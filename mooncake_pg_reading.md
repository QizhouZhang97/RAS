# Mooncake PG 代码阅读笔记

rank 3 退出后，剩下三个进程连续做了两次 `all_reduce(SUM)`。[日志里两次都是 6](mooncake_pg_demo/sample_output.txt#L21-L31)，**为什么第一次要丢，第二次才能用？**

先跟着这次故障读到第 4 章。查实现可以直接看 [故障时序](#故障时序)、[扩容时序](#扩容时序)、[接回时为什么要清计数器](#56-接回时为什么要重置轮次) 或 [源码索引](#5-源码索引)。

## 1. 一个组的六个阶段

Mooncake PG 是 `torch.distributed` 的进程组（Process Group）后端。它允许在预留容量内增减成员，幸存者可以继续用原来的组，组内编号也不变。

假设有 5 个座位，先坐 4 人，每人贡献 `rank + 1`。比较图中 ② 和 ③ 的 **rank 3 那一格**：求和开始时，大家还要不要等它？

![② 按四人名单发起，缺 rank 3；③ 按三人名单重新发起。接回、扩容、缩容后分别得到 10、15、10](figures/pgreading/pgr_seats.svg)

② 是**失败的四人求和**。中途换名单补不回缺失的输入，得到 6 只是这个例子的巧合。③ 是三人拿原始输入 `1、2、3` 发起的**新操作**。Mooncake PG 负责换名单，调用方负责丢弃失败结果、安排重算。

顺带一个容易踩的点：`getSize()` 不是人数。[假如摘掉的是中间的 rank 1](figures/pgreading/pgr_fault_vs.svg)，名单变成 `[1,0,1,1,0]`，参与者 3 人，`getSize()` 却是 4，因为它等于最高的活跃编号加一。要知道有几个人，得数名单里的 1。

## 2. 谁能改名单

rank 1 写不到 rank 3，可能是 rank 3 退出了，也可能只是两者之间的链路断了。如果 rank 1 自己把 3 删掉，rank 2 还在等 3，同一次求和就有了两份名单。

![Worker 发现传输失败，Agent 上报，Coordinator 裁决，各进程的 Communicator 应用新视图](figures/pgreading/pgr_roles.svg)

图里的几个角色，后面一直用这些名字：

| 名字 | 是什么 |
|---|---|
| Coordinator | 唯一能改名单的裁决者，只在 rank 0 的进程里 |
| Agent | 每个进程在 Coordinator 那里的代表：上报、收视图、回执 |
| Communicator | 一个组在本进程里的对象，手里拿着本地的名单 |
| Worker | 后台线程，真正执行 `all_reduce` 的数据传输 |
| LinkManager | 探测本进程到其他 rank 的链路通不通 |
| Transfer Engine | 底层的 RDMA 传输库，不属于 PG |

几个词在文中是同一个意思：**名单 = 成员表 = `active_ranks`**；**视图 = 组视图 = `GroupView`**；**回执 = ACK**；**会话版本 = `rank_epoch`**（同一个 rank 换了进程就加一）。函数名带下划线的是 Python 接口（`join_group`、`sync_after_failure`），驼峰的是对应的 C++ 实现（`joinGroup`、`syncAfterFailure`）。**端点**指一个进程公布出来的接收缓冲区地址。

Worker 报告的是“**我到谁不通**”。Coordinator 发回的是“**这个组下一步和谁通信**”。它把成员、缓冲区地址和版本号 `epoch` 放进一份组视图 `GroupView`。各进程收到后分别更新本地的 Communicator，更新时间可能不同。

## 3. rank 3 已经健康，为什么只算出 4

故障怎么处理放在 4.3 讲。这里先跳到第 ④ 步之前看一个反直觉的现象，因为它能说明为什么一个 rank 身上要有三套状态。

替换 rank 3 的新进程刚连通，先自己做一次预热。此时老成员仍算 `1 + 2 + 3 = 6`，新进程只得到自己的 `4`，两边都没算错。

先竖着读橙色一列，再向右看到接回：

![rank 3 的链路已通、组内尚未激活、本地只能预热。join 等到本地应用激活视图才返回](figures/pgreading/pgm_rank3_life.svg)

同一个 Coordinator 管的进程组成一个 **world**，里面可以有多个组。`Healthy` 表示进程已进入 world 的互通集合，`Active` 表示某个组选中了它，`Isolated` 表示它本地只能和自己算。前两项由 Coordinator 维护，最后一项是本地 Communicator 的执行模式。

[状态图：进程健康与组内资格怎样独立变化](figures/pgreading/pgr_states.svg)

## 4. 从建组到缩容

### 4.1 建组要等谁

只等创始成员 0–3，不等预留的 rank 4。四人都健康、两两互通、都发布了接收数据的端点，且都确认已应用初始视图后，组才进入 `Ready`。

[与 NCCL 对照](figures/pgreading/pgr_build.svg)：NCCL 2.32.7 默认也有常驻的 RAS 保活和诊断。区别在成员怎么变：`ncclCommShrink` / `ncclCommGrow` 返回新 comm，Mooncake 给原组下发新视图。

### 4.2 正常求和时数据走哪条路

① 只看 rank 1 的接收区：四个发送方通过 Transfer Engine 各写一个格子，自己也写。**数据和求和结果都不经过 Coordinator。** 这里和后面的缓冲区分析用 CPU 或默认的 `legacy` GPU 路径。

![四人分别写数据和同步标志，rank 1 在本地求和得到 10](figures/pgreading/pgr_allreduce.svg)

标志表示“**数据写到了**”，不表示“**对方读完了**”。这个差别决定了[下一次能不能覆盖同一块内存](#55-worker-如何复用双缓冲)。

### 4.3 故障后怎么判断能否重算

② rank 3 退出，幸存者按旧名单发起求和。默认配置下，发现传输失败的 Worker 上报并等待 `sync_after_failure`。同步成功只保证**本地**已经应用裁决返回的视图或更新版本，不保证其他人也换好了，更不会自动重做这次求和。

[演示脚本](mooncake_pg_demo/mooncake_pg_demo.py#L162-L184) 用 `mooncake.pg`（下称 `pg`）分开回答两个问题：

1. **这次能用吗？** 等任务完成后查 `pg.get_local_success(work)`。样例返回 `False`，`pg.get_failed_ranks_hint(work)` 下标 3 的值为 1。丢弃这次结果，哪怕值恰好是 6。反过来，`True` 也只代表本端没观察到失败。
2. **下次和谁算？** 查 `pg.get_active_ranks(group)`。③ 三个幸存者按 `[1,1,1,0,0]` 重新求和。`all_reduce` 会改写输入，重算前要恢复原值；不能把上次的三个 6 再加一遍。

[为什么样例等了约 31 秒](#故障时序) · [三种配置：自动摘除、延后同步、框架指定摘谁](figures/survey/ep_pg_modes.svg)

### 4.4 接回和扩容时谁等谁

④ 替换进程用原来的 rank 3 登记，⑤ 新进程占预留的 rank 4。登记以后，两者都要过同一关：**加入方说“我准备好了”，组里有人提议“让它进来”。**

- 加入方调 `join_group`，停止接新操作、排空本地任务，声明就绪，然后**留在调用里等激活**。
- 老成员可等 `get_peer_state` 提示就绪，再调 `recover_ranks`（和 `activate_ranks` 都调用 `activateRanks`）。目标已登记时，提案先到也可以排队。**别等 `join_group` 返回才提案**，否则双方都在等。
- Coordinator 检查未来整组的健康、端点和双向连通性。新人应用激活视图后 `join_group` 就能返回；提案者要等所需回执收齐才能收到 `Applied`。[看两个返回点](#扩容时序)

另一种情况是**原位接回**：原进程还在，只因链路故障被摘。它保留原 Communicator，恢复后在 `join_group` 里重新发布端点。④ 则是**新进程替换**。

### 4.5 缩容为什么还要等被停用的人

⑥ 五人先做完最后一次求和，再由 rank 4 调 `deactivate_ranks([4])`。它也要确认已停用自己，否则其他人开始四人求和时，它还可能按五人名单发数据。停用只改变这个组的成员资格，不把进程判坏。示例等停用完成后才销毁进程组。

## 5. 源码索引

- **建组或接回失败**：[对象归属](#51-哪些资源按组分配) → [建组入口](#52-建组卡在哪一步) → [操作准入](#53-communicator-允许谁发起操作) → [激活时序](#扩容时序)。
- **求和卡住或数据被覆盖**：[共享状态](#54-如何从组内编号找到进程) → [双缓冲与计数器](#55-worker-如何复用双缓冲) → [换成员](#56-接回时为什么要重置轮次)。`send` / `recv` 另看 [P2P](#57-p2p-为什么由接收方先发消息)。
- **定位摘除决策**：[链路探测](#58-linkmanager-如何确认链路恢复) → [Agent 应用视图](#59-agent-何时回执) → [Coordinator 裁决](#510-coordinator-如何决定摘谁) → [排除旧消息](#511-四种编号各挡什么)。复用设计前看 [5.13](#513-复刻时的边界)。

行号对应 Mooncake 上游 `3c1cfbf6`，路径相对 `mooncake-pg/`。双栏图按需展开，左边是源码行号，右边是运行过程，点图可看原图。[HIP 样例与上游有一处影响接回的区别](#样例与上游的区别)。

### 5.1 哪些资源按组分配

在 rank 1 上再建一个同设备的组，新增的是成员表和缓冲区，执行通信的线程仍可共用。代价是一个组在 Worker 里阻塞时，同设备其他组的任务也可能停下来。

![一个进程内，Context 持有控制面，Worker 按设备共享，Communicator 和缓冲区按组分配](figures/pgreading/pgr_ownership.svg)

<details>
<summary>查线程和销毁顺序</summary>

- **每组**：`MooncakeCommunicator` 持有 `TransferGroupMeta` 和 `P2PProxy`。后两者有共享引用。销毁时先处理在途任务、释放数据面资源，最后 `unregisterGroup`。
- **同一 Context 的每个设备**：`MooncakeWorker` 一个集合通信线程，Manager 持强引用；`P2PDeviceWorker` 收、发各一个线程，Manager 只持弱引用。
- **每个本地 Context**：`LinkManager` 一个轮询线程；`AgentHost` 一个状态机执行线程、一个设备端点安装线程、两个 RPC 服务线程。仍有 Communicator 时销毁 Context 会报 `ResourceBusy`。
- **每个 world**：global rank 0 的 Context 另有 `CoordinatorHost`，一个状态机执行线程、两个 RPC 服务线程。

</details>

### 5.2 建组卡在哪一步

先分清在建**进程的控制面**，还是在建**一个组**。

1. `torch/src/pg_py.cpp:31–106`：`createMooncakeBackend` 调 `initControlPlane`。第一次传入的 `group_rank` 成为进程的 global rank。rank 0 把 Coordinator 地址写进 PyTorch Store，各进程读出地址并注册 Agent。`call_once` 限制的是这层封装；C API 可以建多个 Context。
2. `src/mooncake_communicator.cpp:770–816`：每个组等 Agent 注册（30 s），再 `registerGroup`、发布本地端点、等组 `Ready`（300 s）。这两个超时分别计时。**组已 Ready 不代表后来登记的成员已 Active**，后者还要走 `join_group`。

<details>
<summary>双栏源码图 · 从 PyTorch 入口到创始成员回执</summary>

[![Context 初始化、Communicator 注册和 Ready 的条件](figures/pgreading/pgc_create.svg)](figures/pgreading/pgc_create.svg)

</details>

### 5.3 Communicator 允许谁发起操作

同样是 `Inactive`，新来的 rank 3 能预热，被停用但没退出的 rank 4 却不能。区别在 `checkOpState()` 看到的**本地模式**（`mooncake_communicator.cpp:831–864`）：

- `Isolated`：新人的有效名单只有自己，允许本地集合通信。此时 `getSize()` 仍返回创建时声明的大小。
- `Quiescing`：`joinGroup()` 已经开始，拒绝新集合通信和点对点操作。
- `Normal`：按组视图通信。被停用的进程仍在这个模式，自己的位是 0，发起集合通信会被拒绝。点对点不要求双方都是 Active，但要有有效组和已分配的对端编号。

<details>
<summary>双栏源码图 · 三种模式、操作检查与控制面回调</summary>

[![Communicator 将应用操作交给 Worker，将组视图写入本地状态](figures/pgreading/pgc_communicator.svg)](figures/pgreading/pgc_communicator.svg)

</details>

### 5.4 如何从组内编号找到进程

Worker 服务多个组。每个任务槽带一个指向本组 `TransferGroupMeta` 的指针，里面有两套下标。假设从原来的 world 另建子组 `[1,2,3]`，要找**组内 rank 2**：

- 给谁写数据？查 `activeRanks[2]` 和 `segmentInfos[2]`，都按**组内编号**。
- 还是原来那个进程吗？先查 `rank_order[2] = 3`，再按 **global rank** 查 `rankEpochs[3]` 和 `rankStates[3]`。

`activeRanks` 属于组，`failed_ranks_hint` 随本次操作传入。前者回答“和谁通信”，后者回答“这次和谁通信失败”。

<details>
<summary>双栏源码图 · TransferGroupMeta 字段、读写线程与下标</summary>

[![组内编号经 rank_order 映射到全局编号](figures/pgreading/pgc_group_meta.svg)](figures/pgreading/pgc_group_meta.svg)

</details>

### 5.5 Worker 如何复用双缓冲

**先看一次覆盖会出什么错。** 一次大求和可以拆成多片，每片占一个任务槽。下面把三次小求和都设成一片，依次用前半、后半、前半。rank 0 算完第一片时，rank 1 可能还在读它。

![rank 0 想用片 2 覆盖片 0，必须先确认 rank 1 已经读完前半块](figures/pgreading/pgm_double_buffer.svg)

这个交错来自 `tests/test_pg_half_reuse.py:616–645`，图中把预热后的已读数记作 0。rank 1 发标志时已读数是 0，rank 0 就得等它**至少读完 1 轮**才能再写前半块。后续标志捎来的数字不够新，就直接 READ 对端的计数。

**再看三个计数为什么不能合并。** 从零开始，固定四人，连续做四次单片求和。只看橙框里的第 3 次：前半块第 2 轮已经开始，但读完的仍只有 1 轮。

![第 3 次处理中已提交 3 片，前半块已开始 2 轮，只读完 1 轮；拷出后才记为读完 2 轮](figures/pgreading/pgm_counters.svg)

`taskCount` 的旧值选半块，`bufferHalfRuns` 的旧值给这半块的标志编号，结果拷出后才加 `halfReads`。所以第 3 次用的是**前半块、1 号标志**，不是 2 号。各端进度可以不同，但对同一片的选择要相同。

[选读：16 B 标志怎样同时传轮次和已读数](figures/pgreading/pgm_flag.svg)

<details>
<summary>双栏源码图 · 任务槽、传输状态与 CPU / GPU 分工</summary>

[![Worker 从等待读者、传输数据到同步标志和释放任务槽](figures/pgreading/pgc_worker.svg)](figures/pgreading/pgc_worker.svg)

看 CPU 路径可按这三处走：`mooncake_worker_host.cpp:221` 选半块，`mooncake_worker_thread.cpp:259–262` 取轮次号，回到 `mooncake_worker_host.cpp:236–242` 的归约回调累加已读数。

`legacy` GPU 在同一条 stream 上依次执行归约和已读计数 kernel。GPU 选 `new` 时，`allReduceGpu` 转到 `device_collective_->enqueueAllReduce`，不走这套 Worker 计数（`mooncake_communicator.cpp:1052–1064`）。

</details>

### 5.6 接回时为什么要重置轮次

现在让 rank 3 缺席几轮。为了看清计数，下面只算单片求和：老成员做一次正常、一次故障，摘除后再算两次；新 rank 3 在接回前自己预热一次。这是按源码推演的操作序列，不是演示脚本的逐次记录。

![不清计数会选错半块；只清 taskCount 则同一半块仍差一轮；两项都清才会互相等到前半块 0 号](figures/pgreading/pgm_apply_mismatch.svg)

`applyGroupState()` 区分两种变化（`mooncake_communicator.cpp:1855–1928`）：

- **只摘人**：有效名单变了，`taskCount` 归零。幸存者收到视图时可能正好差一片，保留各半块的轮次，避免各自在不同片之间重启编号。
- **有人加入**：只清 `taskCount`，rank 0 仍在等前半块的 2 号，rank 3 却在发 1 号。还要清 `bufferHalfRuns`，两边才能从前半块、0 号标志重新开始。

仅发布端点或声明就绪也能推进 `epoch`，但只要有效名单和执行模式没变，`taskCount` 就不重置。

**为什么不清 `halfReads`？** 因为新人虽然没参加上一轮，它写进来的数据照样可能盖住别人上一轮还没读的数据。

原因是每个 rank 的格子起点 = 组内编号 × 这一片每格的大小，而每格的大小会变。举个例子：

- 上一片每格 8 B：rank 1 的格子占 `[8, 16)`。
- 这一片每格 4 B：rank 3 的格子从 `3 × 4 = 12` 开始，占 `[12, 16)`，正好落在 rank 1 上一片的格子里。

所以新人写之前，也要确认对端已经把上一轮读完。做法是：老成员清零前，把“我这半块已经开始了几轮”记到 `admissionHalfRuns` 里交接给新人。上图里 rank 0 的前半块已开始 2 轮，rank 3 要等 rank 0 的 `halfReads[前]` 涨到 2，才往 rank 0 的前半块写。

<details>
<summary>双栏源码图 · applyGroupState 的计数交接、成员表和发布顺序</summary>

[![相同组视图在 Normal 和 Isolated 下会产生不同的本地名单](figures/pgreading/pgc_apply_group_state.svg)](figures/pgreading/pgc_apply_group_state.svg)

</details>

### 5.7 P2P 为什么由接收方先发消息

接收方先从池里取一块内存，把“写到哪、能写多长”作为 `credit` 写给发送方。发送方写数据，再写 `ack`。**发送方写完 ack 就能还发送块，接收方把数据拷给用户后才能还接收块。** 收发池分开，避免两边都把块占来接收，却拿不到块发送。

<details>
<summary>双栏源码图 · credit / ack、收发池以及超时后的异步重置</summary>

[![P2PProxy 维护每组队列，P2PDeviceWorker 管理同设备共享的收发池](figures/pgreading/pgc_p2p.svg)](figures/pgreading/pgc_p2p.svg)

</details>

### 5.8 LinkManager 如何确认链路恢复

首次握手时，编号大的一端往小的一端写签到标记，写失败就拆掉这次连接再试。已经 `Connected` 后，数据传输失败触发的是**对现有链路的健康检查**：探测失败先退避重试，成功则通知 Agent。链路恢复只更新连通性，不会自动激活已被摘掉的成员。

<details>
<summary>双栏源码图 · 首次握手、探测重试和拆链条件</summary>

[![LinkManager 区分握手失败与已连接后的健康检查失败](figures/pgreading/pgc_link_manager.svg)](figures/pgreading/pgc_link_manager.svg)

</details>

### 5.9 Agent 何时回执

`AgentStateMachine` 决定要做的事，`AgentHost` 执行。收到激活视图后，先调 `applyGroupState`，再唤醒本地 `join` 等待者，处理完这批动作才回 ACK。顺序不能反：`joinGroup` 醒来就会检查模式是否为 `Normal`、自己是否已在名单上。

同一份视图可能从主动推送和 `sync_after_failure` 的响应各来一次。`agent.cpp:216–245` 丢弃旧版，跳过同版同内容；同版却不同内容会报错。

<details>
<summary>双栏源码图 · Agent 的串行执行线程与回调顺序</summary>

[![Agent 的消息来源、视图应用顺序和 RPC 分工](figures/pgreading/pgc_agent_host.svg)](figures/pgreading/pgc_agent_host.svg)

`registerGroup`、`publishLocalEndpoint`、`unregisterGroup` 在执行线程里等同步 RPC，期间其他消息会排队。`syncAfterFailure` 则在调用方线程等 RPC，执行线程仍能处理推送。执行线程上的回调不能对同一队列调用 `postAndWait`。

</details>

### 5.10 Coordinator 如何决定摘谁

主例里 rank 3 进程退出，心跳超时可以直接判 `Offline`。换一种故障：**四个进程都活着，只有 rank 1 报告它连不上 rank 3**。等对账窗口结束，看 `CentralizedCoordinatorStateMachine::extendHealthySet()`（`src/control_plane/coordinator.cpp:1115–1192`）。

必须双向都通才算一条边。rank 0、2 各有 3 个邻居，rank 1、3 各有 2 个。算法先去掉邻居最少的，平局去掉编号大的，所以去掉 3。留下的 0、1、2 已两两互通。这个选择不能证明是 rank 3 坏了；它从 `Healthy` 退到 `Synced`，不是 `Offline`。

<details>
<summary>双栏源码图 · 从四人的链路矩阵算出健康集合</summary>

[![找出连接最少的 rank，打破平局并尝试补入互通成员](figures/pgreading/pgc_healthy_set.svg)](figures/pgreading/pgc_healthy_set.svg)

</details>

**影响哪些组？** 健康集合是 world 级的。关窗时，`applyAutoDeactivate()` 会从每个已 Ready、开启自动摘除且仍把 3 列为 Active 的组里摘掉它。计划停用只改提案指定的组。

<details>
<summary>双栏源码图 · 同一个 rank 在两个组里，故障和停用有何不同</summary>

[![组 A 里发现的链路故障可以影响组 B，主动停用则不会](figures/pgreading/pgc_world_vs_group.svg)](figures/pgreading/pgc_world_vs_group.svg)

</details>

**推给谁，等谁回？** 视图推给在线、已登记且未退组的成员，包括 `Inactive`。计划变更只等新旧两份名单中至少一次为 `Active` 的在线成员。故障自动摘除不等这组回执。

<details>
<summary>双栏源码图 · 对账窗口、停用提案与回执超时</summary>

[![Coordinator 怎样处理链路报告、成员提案和未回执的 rank](figures/pgreading/pgc_coordinator_host.svg)](figures/pgreading/pgc_coordinator_host.svg)

</details>

### 5.11 四种编号各挡什么

rank 3 的编号可以复用，但**进程、组视图、内存地址、通信轮次**各有自己的新旧：

- `rank_epoch`：新 Agent 会话接管 rank 3 后，旧会话的链路报告不能用来摘新进程。
- 组 `epoch`：接回后不能再装上“摘除 rank 3”的旧视图。它是版本号，不是推送次数或求和次数。
- `endpoint_epoch`：同一进程重新发布端点，即使地址没变，也可能需要刷新访问凭证。
- 半块轮次：同一个标志格被反复使用，上一轮迟到的标志不能当成本轮到达。这里有两种比法：
  - 等标志时，只看标志是否有效、轮次号对不对。
  - 要用标志里捎带的已读数时，还要多核对一项：写标志的是不是对端现在这个进程（`rank_epoch` 的低 8 位）。

<details>
<summary>双栏源码图 · 四个具体的比较与处理分支</summary>

[![旧会话丢弃、旧视图跳过、端点变化刷新、轮次不符继续等](figures/pgreading/pgc_epochs.svg)](figures/pgreading/pgc_epochs.svg)

</details>

### 5.12 两条完整时序

#### 故障时序

② → ③，看 rank 0 的两件事：**本地什么时候换成三人表，失败任务什么时候结束**。图中视图推送先到，Worker 还在等同步请求的回复。

![心跳先超时，Coordinator 摘掉 rank 3；等对账窗口结束才回复 sync。首次结果作废，三人重新求和](figures/pgreading/pgc_flow_fault.svg)

两个 30 s 可以重叠。心跳从**最后一次收到心跳**算起；对账窗口从**首次收到链路由通变断的有效报告**算起，后来的报告不重开窗口。先后顺序取决于事件到达时间。没有待处理的窗口时，`sync_after_failure` 可以直接拿到当前视图，返回 `NoPending`。

[GPU 样例](mooncake_pg_demo/sample_output.txt#L24-L28) 的 30.7–30.8 s 包括提交、`work.wait()` 和设备同步，不是异步 API 返回耗时，也不是故障处理上限。日志没有分段计时。第二次求和，脚本只校验了和为 6，没有打印 `local_success`；图里写的 `True` 是按“重算时没有传输失败”推出来的，不是日志里的值。

#### 扩容时序

⑤，沿左右两条竖线看：rank 4 等自己被激活，提案者等这次变更提交。图只画 rank 0 提案；[演示脚本](mooncake_pg_demo/mooncake_pg_demo.py#L188-L218) 里老成员都提了同一请求，已生效的重复请求不再改成员。

![新人先独算 5，老组算 10。各自应用激活视图后，新人可从 join 返回，提案者等回执收齐后收到 Applied，五人求和为 15](figures/pgreading/pgc_flow_join.svg)

卡住时先区分在哪一段（`include/control_plane/rpc.h:19–20`、`mooncake_communicator.cpp:1721–1762`）：

- **等准入**：提案入队后有 20 s 的准入期限。例如目标已登记但一直没声明就绪，提案会被拒绝，成员没变。
- **等回执**：准入后另计 20 s。视图已经发出，超时未回执的 rank 被判 `Offline`；不回滚，提案者收到 `AppliedWithDroppedRanks`，要检查 `dropped_ranks`。
- **新人等激活**：`joinGroup` 排空任务、声明就绪之后，`waitUntilRankActive` 最多等 300 s。提案被拒不等于新人也立刻返回。

#### 样例与上游的区别

[单机 GPU 演示](mooncake_pg_demo/README.md) 用的是 `pg-hip-rdma` 分支 `11756277`。它把**替换 rank 3** 和**新增 rank 4** 都按 `world_size=5`、`is_extension=True` 注册。对初始 `rank_order=[0,1,2,3]`、容量 5 的组，两版 `resolveGroupId()` 的判断不同：

- **上游 `3c1cfbf6`**（`coordinator.cpp:1791–1889`）：先找完全匹配。若要追加编号，请求者必须在新增部分。替换 rank 3 应沿用四人顺序、容量仍为 5；到 rank 4 加入才声明五人顺序。直接让 rank 3 申报五人顺序，新增部分只有 4，匹配会失败。
- **HIP `11756277`**（`coordinator.cpp:1842–1896`）：允许已分配但未激活的旧座位按兼容顺序接回。样例中 rank 3 登记时就能扩展编号表，rank 4 仍未激活。

所以[日志中的组版本](mooncake_pg_demo/sample_output.txt) `2 → 3 → 7 → 11 → 12` 是这次 HIP 运行的结果。接回时从 3 到 7，依次是扩展编号表、发布端点、声明就绪、批准激活。只有最后一步让求和从 6 变回 10。

<details>
<summary>另一个实跑对照 · 一个进程同时加入两个 world，为什么两次激活的 epoch 不同</summary>

[C API 实验](mooncake_pg_two_worlds/README.md) 使用同一 HIP 分支的 CPU 通信路径。进程 X 先在 world P，再接入 world D；D 中的 X 激活前只算出自己的 10，激活后和 B 一起算出 110。[完整输出](mooncake_pg_two_worlds/sample_output.txt)

[![左边是两个 world 的加入实验，右边是单 world 的故障实验](figures/pgreading/pgc_demos.svg)](figures/pgreading/pgc_demos.svg)

- `group_D`：建组到 Ready（0 → 2），X 扩展注册（3）、发端点（4）、声明就绪（5）、B 激活 X（6），以后停用 X（7）。
- `group_P`：建组到 Ready（0 → 2），A 停用 X（3）。X 销毁 Communicator，成员变 `Left`（4，这一版没推给 A），再注册（5）、发端点（6）、声明就绪（7）、A 激活 X（8）。

括号中的中间版本由 `processGroupRegistration`、`handlePublishEndpoint`、`handleConfirmReadyForActivation` 和 `tryAdmitPendingProposals` 推算，输出只打印了提案结果的版本。

</details>

### 5.13 复刻时的边界

**先规定上层何时能发下一次通信。** 自动摘除后的 `sync` 是本地同步，不是全组屏障。计划变更前要让老成员停止按旧名单发新任务。`joinGroup()` 排空的是加入方自己的队列，不能替其他成员排空。直接销毁 Communicator 也不等于计划停用：`unregisterGroup` 可以只改 Coordinator 的记录，不向幸存者推送（`coordinator.cpp:460–475`）。

**排查三种容易误判的现象。**

- 建组成功返回却只算到自己：部分注册拒绝会记录警告并回退到本地执行；明确禁止回退的拒绝才直接报错（`agent_host.cpp:308–322`）。
- `joinGroup()` 进入 `Quiescing` 后报错：错误路径没有自动恢复原模式。不能假定已回到可预热状态，也不能直接把它当成一次新的 join。
- 集合通信等了 10 s 仍没结束：默认 10 s 是触发存活探测的阈值。对端一直被判存活但不发正确标志时，Worker 可能继续等（`mooncake_worker_thread.cpp:720–773`）。

**再检查两个实现风险。** 这个版本的 Coordinator 在 global rank 0，没有自动接管；Agent 遇到心跳 RPC 错误会跳过这次响应，不会选主。另一个是本地并发：发布 `epoch` 可以让读到新版本的线程看见先前的写入，却不能保护已在读旧表的任务。`activeRanks[]`、`taskCount` 等仍是普通字段，复刻时需要明确读写互斥或快照的生命周期。这是源码审查结论，未用 TSan 验证。

---

源码基准：Mooncake `3c1cfbf6`，设计说明 `docs/source/design/mooncake-backend-pg.md`；NCCL v2.32.7 `351f33fd`。计数器、单链路故障和跨组影响均为源码推演。配图生成器：[概览](mooncake_pg_reading_figs.py) · [组件与时序](mooncake_pg_components_figs.py) · [机制](mooncake_pg_mechanism_figs.py)。
