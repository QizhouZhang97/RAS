# Mooncake PG 代码阅读笔记

代码版本：Mooncake 上游 `main`（`3c1cfbf6`），NCCL v2.32.7（`351f33fd`）。路径相对 `mooncake-pg/`。

图在 `figures/pgreading/`，由 `mooncake_pg_reading_figs.py`（`pgr_*`）、`mooncake_pg_components_figs.py`（`pgc_*`）、`mooncake_pg_mechanism_figs.py`（`pgm_*`）和 `mooncake_pg_buffer8_fig.py`（`pgx_*`）生成；`figures/survey/` 里的 `ep_pg_*.svg` 复用自 [EP 调研](ep_fault_tolerance_elastic_ep_survey.md)。

## 1. PG 是什么

Mooncake PG 是一个 `torch.distributed` 后端，位置和 NCCL 后端相同。它比 NCCL 后端多一样东西：**组在运行中可以换人，不用重建**。

做法是把“有几个座位”和“谁在座位上”分开：

![座位固定，人可以不在](figures/pgreading/pgr_seats.svg)

摘人、接回、扩容、缩容，都只是改 `active_ranks` 这张掩码。

## 2. 有哪些角色

![每个进程里有什么，谁和谁说话](figures/pgreading/pgr_roles.svg)

| 角色（本文和上游设计文档的叫法） | 源码里的类 | 一句话 | 代码 |
|---|---|---|---|
| Coordinator | `CoordinatorHost`（宿主）+ `CentralizedCoordinatorStateMachine`（状态机） | 唯一的裁决者，只在 rank 0 | `src/control_plane/coordinator_host.cpp`、`coordinator.cpp` |
| Agent | `AgentHost`（宿主）+ `AgentStateMachine`（状态机） | 进程在控制面的代表 | `src/control_plane/agent_host.cpp`、`agent.cpp` |
| LinkManager | `LinkManager` | 探测到其他 rank 的链路 | `src/control_plane/link_manager.cpp` |
| Communicator | `MooncakeCommunicator` | 一个组在本进程里的对象 | `src/mooncake_communicator.cpp` |
| Worker | `MooncakeWorker` | 执行集合通信的后台线程 | `src/mooncake_worker_thread.cpp` |
| P2P Proxy | `P2PProxy` + `P2PDeviceWorker` | 执行点对点收发 | `src/p2p_proxy.cpp` |
| Transfer Engine | `TransferEngine` | 底层 RDMA 传输，不属于 PG | `mooncake-transfer-engine/` |

名字的用法全文统一：讲“谁做什么”时用角色名（Coordinator、Agent），这也是上游设计文档的叫法；第 5 章讲到具体代码时用类名。Coordinator 和 Agent 各拆成两个类：状态机只做判断，收到输入后返回一串要做的事；宿主（`*Host`）负责线程、RPC、定时器，把这些事做掉。所以“Agent”指的是 `AgentHost` 和它里面的状态机这一整个角色，不是两个角色。

记住一条就够：**数据面只报告，控制面才裁决。** Worker 看到失败只上报，成员只由 Coordinator 改。

## 3. Coordinator 管的两套状态

![Coordinator 手里的两套状态](figures/pgreading/pgr_states.svg)

后面所有流程，都是在这两套状态上走箭头。

## 4. 角色怎么配合

### 4.1 建组

![建组：NCCL 和 Mooncake PG 各做了什么](figures/pgreading/pgr_build.svg)

看下面那一行即可，上面一行是 NCCL 的做法，放在一起是为了对比最后一格。

### 4.2 正常通信

只走数据面，不经过 Coordinator。

![一次 all_reduce：数据面怎么走](figures/pgreading/pgr_allreduce.svg)

点对点（`send` / `recv`）是另一套协议，由接收方驱动：

1. 接收方留出一块空间，给发送方写一个 credit：“往这里写、写多长”。
2. 发送方把数据写过去，回一个 ack。
3. 接收方看到 ack，把数据拷进用户缓冲区。

### 4.3 故障摘除

![摘除 rank 3：8 个进程里，PG 的各个角色做了什么](figures/survey/ep_pg_remove.svg)

上图是默认模式。失败的操作要不要等对账、由谁决定摘人，有三种配置：

![三个模式：谁决定摘除，谁等待成员同步](figures/survey/ep_pg_modes.svg)

### 4.4 加入

扩容、替换故障进程、原位接回，走的是同一条流程。分两步，由两方分别发起：加入方调 `join_group`，现有成员调 `activate_ranks`（Python 还导出 `recover_ranks`，两者都调 C++ 的 `activateRanks`）。两个调用可以并发发起：激活的条件是目标已声明就绪，不是 `join_group` 已返回（它要等激活完成才返回），激活提案先到会在 Coordinator 里排队。

![接回 rank 3：新进程顶替原来的 rank 3，各个角色做了什么](figures/survey/ep_pg_rejoin.svg)

三种情形只在开头不同：

| 情形 | 加入方是谁 |
|---|---|
| 扩容 | 新进程，占一个没用过的预留座位 |
| 替换 | 新进程，用原来的 rank 重新注册；旧进程留下的链路记录和端点作废 |
| 原位接回 | 原进程没死，链路恢复后直接调 `join_group`，不用重启 |

### 4.5 计划缩容

任意在线 rank 调 `deactivate_ranks`，Coordinator 把目标从 `Active` 改成 `Inactive` 并下发新视图。被缩掉的进程没有被标成不健康，想回来就再走一遍 4.4。

## 5. 源码分析

按组件读。每个组件一张图：左半边是“代码在哪”（行号范围，条形长度是行数），右半边是它怎么工作（状态、数据流、内存布局、具体数字），每块最多一句解释，红字只标异常和关键限制。
行号对应上游 `main`（`3c1cfbf6`），路径相对 `mooncake-pg/`。

阅读顺序是从应用往下：先看对象怎么建起来（5.1–5.2）；再看一个组内部：Communicator 的职责（5.3）、控制面和数据面共享的状态（5.4）、正常通信怎么完成（5.5）、成员变化为什么会破坏正常通信以及怎么解决（5.6）、点对点（5.7）；然后是进程级和全局的控制面（5.8–5.10）；5.11 集中讲四种编号，5.12 把它们串成加入和故障摘除两条完整流程，5.13 是复刻指南。

图里的例子都是自带的：一个组，rank 0 是老成员，rank 1 是新人；讲故障时是 rank 0–3 的组里 rank 3 挂掉。不需要先看任何实验。

### 5.1 组件总览和对象生命周期

![include/ 里的类：谁拥有谁](figures/pgreading/pgr_ownership.svg)

| 组件 | 数量 | 线程 | 活到什么时候 | 实现 | 行数 |
|---|---|---|---|---|---|
| MooncakePGContext | 本进程参加的每个 world 1 个；PyTorch 入口把它做成进程单例，所以只能 1 个 | 无 | 手动销毁；必须先销毁它的所有 Communicator | `src/mooncake_communicator.cpp:211-483` | 约 270 |
| MooncakeCommunicator | 每组 1 个 | 无 | 手动销毁；最后一步才退组 | `src/mooncake_communicator.cpp:488-2043` | 约 1560 |
| TransferGroupMeta | 每组 1 个 | 无（纯数据） | `shared_ptr`，可能比 Communicator 活得久 | `include/mooncake_worker.cuh:181-261` | 81 |
| MooncakeWorker | 每设备 1 个 | 1 个 | Manager 强引用，活到 Context 销毁 | `src/mooncake_worker_host.cpp`、`mooncake_worker_thread.cpp`、`mooncake_worker.cu` | 353 + 934 + 246 |
| P2PProxy | 每组 1 个 | 无（借 Worker 的线程） | `shared_ptr`，排空后释放 | `src/p2p_proxy.cpp:38-1323` | 约 1300 |
| P2PDeviceWorker | 每设备 1 个 | 2 个 | Manager 弱引用，随该设备最后一个 Communicator 销毁 | `src/p2p_proxy.cpp:1325-1650` | 约 330 |
| LinkManager | 每个 Context 1 个 | 1 个轮询线程 | 同 Context | `src/control_plane/link_manager.cpp` | 555 |
| AgentHost + 状态机 | 每个 Context 1 个 | 2 个执行线程，2 个 RPC 线程 | 同 Context | `src/control_plane/agent_host.cpp`、`agent.cpp` | 844 + 499 |
| CoordinatorHost + 状态机 | 每个 world 1 个 | 1 个执行线程，2 个 RPC 线程 | 同 global rank 0 的 Context | `src/control_plane/coordinator_host.cpp`、`coordinator.cpp` | 372 + 2175 |

### 5.2 Context 和 Communicator 如何创建

![Context 和 Communicator 是怎么建起来的](figures/pgreading/pgc_create.svg)

PyTorch 的入口在 `torch/src/pg_py.cpp`，第一次建组时触发，整个进程只跑一次：

```text
dist.init_process_group(backend="mooncake")
  └─ createMooncakeBackend()                          pg_py.cpp:84
       └─ initControlPlane(store, rank, MAX_RANKS)    pg_py.cpp:45
            ├─ getContext()                           创建空的 Context 单例
            └─ call_once 里依次：
                 ① MooncakePGContext::initialize      mooncake_communicator.cpp:211
                 ② launchCoordinator                  :289  仅 rank 0，把地址写进 TCPStore
                 ③ connectCoordinator                 :316  从 TCPStore 读地址，起 AgentHost 并注册
```

- 这里的 `rank` 被当作 global rank，只有第一次调用的值生效，所以第一个建的组里的 rank 决定了谁是 rank 0。
- Coordinator 的地址靠 PyTorch 的 TCPStore 传递。TCPStore 是 PyTorch 自带的键值服务，服务端在 rank 0，NCCL 后端用它传 `ncclUniqueId`，模式相同。这句关于 PyTorch 内部的描述没有对着源码核实。

### 5.3 Communicator：控制面和数据面的桥梁

![Communicator：控制面和数据面之间的桥](figures/pgreading/pgc_communicator.svg)

成员变化进入数据面的入口是 `applyGroupState()`。它除了改成员表还要处理通信计数器，这要先知道一次集合通信怎么完成，所以放到 5.6 讲。

### 5.4 TransferGroupMeta：双方共享什么状态

![TransferGroupMeta](figures/pgreading/pgc_group_meta.svg)

### 5.5 Worker：一次集合通信怎么完成

一个 GPU 上的 all_reduce，从提交到算完经过哪些组件：

![一个 GPU 任务从提交到算完](figures/pgreading/pgm_gpu_task.svg)

![MooncakeWorker](figures/pgreading/pgc_worker.svg)

Worker 不属于任何组：任务槽里带着 `TransferGroupMeta` 的指针，线程按这个指针找到组。归约在 CPU 路径上由 Worker 线程的收尾回调做；GPU 路径上由排在同一个 stream 上的 kernel 做，Worker 线程只负责传输和放开任务槽。这一节讲的是 CPU 和默认的 legacy GPU 后端；GPU 选了 new 后端时，`all_reduce` 不经过 MooncakeWorker 和这三个计数器（`mooncake_communicator.cpp:1052`）。

接收缓冲区分前后两半，轮流用。只有两半，第三片就得复用第一片用过的那一半，这时对端可能还没读完：

![双缓冲](figures/pgreading/pgm_double_buffer.svg)

还有一种要等的情况图里没画：片的大小会变，格子起点 = 组内 rank × 这一片的大小，所以上一片没参加的 rank，它这一片的格子也可能压在别人上一片的数据上，同样要等对端读完。

收发双方没有握手。“这一片用哪半块”“等几号标志”“对端读完没有”，各由一个计数器回答，每个 rank 自己数：

![三个计数器](figures/pgreading/pgm_counters.svg)

### 5.6 成员变化如何影响正在运行的数据面

rank 3 重启后要接回来。它不在的这段时间，rank 0–2 又做了几次 all_reduce；它自己重启后计数器从头数。现在 Coordinator 批准 rank 3 回来，Communicator 只把成员表里 rank 3 那一位改回 1 够吗？

不够。双方下一次写的半块、等的标志编号都对不上：

![rank 3 接回时两边互相等不到](figures/pgreading/pgm_apply_mismatch.svg)

所以 `applyGroupState()` 除了更新成员表，还要处理 5.5 的计数器。它是成员变化进入数据面的唯一入口：

![applyGroupState()](figures/pgreading/pgc_apply_group_state.svg)

### 5.7 P2P：一次点对点通信怎么完成

![P2PProxy 和 P2PDeviceWorker](figures/pgreading/pgc_p2p.svg)

### 5.8 LinkManager：链路如何建立和恢复

![LinkManager](figures/pgreading/pgc_link_manager.svg)

### 5.9 Agent：本地状态如何更新

![AgentHost](figures/pgreading/pgc_agent_host.svg)

有几个阻塞调用把同步 RPC 放在执行线程上跑（`registerGroup`、`publishLocalEndpoint`、`unregisterGroup`），期间这个 Agent 处理不了别的消息，最长 30 s。

### 5.10 Coordinator：成员如何裁决

![CoordinatorHost](figures/pgreading/pgc_coordinator_host.svg)

对账窗口到期时具体摘谁，由 `extendHealthySet()` 决定。心跳或回执超时走另一条路径 `handleTimedOutAgent()`（`coordinator.cpp:908-961`）：不等窗口，立刻重算健康集合并摘人，而且不要求组已 Ready。

![裁决算法](figures/pgreading/pgc_healthy_set.svg)

健康集合是整个 world 一份，所以一个组里发现的故障会影响所有组：

![一个组出故障，会不会影响另一个组](figures/pgreading/pgc_world_vs_group.svg)

### 5.11 四种编号：怎么认出“这是旧的”

![四种编号](figures/pgreading/pgc_epochs.svg)

### 5.12 两条完整流程：加入和故障摘除

**加入**

![一次加入，从头到尾](figures/pgreading/pgc_flow_join.svg)

**故障摘除**

![一次故障摘除，从头到尾](figures/pgreading/pgc_flow_fault.svg)

**实跑对照（可以跳过）**

上面两条流程各有一个可以跑的实验：加入对应 [mooncake_pg_two_worlds/](mooncake_pg_two_worlds/) 的第 2、3 步（进程 B 是上图的 rank 0，X 是 rank 1），故障摘除对应 [mooncake_pg_demo/](mooncake_pg_demo/) 的第 3 步（实测第一次 all_reduce 约 30.7 s 返回）。

![两个可以实跑的实验](figures/pgreading/pgc_demos.svg)

组 epoch 的每一次加 1 都能在源码里找到出处，两个 world 实验实跑的数字和下表一致。

**group_D**（实验输出：激活后是 6，停用后是 7）

| epoch | 事件 | 出处（`coordinator.cpp`） |
|---|---|---|
| 0 | B 建组，B 是 Active，组状态 Bootstrapping | `processGroupRegistration` |
| 1 | B 发布端点后条件满足，进入 BootstrapSyncing | `checkGroupTransitions` |
| 2 | B 回执，进入 Ready。B 的 `CommCreate` 在这里返回 | `commitBarrier` |
| 3 | X 以扩展方式注册，`rank_order` 变长，X 是 Inactive | `processGroupRegistration` |
| 4 | X 发布端点 | `handlePublishEndpoint` |
| 5 | X 调 `CommJoin`：Inactive → AwaitingActivation | `handleConfirmReadyForActivation` |
| 6 | B 调 `CommActivateRanks`：X 变 Active | `tryAdmitPendingProposals` |
| 7 | B 调 `CommDeactivateRanks` | 同上 |

**group_P**（实验输出：停用后是 3，重新激活后是 8）

| epoch | 事件 |
|---|---|
| 0 → 2 | A、X 建组到 Ready |
| 3 | A 停用 X |
| 4 | X 销毁 Communicator：`unregisterGroup`，X 变 Left。这一版不推给 A |
| 5 | X 重新注册：Left → Inactive，座位号不变 |
| 6 | X 发布端点 |
| 7 | X 调 `CommJoin` |
| 8 | A 激活 X |

### 5.13 复刻指南

分三类：不管怎么设计都必须保证的；Mooncake 选的实现方式，可以换；Mooncake 自己没做好、可以改进的。分类是我的判断。

**一、必须保证的正确性条件**

| 条件 | 不满足会怎样 | Mooncake 怎么做到的 |
|---|---|---|
| 一次集合通信里，所有参与者用同一张成员表 | 有的 rank 算三个数、有的算四个，或者有人等一个别人已放弃的对端 | 成员只由 Coordinator 改；带 epoch 的视图。计划内变更（激活、停用）：新旧视图 Active 成员都回执后才回复提案者。故障自动摘除：不等回执，直接推新视图，每个幸存者靠自己的 `syncAfterFailure` 拿到并应用裁决后的视图，它返回成功不代表其他幸存者也已换好（5.9、5.10、5.12） |
| 新成员表生效前，本地数据面已经换好 | 提案者收到“完成”就通信，对端还在用旧表 | Agent 先调 `applyGroupState` 再回执；epoch 最后发布（5.6） |
| 所有参与者对“用哪半块、等几号标志”数得一样 | 互相等不到，卡死 | 加入时全组一起把 `taskCount`、`bufferHalfRuns` 归零（5.6） |
| 对端没读完的数据不能被覆盖，新人也不例外 | 结果算错且没有报错 | 已读计数；写之前读对端的计数；加入时交接旧轮次（5.5、5.6） |
| 换掉的进程、旧视图、旧地址、上一轮的标志都要能认出来 | 新进程被旧证据摘掉，或数据写进已释放的内存 | 四种编号各挡一类（5.11） |
| 留下的成员两两互通 | 集合通信里每个 rank 都要直接写每个成员 | 健康集合算法（5.10） |
| 故障观察只是证据，不能本地改成员 | 各 rank 看法不同，成员表分叉 | Worker 和 P2PProxy 只上报，Coordinator 等一个窗口后统一决定（5.10） |

**二、Mooncake 的实现选择（可以换）**

| 选择 | 换来了什么 | 代价 |
|---|---|---|
| 集中式 Coordinator，跑在 rank 0 | 成员一致变得简单：一个人说了算 | 单点；rank 0 挂了整个 world 不能再变更 |
| 控制面是“纯状态机 + 单线程宿主” | 没有锁，状态机可以脱离网络测试 | 阻塞调用占住执行线程时，这个 Agent 处理不了别的消息 |
| 健康状态 world 级，成员状态 group 级 | 一处发现故障，所有组受益 | 一个组的链路故障会让所有开了自动摘除的组各少一个 rank |
| 健康集合用贪心，平局摘编号大的 | 确定、简单 | 不区分节点坏还是链路坏；不保证留下的人最多 |
| 座位固定，`rank_order` 只增不减 | rank 编号永远稳定，缓冲区按座位预留 | 座位不回收；只有同一个 global rank 能坐回来 |
| Worker 和点对点内存池按设备共享 | 组再多，线程和内存也不涨 | 一个组卡住会拖住同设备上其他组 |
| 数据面以单向 WRITE + 轮询为主；集合通信在标志带回的已读计数不够新时，再 READ 对端的计数 | 不需要对端 CPU 参与收数据 | 需要标志、计数、credit、ack 这一整套来补“被写方不知情” |
| `TransferGroupMeta` 不加锁 | 数据面读成员表没有开销 | 正确性靠约定，不是线程同步（见第三类第 12 条） |
| 加入是两段式：新人 join，老成员 activate | 新人排空、老成员同意，两边都准备好才切换 | 任何一方不动，另一方只能等到超时 |

**三、可以改进的地方**

1. **Coordinator 是单点。** 没有备份，也没有选主。
2. **Agent 不处理心跳失败**（`agent_host.cpp:711`）。Coordinator 挂掉后 Agent 没有任何反应。
3. **只是慢的对端不会被判失败。** 活着但卡住的对端会让集合通信无限等待。
4. **集合通信和点对点都不因对端故障报错。** 只能看失败提示数组和 `local_success`，漏看就会用到不可信的结果。
5. **建组被拒不报错。** Communicator 静默退化成只有自己的本地模式（`mooncake_communicator.cpp:791-805`）。
6. **`joinGroup` 失败后这个 Communicator 就废了**，模式停在 Quiescing，只能销毁重建。
7. **回执超时不回滚。** 视图已经推出去，20 秒内没回执的 rank 被判 Offline，变更照样提交。注意这和提案准入超时是两回事：提案在队列里等了 20 秒仍不满足条件（比如目标还没 join），结果是拒绝，什么都不改。
8. **创始成员缺一个，其他人等满 300 秒。** 建组时所有创始成员在注册之前就算 Active。
9. **`unregisterGroup` 不通知其他成员**（`coordinator.cpp:469-472`）；Agent 正常退出也不改任何组的成员状态（`:332-334`）。
10. **Agent 回调里不能调会阻塞的 Agent 接口**，它们用 `postAndWait`，会死锁。
11. **同步标志不核对发送进程。** 等标志时只看轮次号，靠“加入前排空”排除巧合（5.11）。
12. **`TransferGroupMeta` 的并发安全没有保证。** `activeSize`、`epoch`、模式、`bufferHalfRuns`、`admissionTag` 是原子量；`activeRanks[]`、`taskCount`、`rank_order`、`segmentInfos`、`rankStates` 是普通变量，Agent 线程写的同时 Worker 线程和应用线程在读，按 C++ 标准是数据竞争。“epoch 最后发布”只是发布顺序，不是线程同步。加入时代码只排空新人自己，老成员一侧我没有找到强制排空的代码。复刻时至少给成员表加版本号或读写锁。这是读代码的判断，没有用 TSan 验证。

**这一章哪些核实过，哪些没有**

- 行号：控制面三个组件和 Communicator 的函数起止行是用 grep 从源码取的；`applyGroupState` 的分段、`TransferGroupMeta` 的字段分段、`checkOpState` 是逐行读过的。Worker 和 P2P 的范围来自并行阅读，我抽查了 12 处，其余没有逐条复核。
- 机制描述：对着源码或源码注释写的。设计意图有三种来源：源码注释写明的（握手方向、收发池分开、计数归零的不对称、epoch 最后发布）；设计文档 `docs/source/design/mooncake-backend-pg.md` 写明的（对账窗口、失败提示只是证据）；我从代码行为推的，其中“双缓冲是为了读写错开”在图里标了是推断。
- 三个计数器那张图里 rank 0、rank 1 的数值，是按上游源码推算的，没有在运行时打印核对。
- 裁决算法的例子是按 `extendHealthySet()` 手算的；“一个组出故障影响另一个组”的例子没有跑过。
- 两张流程图：加入流程的 epoch 和两个 world 实验的输出一致。故障流程的步骤顺序来自源码。“进程直接退出时心跳超时先于关窗”是按两个 30 秒常量和 `tick()` 的代码顺序（`coordinator.cpp:807` 在 `:867` 之前）推出的，“30 秒主要花在对账窗口”是从耗时推断的，都没有逐段计时。
- 实验用的是 Mooncake-hip 分支（`pg-hip-rdma`，`11756277`）。它和上游 `3c1cfbf6` 不只是行号有偏移：`coordinator.cpp` 多出的 14 行改了 `resolveGroupId()`，允许已分配但未激活的旧座位以扩展方式重新注册。上游这一版只接受注册者落在新增后缀里（`coordinator.cpp:1861-1866`），所以 `mooncake_pg_demo` 里替换进程 rank 3 按容量 5 重新注册这一步，在上游 `3c1cfbf6` 上会被拒绝，只能在 hip 分支（或带这个修复的上游）复现。
