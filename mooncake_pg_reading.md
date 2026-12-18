# Mooncake PG 代码阅读笔记

代码版本：Mooncake 上游 `main`（`3c1cfbf6`），NCCL v2.32.7（`351f33fd`）。路径相对 `mooncake-pg/`。

图由 `mooncake_pg_reading_figs.py` 生成；`ep_pg_*.svg` 和 `ep_ras_arch.svg` 复用自 [EP 调研](ep_fault_tolerance_elastic_ep_survey.md)。

## 1. PG 是什么

Mooncake PG 是一个 `torch.distributed` 后端，位置和 NCCL 后端相同。它比 NCCL 后端多一样东西：**组在运行中可以换人，不用重建**。

做法是把“有几个座位”和“谁在座位上”分开：

![座位固定，人可以不在](pgr_seats.svg)

摘人、接回、扩容、缩容，都只是改 `active_ranks` 这张掩码。

## 2. 有哪些角色

![每个进程里有什么，谁和谁说话](pgr_roles.svg)

| 角色 | 一句话 | 代码 |
|---|---|---|
| Coordinator | 唯一的裁决者，只在 rank 0 | `src/control_plane/coordinator.cpp` |
| Agent | 进程在控制面的代表 | `src/control_plane/agent.cpp`、`agent_host.cpp` |
| LinkManager | 探测到其他 rank 的链路 | `src/control_plane/link_manager.cpp` |
| Communicator | 一个组在本进程里的对象 | `src/mooncake_communicator.cpp` |
| Worker | 执行集合通信的后台线程 | `src/mooncake_worker_thread.cpp` |
| P2P Proxy | 执行点对点收发 | `src/p2p_proxy.cpp` |
| Transfer Engine | 底层 RDMA 传输，不属于 PG | `mooncake-transfer-engine/` |

记住一条就够：**数据面只报告，控制面才裁决。** Worker 看到失败只上报，成员只由 Coordinator 改。

## 3. Coordinator 管的两套状态

![Coordinator 手里的两套状态](pgr_states.svg)

后面所有流程，都是在这两套状态上走箭头。

## 4. 角色怎么配合

### 4.1 建组

![建组：NCCL 和 Mooncake PG 各做了什么](pgr_build.svg)

看下面那一行即可，上面一行是 NCCL 的做法，放在一起是为了对比最后一格。

### 4.2 正常通信

只走数据面，不经过 Coordinator。

![一次 all_reduce：数据面怎么走](pgr_allreduce.svg)

点对点（`send` / `recv`）是另一套协议，由接收方驱动：

1. 接收方留出一块空间，给发送方写一个 credit：“往这里写、写多长”。
2. 发送方把数据写过去，回一个 ack。
3. 接收方看到 ack，把数据拷进用户缓冲区。

### 4.3 故障摘除

![摘除 rank 3：8 个进程里，PG 的各个角色做了什么](ep_pg_remove.svg)

上图是默认模式。失败的操作要不要等对账、由谁决定摘人，有三种配置：

![三个模式：谁决定摘除，谁等待成员同步](ep_pg_modes.svg)

### 4.4 加入

扩容、替换故障进程、原位接回，走的是同一条流程。分两步，由两方分别发起：加入方调 `join_group`，现有成员调 `activate_ranks`（Python 侧是 `recover_ranks`）。

![接回 rank 3：新进程顶替原来的 rank 3，各个角色做了什么](ep_pg_rejoin.svg)

三种情形只在开头不同：

| 情形 | 加入方是谁 |
|---|---|
| 扩容 | 新进程，占一个没用过的预留座位 |
| 替换 | 新进程，用原来的 rank 重新注册；旧进程留下的链路记录和端点作废 |
| 原位接回 | 原进程没死，链路恢复后直接调 `join_group`，不用重启 |

### 4.5 计划缩容

任意在线 rank 调 `deactivate_ranks`，Coordinator 把目标从 `Active` 改成 `Inactive` 并下发新视图。被缩掉的进程没有被标成不健康，想回来就再走一遍 4.4。

## 5. 源码分析

本节路径相对 `mooncake-pg/include/`，实现文件写成 `../src/...`。目标是看懂“组怎么建、成员怎么变”，所以只展开核心对象和控制面。5.1 到 5.5 是结构，5.6 到 5.10 逐个组件读实现，5.11 用 demo 把它们串起来。

### 5.1 先读哪些，哪些先跳过

| | 文件 | 为什么 |
|---|---|---|
| **先读** | `mooncake_pg.h` | C API，所有功能的入口清单 |
| **先读** | `mooncake_communicator.h` | Context 和 Communicator，见 5.3、5.4 |
| **先读** | `control_plane/`（10 个） | 成员管理全在这里，见 5.5 |
| 用到再查 | `common_types.h`、`error_types.h` | rank 类型、`kMaxNumRanks = 64`；`PG_TRY(...)` 的意思是出错就立刻带着错误返回 |
| 先跳过 | `mooncake_worker.cuh`、`mooncake_worker_kernels.cuh` | all_reduce 等集合通信的执行（主机线程驱动） |
| 先跳过 | `device_comm/`（46 个） | 另一套集合通信实现（kernel 自己发起传输），仅 CUDA，HIP 分支没有打开 |
| 先跳过 | `collective_peer_mappings.h`、`control_plane/collective_algorithm_policy.h` | 集合通信的显存映射和算法选择 |
| 先跳过 | `p2p_proxy.h`、`p2p_progress_timeout.h` | send / recv 的执行 |
| 先跳过 | `gpu_runtime.h`、`pg_utils.h`、`pg_assert.h`、`pg_host_ip_resolve.h` | 工具 |

跳过数据面时只需要记住一个结构：**`TransferGroupMeta`**（`mooncake_worker.cuh:181`）。它是控制面和数据面的交汇点，Communicator 的 `applyGroupState` 把新的成员视图写进去，执行集合通信的线程从里面读。成员变化对数据面的全部影响都经过它。

### 5.2 总图

![include/ 里的类：谁拥有谁](pgr_ownership.svg)

规律只有一条：**按设备共享的东西放在 Context 里，按组独有的东西放在 Communicator 里。** 图里数据面的部分（Worker、P2P、device_comm）可以先不看。

### 5.3 三层：Backend、Communicator、Context

| 类 | 数量 | 是什么 | 位置 |
|---|---|---|---|
| `MooncakeBackend` | 每组 1 个 | PyTorch 适配层。继承 `c10d::ProcessGroup`，把张量拆成指针和长度，调下层，把结果包成 `c10d::Work` | `../torch/include/mooncake_backend.h:18` |
| `MooncakeCommunicator` | 每组 1 个 | 组的真正实现，不依赖 PyTorch | `mooncake_communicator.h:133` |
| `MooncakePGContext` | 每进程 1 个 | 所有组共用的东西 | `mooncake_communicator.h:48` |

Backend 不直接持有 Communicator，中间隔着一层 C API（`mooncake_pg.h`）。三个不透明句柄 `mooncakePgContext_t`、`mooncakePgComm_t`、`mooncakePgCompletion_t` 分别包着 `MooncakePGContext`、`MooncakeCommunicator`、`WorkCompletion`（`../src/mooncake_pg.cpp:22-41`）。非 PyTorch 的框架可以跳过 Backend 直接用 C API。

### 5.4 Context 在哪里初始化

第一次建组时触发，入口在 `../torch/src/pg_py.cpp`，整个进程只跑一次：

```text
dist.init_process_group(backend="mooncake")
  └─ createMooncakeBackend()                          pg_py.cpp:85
       └─ initControlPlane(store, rank, MAX_RANKS)    pg_py.cpp:46
            ├─ getContext()                           创建空的 Context 单例
            └─ call_once 里依次：
                 ① MooncakePGContext::initialize      起 Transfer Engine 和 LinkManager
                 ② launchCoordinator                  仅 rank 0：起 Coordinator，把地址写进 Store
                 ③ connectCoordinator                 所有 rank：从 Store 读地址，起 AgentHost 并注册
```

三个函数的实现在 `../src/mooncake_communicator.cpp:211`、`:289`、`:316`。

- **顺序不能换。** Agent 注册时要带上 LinkManager 的本地地址，所以 ① 必须在 ③ 之前。
- **这里的 `rank` 被当作全局 rank。** 只有第一次调用的值生效，所以第一个建的组里的 rank 决定了谁是 rank 0。
- **Coordinator 的地址靠 PyTorch 的 TCPStore 传递。** TCPStore 是 PyTorch 自带的键值服务，服务端在 rank 0，各进程按 `MASTER_ADDR` / `MASTER_PORT` 连上去，用来在进程互相还不认识时交换启动信息。NCCL 后端用它传 `ncclUniqueId`，Mooncake 用它传 Coordinator 地址，模式相同。这段关于 PyTorch 内部的描述没有对着源码核实。

### 5.5 控制面的结构

核心设计是“纯状态机 + 宿主”的拆分，Agent 和 Coordinator 都这样做：

| | 纯状态机 | 宿主 |
|---|---|---|
| Agent 侧 | `AgentStateMachine`（`control_plane/agent.h:16`） | `AgentHost`（`control_plane/agent_host.h:125`） |
| Coordinator 侧 | `CentralizedCoordinatorStateMachine`（`control_plane/coordinator.h:70`） | `CoordinatorHost`（`control_plane/coordinator_host.h:101`） |
| 做什么 | 输入一条消息，输出一串要做的事（effect）。没有 I/O，没有线程 | 拥有线程、RPC、定时器；把消息喂给状态机，再执行它返回的 effect |

这样拆，状态机可以脱离网络单独测试（`tests/tree_coordinator_test.cpp`）。

其余文件：

| 文件 | 内容 |
|---|---|
| `control_plane/rpc.h` | 全部消息的定义，以及两种 effect 类型（`CoordinatorEffect`:284、`AgentEffect`:369） |
| `control_plane/control_types.h` | 共享数据类型：`GroupView`:293、`GroupMember`:238、`RankState`:45、`GroupMemberState`:229、`GroupEndpointInfo`:189、`LinkEvent`:309 |
| `control_plane/serialized_executor.h` | 单线程任务队列。宿主对状态机的调用都排进它，所以状态机不用加锁 |
| `control_plane/rpc_runtime.h` | 对 coro_rpc 的薄封装 |
| `control_plane/link_manager.h` | 有自己的轮询线程，探测到各 peer 的链路 |
| `control_plane/collective_algorithm_policy.h` | 解析 `MOONCAKE_PG_COLLECTIVE_ALGORITHM` 环境变量 |

消息方向：

| 方向 | 消息 |
|---|---|
| Agent → Coordinator | `registerAgent`、`heartbeat`、`registerGroup`、`publishEndpoint`、`confirmReadyForActivation`、`proposeViewUpdate`、`reportLinkEvent`、`syncAfterFailure`、`unregisterGroup`、`unregisterAgent` |
| Coordinator → Agent | `onViewUpdate`（要确认）、`onRankStateUpdate`、`onPeerJoined`、`onTransferEndpointUpdate`（要确认） |

两点容易忽略：

- **Communicator 只认 `AgentInterface`**（`control_plane/agent_host.h:61`），它是 `AgentHost` 的抽象基类。反过来，`AgentHost` 有一张“组 → Communicator 指针”的表，新视图到了就按表回调 `applyGroupState`。
- **失败观察不来自 LinkManager。** LinkManager 只报“链路通了”；“失败”是数据面报的，来源是 Worker 线程和 P2PProxy。

### 5.6 两个公共零件：SerializedExecutor 和 RPC

**SerializedExecutor**（`control_plane/serialized_executor.h`，纯头文件）：一个线程加一个任务队列。Agent 和 Coordinator 的状态机都只在这个线程上被调用，所以状态机内部没有锁。

| 接口 | 行为 |
|---|---|
| `post(task)` | 入队即返回。已停止则返回错误 |
| `postAndWait(f)` | 入队后阻塞等结果，没有超时。**在执行线程自己身上调用会死锁**（:97） |
| tick 回调 | 每处理完一批任务调一次，空闲时最多隔 50 ms（:160）。心跳、超时检查全靠它，没有单独的定时器线程 |
| `shutdown()` | 停线程后，把队列里剩下的任务在调用者线程上跑完（:67-89） |

**RPC**（`control_plane/rpc_runtime.h`）：对 coro_rpc 的封装。

- 服务端都用端口 0（系统分配）、2 个线程。
- 连接超时 3 s，请求超时默认 30 s（:75-77）。
- 没有任何自动重试。连接坏了要调用方自己 `tryReconnect`。
- 所有传输错误都变成同一个 `RpcError`，调用方分不出超时和拒连。业务上的拒绝放在响应体的 `success` / `reject_reason` 里。
- 消息用 struct_pack 序列化，字段顺序和类型是协议的一部分；新增字段必须用 `struct_pack::compatible`。

### 5.7 LinkManager：两个 rank 之间的链路

文件：`control_plane/link_manager.h`、`../src/control_plane/link_manager.cpp`。每进程 1 个，有自己的轮询线程。

**一条链路是什么**：打开对端的 Transfer Engine segment，再完成一次 4 字节的写入。

```text
init()            分配一个 int32[world 容量] 的“签到表”，注册给引擎           link_manager.cpp:61-78
enablePeerProbe() Agent 告诉它对端的引擎地址和签到表地址                     :166-192
轮询线程           openSegment(对端)                                        :443-457
                  rank 号大的一方：往对端签到表的 [自己 rank] 格写 1          :467-482
                  rank 号小的一方：轮询自己的签到表，看到非 0 就算通          :528-546
                  通了 → 回调 Agent，Agent 上报 Coordinator                  :290-293
```

要点：

- **它自己不发现对端**。对端地址是 Agent 注册时交给 Coordinator、再由 Coordinator 转发回来的。
- **它只报“通了”，从不报“断了”**。健康检查失败只会按 1 s → 10 s 退避重试（:422-431）。“失败”由数据面发现（见 5.10）。
- 轮询线程每轮只处理一个对端，rank 号小的优先；空闲睡 200 ms，有活睡 10 ms（:334-381）。
- 数据面读链路状态（`resolvePeer`）不加锁，靠版本号前后比对（:246-261）。
- 等对端写签到表的一方没有超时。

### 5.8 Agent：每个进程的控制面客户端

文件：`control_plane/agent.h`（状态机）、`control_plane/agent_host.h`（宿主），实现在 `../src/control_plane/agent.cpp`、`agent_host.cpp`。

**状态机里存什么**（`agent.h:63-82`）：自己的 rank 和 rank epoch；每个 rank 的状态、epoch、连接信息；每个组最新的 `GroupView`；本地观察到的链路状态，以及已被 Coordinator 确认到第几版。

**启动**（`agent_host.cpp:105-145`、`:560-662`）：

1. 起 RPC 服务端、起执行线程，然后把“注册”任务丢进队列就返回，**不等注册完成**。
2. 注册请求带：rank、自己的 RPC 地址、引擎地址、签到表地址、会话号。会话号是进程自己生成的，每次重新注册加 1。
3. 成功后拿到 rank epoch、所有 rank 的状态、所有组的视图、其他 rank 的连接信息，然后启动 LinkManager。
4. 失败后没有退避，下一次 tick（约 50 ms）重连重试，无限次。

**心跳**（`agent_host.cpp:676-722`）：每 1 s 发一次，同时补发还没被确认的链路报告。

> **心跳失败被直接忽略**（:711 只有一句 `return`）。没有失败计数，也不会转成断开状态。Coordinator 挂了，Agent 不会从心跳发现；只有心跳成功且对方回复“会话已失效”时才重新注册。

**Coordinator 推过来的四种消息**：

| 消息 | 处理 | 回执 |
|---|---|---|
| `onPeerJoined` | 记下对端连接信息，让 LinkManager 开始探测 | 无 |
| `onRankStateUpdate` | 更新 rank 状态；对端 Offline 就断链路 | 无 |
| `onViewUpdate` | 换成新视图，回调 Communicator | 有，在 Communicator 应用完之后才发（`agent_host.cpp:497-502`） |
| `onTransferEndpointUpdate` | 交给另一个执行线程安装 | 有 |

前两种没有回执、可能乱序，所以消息里带 rank epoch 和状态版本号，旧的直接丢（`agent.cpp:144`、`:196-197`）。

**新视图的处理顺序是固定的**（`agent.cpp:216-287`）：

```text
视图 epoch 比已有的小 → 忽略；相同且内容一样 → 忽略；相同但内容不同 → 报错
否则依次：
  ① 刷新“端点变了”的对端链路
  ② 回调 Communicator::applyGroupState      ← 数据面此刻看到新成员表
  ③ 唤醒在等“某 rank 变 Active”的调用者     ← joinGroup 在这里返回
  ④ 唤醒在等“组就绪”的调用者                ← 建组在这里返回
  ⑤ 让 Communicator 重新解析对端 segment
```

**给 Communicator 用的阻塞调用**：

| 调用 | 发什么 | 等什么 | 超时 |
|---|---|---|---|
| `waitUntilRegistered` | 不发 | 第一次注册成功 | 调用方给 30 s |
| `registerGroup` | `registerGroup` | RPC 返回 | 30 s |
| `publishLocalEndpoint` | `publishEndpoint` | RPC 返回 | 30 s |
| `waitUntilGroupReady` | 不发 | 上面的 ④ | 调用方给 300 s |
| `confirmReadyForActivation` | 同名 RPC | RPC 返回 | 30 s |
| `waitUntilRankActive` | 不发 | 上面的 ③ | 调用方给 300 s |
| `proposeActivate` / `proposeDeactivate` | `proposeViewUpdate` | Coordinator 回复 | 80 s |
| `syncAfterFailure` | 同名 RPC | Coordinator 回复，然后把返回的视图应用掉 | 默认 60 s |
| `pushLinkEvent` | 异步上报 | 不等 | — |

等待都用 promise/future 实现，宿主里有两张表：“组 → 等就绪的 promise”和“组 → rank → 等激活的 promise”（`agent_host.h:226-237`）。

### 5.9 Coordinator：唯一的决策者

文件：`control_plane/coordinator.h`、`../src/control_plane/coordinator.cpp`（约 2200 行，是整个库最该细读的文件）。宿主在 `coordinator_host.h/.cpp`，结构和 Agent 的宿主一样：一个执行线程、一个 RPC 服务端、tick 里检查所有超时。

**它存的两张表**：

| 表 | 下标 | 每项的关键字段 |
|---|---|---|
| `ranks_`（`coordinator.h:137-158`） | global rank | 状态、Agent 地址、会话号、rank epoch、最后心跳时间、`link_status[]`（它报告自己到每个 rank 的链路通不通） |
| `group_views_`（`coordinator.h:188`） | 组 ID | 组状态、组 epoch、座位数、`rank_order`、`members[]`（按 global rank 下标） |

另有三张辅助表：等回执的视图更新（`pending_barriers_`）、排队的提案（`pending_proposals_`）、组名到组 ID 的映射。

**rank 的三个状态怎么变**：

| 变化 | 触发 | 位置 |
|---|---|---|
| Offline → Synced | Agent 用新会话号注册成功，rank epoch 加 1 | `coordinator.cpp:198-242` |
| Synced ↔ Healthy | `updateRankStates`，按 `extendHealthySet` 的结果 | `:1194-1215` |
| 任意 → Offline | 30 s 没心跳；视图更新 20 s 没回执；Agent 主动注销 | `:889-961` |

`extendHealthySet`（`:1115-1192`）算的是“互相都连得通的一组 rank”：从现有 Healthy 集合出发，反复踢掉连接数最少的，直到剩下的两两互通；再按 rank 号从小到大，把和集合里所有人都互通的 rank 加进来。“互通”要求双方都报告了到对方的链路是通的（`:1100-1113`）。

一个限制：**旧进程还是 Healthy 时，同一个 global rank 的新进程注册会被拒绝**（`:190-196`），必须等旧的掉出健康集合。

**组的三个状态**（`control_types.h:261-275`）：

```text
Bootstrapping ──(所有 Active 成员都 Healthy、两两互通、都发布了端点)──▶ BootstrapSyncing
BootstrapSyncing ──(所有 Active 成员都回执了这一版视图)──▶ Ready
```

组 epoch 在创建时是 0，进入 BootstrapSyncing 加 1，进入 Ready 再加 1。

**建组：`processGroupRegistration`**（`coordinator.cpp:1900-1963`）

| 情况 | 结果 |
|---|---|
| 组不存在 | 创建。**`rank_order` 里的所有 rank 立刻是 Active，不管它们注册了没有**。组状态 Bootstrapping |
| 组已存在，请求的 `rank_order` 更长 | 用长的替换 |
| 组已存在，注册者是 None 或 Left | 变成 Inactive |
| 组已是 Ready | 把当前视图推给所有成员，包括新来的 Inactive 成员 |

这回答了一个之前没搞清的问题：**后来者建 Communicator 为什么不用等老成员**。“组就绪”是组级别的状态，创始成员已经把它推到 Ready 了；后来者注册后拿到的视图就是 Ready，`waitUntilGroupReady` 立刻返回，只是它自己的成员状态是 Inactive。

**两种解析策略**（`coordinator.cpp:1791-1891`）：都是先在同名的组里找 `rank_order` 和座位数完全相同的。

| 策略 | 没有完全相同的组时 |
|---|---|
| `CreateOrAttach` | 新建一个组 |
| `AttachOrExtend` | 找一个“现有 `rank_order` 是请求的前缀、座位数相同、注册者在新增部分里”的组并扩展。找不到或找到多个都拒绝，绝不新建 |

**成员的五个状态怎么变**：

| 变化 | 触发 | 是否推新视图 |
|---|---|---|
| None → Active | 创始成员，建组时 | 否 |
| None / Left → Inactive | 向已有的组注册 | 组 Ready 时推 |
| Inactive → AwaitingActivation | 新人调 `confirmReadyForActivation`（`:391-431`） | 推 |
| AwaitingActivation → Active | 老成员的激活提案被接受（`:1377-1380`） | 推，并等回执 |
| Active → Inactive | 停用提案；或被自动摘除 | 推 |
| AwaitingActivation → Inactive | 该 rank 换了会话或超时 | 推 |
| 任意成员 → Left | `unregisterGroup`（`:433-478`） | **不推** |

没有 Inactive → Active 的直达路径：新人不调 join，老成员的激活提案就一直排队，20 s 后超时被拒。

**提案的处理**（`tryAdmitPendingProposals`，`:1251-1416`）：每个组一个先进先出的队列，一次只处理一个。

1. 接受提案 → 改成员状态 → 组 epoch 加 1 → 把新视图推给新旧视图里所有 Active 的 rank，等它们回执，期限 20 s。
2. 回执到齐 → 回复提案者 `Applied`。
3. 20 s 没到齐 → **不回滚**。没回执的 rank 被判成 Offline，提案者收到 `AppliedWithDroppedRanks`（`:851-865`）。

**故障处理的两条路**：

| | 链路失败报告 | 心跳超时 |
|---|---|---|
| 来源 | 某个 rank 的数据面发现对端传输失败 | Coordinator 30 s 没收到心跳 |
| 立即做 | 只记下这条链路不通，打开一个对账窗口（默认 30 s） | 判 Offline，摘除，重算健康集合 |
| 窗口关闭时 | 重算健康集合 → 把不健康的 Active 成员降为 Inactive → 回复所有在等的 `syncAfterFailure` | — |
| 位置 | `:602-688` | `:908-961` |

对账窗口的作用是把同一次故障的多份报告攒齐，只做一次决定。窗口打开后不会延长。

### 5.10 Communicator：把成员表交给数据面

文件：`mooncake_communicator.h`、`../src/mooncake_communicator.cpp`。

**建组**（`initialize`，`:520-816`）分四段：校验参数 → 分配收发缓冲区并注册给引擎 → 填 `TransferGroupMeta` → 控制面握手。握手是 `waitUntilRegistered` → `registerGroup` → `publishLocalEndpoint` → `waitUntilGroupReady`。

> **注册被拒不会报错**（`:791-805`）。Communicator 照样创建成功，但退化成“只有自己”的本地模式，只打一条 WARNING。之后集合通信在本地空转，点对点和成员管理接口报错。

**三种模式**（`mooncake_worker.cuh:156-179`）：

| 模式 | 什么时候 | 成员表 | 能做什么 |
|---|---|---|---|
| Isolated | 刚创建 | 只有自己 | 本地集合通信 |
| Quiescing | 调了 `joinGroup`，还没被激活 | 只有自己 | 什么都不能做 |
| Normal | 收到一个“自己是 Active”的视图之后 | 按视图 | 自己是 Active 时全部可用；不是时只能点对点 |

进入 Normal 后不会再退回去。被自动摘除的 rank 仍是 Normal，只是成员表里自己那一位是 0，集合通信报“rank is not active”。

**`applyGroupState`**（`:1774-2006`）是成员变化落到数据面的唯一入口，在 Agent 的执行线程上被调用。它按这个顺序写 `TransferGroupMeta`：

```text
成员表 activeRanks → rank_order 和各 rank 的缓冲区地址 → rank 状态 → activeSize
→ 调用方的镜像数组 → epoch → 模式（最后）
```

- **里面没有锁，也不等正在进行的集合通信**。靠三件事保证不出错：新人入组前在 `joinGroup` 里先把自己的任务排空；执行线程每一步都重新读成员表；epoch 和模式最后才写。
- `activeSize` 是“最高的 Active 座位号加 1”，不是 Active 的个数。
- 下标有两套，容易混：`rankStates`、`rankEpochs` 按 global rank；`activeRanks`、`segmentIDs`、失败提示数组按组内 rank。

**`joinGroup`**（`:1721-1762`）：

```text
检查：必须是 Isolated（首次加入）或 Normal 且自己不是 Active（原地重新加入）
→ 模式改成 Quiescing
→ 排空点对点任务（5 s）→ 排空集合通信任务（5 s）
→ 原地重新加入时：重新发布端点（被摘除时 Coordinator 把它清掉了）
→ confirmReadyForActivation
→ waitUntilRankActive（300 s）
```

中途失败不会回滚，模式停在 Quiescing，之后所有操作都被拒，再调 `joinGroup` 也过不了第一步的检查。

**`activateRanks` / `deactivateRanks`**（`:1683-1719`）：本地只检查 rank 号范围，然后发提案。被拒绝时函数仍然返回成功，拒绝原因在返回值的 `status` 里。参数是组内 rank。

**故障怎么从数据面报上来**（`../src/mooncake_worker_thread.cpp:774-906`）：

1. 判定对端失败的条件：引擎报传输失败；或者超过集合通信超时，**并且**探测对端不是存活。只是慢、但还活着的对端不算失败，操作会一直等下去。
2. 操作结束时：把失败的 rank 写进调用方的失败提示数组 → 向 Agent 推一条链路事件（失败的和成功的对端都报）→ 如果开了 `auto_sync_on_failure`，就在执行线程上直接调 `syncAfterFailure` 并阻塞到对账结束。
3. **集合通信本身照常返回成功**。调用方必须自己看失败提示数组。

**销毁**（`shutdown`，`:1510-1609`）：先从 Agent 的回调表里摘掉自己 → 排空任务（各 5 s）→ 释放缓冲区 → 最后才 `unregisterGroup`。排空超时的话，缓冲区故意不释放。

### 5.11 demo 的每一步走了哪些代码

对着 [mooncake_pg_two_worlds/](mooncake_pg_two_worlds/) 的输出看。组 epoch 的每一次加 1 都能在源码里找到出处，实跑的数字和下表一致。

**group_D 的 epoch**（demo 输出：激活后是 6，停用后是 7）

| epoch | 事件 | 出处 |
|---|---|---|
| 0 | B 建组，B 是 Active，组状态 Bootstrapping | `processGroupRegistration` |
| 1 | B 发布端点后条件满足，进入 BootstrapSyncing | `checkGroupTransitions` |
| 2 | B 回执，进入 Ready。B 的 `CommCreate` 在这里返回 | `commitBarrier` |
| 3 | X 以扩展方式注册，`rank_order` 变长，X 是 Inactive。拿到的视图已是 Ready，所以 X 的 `CommCreate` 不用等 B | `processGroupRegistration` |
| 4 | X 发布端点 | `handlePublishEndpoint` |
| 5 | X 调 `CommJoin`：Inactive → AwaitingActivation，然后阻塞 | `handleConfirmReadyForActivation` |
| 6 | B 调 `CommActivateRanks`：X 变 Active，B 和 X 都回执后 B 收到 `Applied`；X 的 Agent 应用视图后唤醒 `CommJoin` | `tryAdmitPendingProposals` |
| 7 | B 调 `CommDeactivateRanks` | 同上 |

**group_P 的 epoch**（demo 输出：停用后是 3，重新激活后是 8）

| epoch | 事件 |
|---|---|
| 0 → 2 | A、X 建组到 Ready |
| 3 | A 停用 X |
| 4 | X 销毁 Communicator：`unregisterGroup`，X 变 Left。这一版不推给 A |
| 5 | X 重新注册：Left → Inactive，座位号不变 |
| 6 | X 发布端点 |
| 7 | X 调 `CommJoin` |
| 8 | A 激活 X |

demo 里 A 和 X 必须同时建 group_P 的原因也在这里：建组时两人都是 Active，组要等两人都 Healthy、互通、发布了端点才会离开 Bootstrapping。

### 5.12 复刻时要留意的行为

按“不看源码想不到”的程度排：

1. **建组成功不等于进了组。** 注册被拒时 Communicator 静默退化成本地模式。
2. **集合通信不会因为对端挂了而报错。** 只能看失败提示数组。
3. **Agent 不处理心跳失败。** Coordinator 挂掉后 Agent 没有任何反应。
4. **提案超时不回滚。** 没回执的 rank 被判 Offline，变更照样生效。
5. **创始成员在注册之前就是 Active。** 任何一个创始成员没来，组就永远到不了 Ready，其他人等满 300 s。创始阶段没有自动摘除（`applyAutoDeactivate` 跳过非 Ready 的组，`coordinator.cpp:1227`）。
6. **座位永不回收。** `rank_order` 只增不减，离开的 rank 留着座位，只有同一个 global rank 能坐回来。组的座位数会被离开的成员永久占掉。
7. **`unregisterGroup` 不通知其他成员。** 留下的人要等下一次别的变更才看到新视图。注释说这是为了避免在集合通信进行中改成员表（`coordinator.cpp:469-472`）。
8. **Agent 正常退出（`unregisterAgent`）不改任何组的成员状态。** 它在组里仍是 Active，要等之后的对账或别人的超时才会被摘掉（`coordinator.cpp:332-334`）。
9. **Offline 的 rank 无法 `unregisterGroup`**，它的座位会一直挡着这个组被删除。
10. **`joinGroup` 失败后这个 Communicator 就废了**，只能销毁重建。
11. **只是慢的对端不会被判失败。** 活着但卡住的对端会让集合通信无限等待。
12. **不要在 Agent 回调里调用会阻塞的 Agent 接口**（`registerGroup`、`syncAfterFailure` 等），它们用 `postAndWait`，会死锁。

### 5.13 核实情况

- 5.6 到 5.10 由四路并行阅读整理而成，行号对应上游 `main`（`3c1cfbf6`）。我逐段复核过的是：心跳处理、Healthy 时拒绝重新注册、`unregisterAgent` 和 `unregisterGroup` 的处理、`checkGroupTransitions`、`processGroupRegistration`、链路握手的方向、`joinGroup`。其余条目没有逐行复核。
- 5.11 的 epoch 序列和 demo 实跑输出完全吻合，这是对建组、加入、停用、离开、重新加入这几条路径的一次端到端验证。demo 用的是 Mooncake-hip 分支，它的 `coordinator.cpp` 和上游有差异，差异内容没有比对。
- 没读的：`link_manager` 之外的 Transfer Engine 内部、`p2p_proxy.cpp`、集合通信的执行细节、`coordinator.cpp` 里和新数据面（transfer endpoint、tree 算法）有关的分支。
- 5.12 的第 3、5、9 条是从代码推出来的行为，没有做实验验证。
