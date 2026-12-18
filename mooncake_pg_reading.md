# Mooncake PG 代码阅读笔记

代码版本：Mooncake 上游 `main`（`3c1cfbf6`），NCCL v2.32.7（`351f33fd`）。Mooncake 的路径相对 `mooncake-pg/`，NCCL 的路径相对 `src/`。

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

## 5. 和 NCCL 的对照

NCCL 里没有 process group，对应物是 communicator（`struct ncclComm`，`include/comm.h:585`）。PyTorch 的 `ProcessGroupNCCL` 是它上面的一层薄封装，本机没有 PyTorch 源码，这层没有读。

### 5.1 最大的差别：rank 死了之后

![一个 rank 死了之后：NCCL 和 Mooncake PG 的处理路径](pgr_fault_vs.svg)

### 5.2 存活探测

NCCL 也有探活（RAS），但它只观测，结果到不了应用：

![存活探测的三种结构](ep_ras_arch.svg)

图里右边一栏是 NIXL，和本节无关，可以略过。

### 5.3 对照表

| | NCCL | Mooncake PG |
|---|---|---|
| 成员变更 | 每次新建 comm，Shrink 后 rank 重新编号 | 同一个组改 `active_ranks`，rank 不变 |
| 谁决定成员 | 框架带外判定，幸存者用相同名单各自调 Shrink | rank 0 的 Coordinator |
| 常驻控制面 | 无，握手只在建组时用 | Coordinator 加 Agent，持续运行 |
| 故障检测 | 传输层报错，无心跳无超时 | 操作超时 10 秒，心跳超时 30 秒 |
| 告诉用户什么 | 一个 comm 级错误码 | `failed_ranks_hint` 给出具体 rank |
| 判死之后 | 不可恢复 | 可原位接回或替换 |
| 发送方 | GPU kernel | 主机 Worker 线程（旧数据面） |
| 出错后 | kernel 继续自旋，等调用方 Abort | 操作带着失败结果返回 |
| 单点 | 无中心 | Coordinator 在 rank 0，挂了就没法再变成员 |

### 5.4 NCCL 的代码在哪

| 部分 | 位置 | 规模 | 对应 Mooncake PG 的什么 |
|---|---|---|---|
| 组的结构 | `include/comm.h:585` | — | `MooncakeCommunicator`、`TransferGroupMeta` |
| 生命周期和成员变更 | `init.cc` | 4158 行 | `mooncake_communicator.cpp` 加 Coordinator |
| 握手 | `bootstrap.cc` | 1594 行 | Agent 注册和端点发布 |
| 拓扑和算法图 | `graph/` | 约 8 千行 | 无（旧数据面是全连接直写） |
| 操作入队 | `collectives.cc`、`enqueue/`、`group.cc` | 约 7 千行 | `putTaskCpu` / `putTaskCuda` |
| GPU kernel | `device/` | 约 1.4 万行 | `mooncake_worker.cu`、`device_comm/` |
| 主机进度线程 | `proxy.cc` | 2233 行 | `MooncakeWorker` 线程 |
| 传输 | `transport.cc`、`transport/` | 约 4.7 万行 | Transfer Engine、`LinkManager` |
| 带外观测 | `ras/` | 约 1.4 万行 | 无直接对应 |

成员变更的入口都在 `init.cc`：

| 接口 | 行号 | 语义 |
|---|---|---|
| `ncclCommInitRank` | 3071 | 建组，主体是 `initTransportsRank`（1219-2119） |
| `ncclCommSplit` | 4028 | 按 `(color, key)` 拆出新 comm |
| `ncclCommShrink` | 3804 | 幸存者各自调用，传同一份排除名单，得到新 comm |
| `ncclCommGrow` | 3851 | 现有 rank 和新 rank 分别调用，得到新 comm |
| `ncclCommRevoke` | 3551 | 停掉 comm 但保留对象，方便随后 Shrink |
| `ncclCommAbort` | 3616 | 中止并销毁 |
| `ncclCommGetAsyncError` | 4085 | 查 comm 级错误码 |

### 5.5 没核实的地方

- PyTorch 的 `ProcessGroupNCCL` 没有读。
- “proxy 出错不会中止 kernel”只做了 grep，没有逐个排查网络插件内部。
- Mooncake 建组（4.1）的步骤是按设计文档和函数结构整理的，没有逐行读实现。

## 6. 读代码的顺序

1. 设计文档 `docs/source/design/mooncake-backend-pg.md`。
2. 数据结构：`include/control_plane/control_types.h`（`GroupView`）、`include/control_plane/rpc.h`（全部控制面消息）、`include/mooncake_worker.cuh:181`（`TransferGroupMeta`）。
3. 一次 `all_reduce`：`torch/src/mooncake_backend.cpp` → `src/mooncake_communicator.cpp:1016` → `src/mooncake_worker_host.cpp:185` → `src/mooncake_worker_thread.cpp:171`。对应 4.2 的图。
4. 建组：`src/mooncake_communicator.cpp:211` 和 `:520`。对应 4.1 的图。
5. 控制面：`src/control_plane/coordinator.cpp`，按 4.3 和 4.4 图里的函数名找。
6. 视图落地：`src/mooncake_communicator.cpp:1774` 的 `applyGroupState`。
7. 点对点：`src/p2p_proxy.cpp`。
8. `src/device_comm/` 是 CUDA 专用的新数据面，约 1.1 万行，第一遍可以跳过。

## 7. include/ 里的类怎么组织

本节路径相对 `mooncake-pg/include/`。`control_plane/` 和 `device_comm/` 两个子目录没有逐个文件复核；oneshot 和 twoshot 的算法描述是按头文件推断的。

### 7.1 总图

![include/ 里的类：谁拥有谁](pgr_ownership.svg)

规律只有一条：**按设备共享的东西放在 Context 里，按组独有的东西放在 Communicator 里。**

### 7.2 三层：Backend、Communicator、Context

| 类 | 数量 | 是什么 | 位置 |
|---|---|---|---|
| `MooncakeBackend` | 每组 1 个 | PyTorch 适配层。继承 `c10d::ProcessGroup`，把张量拆成指针和长度，调下层，把结果包成 `c10d::Work` | `../torch/include/mooncake_backend.h:18` |
| `MooncakeCommunicator` | 每组 1 个 | 组的真正实现，不依赖 PyTorch | `mooncake_communicator.h:133` |
| `MooncakePGContext` | 每进程 1 个 | 所有组共用的东西 | `mooncake_communicator.h:48` |

Backend 不直接持有 Communicator，中间隔着一层 C API（`mooncake_pg.h`）。三个不透明句柄 `mooncakePgContext_t`、`mooncakePgComm_t`、`mooncakePgCompletion_t` 分别包着 `MooncakePGContext`、`MooncakeCommunicator`、`WorkCompletion`（`../src/mooncake_pg.cpp:22-41`）。非 PyTorch 的框架可以跳过 Backend 直接用 C API。

### 7.3 Context 在哪里初始化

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

### 7.4 六组头文件

| 组 | 文件 | 作用 |
|---|---|---|
| 对外接口 | `mooncake_pg.h` | C API，约 50 个函数 |
| 核心对象 | `mooncake_communicator.h` | Context、Communicator、建组配置 |
| 旧数据面 | `mooncake_worker.cuh`、`mooncake_worker_kernels.cuh` | 主机线程驱动的集合通信 |
| 点对点 | `p2p_proxy.h`、`p2p_progress_timeout.h` | send / recv |
| 控制面 | `control_plane/`（10 个） | Coordinator、Agent、RPC、成员视图 |
| 新数据面 | `device_comm/`（46 个） | kernel 自己发起传输的 AllReduce，仅 CUDA |
| 公共工具 | `common_types.h`、`error_types.h`、`pg_assert.h`、`pg_utils.h`、`gpu_runtime.h` | 类型、错误处理、GPU 封装 |

约定：`.h` 是主机侧，`.cuh` 是主机和 GPU 都要看到的结构，或 kernel 侧的代码。

### 7.5 旧数据面

关系是“一个线程轮询一张任务表”。

| 类型 | 位置 | 是什么 |
|---|---|---|
| `Task` | `mooncake_worker_kernels.cuh:15` | 一个任务槽，主机和 GPU 都能读写 |
| `MooncakeWorker` | `mooncake_worker.cuh:271` | 4 个任务槽（CPU、GPU 各 2 个）加 1 个线程 |
| `TransferGroupMeta` | `mooncake_worker.cuh:181` | 一个组在数据面的全部状态 |
| `WorkCompletion` | `mooncake_worker.cuh:129` | 包着一个 future，调用方用它等操作完成 |
| `MooncakeWorkerManager` | `mooncake_worker.cuh:347` | “设备号 → Worker”的表 |

- `putTaskCpu` 由主机直接填槽；`putTaskCuda` 在用户的 CUDA stream 上排一个小 kernel 去填槽，这样任务顺序跟着 stream 走。
- **`TransferGroupMeta` 是控制面和数据面的交汇点。** Communicator 的 `applyGroupState` 往里写，Worker 线程从里读。Communicator 创建它，Worker 和 P2PProxy 通过 `shared_ptr` 共用。
- `SyncFlag`、`HalfRecvSync`、`HalfSendSync`、`ReadCounts` 定义的是“数据到了”这个标志的内存布局。对端按偏移量写它，所以布局是各 rank 之间的约定。

### 7.6 点对点

| 类型 | 位置 | 数量 | 持有什么 |
|---|---|---|---|
| `P2PProxy` | `p2p_proxy.h:272` | 每组 1 个 | 每个 peer 的收发队列，credit 和 ack 两块控制区 |
| `P2PDeviceWorker` | `p2p_proxy.h:601` | 每设备 1 个 | 收发 2 个线程，2 个内存池 |
| `P2PChunkPool` | `p2p_proxy.h:252` | — | 固定大小的内存块池 |
| `CreditSlot` / `AckSlot` | `p2p_proxy.h:202` / `:230` | — | 控制消息的内存布局 |

内存池和线程按设备共享，队列按组独有，所以组再多内存占用也不变（默认每设备收发各 128 MiB）。`p2p_proxy.h` 开头有一段注释用 ASCII 图画了协议的 5 步，值得直接读。

### 7.7 控制面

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

### 7.8 新数据面（device_comm/）

仅 CUDA 启用，HIP 分支没有打开。自底向上 6 层：

| 层 | 目录 | 提供什么 |
|---|---|---|
| 1 | `device_utils/` | 主机和 GPU 之间的单槽信箱（D2H、H2D），kernel 里的超时判断 |
| 2 | `device_transfer/` | kernel 里可用的 `put` / `signal` / `waitSignal`，屏蔽底下走哪条路 |
| 3 | `device_primitives/` | 载荷写入器，归约的类型特化 |
| 4 | `device_collective/protocols/` | 两种握手协议：`simple`（分块流水）和 `ll`（小消息低延迟） |
| 5 | `device_collective/algorithms/` | 四种 AllReduce：ring、oneshot、twoshot、tree |
| 6 | `device_collective/` 顶层 | 运行时：生命周期、成员视图下发、算法选择、故障恢复 |

第 2 层有三条路由，每个 peer 按优先级取第一条可达的：

| 路由 | 怎么传 |
|---|---|
| `p2p_route` | 把对端显存映射进来，kernel 直接写 |
| `rdma_route` | kernel 直接向网卡提交请求（默认关） |
| `host_proxy_route` | kernel 把请求写进信箱，主机线程代发（兜底） |

所有权和旧数据面是同一个模式：进程级的四样在 Context 里，每组一个 `DeviceCollectiveRuntime`（`device_comm/device_collective/device_collective.h:36`）在 Communicator 里。

### 7.9 公共工具

| 文件 | 内容 |
|---|---|
| `common_types.h` | `GlobalRank` / `InGroupRank`、`OpType`、`DataType`、`ReduceOp`、`kMaxNumRanks = 64` |
| `error_types.h` | `PGResult<T>`（要么是值，要么是错误）和 `PG_TRY` 系列宏。`PG_TRY(...)` 的意思是出错就立刻带着错误返回 |
| `pg_assert.h` | `PG_ASSERT`，用于不该发生的情况 |
| `gpu_runtime.h` | `GpuStream`、`GpuEvent`、`GpuDeviceGuard`，对 CUDA 对象的 RAII 封装。移植到 HIP 主要改这里 |
| `pg_utils.h` | `BackoffWaiter`，轮询时的退避等待 |

复刻到 HIP 时，`device_comm/` 可以整个先不管，要读细的是其余几组，头文件合计约 4500 行。
