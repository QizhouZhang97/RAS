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

## 5. include/ 里的类怎么组织

本节路径相对 `mooncake-pg/include/`。目标是看懂“组怎么建、成员怎么变”，所以只展开核心对象和控制面；`control_plane/` 没有逐个文件复核。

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

### 5.5 控制面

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
