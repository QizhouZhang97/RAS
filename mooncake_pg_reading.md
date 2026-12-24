# Mooncake PG 代码阅读笔记

代码版本：Mooncake 上游 `main`（`3c1cfbf6`），NCCL v2.32.7（`351f33fd`）。路径相对 `mooncake-pg/`。

**范围：数据面只讲 IBGDA 这一条路径**，也就是 GPU 上的 `all_reduce` 由一个 kernel 自己发 RDMA。legacy 路径（主机上的 Worker 线程、双缓冲、点对点 `send` / `recv`）和 CPU 路径不讲。控制面（Coordinator、Agent、成员裁决）和走哪条数据路径无关，照常讲。

这条路径要同时满足下面几条才会走到：

| 条件 | 怎么满足 |
|---|---|
| GPU 后端选 new | 组里每个活跃 rank 都设 `MOONCAKE_PG_PREFERRED_GPU_COLLECTIVE_BACKEND=new`。有一个不一样，或者有一个 rank 不支持 new，Coordinator 就让全组退回 legacy（`src/control_plane/coordinator.cpp:1539-1607`） |
| 打开 RDMA 路由 | `MOONCAKE_PG_DISABLE_RDMA_ROUTE=0`。默认是关的（`include/device_comm/device_transfer/routes/rdma_route/rdma_route.h:17`） |
| 对端走不了 P2P | 路由的优先级是 P2P > RDMA > 主机代理（`src/device_comm/device_transfer/transfer_service.cpp:227-237`）。P2P 通的对端不会走 IBGDA；`MOONCAKE_PG_DISABLE_P2P_ROUTE=1` 可以强制关掉 P2P。P2P 算通的条件是能把对端那块显存的句柄导入本进程（`src/device_comm/device_transfer/routes/p2p_route/p2p_route.cpp:94-119`）；`create()` 里查的 peer access 和原生原子操作只用来记下哪些对端支持原子操作，不决定通不通 |
| 硬件 | CUDA，mlx5 网卡。new 后端的编译开关只认 `USE_CUDA`（`include/device_comm/device_collective/device_collective_feature.h`） |
| 操作是 `all_reduce` | new 后端只接管 `all_reduce`（`src/mooncake_communicator.cpp:1052`）。`broadcast`、`all_gather` 等其他 GPU 集合通信仍走 legacy。new 后端不支持的数据类型和归约操作直接报 `NotSupported`，不会退回 legacy（`:1056-1061`） |

算法：默认值是 auto，即不超过 512 KiB 且组里每一对 rank 都走得了 P2P 时用 oneshot，否则用 Ring（`src/control_plane/coordinator.cpp:1625-1640`）。IBGDA 的前提是对端走不了 P2P，所以这条路径上默认就是 Ring。可以用 `MOONCAKE_PG_COLLECTIVE_ALGORITHM=tree` 换成 Tree，这个环境变量只有 rank 0（Coordinator 所在的进程）读。oneshot 和 twoshot 依赖 P2P，跨机用不了。本文只讲 Ring。

图在 `figures/pgreading/`，由 `scripts/pgreading/` 下的 `mooncake_pg_reading_figs.py`（`pgr_*`）、`mooncake_pg_components_figs.py`（`pgc_*`）、`mooncake_pg_ibgda_figs.py`（`pgi_*`）、`mooncake_pg_join_example_fig.py`（`pgt_join_example`）、`mooncake_pg_device_comm_fig.py`（`pgd_device_comm`）生成。

## 1. PG 是什么

Mooncake PG 是一个 `torch.distributed` 后端，位置和 NCCL 后端相同。它比 NCCL 后端多一样东西：**组在运行中可以换人，不用重建**。

做法是把“有几个座位”和“谁在座位上”分开：

![座位固定，人可以不在](figures/pgreading/pgr_seats.svg)

摘人、接回、扩容、缩容，都只是改 `active_ranks` 这张掩码。

## 2. 有哪些角色

![每个进程里有什么，谁和谁说话](figures/pgreading/pgr_roles.svg)

| 角色 | 源码里的类 | 一句话 | 代码 |
|---|---|---|---|
| Coordinator | `CoordinatorHost`（宿主）+ `CentralizedCoordinatorStateMachine`（状态机） | 唯一的裁决者，只在 rank 0 | `src/control_plane/coordinator_host.cpp`、`coordinator.cpp` |
| Agent | `AgentHost`（宿主）+ `AgentStateMachine`（状态机） | 进程在控制面的代表 | `src/control_plane/agent_host.cpp`、`agent.cpp` |
| LinkManager | `LinkManager` | 探测到其他 rank 的链路 | `src/control_plane/link_manager.cpp` |
| Communicator | `MooncakeCommunicator` | 一个组在本进程里的对象 | `src/mooncake_communicator.cpp` |
| 设备运行时 | `DeviceCollectiveRuntime` | 把 `all_reduce` 排成 kernel；把成员变化做成“计划”交给 kernel | `src/device_comm/device_collective/device_collective.cpp` |
| GPU kernel | `ringAllReduceKernel` | 真正干活的：发 RDMA、等信号、做归约 | `src/device_comm/device_collective/algorithms/ring/ring_all_reduce.cu` |
| 设备传输服务 | `DeviceTransferService` + `RdmaRoute` | 管对端可写的显存、QP、路由表 | `src/device_comm/device_transfer/` |
| 恢复线程 | `DeviceCollectiveRecoveryWorker` | kernel 报故障时，替它去问控制面 | `src/device_comm/device_collective/device_collective_recovery.cpp` |
| IBGDA | `mlx5gda`、`ibgda_device.cuh` | 让 GPU 能直接写网卡的队列和 doorbell，不属于 PG | `mooncake-transfer-engine/include/transport/device/`、`src/transport/device/` |

Coordinator 和 Agent 各拆成两个类：状态机只做判断，收到输入后返回一串要做的事；宿主（`*Host`）负责线程、RPC、定时器，把这些事做掉。

记住一条就够：**数据面只报告，控制面才裁决。** kernel 发现对端不通只上报，成员只由 Coordinator 改。

## 3. Coordinator 管的两套状态

![Coordinator 手里的两套状态](figures/pgreading/pgr_states.svg)

后面所有流程，都是在这两套状态上走箭头。

## 4. 角色怎么配合

重点是 4.4，其余几节各看一张图即可，细节在第 5 章。

### 4.1 建组

![建组：NCCL 和 Mooncake PG 各做了什么](figures/pgreading/pgr_build.svg)

### 4.2 正常通信

只走数据面，不经过 Coordinator，也不经过主机上的任何线程。怎么传、怎么算见 5.5。

### 4.3 故障摘除

![all_reduce 跑到一半，rank 3 挂了](figures/pgreading/pgi_failure.svg)

kernel 停多久、谁决定摘人（三种配置），见 5.9。

### 4.4 加入

加入要两方各调一个函数，缺一个都不成：

- **加入方调 `join_group`**：声明“我准备好了”，然后一直等到被激活。
- **现有成员调 `recover_ranks`**（或 `activate_ranks`，两者是同一个入口）：提议“让它进来”。

谁先调都行。提议先到，就在 Coordinator 里排队等加入方就绪。

下面是一个完整的例子：组里有 rank 0、1、2 在跑，新启动的 rank 3 加进来。左右两边是两方各自的调用层，中间是 Coordinator；虚线框是每个阶段结束时的状态。

![例子：rank 3 加入正在跑的组](figures/pgreading/pgt_join_example.svg)

看虚线框就能抓住主线：

- **阶段一、二里 rank 0、1、2 的成员不变，但不是完全不受影响。** 视图从 epoch 2 走到 5，它们的 `active_ranks` 一直是 `[1,1,1,0]`，`all_reduce` 的结果应是 6。风险在 epoch：每推一版视图都会重发 Ring 计划，`view_epoch` 跟着变（`src/device_comm/device_collective/device_collective.cpp:240`），而 kernel 开头要求邻居的 epoch 和自己相等（`include/device_comm/device_collective/device_collective_kernel.cuh:70-82`）。如果推送时正在连续跑 `all_reduce`，同一次调用里可能有的 rank 用旧 epoch、有的用新 epoch，这一次就按故障处理：看到更大 epoch 的一方立刻报，另一方等满 10 s 再报，之后 kernel 还要停到对账窗口到期（见 5.9）。这是按源码推的，没有跑过。
- **只有 epoch 6 这一次改了参加通信的人。** 四个 rank 装上视图 6 的先后不保证一致，所以要等四份 ACK 收齐，`recover_ranks` 才返回。

图里省略了三处：

- PG 一列把两层合在一起画。完整的链是 `recover_ranks`（`pg_py.cpp`）→ `MooncakeBackend::activateRanks` → C 接口 `mooncakePgCommActivateRanks` → `MooncakeCommunicator::activateRanks` → `AgentHost::proposeActivate`。
- 视图 3、4、5 也会推给 rank 3，图里只画了推给 rank 0、1、2 的。
- CUDA 构建还要先给 rank 3 装好设备端点，它才能变成 Healthy。

**Coordinator 什么时候放行。** 激活之后的每个在岗 rank（原来的加上新来的）都要满足（`src/control_plane/coordinator.cpp:1485-1537`）：

1. 状态是 Healthy；
2. 和其他每个在岗 rank 双向连通；
3. 已经是 Active，或者已声明就绪（AwaitingActivation）；
4. 发布过本组的端点。

**等不到会怎样。**

| 谁在等 | 最多等 | 到点的结果 |
|---|---|---|
| 提议在队列里等上面四条满足 | 20 s | 拒绝，成员不变 |
| Coordinator 等各 rank 装好新视图的回执 | 20 s | 没回的 rank 判 Offline，变更照样提交 |
| 加入方等自己被激活 | 300 s | `join_group` 报错，也不能再调一次；但 Coordinator 那边仍是 AwaitingActivation，之后有人激活它，它照样会进 Normal |

**重复提议没有副作用。** SGLang 里每个幸存的 rank 都会调一次 `recover_ranks`：第一个提议真正改成员，后面的发现目标已在岗，直接返回 `Applied`。

**扩容、替换、接回走同一条流程**，只有加入方的来历不同：

| 情形 | 加入方是谁 |
|---|---|
| 扩容 | 新进程，占一个没用过的预留座位 |
| 替换 | 新进程，用原来的 rank 重新注册；旧进程留下的链路记录和端点作废 |
| 原位接回 | 原进程没死，链路恢复后直接调 `join_group`；端点在摘除时被清掉了，所以要先重发一次 |

### 4.5 计划缩容

任意在线 rank 调 `deactivate_ranks`，Coordinator 把目标从 `Active` 改成 `Inactive` 并下发新视图。想回来就再走一遍 4.4。

## 5. 源码分析

行号对应上游 `main`（`3c1cfbf6`），路径相对 `mooncake-pg/`。红字只标异常和关键限制。

顺序是从应用往下：对象怎么建起来（5.1–5.2）；一个组内部：Communicator（5.3）、内存（5.4）、一次 `all_reduce`（5.5）、GroupView（5.6）；然后是控制面（5.7–5.9）；5.10 讲四种编号，5.11 是加入流程的实跑对照，5.12 把 `device_comm` 的传输层整个讲一遍，5.13 是复刻指南。

图里的例子：rank 0–3 的组，每个 rank 出 rank + 1，结果是 10；讲故障和接回时是 rank 3。

### 5.1 组件总览和对象生命周期

![include/ 里的类：谁拥有谁](figures/pgreading/pgr_ownership.svg)

| 组件 | 数量 | 线程 | 活到什么时候 | 实现 | 行数 |
|---|---|---|---|---|---|
| MooncakePGContext | 本进程参加的每个 world 1 个；PyTorch 入口把它做成进程单例 | 无 | 手动销毁；必须先销毁它的所有 Communicator | `src/mooncake_communicator.cpp:211-483` | 约 270 |
| MooncakeCommunicator | 每组 1 个 | 无 | 手动销毁；最后一步才退组 | `src/mooncake_communicator.cpp:488-2043` | 约 1560 |
| DeviceCollectiveRuntime | 每组 1 个 | 无 | 随 Communicator；还有 CUDA Graph 引用它时不让销毁 | `src/device_comm/device_collective/device_collective.cpp` | 630 |
| Ring 算法 + Simple 协议 | 每组 1 份 | 无（在 kernel 里跑） | 随设备运行时 | `src/…/algorithms/ring/ring_all_reduce.cu`、`include/…/protocols/simple/simple_primitives.cuh` | 332 + 402 |
| DeviceTransferService + RdmaRoute | 每个 Context 1 个，绑定初始化时的当前 GPU | 这两个类没有；服务还会加载默认开启的主机代理路由，它有一个线程，不在 RDMA 数据路径上 | 同 Context | `src/device_comm/device_transfer/transfer_service.cpp`、`…/routes/rdma_route/rdma_route.cpp`、`include/…/rdma_route.cuh` | 742 + 315 + 227 |
| DeviceCollectiveWorkspace | 每个 Context 1 个，同上 | 无 | 同 Context | `src/device_comm/device_collective/device_collective_workspace.cpp` | 88 |
| StrongStream | 每个 Context 1 个，同上 | 无 | 同 Context | `src/device_comm/device_collective/strong_stream.cpp` | 337 |
| DeviceCollectiveRecoveryWorker | 每个 Context 1 个 | 1 个 | 同 Context | `src/device_comm/device_collective/device_collective_recovery.cpp` | 165 |
| LinkManager | 每个 Context 1 个 | 1 个轮询线程 | 同 Context | `src/control_plane/link_manager.cpp` | 555 |
| AgentHost + 状态机 | 每个 Context 1 个 | 2 个执行线程（其中一个专门装设备传输的端点），2 个 RPC 线程 | 同 Context | `src/control_plane/agent_host.cpp`、`agent.cpp` | 844 + 499 |
| CoordinatorHost + 状态机 | 每个 world 1 个 | 1 个执行线程，2 个 RPC 线程 | 同 global rank 0 的 Context | `src/control_plane/coordinator_host.cpp`、`coordinator.cpp` | 372 + 2175 |

IBGDA 本身在 Transfer Engine 里：`mooncake-transfer-engine/include/transport/device/ibgda_device.cuh`（311 行，kernel 里写 WQE、敲 doorbell、看完成队列）和 `src/transport/device/mlx5gda.cpp`、`ibgda_device_transport.cpp`（714 + 1124 行，主机上建 QP、把队列和 doorbell 映射给 GPU）。这部分我只看了接口，没有细读。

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

### 5.4 内存：在哪个对象里，收和发怎么分

![IBGDA 路径用到的内存](figures/pgreading/pgi_memory.svg)

上图是分配完的样子。下图是分配的先后：哪一步由谁发起，从哪块里切，多大。

![内存是什么时候、由谁分配的](figures/pgreading/pgi_alloc.svg)

工作区是每个 Context 一份、所有组共用的，同一个 Context 里的 `all_reduce` 由 StrongStream 排成一个一个来。源码注释把因果写成：StrongStream 把借用这些缓冲的 kernel 串行化了，所以工作区和暂存区可以让所有 Communicator 共用（`include/device_comm/device_collective/device_collective_workspace.h:24-26`）。

### 5.5 一次 all_reduce：提交到哪，谁传，谁算

各 rank 排成一个环，每份数据先沿环传 P−1 次做归约，再传 P−1 次把结果发下去：

![Ring：数据怎么在环上算出 10](figures/pgreading/pgi_ring.svg)

落到一块 GPU 上：

![一个 GPU 上的 all_reduce](figures/pgreading/pgi_task.svg)

### 5.6 GroupView：成员变化怎么下发、怎么落地

成员的任何变化（注册、接回、摘除、扩容、缩容），都是 Coordinator 改一份 GroupView，再把整份推给组里的成员。Communicator 的 `applyGroupState()` 是视图进入数据面的唯一入口。

下面用扩容做例子：rank 0、1、2 建的组，rank 3 是新进程。图里的组 epoch 是按 `coordinator.cpp` 里每一处 `view.epoch++` 推出来的，没有实跑；5.11 的两个 world 实验里同样的四步（注册、发布端点、join、激活）实跑出来也是 3、4、5、6。

![GroupView：扩容时视图怎么变，各个组件怎么配合](figures/pgreading/pgc_group_view.svg)

IBGDA 路径上，`applyGroupState()` 的最后一步是把视图交给设备运行时。视图要变成 Ring 的“计划”，等 kernel 下一次开头换上：

![epoch 6 的视图怎么进到 kernel 里](figures/pgreading/pgi_view.svg)

新人在被激活之前（模式是 Isolated 或 Quiescing），拿到的计划里只有自己，`all_reduce` 就是把输入拷到输出。这样在激活前录好的 CUDA Graph，激活后不用重录：kernel 不变，变的只是它读到的计划（`src/mooncake_communicator.cpp:1809-1817`）。

### 5.7 LinkManager：链路如何建立和恢复

![LinkManager](figures/pgreading/pgc_link_manager.svg)

LinkManager 探测的是主机之间经 Transfer Engine 的链路。GPU 到对端的 RDMA 连接（QP）没有单独的探测：Coordinator 把“这个 rank 的端点已经被大家装好”当作设备链路通（`src/control_plane/coordinator.cpp:1090-1098`，源码注释说以后可能加设备侧的 LinkManager）。

### 5.8 Agent：本地状态如何更新

![AgentHost](figures/pgreading/pgc_agent_host.svg)

有几个阻塞调用把同步 RPC 放在执行线程上跑（`registerGroup`、`publishLocalEndpoint`、`unregisterGroup`），期间这个 Agent 处理不了别的消息，最长 30 s。

### 5.9 Coordinator：成员如何裁决

![CoordinatorHost](figures/pgreading/pgc_coordinator_host.svg)

对账窗口到期时具体摘谁，由 `extendHealthySet()` 决定。心跳或回执超时走另一条路径 `handleTimedOutAgent()`（`coordinator.cpp:908-961`）：不等窗口，立刻重算健康集合并摘人，而且不要求组已 Ready。

![裁决算法](figures/pgreading/pgc_healthy_set.svg)

健康集合是整个 world 一份，所以一个组里发现的故障会影响所有组：

![一个组出故障，会不会影响另一个组](figures/pgreading/pgc_world_vs_group.svg)

**故障时 kernel 停多久。** 按常量推算（没有实测）：先等 10 s 超时，再排空 RDMA，然后等 Coordinator 答复 `syncAfterFailure`。排空是逐个 QP 串行做的，只等还有未完成请求的 QP，每个最多 5 s；每个对端最多 8 个 QP，所以一个死掉的对端最坏要约 40 s，网卡很快报错时则很短（`include/device_comm/device_transfer/routes/rdma_route/rdma_route.cuh:193-223`）。上报会开一个 30 s 的对账窗口，窗口开着时 Coordinator 把答复挂起，到期才一起答（`src/control_plane/coordinator.cpp:722-726`、`611-625`）。所以 4.3 图里的情形大约是 10 s + 排空 + 30 s。rank 3 的心跳超时（30 s）会更早把它摘掉并推新视图，但不放行挂起的答复。只有心跳超时先于上报发生时（比如排空拖得久）才不用等窗口：rank 3 已经是 Offline，上报不再开窗口，答复立刻回来。

**误报怎么被纠正。** 上报故障的同时，Agent 会让 LinkManager 重新探测这条链路（`src/control_plane/agent.cpp:437-438`）：往对端的签到表再写一次，成功就补报“通了”（`src/control_plane/link_manager.cpp:383-436`）。窗口到期时按最新的链路矩阵裁决，所以对端只是慢、或者只是 epoch 错开时，kernel 照样停到窗口到期，但对端通常不会被摘。例外是启用 fabric 显存、建链时跳过了握手的情况，那时不做复查（`:202-212`）。

**谁决定摘人。** 由两个环境变量控制，它们同时决定失败的操作等不等裁决。共三种配置，4.3 的图是默认的那种（`torch/src/mooncake_backend.cpp:390-401`）：

| 配置 | `MOONCAKE_PG_AUTO_DEACTIVATE_ON_FAILURE` | `MOONCAKE_PG_AUTO_SYNC_ON_FAILURE` | 谁决定摘人 | 4.3 图的第 ⑥ 步 |
|---|---|---|---|---|
| PG 管，同步（默认） | 1 | 1 | Coordinator | 做：kernel 等到裁决才退出 |
| PG 管，延后同步 | 1 | 0 | Coordinator | 不做：kernel 上报后就退出，成员表和 epoch 不变（传输计数照样清零）；Coordinator 仍会在窗口到期时摘人并推新视图，应用可以稍后自己调 `sync_after_failure` 等这个结果 |
| 框架管 | 0 | 0 | 上层框架调 `deactivate_ranks` | 不做 |

第四种组合（0 和 1）在建组时被拒绝。

### 5.10 四种编号：怎么认出“这是旧的”

![四种编号](figures/pgreading/pgc_epochs.svg)

### 5.11 加入流程的实跑对照（可以跳过）

加入的时序图在 4.4。这条流程有一个可以跑的实验：[mooncake_pg_two_worlds/](scripts/demos/mooncake_pg_two_worlds/) 的第 2、3 步（进程 B 是现有成员，X 是加入方）。实验是在一台 AMD GPU 机器上用 Mooncake-hip 分支跑的，但用的是 CPU communicator，`all_reduce` 的是 CPU 张量，没有走任何 GPU 数据面；能对照的只有控制面，也就是组 epoch 怎么变。

![一个可以实跑的实验：两个 world](figures/pgreading/pgc_demos.svg)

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

### 5.12 device_comm：设备传输服务和三条路由

`include/device_comm/` 分两层。上层 `device_collective/` 是 `all_reduce` 的 kernel 和它的运行时（5.5、5.6 讲过）。下层 `device_transfer/` 是每块 GPU 一个的设备传输服务（DTS），kernel 通过它把数据送到对端。前面只讲了 RDMA 这一条路由，这一节把 DTS 整个讲一遍。

![device_comm：kernel 怎么把数据送到对端](figures/pgreading/pgd_device_comm.svg)

**目录**

| 目录 | 内容 | 行数（头文件 + 实现） |
|---|---|---|
| `device_transfer/` | DTS、显存区域、`TransferLane`、设备上的类型 | 673 + 1012 |
| `device_transfer/routes/` | 路由接口和三条路由：P2P、RDMA、主机代理 | 886 + 1105 |
| `device_collective/` | 运行时、kernel 公共部分、恢复线程、工作区、StrongStream | 1229 + 1289 |
| `device_collective/algorithms/` | Ring、Tree、oneshot、twoshot | 652 + 1739 |
| `device_collective/protocols/` | Simple、LL 两种协议 | 1586 + 285 |
| `device_primitives/`、`device_utils/` | 按值拷贝、超时、主机和设备之间的请求槽位 | 1063 + 0 |

**kernel 看到的接口**（`transfer_lane.cuh:109-222`）。只有三个操作，都以对端的 global rank 为参数，都带超时（`timeout_ticks`，0 表示一直等）：

| 操作 | 做什么 | 返回 |
|---|---|---|
| `put` | 把本地一段数据写进对端的区域，可以顺带改一个信号。看到信号，就说明这段数据已经到了 | 一张票（`TransferTicket`），`wait()` 只证明本地这一侧做完了 |
| `signal` | 只改对端区域里的一个 64 位计数：加一个数，或设成某个值 | 同上 |
| `waitSignal` | 等本地区域里的一个计数涨到某个值 | `Reached` 或 `TimedOut` |

`put` 的源地址必须落在 DTS 管的两块显存里：对端能写的区域，或本地暂存区。结果有四种：`Succeeded`、`RouteUnavailable`、`TimedOut`、`Failed`（`transfer_types.cuh:31-36`）。

**路由表**（`transfer_types.cuh:55-62`）。设备上有一张按 global rank 索引的表，每格记这个对端走哪条路由和该路由要用的地址。对端不在时这一格是 `Unreachable`，`put` 什么都不发，`wait()` 返回 `RouteUnavailable`。

**三条路由**

| | P2P | RDMA | 主机代理 |
|---|---|---|---|
| 默认 | 开 | 关 | 开 |
| 数据怎么走 | 对端显存映射进本进程，kernel 直接写 | kernel 自己写 WQE、敲 doorbell | kernel 把命令写进槽位，主机线程经 Transfer Engine 代发 |
| 信号怎么改 | 一次 store | 加：RDMA 原子加；设：inline 写 | 加：先读回来再写；设：直接写 |
| 并发 | 不排队 | 每个对端最多 8 个 QP，lane 号取模选一个 | 每条 lane 一个命令槽位，共 32 个 |
| 故障后排空 | 不需要 | 等每个 QP 的完成队列，最多 5 s | 等每个槽位空闲，合计最多 5 s |
| 代码 | `routes/p2p_route/p2p_route.cuh:52-66` | `routes/rdma_route/rdma_route.cuh:119-183` | `routes/host_proxy_route/host_proxy_route.cuh:48-76` |

- 选哪条：加载顺序是 P2P、RDMA、主机代理（`transfer_service.cpp:227-237`），每个对端取第一条通的（`:258-279`）。
- 主机代理的线程每 50 µs 轮询一次（`host_transfer_proxy.h:39`）。Transfer Engine 没有远端原子加，所以“加”是读一次再写一次，靠“每个计数只有一个写的人”保证不出错（`host_transfer_proxy.cpp:262-265`）。
- 排空是尽力而为：超时只打印一行，不拦着恢复（`rdma_route.cuh:214-221`）。

**端点变了怎么换**（`transfer_service.cpp:679-723`）。Coordinator 推一份端点快照，带一个只增不减的版本号。Agent 调 `installEndpoints()`，里面分五步：

1. 各条路由按快照备好新资源，旧路由照常能用。有一条路由失败，就把它摘掉，其余路由继续（`:239-256`）。
2. 暂停。主机往暂停信箱写请求，然后等 kernel 回执，或等已提交的 kernel 跑完，最多 30 s（`:386-415`）。kernel 只在两处看信箱：每次 `all_reduce` 开头，和报故障后等答复的循环里（`device_collective_kernel.cuh:95`、`:155`）。
3. 换路由表。RDMA 路由在这一步给新来的或重启过的对端重置 QP、建连。
4. 把新表拷到设备上。
5. 恢复（`:416-428`）。

换下来的那一版不马上释放。P2P 路由手里有当前和备用两版，下一次安装时才把上上版释放掉，而且要先确认它的版本号低于 Coordinator 给的回收水位（`p2p_route.cpp:83-87`；水位取上一次全员装好的版本，`coordinator.cpp:1082-1086`）。

**这一层没有管的事**

- 路由表按 world 的最大 rank 数建，不按组建。组里有谁，是上层的计划决定的。
- 没有设备侧的探测。一个对端的端点被大家装好，就算设备链路通（5.7）。
- 没有重试。超时和失败原样返回给 kernel，kernel 报给恢复线程（4.3）。

### 5.13 复刻指南

分三类：不管怎么设计都必须保证的；Mooncake 选的实现方式，可以换；Mooncake 自己没做好、可以改进的。分类是我的判断。

**一、必须保证的正确性条件**

| 条件 | 不满足会怎样 | Mooncake 怎么做到的 |
|---|---|---|
| 一次集合通信里，所有参与者用同一张成员表 | 有的 rank 的环里是三个人、有的是四个人，数据发给不在等的人 | 成员只由 Coordinator 改；带 epoch 的视图；kernel 开始传数据前先和邻居对 epoch，对不上就按故障处理（5.6） |
| 换计划时，没有 kernel 还在用旧计划 | kernel 读到换了一半的邻居表或地址 | 主机只往信箱里放；kernel 只在开头换；出故障时等所有线程块都结束，由最后一个来换；同一块 GPU 同一时刻只有一个 `all_reduce` kernel（5.6、4.3） |
| 换 RDMA 连接时，没有 kernel 正在发 | WQE 写进正在重置的 QP | 暂停信箱：跑着的等它跑完，新来的停在入口，停在故障恢复里的也会应答暂停，换完再放行（5.6） |
| 两边的传输计数从同一个起点数 | 互相等不到，或把上一片当成这一片 | 换视图和故障恢复时都清零；对上 epoch 才开始数（5.6、5.10） |
| 对端没读完的数据不能被覆盖 | 结果算错且没有报错 | 每个槽一个“读完了”计数；写之前等它（5.4、5.5） |
| 换掉的进程、旧视图、旧连接、上一片的信号都要能认出来 | 新进程被旧证据摘掉，或 WQE 发给不存在的 QP | 四种编号各挡一类（5.10） |
| 留下的成员两两互通 | 换一个视图，环上的邻居就变了，任何两个 rank 都可能相邻 | 健康集合算法（5.9）。“因为邻居会变所以要两两互通”是我的理解 |
| 故障观察只是证据，不能本地改成员 | 各 rank 看法不同，成员表分叉 | kernel 和恢复线程只上报，Coordinator 等一个窗口后统一决定（5.9） |

**二、Mooncake 的实现选择（可以换）**

| 选择 | 换来了什么 | 代价 |
|---|---|---|
| 集中式 Coordinator，跑在 rank 0 | 成员一致变得简单：一个人说了算 | 单点；rank 0 挂了整个 world 不能再变更 |
| 控制面是“纯状态机 + 单线程宿主” | 没有锁，状态机可以脱离网络测试 | 阻塞调用占住执行线程时，这个 Agent 处理不了别的消息 |
| 健康状态 world 级，成员状态 group 级 | 一处发现故障，所有组受益 | 一个组的链路故障会让所有开了自动摘除的组各少一个 rank |
| 健康集合用贪心，平局摘编号大的 | 确定、简单 | 不区分节点坏还是链路坏；不保证留下的人最多 |
| 座位固定，`rank_order` 只增不减 | rank 编号永远稳定，信号按座位预留 | 座位不回收；只有同一个 global rank 能坐回来 |
| `all_reduce` 是用户流上的一个 kernel，自己发 RDMA | 主机线程不在数据路径上；可以录进 CUDA Graph，成员变了不用重录 | 等信号是在 GPU 上忙等；出故障时 kernel 停在 GPU 上，整条流卡住；要 CUDA + mlx5 |
| 只用 RDMA WRITE 和原子加，收的一方只盯自己显存里的计数 | 收的一方不用处理任何消息 | 需要“到了 / 读完了 / 缓冲就绪 / 视图号”这一整套计数来补“被写方不知情” |
| 成员变化做成“计划”，经信箱交给 kernel | kernel 不会看到换了一半的状态 | 新成员表要到下一次 `all_reduce` 开头才真正生效，中间靠对 epoch 发现不一致 |
| 工作区、QP、恢复线程每个 Context 一份，所有组共用，`all_reduce` 串行 | 组再多，显存和线程也不涨 | 一个组的 kernel 卡住（超时加等裁决），其他组的 `all_reduce` 都排着；恢复线程一次只处理一个组，其他组的故障上报也排着 |
| 加入是两段式：新人 join，老成员 activate | 新人排空、老成员同意，两边都准备好才切换 | 任何一方不动，另一方只能等到超时 |

**三、可以改进的地方**

1. **Coordinator 是单点。** 没有备份，也没有选主。
2. **Agent 不处理心跳失败**（`agent_host.cpp:711`）。Coordinator 挂掉后 Agent 没有任何反应。
3. **kernel 不区分慢和死。** 等信号超过 10 s 就按对端故障上报，对端只是慢也一样。链路复查通常能让慢的对端不被摘（5.9），但 kernel 仍要停到窗口到期，这一次的输出也不可信。
4. **`all_reduce` 不因对端故障报错。** 提交时 kernel 还没跑，只能事后看失败提示数组或查 epoch；输出可能已被写了一部分，不重试也不回滚。
5. **恢复线程出错有两种结果。** 问控制面失败（比如 `syncAfterFailure` 的 RPC 出错）有兜底：把所有计划作废，kernel 退出，之后的 `all_reduce` 报计划未就绪（`device_collective.cpp:554-567`、`307-308`）。发布更新失败或者有异常抛出时没有兜底：kernel 永远停在 GPU 上，恢复线程也退出，这个进程里以后任何组出故障都会永远停住（`device_collective_recovery.cpp:42-52`、`65-84`）。
6. **只有 `all_reduce` 走这条路径**，其他 GPU 集合通信仍是 legacy；IBGDA 路由默认关；只支持 CUDA 加 mlx5。
7. **建组被拒通常不报错。** Communicator 退化成只有自己的本地模式，只打一条警告日志（`mooncake_communicator.cpp:792-805`）。例外是指定了 Tree 而后端不是 new，这时直接报错（`coordinator.cpp:1724-1731`）。
8. **`joinGroup` 失败后不能重试**，模式停在 Quiescing，再调会被拒绝。在声明就绪之前失败的（比如排空超时）只能销毁重建；声明就绪之后等激活超时的，还可能被迟到的激活带进 Normal（`mooncake_communicator.cpp:1802-1807`）。
9. **回执超时不回滚。** 视图已经推出去，20 秒内没回执的 rank 被判 Offline，变更照样提交。这和提案准入超时是两回事：提案在队列里等了 20 秒仍不满足条件（比如目标还没 join），结果是拒绝，什么都不改。
10. **创始成员缺一个，其他人等满 300 秒。** 建组时所有创始成员在注册之前就算 Active。
11. **`unregisterGroup` 不通知其他成员**（`coordinator.cpp:469-472`）；Agent 正常退出也不改任何组的成员状态（`:332-334`）。
12. **Agent 回调里不能调会阻塞的 Agent 接口**，它们用 `postAndWait`，会死锁。
13. **`joinGroup` 不排空 IBGDA kernel。** `drainTasks()` 只排空 legacy 的 Worker 和 P2PProxy（`src/mooncake_communicator.cpp:1732-1738`）。
14. **不改成员的视图也会打断 `all_reduce`。** 注册、发布端点、join 各推一版视图，成员没变，但计划里的 epoch 变了；正在跑的老成员如果没在同一次 `all_reduce` 换上，就会互相报故障（4.4）。可以只在成员或端点真正影响计划时才换 `view_epoch`，或者推视图前先让老成员停在同一个位置。
15. **装视图失败可能照样回执成功。** `applyGroupState()` 用 `PG_ASSERT_OK` 检查设备运行时的结果（`mooncake_communicator.cpp:1961-1971`），而定义了 `NDEBUG` 时这个断言是空的（`include/pg_assert.h`）。默认构建类型是 `RelWithDebInfo`，CMake 默认会给它加 `-DNDEBUG`；我没有核对实际的编译命令。

**这一章哪些核实过，哪些没有**

- IBGDA 路径（4.3、5.4–5.6、5.9 里的停顿时间）是这次对着上游 `3c1cfbf6` 的源码读出来的，读过的文件：`device_collective.cpp`、`device_collective_kernel.cuh`、`device_collective_recovery.cpp`、`transfer_service.cpp`、`transfer_lane.cuh`、`transfer_types.cuh`、`rdma_route.cpp`、`rdma_route.cuh`、`ring_all_reduce.cu`、`ring_all_reduce.cpp`、`simple_types.cuh`、`simple_primitives.cuh`、`simple_resources.cpp`、`payload_writer.cuh`，以及 `mooncake_communicator.cpp`、`coordinator.cpp` 里相关的段落。**一行都没有跑过**：手头没有 CUDA 加 mlx5 的环境。
- 5.12 是后来补读的：`transfer_lane.cuh`、`transfer_types.cuh`、三条路由的 `.cuh` 是整份读的；`transfer_service.cpp`、`p2p_route.cpp`、`rdma_route.cpp` 读了选路、暂停、安装这几段；主机代理的主机侧（`host_transfer_proxy.cpp`）只看了函数列表和注释。行数用 `wc -l` 数的。都没有跑过。
- 没有读的：Tree、oneshot、twoshot 三种算法，LL 协议，StrongStream 的实现（只读了头文件注释），IBGDA 在 Transfer Engine 里的实现（只看了接口）。
- 图里的行号是用 grep 从源码取的函数起止行。图里的 epoch 数字（7、8、9）是举例，不是实测。
- 4.4 的例子是按源码推出来的，没有照原样跑过。
- 5.9 里“kernel 停多久”是按常量（超时 10 s、对账窗口 30 s、心跳超时 30 s）和 Coordinator 挂起答复的代码推的，没有计时。
- 控制面（5.7–5.9、5.11）沿用之前的核实结果：函数起止行用 grep 取过；裁决算法的例子是按 `extendHealthySet()` 手算的；“一个组出故障影响另一个组”的例子没有跑过；加入流程的 epoch 和两个 world 实验的输出一致。
- 实验用的是 Mooncake-hip 分支（`pg-hip-rdma`，`11756277`），跑在 AMD GPU 机器上，用的是 CPU communicator。这个分支里也有 `device_comm/` 目录，但 new 后端的编译开关同样只认 `USE_CUDA`，所以在 AMD GPU 上 IBGDA 这条路径目前编不进去。它和上游 `3c1cfbf6` 在控制面上还有一处不同：`coordinator.cpp` 的 `resolveGroupId()` 允许已分配但未激活的旧座位以扩展方式重新注册，上游这一版只接受注册者落在新增后缀里（`coordinator.cpp:1861-1866`）。
