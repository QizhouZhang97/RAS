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
