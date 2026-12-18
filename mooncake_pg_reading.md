# Mooncake PG 代码阅读笔记

代码版本：Mooncake 上游 `main`（`3c1cfbf6`），NCCL v2.32.7（`351f33fd`）。路径相对 `mooncake-pg/`。

图在 `figures/pgreading/`，由 `mooncake_pg_reading_figs.py` 和 `mooncake_pg_components_figs.py` 生成；`figures/survey/` 里的 `ep_pg_*.svg` 复用自 [EP 调研](ep_fault_tolerance_elastic_ep_survey.md)。

## 1. PG 是什么

Mooncake PG 是一个 `torch.distributed` 后端，位置和 NCCL 后端相同。它比 NCCL 后端多一样东西：**组在运行中可以换人，不用重建**。

做法是把“有几个座位”和“谁在座位上”分开：

![座位固定，人可以不在](figures/pgreading/pgr_seats.svg)

摘人、接回、扩容、缩容，都只是改 `active_ranks` 这张掩码。

## 2. 有哪些角色

![每个进程里有什么，谁和谁说话](figures/pgreading/pgr_roles.svg)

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

扩容、替换故障进程、原位接回，走的是同一条流程。分两步，由两方分别发起：加入方调 `join_group`，现有成员调 `activate_ranks`（Python 侧是 `recover_ranks`）。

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

按组件读。每个组件一张图：左半边是“代码在哪”（行号范围，条形长度是行数），右半边回答几个设计问题，每个问题按“怎么做 / 为什么 / 不这样会怎样”来讲。
行号对应上游 `main`（`3c1cfbf6`），路径相对 `mooncake-pg/`。

阅读顺序是从应用往下：先看对象怎么建起来（5.1–5.2），再看一个组内部（5.3–5.6），最后看进程级和全局的控制面（5.7–5.9），5.10 用两个实验把它们串起来。

### 5.1 组件总览和对象生命周期

![include/ 里的类：谁拥有谁](figures/pgreading/pgr_ownership.svg)

| 组件 | 数量 | 线程 | 活到什么时候 | 实现 | 行数 |
|---|---|---|---|---|---|
| MooncakePGContext | 每进程 1 个（C API 可以多个） | 无 | 手动销毁；必须先销毁它的所有 Communicator | `src/mooncake_communicator.cpp:211-483` | 约 270 |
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

`applyGroupState()` 是成员变化进入数据面的唯一入口，单独一张图：

![applyGroupState()](figures/pgreading/pgc_apply_group_state.svg)

### 5.4 TransferGroupMeta：双方共享什么状态

![TransferGroupMeta](figures/pgreading/pgc_group_meta.svg)

### 5.5 Worker：一次集合通信怎么完成

![MooncakeWorker](figures/pgreading/pgc_worker.svg)

Worker 不属于任何组：任务槽里带着 `TransferGroupMeta` 的指针，线程按这个指针找到组。归约发生在收尾的回调里，在 Worker 线程上，直接算进用户缓冲区。

### 5.6 P2P：一次点对点通信怎么完成

![P2PProxy 和 P2PDeviceWorker](figures/pgreading/pgc_p2p.svg)

### 5.7 LinkManager：链路如何建立和恢复

![LinkManager](figures/pgreading/pgc_link_manager.svg)

### 5.8 Agent：本地状态如何更新

![AgentHost](figures/pgreading/pgc_agent_host.svg)

有几个阻塞调用把同步 RPC 放在执行线程上跑（`registerGroup`、`publishLocalEndpoint`、`unregisterGroup`），期间这个 Agent 处理不了别的消息，最长 30 s。

### 5.9 Coordinator：成员如何裁决

![CoordinatorHost](figures/pgreading/pgc_coordinator_host.svg)

### 5.10 对照 demo 串起完整流程

**加入**：[mooncake_pg_two_worlds/](mooncake_pg_two_worlds/) 的第 2、3 步。

![一次加入，从头到尾](figures/pgreading/pgc_flow_join.svg)

**故障摘除**：[mooncake_pg_demo/](mooncake_pg_demo/) 的第 3 步。

![一次故障摘除，从头到尾](figures/pgreading/pgc_flow_fault.svg)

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

### 5.11 复刻时需要注意的问题

1. **建组成功不等于进了组。** 注册被拒时 Communicator 静默退化成只有自己的本地模式（`mooncake_communicator.cpp:791-805`）。
2. **集合通信和点对点都不会因为对端挂了而报错。** 只能看失败提示数组和 `local_success`。
3. **只是慢的对端不会被判失败。** 活着但卡住的对端会让集合通信无限等待。
4. **Agent 不处理心跳失败。** Coordinator 挂掉后 Agent 没有任何反应。
5. **提案超时不回滚。** 没回执的 rank 被判 Offline，变更照样生效。
6. **创始成员在注册之前就是 Active。** 任何一个没来，组到不了 Ready，其他人等满 300 s。
7. **座位永不回收。** `rank_order` 只增不减，离开的 rank 留着座位，只有同一个 global rank 能坐回来。
8. **`unregisterGroup` 不通知其他成员**（`coordinator.cpp:469-472`）；Agent 正常退出也不改任何组的成员状态（`:332-334`）。
9. **`joinGroup` 失败后这个 Communicator 就废了**，模式停在 Quiescing，只能销毁重建。
10. **`TransferGroupMeta` 没有锁。** 它靠写入顺序、加入前排空、每步重读来保证正确（5.4），重新实现时要么原样保留，要么自己加同步。
11. **加入和离开对计数的处理不对称。** 加入时所有 rank 一起把轮次计数归零，离开时不归零（5.3）。漏掉任何一份“有人加入”的视图，这个 rank 的计数就和别人对不上。
12. **不要在 Agent 回调里调用会阻塞的 Agent 接口**，它们用 `postAndWait`，会死锁。

**这一章哪些核实过，哪些没有**

- 行号：控制面三个组件和 Communicator 的函数起止行是用 grep 从源码取的；`applyGroupState` 的分段、`TransferGroupMeta` 的字段分段、`checkOpState` 是逐行读过的。Worker 和 P2P 的范围来自并行阅读，我抽查了 12 处，其余没有逐条复核。
- “怎么做”：对着源码或源码注释写的。
- “为什么”：有三种来源。源码注释里写明的（握手方向、收发池分开、计数归零的不对称、epoch 最后发布）；设计文档 `docs/source/design/mooncake-backend-pg.md` 里写明的（对账窗口、失败提示只是证据）；其余是我从代码行为推的，其中“缓冲区分两半是为了读写错开”和“握手顺便预建连接”在图里已标明是推断。
- “不这样会怎样”：全部是我的推演，没有改代码验证过。
- 两张流程图：加入流程的 epoch 和实验输出一致。故障流程的步骤顺序来自源码，“30 秒主要花在对账窗口”是从耗时推断的，没有逐段计时。
- 实验用的是 Mooncake-hip 分支，它和上游有差异（例如 `coordinator.cpp` 多 14 行），所以图里的行号在 hip 分支上会有偏移。
