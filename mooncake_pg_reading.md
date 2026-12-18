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

按组件读。每个组件一张图：左半边是“代码在哪”（行号范围，条形长度是行数），右半边是它怎么工作。
行号对应上游 `main`（`3c1cfbf6`），路径相对 `mooncake-pg/`。

### 5.1 组件总览

![include/ 里的类：谁拥有谁](figures/pgreading/pgr_ownership.svg)

| 组件 | 数量 | 线程 | 实现 | 行数 |
|---|---|---|---|---|
| CoordinatorHost + 状态机 | 每个 world 1 个 | 1 个执行线程，2 个 RPC 线程 | `src/control_plane/coordinator_host.cpp`、`coordinator.cpp` | 372 + 2175 |
| AgentHost + 状态机 | 每个 Context 1 个 | 2 个执行线程，2 个 RPC 线程 | `src/control_plane/agent_host.cpp`、`agent.cpp` | 844 + 499 |
| LinkManager | 每个 Context 1 个 | 1 个轮询线程 | `src/control_plane/link_manager.cpp` | 555 |
| MooncakeWorkerManager / MooncakeWorker | 每设备 1 个 Worker | 每个 Worker 1 个线程 | `src/mooncake_worker_host.cpp`、`mooncake_worker_thread.cpp`、`mooncake_worker.cu` | 353 + 934 + 246 |
| TransferGroupMeta | 每组 1 个 | 无（纯数据） | `include/mooncake_worker.cuh:181-261` | 81 |
| P2PDeviceWorkerManager / P2PDeviceWorker | 每设备 1 个 Worker | 每个 Worker 2 个线程 | `src/p2p_proxy.cpp:1325-1650` | 约 330 |
| P2PProxy | 每组 1 个 | 无（借 Worker 的线程） | `src/p2p_proxy.cpp` 其余部分 | 约 1300 |

### 5.2 CoordinatorHost

![CoordinatorHost](figures/pgreading/pgc_coordinator_host.svg)

- 宿主只有 372 行，全是“收请求 → 丢进执行线程 → 执行状态机返回的 effect”。业务逻辑都在 2175 行的状态机里。
- 状态机只在执行线程上被调用，所以内部没有锁。
- 提案和 `syncAfterFailure` 不是立刻回复的：宿主先把请求存起来，等状态机发出 `ReplyProposal` / `ReplySync` 才回。
- 没有独立的定时器，所有超时都在 `tick()` 里轮询，精度约 50 ms。

### 5.3 AgentHost

![AgentHost](figures/pgreading/pgc_agent_host.svg)

- 四路输入都排进同一个执行线程，状态机算出 effect，宿主再分四路执行。
- 新视图到达后，先让 Communicator 应用，再唤醒等待者，最后才给 Coordinator 发回执。
- 心跳请求失败被直接忽略（`agent_host.cpp:711`）。
- 部分阻塞调用把同步 RPC 放在执行线程上跑（`registerGroup`、`publishLocalEndpoint`、`unregisterGroup`），期间这个 Agent 处理不了别的消息，最长 30 s。

### 5.4 LinkManager

![LinkManager](figures/pgreading/pgc_link_manager.svg)

- 它不自己发现对端，地址都是 Agent 给的。
- 只报“通了”。“断了”由数据面（MooncakeWorker、P2PProxy）发现并上报。
- `disconnect` 之后轮询线程还会重连；要彻底停止得调 `stopReconnect`。

### 5.5 MooncakeWorkerManager 和 MooncakeWorker

![MooncakeWorker](figures/pgreading/pgc_worker.svg)

- Worker 不属于任何组。任务槽里带着 `TransferGroupMeta` 的指针，线程按这个指针找到组。
- 一次 all_reduce 的三次传输：读对端的已读计数（可能跳过）→ 写数据 → 写同步标志。自己也是写入目标之一。
- 归约发生在收尾的回调里，在 Worker 线程上，直接算进用户缓冲区。
- 对端失败不会让集合通信报错，只体现在失败提示数组里。

### 5.6 TransferGroupMeta

![TransferGroupMeta](figures/pgreading/pgc_group_meta.svg)

- 它没有方法，只是一块共享状态：Communicator 和 P2PProxy 用 `shared_ptr` 持有，Worker 的任务槽里存的是裸指针。
- 控制面只通过 `applyGroupState` 等四个函数写它，这四个函数都在 Agent 的执行线程上跑。

### 5.7 P2PDeviceWorkerManager 和 P2PDeviceWorker

![P2PDeviceWorker](figures/pgreading/pgc_p2p_worker.svg)

- 和 MooncakeWorkerManager 的区别：这张表存弱引用，Worker 会随最后一个 Communicator 销毁。
- 内存池按设备共享，所以组再多，点对点占用的内存也不变（默认每设备 256 MiB）。
- 反过来，一个慢的对端占住接收池的块，会拖住同一设备上其他组的 recv。

### 5.8 P2PProxy

![P2PProxy](figures/pgreading/pgc_p2p_proxy.svg)

- 三次传输全是单向 WRITE，收发双方都靠轮询自己的控制区来发现对方的动作。
- 发方写完 ack 就算完成，不等收方把数据拷给用户。
- 失败和集合通信一样不抛错：操作照常“完成”，失败只写进失败提示数组。

### 5.9 这些组件在哪里被创建

第一次建组时触发，入口在 `torch/src/pg_py.cpp`，整个进程只跑一次：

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

三个函数的实现在 `src/mooncake_communicator.cpp:211`、`:289`、`:316`。CoordinatorHost 在 ② 里创建，AgentHost 在 ③ 里创建，LinkManager 在 ① 里初始化。

每组的三样在建 Communicator 时创建（`src/mooncake_communicator.cpp:640-684`）：向两个 Manager 要 Worker，新建 P2PProxy 并登记到 P2PDeviceWorker，新建 TransferGroupMeta 并交给 P2PProxy。

- **顺序不能换。** Agent 注册时要带上 LinkManager 的本地地址，所以 ① 必须在 ③ 之前。
- **这里的 `rank` 被当作全局 rank。** 只有第一次调用的值生效，所以第一个建的组里的 rank 决定了谁是 rank 0。
- **Coordinator 的地址靠 PyTorch 的 TCPStore 传递。** TCPStore 是 PyTorch 自带的键值服务，服务端在 rank 0，各进程按 `MASTER_ADDR` / `MASTER_PORT` 连上去，用来在进程互相还不认识时交换启动信息。NCCL 后端用它传 `ncclUniqueId`，Mooncake 用它传 Coordinator 地址，模式相同。这段关于 PyTorch 内部的描述没有对着源码核实。

### 5.10 demo 的每一步走了哪些代码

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

### 5.11 复刻时要留意的行为

1. **建组成功不等于进了组。** 注册被拒时 Communicator 静默退化成只有自己的本地模式（`mooncake_communicator.cpp:791-805`）。
2. **集合通信和点对点都不会因为对端挂了而报错。** 只能看失败提示数组。
3. **只是慢的对端不会被判失败。** 活着但卡住的对端会让集合通信无限等待。
4. **Agent 不处理心跳失败。** Coordinator 挂掉后 Agent 没有任何反应。
5. **提案超时不回滚。** 没回执的 rank 被判 Offline，变更照样生效。
6. **创始成员在注册之前就是 Active。** 任何一个没来，组到不了 Ready，其他人等满 300 s。
7. **座位永不回收。** `rank_order` 只增不减，离开的 rank 留着座位，只有同一个 global rank 能坐回来。
8. **`unregisterGroup` 不通知其他成员**（`coordinator.cpp:469-472`）；Agent 正常退出也不改任何组的成员状态（`:332-334`）。
9. **`joinGroup` 失败后这个 Communicator 就废了**，模式停在 Quiescing，只能销毁重建。
10. **`TransferGroupMeta` 没有锁。** 重新实现时要么保留它的写入顺序，要么自己加同步。
11. **不要在 Agent 回调里调用会阻塞的 Agent 接口**，它们用 `postAndWait`，会死锁。

### 5.12 核实情况

- 图里的行号范围：控制面三个组件的函数起止行是我用 grep 从源码里取的；Worker 和 P2P 两组来自并行阅读的结果，我抽查了其中 12 处（分片公式、写入偏移、失败判定、两个 Manager 的表、内存池大小、失败上报路径等），都对得上。其余范围没有逐条复核。
- 图里的机制描述：5.2–5.4 的关键路径上一轮已逐段复核；5.5–5.8 中“发方写完 ack 就算完成”和“没人接的 send / recv 会把对端报成链路失败”读过对应代码确认。
- 5.10 的 epoch 序列和 demo 实跑输出完全吻合。demo 用的是 Mooncake-hip 分支，它的源码和上游有差异（例如 `coordinator.cpp` 多 14 行），差异内容没有比对，所以图里的行号在 hip 分支上会有偏移。
- 没读的：Transfer Engine 内部、`device_comm/`（另一套集合通信实现，HIP 分支没有打开）、GPU 路径上的 kernel 细节。
- 5.11 的第 4、6 条是从代码推出来的行为，没有做实验验证。
