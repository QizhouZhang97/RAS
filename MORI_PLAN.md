# MORI PG + Elastic EP 方案

目标：MORI 自己做成员可变的进程组（PG），并让 EP 能在运行中加入和离开 rank。**集合通信由 mori-pg 实现，MORI-IO 只做点对点传输，EP 的 token 走 CCO。** PG 上的 `all_reduce` 不追求性能，不依赖 RCCL。

代码基线：MORI `d4b97b80f`（`dev/ep_telemety`）。下文是设计和验收条件，没有运行验证。参照 [Mooncake PG 阅读笔记](mooncake_pg_reading.md) 和 [EP 调研](ep_fault_tolerance_elastic_ep_survey.md)。

## 0. 要实现的 API

下面是给框架用的 Python 接口草案，只列关键参数。`dist` 是 `torch.distributed`，`pg` 是使用 `mori` 后端的进程组，`ep` 是该组的 MORI v2 `EpDispatchCombineOp`。沿用 PyTorch 和 EP v2 的构造、收发入口，新增 `mori` 后端、`mori.pg` 成员接口和 EP 的弹性、容错能力。

### PG：谁在组里，谁参加通信

| API | 用法 |
|---|---|
| `dist.init_process_group(backend="mori", …)`、`dist.new_group(…)` | 通过 `pg_options` 指定容量 `max_group_size`（下文的 `maxRanks`）。后来加入的进程设 `is_extension=True`，先登记，不在岗 |
| `dist.all_reduce`、`dist.broadcast`、`dist.barrier` | **集合通信**。mori-pg 按同一份视图组织在岗成员。先实现 `all_reduce`；广播要求源 rank 在岗 |
| `dist.send`、`dist.recv`、`dist.isend`、`dist.irecv`、`dist.batch_isend_irecv` | **点对点**。mori-pg 匹配收发，MORI-IO 在指定两端传数据，例如搬运 expert 权重。对端不在岗时显式报错 |
| `mori.pg.get_active_ranks(pg)`、`mori.pg.get_current_epoch(pg)` | 查已提交的在岗名单和视图版本。`active_ranks[r] = 1` 表示在岗 |
| `mori.pg.get_peer_state(pg, ranks)` | 查询候选人是否已就绪。就绪不等于在岗 |
| `mori.pg.join_group(pg)` | 加入方声明就绪，等待现有成员接纳 |
| `mori.pg.activate_ranks(pg, ranks)`、`mori.pg.deactivate_ranks(pg, ranks)` | 现有成员提议扩容或缩容。加入和变更调用都要等第 4 节的 Resume 才能返回成功 |

### Elastic EP：成员变化时复用同一个 EP 对象

| API | 用法 |
|---|---|
| `EpDispatchCombineOp(cfg, comm)` | `comm` 是对应的 CCO 通信器。`cfg.world_size` 按容量设置，建一次对象，预留窗口和计数器 |
| `ep.connect_ranks(ranks, activate=False)` | Prepare 时双向建连并试通，新座位仍被屏蔽 |
| `ep.update_mask_buffer(rank, masked)` | `True` 屏蔽，`False` 解除屏蔽。计划变更时按已提交视图更新，不能靠本地翻位接纳新成员 |
| `ep.disconnect_ranks(ranks)` | 退出方已屏蔽、旧操作已排空后，断开对应连接和映射 |
| `ep.dispatch(…, return_routing=True)`、`ep.combine(…, routing=handle)` | dispatch 返回路由句柄，配对的 combine 使用同一视图。切换后拒绝旧句柄 |

框架适配层的 `update_memory_buffers(num_ranks=…, …)` 对应按容量建一次 `ep`，`set_tcp_store_group(store)` 只换元数据交换用的 Store。vLLM manager 用 `stage_ep_size()` 预连接、`mask_remote_ranks()` 隔离预热、`commit_ep_size()` 提交扩缩容。

### FT（Fault Tolerance）：发现故障、确认裁决、恢复通信

| API | 用法 |
|---|---|
| `EpDispatchCombineConfig(…, peer_wait_timeout_ms=…)` | 启用 FT 时设正值，限制设备等待时间。超时作废本步，不在本地摘人 |
| `ep.query_mask_buffer(out)`、`ep.any_peer_masked()` | 读本地屏蔽位（`1` 表示屏蔽）或检查是否有屏蔽。判断新故障时要排除本来就屏蔽的座位 |
| `work.wait()`、`mori.pg.get_local_success(work)`、`mori.pg.get_failed_ranks_hint(work)` | `async_op=True` 返回的 `Work` 在操作中止时由 `wait()` 报错。另可查本地成败和可疑 rank；后者不是摘除名单 |
| `mori.pg.sync_after_failure(pg)` | 经控制通道等待 Coordinator 裁决，返回恢复状态和视图版本。不能恢复时明确报错 |
| `ep.recover()` | 幸存者排空并隔离旧写后，各自复位本地握手和计数，保留 mask，不等旧组的 barrier |
| `ep.clean_mask_buffer()` | 清理本地故障标记，不得解除已停用座位的屏蔽 |
| `mori.pg.recover_ranks(pg, ranks)` | 兼容 SGLang 的接回入口，等同于 `activate_ranks`。它接纳替换进程，和本地 `ep.recover()` 是两件事 |

vLLM manager 对应的四个钩子是 `query_fault()`、`query_active_mask()`、`clean_buffers()`、`update_mask()`。EP 接口名参考 [MORI 的节点内容错方案](https://github.com/ROCm/mori/pull/1134)，这里还要求覆盖跨节点发送、接收、`flush` 和 barrier，见第 6 节。

## 1. 分层

**第一版允许在两次 forward 之间暂停。** 按 `maxRanks` 预留座位，保留在岗 rank 的 EP 对象。单节点按座位增减；跨节点的 v2 / v2_ll 先按整节点增减，原因见第 3 节。Coordinator 固定在 rank 0；如果它失联，其他 rank 超时后报错，由框架重建组。

图由 `python3 mori_plan_figs.py` 生成，在 `figures/moriplan/`。绿色是复用已有能力（RAS、MORI-IO），橙色是要改造（CCO、EP），紫色是新写（mori-pg），红色标故障。

![分层](figures/moriplan/mp_layers.svg)

只有 Coordinator 能改成员。Agent 用独立于集合通信的控制通道收发提案、回执和裁决，不能靠一个还在等故障 rank 的 `all_reduce` 来摘除它。框架决定在哪一步停发、怎么搬 expert、失败的请求是否重算。

**只做集合通信也能独立启动 RAS。** 基线中是 IOEngine 调 `RasRuntime::EnsureStarted()`。本方案由 Agent 直接启动或复用进程内的 RAS，通过 PG 控制通道交换 `RasEndpoint`，用独立于 IO 的关系键登记和移除 peer。这样即使不创建 IOEngine，也能跟踪心跳。

第一版要求编译时 `BUILD_RAS=ON`、启动前 `MORI_RAS_ENABLE=1`，两者默认都关。检查 `RasRuntime::Status().state` 为 `kRunning`，并校验对端端点和 UUID。`CONNECTED` 只表示带外 TCP 握手成功，不能代替数据通路测试。

## 2. PG 的集合通信和点对点

![集合通信由 mori-pg 归约和回传，点对点由 MORI-IO 在两端传输](figures/moriplan/mp_collective.svg)

### 集合通信：mori-pg 按视图执行

第一版建议用 **mori-pg 自己的主机 TCP 数据连接**，与成员控制通道、RAS 心跳分开。集合通信不调用 MORI-IO，也不转调 `dist.send/recv`。同一个组的集合通信按序执行，先用集中式 `all_reduce(SUM)` 验证正确性：

1. **收集。** 固定本轮在岗名单，取组内编号最小的在岗 rank 为根。各 rank 把输入交给根的 PG 工作线程。消息带组、`epoch`、`seq` 和发送方世代；根按来源去重，核对操作、数据类型和形状。
2. **归约和回传。** 根收齐每个在岗 rank 的一份输入后在 CPU 上求和，把结果发回各参与者。各 rank 暂存结果并回执。根负责算数据，Coordinator 只收回执、裁决本轮成败，两者不必在同一进程。
3. **交付。** Coordinator 收齐回执后发 `RELEASE`，各 rank 才把结果写回用户张量。GPU 张量先等输入流就绪再拷到主机，结果拷回设备后 `Work` 才完成。超时或断链时查询本轮裁决：已放行就重发 `RELEASE`，否则 `ABORT` 并报错，不交付部分和。裁决不明时停发。

`broadcast` 由指定源分发数据，不做归约；`barrier` 只收集到达通知。两者沿用相同的视图、轮次和放行规则。只跑集合通信不要求 RDMA 网卡。

### 点对点：mori-pg 匹配，MORI-IO 传输

以 rank 1 给 rank 2 传一块 expert 权重为例。mori-pg 按组、视图、两端座位和世代、`tag` 及同一对端的收发顺序匹配请求。接收方登记目标缓冲区，发送方拿到 `MemoryDesc` 后通过 MORI-IO 写入，完成后通知接收方。只等这两个 rank，不占集合通信的 `seq`。`batch_isend_irecv` 仍是一批独立的点对点请求。

只有启用点对点的组才需要 IOEngine 和可用的 IO 后端。`src/io/engine.cpp` 的 `SelectBackend()` 对 CPU 缓冲区会跳过 XGMI 和 FABRIC；实机首版点对点容错先验证可按 peer 围栏的 RDMA 路径。MORI-IO 的 TCP 后端仅用于模拟，和上面的 PG 数据连接无关。

## 3. CCO 要补什么

![CCO：按座位管理资源，给设备等待加上界](figures/moriplan/mp_cco.svg)

按容量固定 LSA（本地可直接读写的 GPU 集合）布局、窗口和设备表地址。空座位不参加初始化和 barrier；发送、接收、计数、等待都要跳过它。加入时先在独立资源上建连和试写，不能原地改正在被 kernel 使用的表。每个窗口的布局、句柄、rkey 以及每个 DevComm 的 QP 都要能按座位和世代更新。

### 跨节点为什么不能只改 mask

![两台机器各 8 卡：rank 11 经 rank 3 转发给 rank 0](figures/moriplan/mp_rail.svg)

`hip_backend.py` 的 `_make_dev_comm` 给 v2 / v2_ll 选的是 `GDA_CONNECTION_RAIL`。`ep_internode_kernel.hpp` 里的 `DispatchInterNodeSend` 和 `DispatchInterNodeLLSend` 先发给对面节点上本地编号相同的中继，再由它转发。combine 和跨节点 barrier 也依赖这条路径。

走 RAIL 时，第一版只接纳座位齐全的节点。若一个 rank 故障，不能只屏蔽它就继续跑。要么先安全替换它，要么在整节点能安全退出、剩余节点放得下全部 expert 时按节点缩容；两者都做不到就报错重建。图中 rank 3 和 Coordinator 同节点，不能自动退掉该节点。

将来支持任意空位，需要重选中继并改收发、计数和 barrier，或另行验证 AsyncLL 的跨 rail 直连。

## 4. 视图切换与数据面一致性

**一次 dispatch 和对应的 combine 必须用同一份视图。** 各进程收到通知的时间不同，不能收到新掩码就让下一个 kernel 用它。下面以单机从 3 个 rank 扩到 4 个为例。

![视图切换：第 100 步用旧视图，第 101 步用新视图](figures/moriplan/mp_switch.svg)

| 编号 | 什么时候变 | 防止什么 |
|---|---|---|
| 组视图 `epoch` | 提交新成员表或故障恢复时递增；仅登记候选人不变 | 同一轮混用两张成员表 |
| 座位世代 `generation` | 重新分配座位时发新号，绑定 PG 会话；启用点对点时也写进 `EngineKey` | 把旧进程的回执、故障证据算给新人 |
| 集合通信 `seq` | 每个已提交视图从 1 开始，按集合通信顺序递增 | 把上一轮的输入或回执算进本轮 |
| EP barrier 轮次 | 每个 EP 对象按自己的协议推进，切换时两端一起复位 | 老成员等第 101 轮，新人却只发第 1 轮 |

同组一次只处理一个变更。每次尝试都分配唯一的 `change_id`，消息带组、原 `epoch`、变更号和座位世代。重复回执只算一次，迟到的旧消息丢弃。已经应用过的 Commit 再次到达时，只补发回执，不能再清一次计数。

1. **Prepare，准备。** 确定候选名单、连接和 expert 布局版本。框架与原成员约好尚未越过的最后一步和最后一轮集合通信，另列出需在旧视图内完成的点对点权重传输。加入方仍被屏蔽。各方确认后回 `READY`。
2. **Quiesce，排空。** 到约定边界后禁止新任务和 graph 重放，允许已发出的 dispatch 完成配对的 combine。原成员（含计划退出方）等集合通信、点对点请求、各 GPU 流和在途写都结束，回报 `DRAINED`。故障时改走第 6 节，不等失联者回执。
3. **Commit，提交。** Coordinator 核对边界和回执后提交新 `epoch`。此时仍停发。新名单内各 rank 安装端点、掩码和布局，清旧信号，复位 PG 序号和 EP 计数，使旧路由句柄失效。设备更新完成、框架确认权重和路由就绪后，才回 `APPLIED`。若需补载权重，不能依赖还没放行的 PG。
4. **Resume，放行。** 收齐新名单的 `APPLIED` 后统一放行。收到 `RESUME` 的 rank 才能按新视图发起下一步。退出方不再接收任务。

**为什么要复位？** HIP v2 节点内的 `EpCrossDeviceBarrier` 等的是对方写来的值**等于**本地轮次。新进程从头数、老成员接着数，第一次 combine 就可能卡住。不能直接调现有 `EpDispatchCombineOp.reset()`，它最后的 `comm.barrier()` 仍会等旧组。要拆出本地复位，用 Agent 回执同步。节点内的 `cross_device_flag` 从 1 开始，跨节点从 0 开始；对端写入的信号和本地计数要一起处理，不能直接填组 `epoch`。

**变更失败怎么办？** 提交前可以撤销准备，确认原成员和旧资源都完好后才恢复旧视图。提交后不允许单边回滚；回执超时先重发并查询同一变更的裁决，仍无法收齐就保持停发，转故障恢复或报错重建。

## 5. 加入和计划缩容

![加入：新老成员双向试通，声明就绪后等统一切换](figures/moriplan/mp_join.svg)

图中是 Prepare 的通信部分。Agent 通过控制通道交换座位世代、PG 数据地址和 RAS 端点。各条路径分别验证，不能用一条路径的成功代替另一条：

- **集合通信**：在候选连接上核对身份、收发测试消息，不让新人参加当前视图的集合通信。
- **点对点（启用时）**：双方交换 `EngineDesc`，各自调用 `RegisterRemoteEngine`，用测试缓冲区的 `MemoryDesc` 双向试写。
- **EP**：LSA 试做对端读写，GDA 试做 `put` 和 `signal`。一次加入多个 rank 时，加入方之间需要的路径也要试通。

加入方 `join_group()` 声明就绪，现有成员提议 `activate_ranks`，成功返回要等到 Resume。替换旧进程还要先满足第 6 节的隔离条件。

计划缩容由 `deactivate_ranks` 提议。先检查剩余容量和 expert 迁移方案，退出方也要完成最后一步并排空。提交后关闭退出方的 PG 数据连接、移除 RAS 关系；若启用了点对点，另行注销 IO 对端。CCO 双方 `detach_peer`，确认不再互写后才允许释放旧窗口。退出方不参加新视图的 barrier。

## 6. 故障摘除

![故障摘除：先停发、作废失败步并隔离旧写，再决定能否继续](figures/moriplan/mp_fault.svg)

**先让出错的一步停下来。** EP 本地故障 mask 只用于退出等待，不改组成员。除了接收和 barrier，CCO 的发送队列等空位、`flush` 等完成也要有超时。`cco_scale_out.hpp` 里 GDA 的 `waitSqSpaceUntil()`、`quietUntil()` 目前可能无限等，部分 CQE 错误还会触发断言。需要把错误传给整次操作，让各线程块协同退出。框架交付前确认各参与者本步成功；失败步整体作废，由框架重算或报错。

**再判断谁能留下。** 集合通信独立报告缺席、超时和断链。点对点的被动接收方没有发送请求可超时，不能把 `PopPeerFailure()` 没有事件当作健康。RAS 的 20 秒是默认链路超时；这版 `RuntimeSnapshot` 还不能确认进程异常退出。Coordinator 在对账窗口内汇总证据，按实际通信路径和第 3 节的拓扑限制提出候选名单。

**最后确认旧写不能碰到新一轮。** 幸存方停止提交，排空或中止本地操作，逐条检查旧进程仍能写到的路径：

- **集合通信**：关闭旧世代的 PG 数据连接，丢弃旧轮次的残留消息。待本地收发和异步拷贝结束后释放暂存区。
- **点对点（启用时）**：在接收方对旧 `EngineKey` 调 `FenceRemoteEngine()`，检查 `FenceResult::Ok()`。仅 `DeregisterRemoteEngine()` 不会切断已有连接。
- **CCO 的 RDMA**：QP 由 CCO 另建，IO 围栏管不到。要单独切断旧连接，确认在途写不再落到要复用的窗口。
- **XGMI / LSA**：本地解除映射不能撤销对方持有的映射。须确认旧进程退出且设备写已排空，或改用旧进程碰不到的新物理页，连同信号和共享计数器一起隔离。只给 token 加世代号挡不住旧的 `atomicAdd`。

收到全部幸存者的排空和隔离回执，且新路径可用，才按第 4 节提交和放行。证明不了就停止复用、报错重建，不能只靠改 mask 继续。

**点对点的旧 key 也要回收。** `src/io/rdma/backend_impl.cpp` 把围栏切下的端点和会话保存在 `heldUntilUnfence_`，调用 `UnfenceRemoteEngine()` 后才延迟释放，以防 QP 编号过早复用。PG 不再接纳旧世代；只有确认旧进程不能重连且旧写已排空，才允许解除围栏并回收。未确认的资源保持隔离，达到上限则停止接纳并重建。

## 7. 实施顺序和验收

![顺序：PG 和 CCO 并行验证，再联调扩缩容、故障和框架](figures/moriplan/mp_roadmap.svg)

- **1a · PG**：不创建 IOEngine，复用[两个 world 的场景](mooncake_pg_two_worlds/README.md)，验证 `all_reduce`、`broadcast`、`barrier`。注入迟到消息、丢回执和断链，不能串轮或交付部分和。再启用 MORI-IO，让两个 rank 单独传权重，验证其他 rank 不必参与且下一轮集合通信序号一致。
- **1b · CCO**：反复挂接、断开、同座位换进程，逐次校验 `put`、`signal` 和旧写隔离。回收期后检查 QP 数、映射数和显存占用不随轮数增长。
- **2 · 计划变更**：先跑 100 步再做单机 2 → 4 → 2，跨机按整节点做。延迟一个 `APPLIED`，检查没有提前发起新步。保留方不重建 EP 对象，每步核对 token 去向和 combine 结果。
- **3 · 故障**：分别注入进程退出、暂停后恢复、CQ 错误、中继缺失以及 dispatch 和 combine 之间的故障。要求等待有上界，失败步不交付；恢复后的首步对照参考结果，不能隔离时明确失败。
- **4 · 框架**：SGLang 验证 WORLD 集合通信、dispatcher 和 expert 重排；vLLM 验证 manager 的准备、提交与故障处理。检查失败请求重算或中止，不交付残缺结果。

## 8. 待核实

| 问题 | 影响哪一步 |
|---|---|
| 集合通信的主机暂存上限、GPU 流同步开销，以及根 rank 在各消息大小下的吞吐 | 1a |
| 点对点传主机缓冲区时，同机 RDMA 回环是否可用，接收方如何确认写入已完成 | 1a |
| RAS [RFC #811](https://github.com/ROCm/mori/issues/811) 的 P3 和 mori-pg 如何划分状态机、提供退出证据 | 1a、3 |
| dma-buf FD 路径怎么按 peer 传 fd；HIP 上对称内存能否按 peer 重新映射 | 1b |
| 各网卡和 SDMA 路径如何证明在途写已排空；旧映射无法撤销时能否隔离物理页 | 1b、3 |
| 设备等待、对账和回执的超时预算；隔离资源的上限，是否需要 IO 单独提供安全回收接口 | 3 |
