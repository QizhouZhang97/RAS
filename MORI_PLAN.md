# MORI PG + Elastic EP 方案

目标：用 MORI 自己的进程组（PG）接替 SGLang Elastic EP 的 Mooncake PG，让保留的 rank 不重建 EP 对象就能扩容、缩容、隔离故障并接回替换进程。**集合通信由 mori-pg 实现，MORI-IO 只做点对点传输，EP 的 token 走 CCO。** PG 先保证正确性，不依赖 RCCL。

代码基线：MORI `d4b97b80f`（`dev/ep_telemety`）、SGLang `4e7e837706`、vLLM `7918d71537`。下文区分基线调用和拟新增接口，**没有运行验证**。参照 [Mooncake PG 阅读笔记](mooncake_pg_reading.md) 和 [EP 调研](ep_fault_tolerance_elastic_ep_survey.md)。

## 0. 交付范围与分层

完整验收要跑通以下四件事。第 7 节按依赖关系拆任务，计划变更和故障恢复都在交付范围内。

1. **冷启动和扩缩容。** 容量为 4，只启动 0、1 就能服务；运行中再启动 2、3，跑完 `2 → 4 → 2`，退出进程释放资源。允许在两次 forward 之间暂停。
2. **故障降级。** 一方超时，其余 rank 即使已经算完也不能交付失败步。能证明旧写已隔离、拓扑和 expert 副本满足要求时继续服务，否则限时失败。
3. **原位接回。** 新进程使用原座位、新世代，补齐连接、权重、路由和计数。旧进程恢复运行也不能污染新结果。
4. **框架接入。** SGLang 替换 WORLD 和相关 CPU/GPU 子组，接通调度、EPLB 和 dispatcher。vLLM 保留自己的换组和故障编排，复用同一套 MORI EP v2 能力，不要求它换用 mori-pg。

**边界：** 单节点按座位增减；跨节点 v2 / v2_ll 走 RAIL，先按整节点增减（第 3 节）。容量固定，超出容量要重建。每个 world 的 Coordinator 固定在全局 rank 0；不支持它计划退出或失联后自动选主。失联后停止交付，由框架用新的 `world_id` 重建。

![SGLang 的三条数据路径：集合通信走 PG 专用 TCP，expert 权重走 MORI-IO，token 走 CCO。右侧控制面由 Coordinator 裁决成员变更，Agent 下发视图、上报故障。](figures/moriplan/mp_layers.svg)

只有 Coordinator 能改成员。进程内的 Agent 通过独立控制通道收发提案、回执和裁决，不在处理心跳的线程上等待 GPU、框架回调或某次集合通信。框架决定在哪一步停发、怎么搬 expert、失败请求是否重算。vLLM 不用 mori-pg 时，这些跨进程裁决由框架编排器承担，不能有两份成员名单同时生效。

**只做集合通信也能独立启动 RAS。** 基线中由 IOEngine 调 `RasRuntime::EnsureStarted()`。本方案由 Agent 直接启动或复用进程内的 RAS，经控制通道交换 `RasEndpoint`，用独立于 IO 的关系键登记和移除 peer。复用 `EngineRegistered` / `PeerAdded` / `PeerRemoved` / `EngineUnregistered` 事件，关系键区分 world、组和世代，同一进程的多条关系可以共享一个 RuntimeUuid。

mori-pg 要求编译时 `BUILD_RAS=ON`、启动前 `MORI_RAS_ENABLE=1`，两者默认都关。检查 `RasRuntime::Status().state` 为 `kRunning`，并校验端点和 UUID。`CONNECTED` 只表示带外 TCP 握手成功，不能代替数据通路测试。

图由 `python3 mori_plan_figs.py` 生成，在 `figures/moriplan/`。绿色是复用已有能力（RAS、MORI-IO），橙色是要改造（CCO、EP），紫色是新写（mori-pg），红色标故障。

## 1. 框架需要的接口

`dist` 是 `torch.distributed`，`pg` 是 MORI 进程组，`ep` 是 MORI v2 `EpDispatchCombineOp`。以下是 **SGLang 调用面**，不是每行都要另写一套传输。常规路径和按配置触发的路径都要覆盖；后者单独开配置验收。

### 1.1 PyTorch 接口和后端分工

| Python 入口 | SGLang 的调用点 / 触发条件 | MORI 要交付什么 |
|---|---|---|
| `dist.init_process_group`、`dist.new_group`、`dist.destroy_process_group` | `distributed/bootstrap.py`、`distributed/parallel_state.py`：默认 WORLD、框架的 world 组、TP / EP 等子组 | 注册 `mori`（GPU）和 `mori-cpu`（CPU）；支持 `pg_options`、`timeout`、`group_desc`、`use_local_synchronization` 和有界销毁 |
| `dist.is_available`、`dist.is_initialized`、`dist.get_backend`、`dist.get_rank`、`dist.get_world_size`、`dist.get_process_group_ranks`、`dist.get_global_rank` | 建组、调度、EPLB、子组根和 peer 换算 | 沿用 PyTorch 查询与映射；不能把在岗人数当成 rank 编号上限，见第 2 节 |
| `dist.all_reduce` | `utils/device.py` 启动时 CPU `MIN` 求最小可用显存；`scheduler_components/dp_attn.py`、`layers/dp_attention.py`、`eplb/expert_distribution.py` 用 `SUM`；部分错误同步用 `MAX` | `allreduce` 覆盖 `SUM/MIN/MAX`，包括标量和整数；启用需要位运算的路径时补整数 `BAND` |
| `dist.all_gather`、`dist.all_gather_single`（旧版 `dist.all_gather_into_tensor`） | `GroupCoordinator`、MLP 同步、DP Attention 的 `MAX_LEN`、扩容后 graph 配置校验 | `allgather` 列表和 `_allgather_base` 单缓冲区两个入口，复用同一个收集过程 |
| `dist.gather`、`dist.broadcast`、`dist.barrier` | `exchange_sync_rows` 对 CPU 组大于 2 且输出宽度匹配时走 gather + broadcast；加载模型后同步、分发元数据 | `gather`、`broadcast`、`barrier`；支持非零根、子组、异步广播 |
| `dist.reduce` | `expert_distribution.py` 启用负载均衡指标时按 `SUM` 归约到 0 | `reduce`，只有目标 rank 使用输出 |
| `dist.reduce_scatter`、`dist.reduce_scatter_single`（旧版 `dist.reduce_scatter_tensor`） | `parallel_state.py` 的列表和单缓冲区路径；例如 attention TP 大于 1 时的分片 | `reduce_scatter`、`_reduce_scatter_base`，按目标切分归约结果 |
| `dist.all_to_all_single`、`dist.all_to_all` | 特定模型或 TP 通信走通用 PG 时使用，不是 MORI EP 的 token 路径 | `alltoall_base`、`alltoall`，校验每一对收发长度，覆盖不等长和零长分片 |
| `dist.broadcast_object_list`、`dist.all_gather_object`、`dist.gather_object` | CCO 唯一 ID、故障接回标记、部分缓存和权重同步 | 稠密组复用 PyTorch 对象序列化和上述张量操作；有空位时走第 2 节的适配层 |
| `dist.send`、`dist.recv`、`dist.isend`、`dist.irecv`、`dist.P2POp`、`dist.batch_isend_irecv`、`Work.wait()` | `eplb/expert_location_updater.py` 将同一批 expert 的收发排好序后整批提交，再逐个 `wait()` | `send`、`recv`、`Work` 及目标 PyTorch 版本要求的批提交接口；只有指定两端参加 |

`distributed/utils.py` 按 PyTorch 版本选用 `*_single` 或旧名字。上表 C++ 名称按 c10d 的常见入口列出，按目标 PyTorch 头文件适配。用真实 `dist.*` 调用验证注册、分派、`async_op` 和批量收发，不只测 C++ 通信器。未覆盖的操作、设备或 dtype 在提交前明确报错，不能静默改用 RCCL 或只算本地。

### 1.2 mori.pg：谁在组里，谁能参加通信

| 拟新增 API | 契约 |
|---|---|
| `MoriBackendOptions(active_ranks, is_extension, max_group_size, …)` | 同时提供 `world_id`、稳定的 `group_key` 和初始成员 `initial_ranks`。`active_ranks` 是 PG 写入的连续 `int32` 镜像，1 表示在岗，不接受框架直接改位作为提案 |
| `mori.pg.get_view(pg)`、`get_active_ranks(pg)`、`get_current_epoch(pg)` | `get_view` 一次返回已提交的成员、世代、版本和放行状态。后两者是单项查询，不能用两次独立查询拼一致快照 |
| `mori.pg.get_peer_state(pg, ranks)` | 区分登记、就绪、在岗、隔离和已退出。就绪不等于在岗；本地 mask 清零也不证明对端已退出 |
| `mori.pg.join_group(pg)`、`activate_ranks(pg, ranks)`、`deactivate_ranks(pg, ranks)` | 加入方声明就绪；在岗方提议扩缩容，允许计划退出方提议停用自己。`ranks` 用组内编号 |
| `mori.pg.recover_ranks(pg, ranks)` | 兼容 SGLang 的接回入口，与 `activate_ranks` 共用接纳协议。替换时必须校验新世代和旧写隔离证明 |
| 上述变更传 `async_op=True`，其他参与者用 `mori.pg.next_change(pg)` | 返回同一变更的本地 `Change` 句柄，供框架在提交和放行之间工作，见第 4 节。它不是张量通信的 `Work` |

### 1.3 Elastic EP：成员变化时复用同一个 EP 对象

| API | 用法 |
|---|---|
| `EpDispatchCombineOp(cfg, comm)` | 沿用构造入口，`comm` 是支持空座位的 CCO 通信器。`cfg.world_size` 按容量设置，建一次对象，预留窗口和计数器 |
| `ep.connect_ranks(ranks, activate=False)` | Prepare 时双向建连并试通，新座位仍被屏蔽 |
| `ep.update_mask_buffer(rank, masked)` | `True` 屏蔽，`False` 解除屏蔽。计划变更时按已提交视图更新，不能靠本地翻位接纳新成员 |
| `ep.disconnect_ranks(ranks)` | 退出方已屏蔽、旧操作已排空后，断开对应连接和映射 |
| `ep.dispatch(…, return_routing=True)`、`ep.combine(…, routing=handle)` | dispatch 返回路由句柄，配对的 combine 使用同一视图。切换后拒绝旧句柄 |

框架适配层的 `update_memory_buffers(num_ranks=…, …)` 对应按容量建一次 `ep`，`set_tcp_store_group(store)` 只换元数据交换用的 Store。vLLM manager 用 `stage_ep_size()` 预连接、`mask_remote_ranks()` 隔离预热、`commit_ep_size()` 提交扩缩容。

### 1.4 FT（Fault Tolerance）：发现故障、确认裁决、恢复通信

| API | 用法 |
|---|---|
| `EpDispatchCombineConfig(…, peer_wait_timeout_ms=…)` | 启用 FT 时设正值，限制设备等待时间。超时作废本步，不在本地摘人 |
| `ep.query_mask_buffer(out)`、`ep.any_peer_masked()` | 读本地屏蔽位（`1` 表示屏蔽）或检查是否有屏蔽。判断新故障时要排除本来就屏蔽的座位 |
| `work.wait()`、`mori.pg.get_local_success(work)`、`mori.pg.get_failed_ranks_hint(work)` | `async_op=True` 返回的 `Work` 在操作中止时由 `wait()` 报错。另可查本地成败和可疑 rank；后者不是摘除名单 |
| `mori.pg.begin_step(pg, …)`、`finish_step(ticket, status)` | 领取同一 forward 的执行编号，汇报本地结果，等待整步交付或作废的裁决，见第 6 节 |
| `mori.pg.sync_after_failure(pg, async_op=True)` | 经控制通道取得恢复 `Change` 或明确的重建错误。按第 4 节完成安装和放行后才算恢复 |
| `ep.recover()` | 幸存者排空并隔离旧写后，各自复位本地握手和计数，保留 mask，不等旧组的 barrier |
| `ep.clean_mask_buffer()` | 清理本地故障标记，不得解除已停用座位的屏蔽 |

vLLM manager 对应的四个钩子是 `query_fault()`、`query_active_mask()`、`clean_buffers()`、`update_mask()`。EP 接口名参考 [MORI 的节点内容错方案](https://github.com/ROCm/mori/pull/1134)，这里还要求覆盖跨节点发送、接收、`flush` 和 barrier，见第 6 节。

## 2. PG 的建组、集合通信和点对点

### 2.1 固定编号空间，动态改变参与者

**设计选择：弹性 WORLD 用容量建组，PyTorch 的 rank 表不在运行中改写。** 这与 Mooncake 的动态 `getSize()` 有差别，需要一起改 SGLang 调用点，不是只替换后端字符串。

- `maxRanks` 是 WORLD 预留容量；子组按建组时的 `rank_order` 预留。`dist.get_world_size(pg)` 返回该组固定的座位数，`dist.get_rank(pg)` 返回自己的组内座位。`get_process_group_ranks` 和 `get_global_rank` 负责全局与组内映射。
- `initial_ranks` 指定本次建组真正到场的座位；`active_ranks` 决定某个 `epoch` 参加通信的座位。`active_count` 是位图中 1 的个数，`active_order` 是按组内编号排序的在岗列表。框架需要紧凑结果时，按这张表取行并保留反向映射。
- 例：容量 4，在岗 `{0,2}`。`get_world_size()` 为 4，`active_count` 为 2，rank 2 仍是 2。两人各贡献 1 和 3，SUM 是 4；按座位的 all-gather 是 `[1,0,3,0]`，选取在岗行得到 `[1,3]`。不能根据值是否为 0 推断缺席。

启动时调用 `dist.init_process_group(backend="mori", store=store, rank=seat, world_size=maxRanks, pg_options=opts)`。用不等满容量的 `TCPStore(wait_for_workers=False)` 或已有 Store，按 `world_id` 隔离键；建组只等 `initial_ranks`。检查 PyTorch 的建组后 barrier、调试包装和 `new_group` 的同步范围，任何会等待空座位的组合必须在启动前拒绝。扩展进程以 `is_extension=True` 登记，读取现有视图而不重置初始名单；原成员不用重跑初始化。候选人不能在旧 WORLD 发业务，可在独立的预热组初始化。

同一组用 `(world_id, group_key, CPU/GPU, rank_order)` 对齐，重复创建还要分配新的实例号；不能只靠各进程第几次 `new_group`。进程级 Agent 可服务多个 world，但会话、请求队列和序号独立。销毁时停止提交、结束或中止 `Work`、解除关系，再释放本组资源；最后一个使用者退出才关闭共享资源。

**控制面。** rank 0 经 Store 发布 Coordinator 地址和本次启动的 `world_id`，Agent 建独立 TCP 会话。Coordinator 串行处理登记、探测、提案、回执和超时，网络收发与状态机分离。每个座位记录所属进程、世代、端点和状态；每个组记录已提交视图、唯一在途变更和未确认裁决。重连必须先对账，不能凭旧连接恢复发包。裁决保留到各方确认或旧会话被隔离；达到记录上限时停止接收新工作，不丢弃尚需查询的裁决。

![mori-pg 内部：通信器分派请求，集合通信线程经 Agent 上报暂存回执、等待 Coordinator 裁决；同座位换进程时重新关联 RAS、PG 和 IO 身份。](figures/moriplan/mp_pg_runtime.svg)

### 2.2 集合通信：共用收集、计算、分发和裁决

![集合通信由 mori-pg 归约和回传，点对点由 MORI-IO 在两端传输](figures/moriplan/mp_collective.svg)

使用 **mori-pg 自己的主机 TCP 数据连接**，与成员控制通道、RAS 心跳分开。集合通信不调用 MORI-IO，也不转调 `dist.send/recv`。同一个组按序执行，每次公开的张量 collective 只占一个 `seq`，内部阶段和分块另有编号。以 `all_reduce(SUM)` 为例：

1. **收集。** 固定本轮在岗名单，取组内编号最小的在岗 rank 为根。各 rank 把输入交给根的集合通信线程。消息带组、`epoch`、`seq` 和发送方世代；根按来源去重，核对操作、数据类型和形状。
2. **归约和回传。** 根收齐每个在岗 rank 的一份输入后在 CPU 上求和，把结果发回各参与者。各 rank 暂存结果并回执。根负责算数据，Coordinator 只收回执、裁决本轮成败，两者不必在同一进程。
3. **交付。** Coordinator 收齐回执，先记录唯一裁决再发 `RELEASE`，各 rank 才把结果写回用户张量。超时或断链时查同一轮裁决，已放行只能重发，未放行可裁决 `ABORT`。裁决不明时停发。放行后某个设备拷贝失败不能撤回别人的写回，按第 6 节作废整步。

其他操作复用这些内部阶段，不递归发起多次公开 collective：

- `broadcast` 只分发，`barrier` 只收集到达通知。`gather` / `reduce` 只写指定目标，其余成员也要回执。显式源、目标必须在岗，不能自动换根。
- `gather` 和 `all_gather` 按座位顺序输出，空位清零；后者还要分发给全员。稀疏组的对象收集由框架适配层在同一视图内先交换长度再交换字节，只反序列化在岗行，空位返回 `None` 并保留位图。不能让 PyTorch 把空位的零字节当作序列化对象。
- `reduce_scatter` 每个发送方按座位提供分片，只归约在岗输入、交付在岗目标。`all_to_all` 按源和目标转发；显式 split 数组按座位排列，空位长度为 0，进入数据阶段前核对双方长度。收集和转发都在 PG 的 TCP 通道内完成。
- 校验根、归约算子、dtype、元素数、分片元数据和容量。覆盖 `uint8/int32/int64/bool/fp16/bf16/fp32` 的合法组合，低精度 SUM 用 FP32 累加后再转回。按固定座位顺序对照参考实现，覆盖负值、零长、非连续视图和原地写回。缺席者不参加 MIN/MAX，不能补 0 再归约。

**异步和内存。** `Work` 持有输入、输出和暂存区。GPU 输入先等调用流事件再拷到主机，放行后拷回并等完成事件；`wait()` 成功才可消费，失败要带组、轮次和原因。限制在途字节和队列深度，先预留完整输出再分块传输，不能为了省内存提前覆盖用户张量。任一方分配失败要通知整轮中止。只跑集合通信不要求 RDMA 网卡。

### 2.3 点对点：mori-pg 匹配，MORI-IO 传输

以 rank 1 给 rank 2 传一块 expert 权重为例：

1. 按组、视图、两端座位和世代、方向、`tag` 及该方向同 tag 的顺序匹配。对端不在岗时显式报错。核对长度、类型和内存位置。整批先投递所有请求再等待，不能在第一条 `isend` 内等对端 `irecv`。只等这两个 rank，不占集合通信的 `seq`。
2. 发送方将唯一 `TransferUniqueId` 随请求发给接收方，拿到对方独立暂存区的 `MemoryDesc` 后通过 MORI-IO 写入。先验证开启 RDMA notification 的路径：发送方校验本地完成，接收方按 `EngineKey + id` 查询 `PopInboundTransferStatus()`，确认全部分片到达且对消费流可见后才拷到目标并回执。
3. 双端各有超时和错误出口。发送完成不能替代接收完成；通知丢失、重复或与世代不符时不得交付未确认的数据。未确认的暂存区保持隔离，直到排空或围栏成功。EPLB 一批有任一失败，整批新权重不发布。

只有启用点对点的组才需要 IOEngine。`src/io/engine.cpp` 的 `SelectBackend()` 对 CPU 缓冲区跳过 XGMI 和 FABRIC；实机容错先限定到能按 peer 围栏的 RDMA 路径，检查实际选路，不能悄悄回退。MORI-IO 的 TCP 后端仅用于模拟，和 PG 的 TCP 数据连接无关。

## 3. CCO 和 EP 要补什么

![CCO：按座位管理资源，给设备等待加上界](figures/moriplan/mp_cco.svg)

按容量固定 LSA（本地可直接读写的 GPU 集合）布局、窗口和设备表地址。空座位不参加初始化和 barrier；发送、接收、计数、等待都要跳过它。加入时先在独立资源上建连和试写，不能原地改正在被 kernel 使用的表。每个窗口的布局、句柄、rkey 以及每个 DevComm 的 QP 都要能按座位和世代更新。

### 3.1 冷启动不能等满容量，晚到者不能拉老成员重新构造

| 基线依赖 | 弹性模式的改造 |
|---|---|
| `src/cco/cco_init.cpp` 的 `ccoCommCreate` 通过全员交换发现进程、GPU 和 LSA 拓扑 | 新增弹性构造入口，显式传容量、座位布局、初始成员及元数据通道。只核验到场者，保留固定的 LSA 基址、步长和本地编号 |
| `ccoWindowRegister`、`ccoDevCommCreate` 全员交换窗口和端点 | 每个对象分配稳定 ID，记录窗口大小、偏移、句柄类型和 QP 配置。新人按目录重建自己的窗口，`attach_peer` / `detach_peer` 只交换变化的资源，失败能释放候选资源 |
| `hip_backend.py` 构造末尾 `comm.barrier()`，跨节点 `_check_ranks_agree()` 有条件调用默认组 `all_gather_object` | 改为对本次参与集合核对配置并确认清零完成。核对布局、GPU 拓扑、kernel 家族、RDMA atomics 和 QP 数，不能因默认组大小不同而跳过校验 |
| SGLang `moriep.py`、vLLM `all2all.py` 还会广播 CCO ID、创建 communicator 并额外 barrier | 同时改框架构造入口，按对象和世代分发元数据；冷启动只等首批成员，晚到者由 Agent 或框架协调，不进入旧组 barrier |

新进程不能依赖与老进程完全相同的窗口创建顺序。用 `(world_id, EP 组, op_id, window_id, generation)` 对齐目录，包含所有层、双缓冲区和不同调度配置。新增窗口与成员变更串行化，避免新人漏掉一个在建窗口。

同机 dma-buf FD 沿用 Unix 域套接字的 `SCM_RIGHTS`，把全员交换拆成对端握手，不能直接在 TCP 上传 FD 数字。分别跟踪导入句柄、映射、MR、QP 和临时 FD 的所有者，失败时按依赖逆序释放；无法证明对端已经停止访问的资源转入隔离清单。

### 3.2 路由、屏蔽和 graph

- **expert 位置。** 基线 kernel 按 `expert_id / numExpertPerRank` 求目标。框架把逻辑 expert 先映射为 `座位 × 每座位槽数 + 本地槽号`，同一布局版本同时约束权重、top-k 编号和返回映射。每个必需 expert 至少有一个可用副本，落到空位或版本不符要报错，不能当 padding 丢弃。
- **三种屏蔽分开。** 设备有效屏蔽位是未在岗、临时预热屏蔽、本地故障位的并集。`clean_mask_buffer` 只清故障位，预热结束只撤自己的临时屏蔽。没有 token 的在岗 rank 仍发协议要求的零计数和信号。
- **句柄。** 路由句柄绑定 `op_id`、`epoch`、布局版本和 dispatch 轮次。普通句柄遵守基线共享缓冲区的覆盖规则；`snapshot=True`、`from_tensors`、路由重放和分段收发都不能绕过跨视图校验。旧句柄在发 kernel 前拒绝。
- **捕获。** 设备从地址稳定的视图表读取成员和端点；换表前排空所有流。窗口地址、编译常量或 graph 捕获的路由变化时重新捕获。主机 TCP collective 不能假定能随 GPU graph 重放，移到图外、分段捕获或显式用 eager。验证实际重放发生通信后才允许开复用开关。

### 3.3 跨节点为什么不能只改 mask

![两台机器各 8 卡：rank 11 经 rank 3 转发给 rank 0](figures/moriplan/mp_rail.svg)

`hip_backend.py` 的 `_make_dev_comm` 给 v2 / v2_ll 选的是 `GDA_CONNECTION_RAIL`。`ep_internode_kernel.hpp` 里的 `DispatchInterNodeSend` 和 `DispatchInterNodeLLSend` 先发给对面节点上本地编号相同的中继，再由它转发。combine 和跨节点 barrier 也依赖这条路径。

走 RAIL 时，第一版只接纳座位齐全的节点。若一个 rank 故障，不能只屏蔽它就继续跑。要么先安全替换它，要么在整节点能安全退出、剩余节点放得下全部 expert 时按节点缩容；两者都做不到就报错重建。图中 rank 3 和 Coordinator 同节点，不能自动退掉该节点。

节点内 HIP（含专用 kernel）和 FlyDSL 分别验证；跨节点覆盖 HIP v2 / v2_ll。AsyncLL 的 `CROSSNODE` 直连、分段收发和 SDMA 单独验证可达性、超时与隔离，不能据此宣布 RAIL 支持任意空位。未验证的组合拒绝开启对应弹性或 FT 能力。

## 4. 视图切换与数据面一致性

**一次 dispatch 和对应的 combine 必须用同一份视图。** 各进程收到通知的时间不同，不能收到新掩码就让下一个 kernel 用它。下面以单机从 3 个 rank 扩到 4 个为例。

![视图切换：第 100 步用旧视图，第 101 步用新视图](figures/moriplan/mp_switch.svg)

| 编号 | 什么时候变 | 防止什么 |
|---|---|---|
| 组视图 `epoch` | 提交新成员表或故障恢复时递增；仅登记候选人不变 | 同一轮混用两张成员表 |
| 座位世代 `generation` | 重新分配座位时发新号，绑定 PG 会话；启用点对点时也写进 `EngineKey` | 把旧进程的回执、故障证据算给新人 |
| 集合通信 `seq` | 每个已提交视图从 1 开始，按集合通信顺序递增 | 把上一轮的输入或回执算进本轮 |
| `step_id`、`attempt_id` | 调度器向协调者领取统一步号；重算同一步时增加尝试号 | 迟到的成功报告放行重算中的请求 |
| EP barrier 轮次 | 每个 EP 对象按自己的协议推进，切换时两端一起复位 | 老成员等第 101 轮，新人却只发第 1 轮 |

同组一次只处理一个变更。每次尝试都分配唯一的 `change_id`，消息带 world、组、原 `epoch`、变更号和座位世代。重复回执只算一次，迟到的旧消息丢弃。已经应用过的 Commit 再次到达时，只补发回执，不能再清一次计数。

**一次变更覆盖所有受影响的组。** Coordinator 先列出 WORLD、需要变化的 CPU/GPU 子组和 EP 对象，以及各自的原版本和目标映射。按同一个 `change_id` 收集逐组回执，任一必需组没就绪都不放行。组外进程不参加该组通信；不允许先阻塞等 WORLD 放行，再去提交它正在等的子组。

### 4.1 框架怎样推进一次变更

SGLang 基线的 `_initialize_elastic_ep_joiner()` 在 `join_scale_process_group()` 返回后才收 expert 位置表、重载权重；保留方也在接纳后才进 `_finalize_scale_up()`。若 join 等 Resume、Resume 等权重、权重又等 join 返回，就会互相等待。**框架用异步 `Change`，把“拿到已提交方案”和“允许发新任务”分开。**

1. **Prepare，准备。** 候选方提交 join，在岗方提议变更，其他成员从 Agent 取得句柄。确定连接、布局版本、尚未越过的最后一步、逐组最后一轮集合通信和旧视图内的权重传输。join 只表示候选人可被接纳，框架装好停发条件后才调用 `change.ready(…)` 回 `READY`。加入方仍被屏蔽。
2. **Quiesce，排空。** 到边界后禁止新任务和 graph 重放，允许旧 dispatch 完成配对的 combine。原成员（含计划退出方）等步裁决、集合通信、点对点、各 GPU 流和在途写结束，`change.drained(…)` 回 `DRAINED`。故障时改走第 6 节，不等失联者。
3. **Commit，提交。** Coordinator 核对边界和回执，提交新 `epoch`。`change.wait_commit()` 返回安装方案，**业务仍停发**。新名单内各 rank 安装端点、掩码和 expert 布局，复位计数，使旧句柄失效。用带 `change_id` 的 Store 交换元数据，权重来自已暂存的迁移、备份或本地重载，不依赖待放行的 PG。逐层核对布局、权重和设备完成事件后 `change.applied(…)` 回 `APPLIED`。
4. **Resume，放行。** 收齐新名单的 `APPLIED` 才发 `RESUME`。`change.wait_resume()` 成功后新视图可以通信，退出方完成断开后收到 `RETIRED`，不参加新组 barrier。依赖新组的 graph 预热、配置校验和框架 `scale_ready` 放在这之后，全部通过才重新对外服务。

同步的 `join_group` / `activate_ranks` 等只用于纯 PG 或已注册完整安装回调的调用方，内部推进相同协议，不能在 Commit 就报成功。`Change` 失败返回阶段、变更号、已提交版本、未确认的组和座位，框架必须检查，不能只打警告继续。

### 4.2 复位与重试

**为什么要复位？** HIP v2 节点内的 `EpCrossDeviceBarrier` 等的是对方写来的值**等于**本地轮次。新进程从头数、老成员接着数，第一次 combine 就可能卡住。不能直接调现有 `EpDispatchCombineOp.reset()`，它最后的 `comm.barrier()` 仍会等旧组。要拆出本地复位，用 Agent 回执同步。节点内的 `cross_device_flag` 从 1 开始，跨节点从 0 开始；对端写入的信号和本地计数要一起处理，不能直接填组 `epoch`。

**变更失败怎么办？** 提交前可以撤销候选资源和暂存权重，确认原成员和旧资源都完好后才恢复旧视图。提交后不能单边回滚；丢失 `APPLIED`、`RESUME` 或 `RETIRED` 时重发并查询同一裁决。提交后安装或预热失败，保持业务停发，发起更高版本的恢复或报错重建。超时重试不重置总截止时间。

## 5. 加入和计划缩容

![加入：新老成员双向试通，声明就绪后等统一切换](figures/moriplan/mp_join.svg)

图中是 Prepare 的通信部分。Agent 通过控制通道交换座位世代、PG 数据地址和 RAS 端点。各条路径分别验证，不能用一条路径的成功代替另一条：

- **集合通信**：在候选连接上核对身份、收发测试消息，不让新人参加当前视图的集合通信。
- **点对点（启用时）**：双方交换 `EngineDesc`，各自调用 `RegisterRemoteEngine`，用测试缓冲区的 `MemoryDesc` 双向试写。
- **EP**：LSA 试做对端读写，GDA 试做 `put` 和 `signal`。一次加入多个 rank 时，加入方之间需要的路径也要试通。

**扩容。** 申请空座位，检查容量、节点布局和 rank 冲突。加入方 `join_group(..., async_op=True)` 声明就绪，现有成员提议 `activate_ranks`。新人可以隔离预热，但不得接收旧视图的业务或权重 P2P。若唯一权重来源只在旧组，先在可访问的备份中准备好，再进入 Commit。替换旧进程还要满足第 6 节的隔离条件。

**计划缩容。** 由 `deactivate_ranks` 提议。逐层检查剩余容量和丢失的唯一副本。需要在旧组内迁移时，退出方在排空前完成收发，保留方写备用槽；采用退出后重载的框架必须在提交前验证可用备份。缺少来源就拒绝缩容。退出方完成最后一步并排空，提交后关闭它的 PG 数据连接、移除 RAS 关系，另行注销 IO 对端。CCO 双方 `detach_peer`，确认不再互写后才允许释放旧窗口；退出方中途失联则转故障处理。

## 6. 故障摘除、降级与接回

![故障摘除：先停发、作废失败步并隔离旧写，再决定能否继续](figures/moriplan/mp_fault.svg)

### 6.1 失败步不交付

例如 rank 0 已经算出 token，rank 3 的 combine 却超时。**一次 collective 的 `RELEASE` 只允许写回张量，一次变更的 `RESUME` 只允许新视图通信，两者都不授权把 token 发给用户。**

1. 调度器向协调者领取 `ticket = (world_id, group_id, epoch, step_id, attempt_id)`，冻结本步参与者和布局版本。所有参与者使用同一个编号，包括参与同步的空批次。SGLang 的弹性 WORLD 路径不能假定已有 `dp_step_id`。
2. 框架暂存输出。只有本步全部 EP 操作、有关 `Work` 和 GPU 完成事件成功，Agent 才经**独立控制通道**报 `STEP_OK`。异常或超时报 `STEP_FAILED`；失联由截止时间判定。不能再用正在等故障 rank 的 `all_reduce` 表决。
3. Coordinator 对每个 ticket 按座位和世代去重，收齐全部成功才记录 `STEP_RELEASE`；确定失败或到期缺报告则记录 `STEP_ABORT`。示例中 rank 0 必须丢弃暂存 token。丢裁决时查询同一 ticket，已放行不能改判；查不到就停发，不盲目重试。
4. 框架只按顺序发布已放行步。收到 `STEP_ABORT` 后作废本步及依赖它的流水线结果，恢复请求进度、KV 和采样状态，能重算才以新 `attempt_id` 重试，否则中止请求。按请求和输出位置去重；不能因恢复重复发送已经交付的 token。

### 6.2 超时和成员裁决

**先让出错的一步停下来。** EP 本地故障 mask 只用于退出等待，不改组成员。除了接收和 barrier，CCO 的发送队列等空位、`flush` 等完成也要有超时。`cco_scale_out.hpp` 里 GDA 的 `waitSqSpaceUntil()`、`quietUntil()` 目前可能无限等，部分 CQE 错误还会触发断言。需要记录首错、peer、阶段和操作编号，把中止信号传给所有线程块；不能只有一部分线程提前返回，留下其他线程等栅栏。设备不再执行或驱动卡死时，由独立主机看门狗超时报错，不能声称已经排空。

**再判断谁能留下。** 集合通信独立报告缺席、超时和断链。点对点的被动接收方没有发送请求可超时，不能把 `PopPeerFailure()` 没有事件当作健康。RAS 的 20 秒是默认链路超时；这版 `RuntimeSnapshot` 还不能确认进程异常退出。Coordinator 在对账窗口内汇总证据，按实际通信路径和第 3 节的拓扑限制提出候选名单。

按世代核对报告和双向探测结果，区分单链路、整机、本地设备和控制面失联。路径恢复且所有旧操作可安全终止时，可以原名单升 `epoch` 恢复。否则按允许的拓扑单位移除或替换，检查所有保留的必需路径、attention 副本和 expert 覆盖。不能达成唯一安全方案时不猜测故障源，返回 `REBUILD_REQUIRED`。

### 6.3 旧写隔离与资源回收

幸存方停止提交，排空或中止本地操作，逐条检查旧进程仍能写到的路径：

- **集合通信**：关闭旧世代的 PG 数据连接，丢弃旧轮次的残留消息。待本地收发和异步拷贝结束后释放暂存区。
- **点对点（启用时）**：在接收方对旧 `EngineKey` 调 `FenceRemoteEngine()`，检查 `FenceResult::Ok()`。仅 `DeregisterRemoteEngine()` 不会切断已有连接。
- **CCO 的 RDMA**：QP 由 CCO 另建，IO 围栏管不到。要单独切断旧连接，确认在途写不再落到要复用的窗口。
- **SDMA**：停止入队，按队列检查已提交描述符和完成信号。设备失联、不能确认消费位置时，相关窗口和队列均不得复用。
- **XGMI / LSA**：本地解除映射不能撤销对方持有的映射。须确认旧进程退出且设备写已排空，或改用旧进程碰不到的新物理页，连同信号和共享计数器一起隔离。只给 token 加世代号挡不住旧的 `atomicAdd`。

收到全部幸存者逐路径的排空和隔离回执，且新路径可用，才按第 4 节提交。幸存方在安装期间执行本地 `ep.recover()`，重建缺失的 expert 副本，确认设备和布局后再放行。证明不了就停止复用、报错重建；重建也不能把仍可被写入的页交给新组。

**点对点的旧 key 也要回收。** `src/io/rdma/backend_impl.cpp` 把围栏切下的端点和会话保存在 `heldUntilUnfence_`，调用 `UnfenceRemoteEngine()` 后才延迟释放，以防 QP 编号过早复用。PG 不再接纳旧世代；只有确认旧进程不能重连且旧写已排空，才允许解除围栏并回收。未确认的资源保持隔离，达到上限则停止接纳并重建。

### 6.4 同座位换进程

1. Coordinator 确认旧世代已隔离，给替换进程分配原座位和新 `generation`。重建控制会话，核验新的 RuntimeUuid；IO 使用新 `EngineKey`，CCO 换端点、句柄和映射。旧进程仍有写权限时拒绝接回。
2. 新人按第 5 节试通并 join，保留方用 `recover_ranks` 接纳。若不能先缩容（例如缺少 RAIL 中继），在停发状态直接从旧完整名单切换到换人后的完整名单，不让缺中继的中间视图运行。
3. 逐组安装、恢复 expert、清旧计数并放行。注入旧世代的 `READY`、成功回执、故障报告和迟到写，分别验证消息被丢弃、物理写到不了新页、恢复后首步与参考结果一致。

## 7. 实施顺序与框架改造

![顺序：先验证关键前提，并行开发 PG、CCO/EP 和 IO，再联调扩缩容、故障和框架](figures/moriplan/mp_roadmap.svg)

### 7.1 可独立开发和验收的任务

| 阶段 | 产出与主要落点 | 合入条件 |
|---|---|---|
| 0 · 前置验证 | 锁定 PyTorch / ROCm 版本；分别验证非满员建组、HIP 按 peer 映射和旧写隔离、RDMA 完成通知 | 第 8 节关键实验有结果；不能证明安全的路径明确关闭，不以模拟结果代替实机 |
| 1a · PG | 新增 `include/mori/pg/`、`src/pg/`、`src/pybind/` 中的 PG 绑定和 `python/mori/pg/`；先做 Coordinator 状态机、Agent、RAS、TCP 和 `Work`，再接齐第 1 节集合通信 | 不建 IOEngine 跑真实 `dist.*` 集合通信，CPU/GPU、WORLD/子组、空位、错序和销毁全部通过 |
| 1b · CCO / EP | `src/cco/cco_init.cpp`、`include/mori/cco/`、`src/ops/dispatch_combine_v2/`、`python/mori/ops/dispatch_combine_v2/`：弹性构造、窗口目录、挂接、视图、超时和本地复位 | 容量 4 只启动 2 个进程能 dispatch/combine；反复挂接、断开、同座位替换，`put`、`signal`、token 和计数正确 |
| 1c · P2P | PG 收发匹配接 `src/io/engine.cpp` 和 RDMA 后端；验证通知、双端完成、围栏和回收 | 多组并发、同 tag、双向和多 expert 批次正确；无关 rank 不参加、不占用集合 `seq` |
| 2 · 计划变更 | 合并 1a–1c，接通 `Change`、多组提交、权重迁移和 graph 切换 | 单机 `2 → 4 → 2` 和跨机整节点扩缩容；保留方不重建 EP，不提前发新步 |
| 3 · 故障与接回 | 步裁决、设备中止、旧写隔离、降级、原位替换和失败重建 | 失败步零交付；能恢复时首步正确，不能恢复时有明确的限时错误和隔离记录 |
| 4S / 4V · 框架 | 分别接入下面两套框架流程。可在阶段 1 用模拟 `Change` 并行开发，最终跑真实后端 | SGLang 不依赖 Mooncake PG；vLLM 换组后保留 EP；两边都验证成功、作废、重算或中止 |
| 5 · 发布 | 构建开关、版本和硬件支持清单、示例、故障诊断和回归任务 | 第 8 节测试矩阵通过；不开弹性时原有静态路径不变 |

### 7.2 SGLang：从启动到故障接回

以下路径相对 `python/sglang/srt/`。`dist.group.WORLD` 和 SGLang `get_world_group()` 里的 `device_group`、`cpu_group` 是不同的组。

1. **启动。** `arg_groups/parallel_hook.py`、`distributed/bootstrap.py`、`distributed/parallel_state.py` 增加 MORI 选项，创建两种后端和独立 Store。首批用 `launch_world_size` 校验 `TP × PP`，加入批次按本批大小和全局偏移建子组；`ElasticEPStateManager` 用初始名单设置有效宽度，不能读容量代替。`load_model_utils.py` 为 MORI 选用普通 `barrier`，避免误入 `monitored_barrier`。解除 `MooncakeBackendOptions`、`set_transfer_engine` 等硬依赖，禁用绕过成员视图的通信快路径。
2. **调度与收发。** `managers/scheduler_components/dp_attn.py` 的 WORLD MLP 同步按座位写入后 SUM；`layers/dp_attention.py` 的 `SUM_LEN` 路径做 SUM，`MAX_LEN` 做单缓冲区 all-gather。按第 2 节在容量缓冲区和实际 DP 布局间转换，空位填 IDLE，graph 配置只比较在岗行。`moriep.py` 的 dispatcher 复用 EP 对象并绑定布局版本。
3. **扩缩容。** `elastic_ep/elastic_ep.py` 和 `model_executor/model_runner.py` 改用第 4 节的 `Change`。追加扩容扩展 WORLD 的在岗集合，新批次另建本批并行组；原位恢复还需接回包含该座位的 world 子组和相关并行组。把全局编号转换为各组本地编号，统一提交。保留 `TCPStore` 的表决、expert 位置表和 `scale_ready`，键带 world 和变更号。按 Coordinator 快照更新框架镜像，去掉以本地改位代替成员裁决的路径。
4. **EPLB 与输出。** `eplb/expert_distribution.py` 汇总负载，`expert_location_updater.py` 分批搬权重。用布局里的座位到节点映射替代 `get_world_size() // nnodes` 推断。迁移先写备用槽，旧布局仍可读，整批校验成功才发布。故障时先停发并作废本步，再处理缺副本、重建或重算；调度器的输出队列必须检查步裁决。按基线限制验收 `PP=1`、attention DP、DP LM head，计划缩容先用 `attn_tp_size=1`，不把不完整的 attention 副本当作可用节点。

### 7.3 vLLM：换组时复用窗口和 EP 对象

以下路径相对 `vllm/`。基线 `distributed/device_communicators/all2all.py` 的 `MoriEPv2All2AllManager` 要求单 LSA，`destroy()` 会关闭 op 和窗口，不能直接沿用到换组流程。按基线以 Ray DP、`PP=1`、启用 EPLB 验收扩缩容，按 `elastic_ep_max_dp_size` 和每个 DP 副本的 EP 座位数计算容量。

1. 将窗口、op、连接和 mask 的生命周期从临时 manager 中分离，按部署和 EP 实例持有；换组只替换 Store 和组引用，最后一个使用者退出才销毁。同步改 `config/parallel.py` 的 v2 选择和跨节点能力检查，未验证的拓扑不能回退到不支持弹性的 v1。
2. `distributed/elastic_ep/elastic_execute.py`：扩容时 `stage_ep_size` 预连，`mask_remote_ranks` 隔离新人预热；缩容先在旧组完成 EPLB 迁移。排空后 `commit_ep_size` 才换表或断开。只有实际通过 graph 重放测试才加入 `can_reuse_fused_moe_kernel`，否则走重新捕获路径。
3. `query_fault` / `query_active_mask` 对接 worker 的异步结果，`clean_buffers` / `update_mask` 对接 sentinel。编排器统一决定 `retry` 或 `scale_down`，按第 6 节增加跨 worker 的步裁决和旧写隔离；仅有本地 `query_fault()` 不能保证整步安全。更新 `gpu_worker_sentinel.py` 的 `FT_BACKEND_SET` 时同时校验 v2 能力和 `support_fault_tolerance`。原位接回由 MORI PG + SGLang 验收，不能假设 vLLM 已提供此编排入口。

## 8. 验收、故障注入与待实测项

### 8.1 先验证会改变设计的前提

| 实验 | 必须看到什么 | 不通过时怎么办 |
|---|---|---|
| 真实 PyTorch 建组 | 用最小后端原型，容量 4、初始 2，后启动 rank 2、3；验证默认组、`new_group`、CPU/GPU 镜像、非零根和批量 P2P 的分派 | 逐项确认 rendezvous、c10d 分派和 rank 表；修正版本适配，不能靠四个进程预先到场冒充扩容 |
| HIP 映射与隔离 | 对现有窗口按 peer 传 dma-buf FD 或对应句柄；旧进程暂停，新世代安装后再恢复旧进程，旧写不能改变新 token、信号或计数 | 需要时换物理页并重新捕获 graph；仍无隔离证明则禁止原位复用 |
| IO 的 RDMA | 同机回环和跨机分别验证 CPU/GPU 缓冲区、通知乱序、重复查询、队列回绕、QP 出错和在途写排空。基线 `PopInboundTransferStatus()` 成功返回时未删除该 ID，需测常驻连接下的记录增长 | 必要时给 IO 增加通知消费和安全回收接口；不能用发送成功代替接收确认 |
| CCO 的 GDA / SDMA | 每种支持的网卡验证中止、断开和延迟写；同机 SDMA 验证入队后对端消失，旧描述符不能再污染新窗口 | 不能证明排空就隔离相关资源，禁止声明该路径支持原位恢复 |
| 无 IO 的 RAS | 不建 IOEngine 也能启动心跳，多个组复用同一进程，销毁一组不影响另一组；禁用或初始化失败可诊断 | 明确与 RAS [RFC #811](https://github.com/ROCm/mori/issues/811) P3 的事件接口；缺少退出证据时不能据此解除隔离 |

### 8.2 必跑回归

新增 `tests/cpp/pg/` 做状态机和故障时序测试，`tests/python/pg/` 跑多进程 `dist.*`。扩展 `tests/cpp/cco/`、`tests/cpp/io/test_fence*.cpp` 和 `tests/python/ops/dispatch_combine_v2/` 的实机用例。模拟、单机多卡和跨机测试分别报结果。**拒绝不安全的恢复是负向用例通过，不能代替成功降级和接回的正向验收。**

- **PG。** 第 1 节每个入口分别跑同步和支持的异步形式。覆盖 `1/2/4` 人、`{0,2}` 空洞、CPU/GPU 同编号子组、非零根、空张量、混合 tag、丢回执、断链和配置不一致。与只包含在岗成员的参考计算比较，根结果不提前写回，错误后下一轮不串号。
- **多 world。** 复现[两个 world 的场景](mooncake_pg_two_worlds/README.md)：同一进程先加入新组再退出旧组，两边结果各自正确。原实验是 Mooncake C API；MORI 核心的多 Context 测试和 PyTorch 单默认 WORLD 下的多组测试分别跑，不假定一个进程能同时初始化两个默认 WORLD。
- **EP。** 连跑 100 步后做扩缩容、非尾部座位停用和同座位替换。跨机验证完整节点与中继缺失。逐步比较 token 目的座位、接收计数、带权 combine、零 token rank 和首个新视图结果；同时验证旧句柄、旧 graph 被拒绝或正确更新。
- **切换。** 分别在 `READY`、`DRAINED`、Commit、`APPLIED`、`RESUME` 和框架预热处延迟、重复、丢消息或杀进程。明确区分提交前撤销、提交后继续安装、不能恢复时重建。单个 CPU 子组迟到也不能提前开放业务。
- **故障。** 在发送队列满、CQ 错误、接收、`flush`、barrier、dispatch 与 combine 之间、单方算完未交付、放行消息只送达一部分时注入故障。再测 rank 0 失联、旧进程暂停后恢复和旧世代迟到写。检查每个 `Work` 有结论、失败步不交付、重试不重复输出。
- **端到端。** 两框架分别跑 eager 和支持的 graph 模式、单机和合格的跨机拓扑。SGLang 区分普通推理和 EPLB 重排；vLLM 按第 7.3 节配置。用固定输入和可复现的采样设置，与相同布局的静态参考比较；验证保留方 EP 实例身份、权重版本、请求连续性和错误返回。静态 PG / EP 原有用例不得回退。

### 8.3 超时、资源和可观测性

超时和容量上限由实机测量定值，不能把 RAS 默认 20 秒直接当作设备超时。发布前提交每个支持组合的配置和测试记录：

- **时限。** 设备等待、PG 操作、步裁决、故障对账、隔离和变更各有截止时间。外层预算覆盖内层等待与上报，超时后只能进入明确的中止或重建状态。测试用短预算注入故障，记录从注入到停发、裁决和首步恢复的耗时。
- **资源。** 按 rank 数和消息大小测主机暂存、设备拷贝、根吞吐、稳态步延迟和切换停顿。反复扩缩容后 QP、映射、FD、请求、通知、显存和 pinned memory 回到预热后的基线；不可回收的隔离资源单独计数，达到配额时拒绝继续接纳并重建。
- **定位。** 日志关联 `world_id / group / rank / generation / epoch / change_id / seq / step_id / attempt_id`，区分可疑 peer、实际路径、最终裁决和缺失回执。每个失败用例都要能从日志解释为什么继续、重试或停止。
