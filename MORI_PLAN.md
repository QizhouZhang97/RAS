# MORI PG + Elastic EP 方案讨论

目标：用自己的进程组 mori-pg 接替 SGLang Elastic EP 里的 Mooncake PG，让 EP 能在运行中扩容、缩容和从故障中恢复。

**已经定的：**

- 做自己的 mori-pg；集合通信自己写，不用 Gloo、RCCL。
- 点对点包一层 MORI-IO。
- size 取在岗座位的上界。
- Coordinator 和 rank 0 在同一个进程。
- 成员变更由 Coordinator 发起，应用只报就绪和请求。

其余还在比较，“倾向”随时可以推翻。本文不是实施步骤。

![已定的五件事，还在比较的四件事，以及它们之间的牵制](figures/moriplan/mp_decisions.svg)

代码基线：MORI `d4b97b80f`、SGLang `4e7e837706`、vLLM `7918d71537`。**没有运行验证。** 背景见 [Mooncake PG 阅读笔记](mooncake_pg_reading.md) 和 [EP 调研](ep_fault_tolerance_elastic_ep_survey.md)。图由 `python3 mori_plan_figs.py` 生成。

## 0. 目标和分层

| 硬要求 | 可选，看收益 |
|---|---|
| 容量 4，只启动 0、1 就能服务 | 故障后降级继续服务 |
| 运行中 `2 → 4 → 2`，保留方不重建 EP | 新进程原位接回 |
| 有一方失败，这一步的结果都不发给用户 | 故障后保留方不重建 EP |
| 故障后限时恢复或限时报错，旧进程写不坏新结果 | |
| SGLang 换掉 Mooncake PG；vLLM 只复用 MORI EP | |

**边界：** 容量固定，超出要重建；跨节点按“同编号的一组卡”增减（见 3.3）；rank 0 不能缩掉，也不能单独替换，它那一组也要保留（见 2.4）。

![三条数据路径和一个控制面](figures/moriplan/mp_layers.svg)

- 只有 Coordinator 能发起和提交成员变更。Agent 每进程一个，负责上报和下发视图。
- 框架负责停发和排空、搬 expert，决定失败请求是否重算；没准备好就不回“就绪”。
- RAS 由 Agent 启动，不依赖 IOEngine。需要编译时 `BUILD_RAS=ON`、运行时 `MORI_RAS_ENABLE=1`，默认都关。

## 1. 框架需要的接口

| 接口 | 要满足什么 | 清单 |
|---|---|---|
| PyTorch `dist.*` | 覆盖 SGLang 实际用到的操作，GPU、CPU 组都要；没覆盖的提前报错 | A.1 |
| `mori.pg` | 一次查到一致的视图，区分“就绪”和“在岗”；变更都是异步的 | A.2 |
| Elastic EP | 按容量建一次，之后按 rank 连接、断开、屏蔽 | A.3 |
| 容错 | 设备等待有超时；可疑 rank 只是线索，不是摘除名单 | A.4 |

## 2. PG

### 2.1 size：在岗座位的上界

![容量 4 的组经过四次成员变化，size、人数和 all_gather 结果怎么变](figures/moriplan/mp_numbering.svg)

和 Mooncake 的 `getSize()` 一致（`mooncake_communicator.cpp:1838`），SGLang 现有弹性代码不用改这部分。

- **size 和掩码一起换。** 都在提交新视图时更新，不能一个先变。
- **EP 仍按容量建。** 窗口和 kernel 不随 size 变。
- **要查一处：** graph 里有没有形状依赖 size。有的话，尾部成员变化后要重新捕获。

### 2.2 点对点：包一层 MORI-IO

![rank 1 给 rank 2 发权重：配对、写暂存区、确认、回执](figures/moriplan/mp_p2p.svg)

主要给 EPLB 搬 expert 权重用。mori-pg 要补的是 MORI-IO 没有的部分：按 `tag` 配对、两端都确认、整批成败。只有用到点对点的组才需要建 IOEngine。细节见 B.2。

### 2.3 集合通信：自己写

**共同要求：**

- 只有在岗的 rank 参加；空位不参加归约。
- 同一轮用同一份视图，并核对操作、dtype 和形状。
- 失败要限时返回，不能有人退出、有人还在等。

**讨论：数据怎么传**

![三种传输做法，以及哪些通信需要全员收齐才写回](figures/moriplan/mp_transport.svg)

**倾向先用 A，把传输留成可替换的一层。** 小张量用 A 就够；实测发现大张量慢，再给那些组加 C。B 介于两者之间，只有人数多、又不想碰 GPU 直传时才值得。

**可疑 rank 从哪来：** 根知道谁没交输入；再加上 RAS 心跳和 EP 故障位。自己写的好处之一就是能直接指出是谁。

会改变倾向的问题：

- 每个组传多大的张量，多频繁？TP 组每步都有大张量的话，C 要提前做。
- forward 内省掉“全员收齐才写回”，能省多少时间？省得不多就全都保留，规则更简单。

### 2.4 Coordinator：和 rank 0 同进程

![rank 0 进程里有什么，以及 rank 0 和其他 rank 失联的不同结果](figures/moriplan/mp_coordinator.svg)

- **独立线程，用 C++ 写。** 框架卡在 GPU 或 Python 里时，它仍能裁决。
- **根也常是 rank 0。** 集合通信的根取编号最小的在岗 rank，所以大流量也会压到这个进程；数据线程要和 Coordinator 分开。
- **rank 0 失联就全部重启，** 不做自动选主。各 Agent 自己计时停发，不能等 Coordinator 通知。

## 3. CCO 和 EP

### 3.1 从全员一起做，改成对单个 peer 做

![CCO 和 EP 的六处改造](figures/moriplan/mp_cco.svg)

- **按容量建：** LSA 布局、窗口和设备表的地址都固定，空位跳过。LSA 是本机能直接读写的一组 GPU。
- **按编号对齐：** 新进程建窗口的顺序可能不同，要用 `(world, EP 组, op, 窗口, 世代)` 对上。
- **同机句柄：** dma-buf FD 只能用 Unix 套接字传，要从全员交换改成两两交换。
- **框架也要改：** SGLang `moriep.py`、vLLM `all2all.py` 建 comm 时还有全员 barrier。

### 3.2 路由、屏蔽和 graph

- **路由：** `座位 × 每座位槽数 + 槽号`。落到空位要报错，不能当 padding 丢掉。
- **屏蔽位有三个来源：** 不在岗、预热中、本地故障。清故障位时不能动另外两个。
- **句柄：** combine 只接受同一视图的 dispatch 句柄。
- **graph：** 设备从固定地址的表读成员和端点。换表后能否直接重放，要实测。

### 3.3 跨节点：同编号的卡一起删

![平时、只删 rank 3、3 和 11 一起删，三种情况下跨节点还通不通](figures/moriplan/mp_rail.svg)

v2 / v2_ll 走 RAIL：跨节点的 QP 只连本地编号相同的卡（`cco_init.cpp:1758`），中继固定是目标节点上同编号的那张（`ep_internode_kernel.hpp:604`）。所以 rank 3 没了，断路的只有 rank 11，两张一起删，剩下的都通。N 个节点就每个节点删同编号的一张。

**这样删的条件：**

- **一次提交。** 3 和 11 不能分两次删，中间那份名单是断的。
- **编号不重排。** 每节点仍按 8 卡算，空位跳过；节点内 barrier 现在会等满 8 张，要改。
- **两张卡上的 expert 都要有来源。** 11 还活着，可以先从它拷；3 的只能靠副本或重新加载。
- **两种退法。** 11 按计划退出，排空即可；3 走故障流程，要隔离旧写。

备用卡够就原位替换 rank 3，一张都不少。删整个节点也行，但每节点 8 卡时，超过 8 个节点才更划算。AsyncLL 的直连和 SDMA 要单独验证。以上只读过代码，没有跑过。

### 3.4 讨论：连接归谁管

![rank 3 加入时，四种做法各要新建哪些连接](figures/moriplan/mp_conn.svg)

**两个问题要分开：** 能否逐个 peer 建连，决定能不能做弹性；连接归谁，只影响开销和管理。B、C、D 都能做弹性。

**倾向 B。** 改动最小；框架只调用 `attach_peer` / `detach_peer`，以后换 C、D 不影响框架。Mooncake 接近 D，但它让 `all_reduce` 逐个执行，CCO 的多个 comm 可能同时发送。

**窗口能否也共用？** 可以预注册一大块再切分，但 `iovaBias` 只有 32 位（最多 4 GiB），而且没法只撤销一个窗口的写权限。

会改变倾向的问题：一个进程有几个 comm，建连多久？断开时能否保证不漏？多个 comm 会不会同时发送？

## 4. 视图切换

### 4.1 一次变更怎么切

一次 dispatch 和对应的 combine 必须用同一份视图，所以不能收到新名单就用。

![第 100 步用旧视图，第 101 步用新视图，中间是业务停顿](figures/moriplan/mp_switch.svg)

- **“已提交”和“可通信”要分开。** SGLang 现在等 join 返回后才加载权重；如果 join 又在等权重，就会死锁。
- **一次变更覆盖所有相关的组。** Coordinator 收齐所有组的就绪才提交，有一个没就绪就都不切。
- **提交前可以撤销，提交后只能往前走：** 重发、继续安装，或报错重建。

| 编号 | 何时变 | 防什么 |
|---|---|---|
| `epoch` | 提交新成员表 | 同一轮混用两张名单 |
| `generation` | 座位换进程 | 旧进程的消息算到新人头上 |
| `seq` | 每次集合通信 | 上一轮数据混进本轮 |
| `step_id`、`attempt_id` | 每步、每次重算 | 迟到的成功报告放行重算中的请求 |
| `change_id` | 每次变更尝试 | 重复或迟到的回执 |
| EP barrier 轮次 | EP 自己推进 | 老成员等第 101 轮，新人只发第 1 轮 |

**切换时要复位 EP 计数。** 现有 `reset()` 最后会等旧组 barrier，不能直接用，要拆出只管本地的复位。

### 4.2 讨论：切换时停多久

![三种做法的停顿范围，以及哪些工作能提前做](figures/moriplan/mp_pause.svg)

**倾向 B，A 作为退路。** 如果 graph 捕获和权重重载省不掉，C 多出的复杂度就不划算。故障时业务本来就停着，三者没有区别。

会改变倾向的问题：业务能接受停多久？停顿花在哪一段？原 graph 能否直接重放？

## 5. 加入和计划缩容

![新老成员分别试通集合通信、点对点和 EP，再声明就绪](figures/moriplan/mp_join.svg)

- **扩容：** 三条路径分别试通，不能互相代替。新人可以预热，但不参加旧视图的业务。跨节点时，同编号的一组到齐才能加入。
- **缩容：** 先确认剩余容量够、每个 expert 都有来源，否则拒绝。退出方做完最后一步并排空后，再断开连接、释放窗口；中途失联按故障处理。

### 5.1 变更由 Coordinator 发起

![别人提供信息，Coordinator 检查、补齐、等就绪、一次提交；下方是 rank 3 失联的例子](figures/moriplan/mp_change.svg)

- **应用不提议，但能拦住。** 权重没好、还没排空，就不回“就绪”，Coordinator 不能提交。
- **到期怎么办：** 计划变更取消，继续用旧名单；故障时旧名单已不可用，全部重启。
- **同时只做一个变更。** 准备途中又有 rank 失联，先作废这次，按故障重新算名单；已提交的按 4.1 只往前走。
- **和 Mooncake 不同：** 它加入时要在岗成员提议；失联时默认自动移出，但只移一个（`auto_deactivate_on_failure`），走 RAIL 时会留下断路的名单。

**代价：** Coordinator 要知道拓扑和 expert 分布，才能算名单。拓扑在登记时上报；expert 是否有来源由框架回答，不让 Coordinator 理解权重。

## 6. 故障

### 6.1 从发现到恢复

![四类证据汇总到 Coordinator，确认旧写已隔离后再选做法](figures/moriplan/mp_fault.svg)

- **失败步不交付：** 框架先暂存输出，全员成功才发。rank 0 算出了 token，rank 3 超时，也不能发。
- **先停下来：** 设备上每处等待都要有超时。CCO 的 `waitSqSpaceUntil()` 和 `quietUntil()` 目前可能无限等。
- **旧写隔离，同机映射最难：** 对方的映射撤不回来，只能确认它已退出，或换新的物理内存。

协议和各路径的检查办法见附录 C。

### 6.2 讨论：故障后怎么办

![四种做法各保留什么、需要什么前提](figures/moriplan/mp_recovery.svg)

**倾向先保证 D，再按条件启用其他。** 单节点有冗余 expert 偏向 A；跨节点有备用卡偏向 B，没有就用 A 删同编号的一组。坏的是 rank 0 时只能 D。做法的优先顺序在启动时配好，Coordinator 选第一个条件满足的，不临时问框架。

会改变倾向的问题：四种各要多久？故障多是进程退出还是卡住？有没有备用 GPU 和冗余 expert？

## 7. 工作量

**怎么选都要做：**

| 工作 | 落点 | 怎样算做到 |
|---|---|---|
| Coordinator（rank 0 进程内）、Agent、后端注册 | `src/pg/`、`include/mori/pg/`、`python/mori/pg/`（新增） | 容量 4 只到场 2 个，真实 `dist.*` 能用 |
| EP 空位、超时、逐个挂接、本地复位 | `src/cco/`、`dispatch_combine_v2/` | 只启动 2 个能跑；反复加减结果正确 |
| 集合通信 | `src/pg/`（新增） | A.1 的全部操作和 dtype 正确，失败限时返回 |
| 点对点：包 MORI-IO | `src/pg/`，必要时改 `src/io/` | 多组并发正确，无关 rank 不参加 |
| 整步裁决、停发、全部重启 | PG 控制通道和框架 | 杀掉或卡住任一 rank，限时有结论 |

**看选择：**

| 选择 | 额外工作 |
|---|---|
| 集合通信的传输 | A：主机暂存和根归约。B：分块和重排环。C：传输计划、GPU 连接、超时，再做一套旧写隔离 |
| 连接归属 | B：遍历所有 comm。C：加进程级管理。D：再改发送队列和 `flush` |
| 切换停顿 | B：候选连接、后台加载。C：再加双份窗口和计数器 |
| 故障处理 | A：补 expert、按拓扑补齐同编号的一组、节点内 barrier 跳过空位。B：座位世代、换物理内存。C：重建窗口和 EP。D：清理和拉起进程 |

![SGLang 和 vLLM 各要改的文件](figures/moriplan/mp_frameworks.svg)

## 8. 验收

### 8.1 先做这些实验

| 实验 | 看什么 | 影响 |
|---|---|---|
| 杀掉、暂停对端 | 自写的集合通信多久返回，能否指出是谁，之后能否继续用 | 2.3 |
| 卡住 rank 0 的框架和 GPU | Coordinator 是否还能裁决；杀掉 rank 0 后，其他 rank 多久停发 | 2.4 |
| 停顿分解 | 排空、换表、权重、graph 各多久；换表后原 graph 能否重放 | 4.2 |
| comm 统计 | 一个进程几个 comm、QP 数、建连耗时、是否同时发送 | 3.4 |
| 张量统计 | 每组每步的操作、大小、次数，以及哪些在 forward 之外；TCP 根归约要多久 | 2.3 |
| 非满员建组 | 容量 4 先到 2 个，后启动 2 个；`new_group`、非零根、批量点对点都正常 | 2.1 |
| 旧写隔离 | 暂停旧进程、装好新世代、再恢复旧进程，新数据不变 | 6.2 |
| IO 的 RDMA | 通知乱序和重复、QP 出错、在途写排空；`PopInboundTransferStatus()` 的记录会不会一直增长 | 2.2 |
| CCO 的 RDMA / SDMA | 中止、断开后，延迟写和旧描述符不落到新窗口 | 6.2 |
| 无 IO 的 RAS | 不建 IOEngine 也有心跳；接口对齐 RAS [RFC #811](https://github.com/ROCm/mori/issues/811) | 0 |

### 8.2 必跑回归

没选的做法不用测。模拟、单机、跨机分开报结果。**正确拒绝不安全的恢复，不能算作恢复成功。**

- **PG：** 1、2、4 人和 `{0,2}` 空位；CPU、GPU 组；非零根；丢回执、断链；错误后下一轮不串。
- **多 world：** 复现[两个 world 的场景](mooncake_pg_two_worlds/README.md)。
- **EP：** 跑 100 步后扩缩容，逐步比对 token、计数和 combine 结果。建两个 comm，确认新人加入时老成员之间的 QP 不变。
- **跨节点缩容：** 两节点各 8 卡，一次删掉 3 和 11，剩下 14 张两两互通、结果正确；只删 3 必须被拒绝。
- **切换：** 在每个回执处延迟、丢消息、杀进程；有一方不回“就绪”时，计划变更能取消并继续用旧名单。
- **故障：** 在发送、接收、`flush`、barrier、dispatch 与 combine 之间注入；再测 rank 0 失联和旧进程恢复运行。
- **端到端：** 两框架、eager 和 graph、单机和跨机，与静态布局比对；不开弹性时原有用例不退化。

### 8.3 超时、资源和日志

- **超时：** 按实测定，不直接用 RAS 默认的 20 秒。外层时限要大于内层等待加上报。
- **资源：** 反复扩缩容后，QP、映射、FD、显存回到基线。隔离中、不能回收的资源单独计数，到上限就重建。
- **日志：** 带上 4.1 的各个编号，能看出为什么继续、重试或停止。

## 附录 A. 接口清单

`dist` 是 `torch.distributed`，`pg` 是 MORI 进程组，`ep` 是 MORI v2 `EpDispatchCombineOp`。以下是 **SGLang 调用面**，不是每行都要另写一套传输。常规路径和按配置触发的路径都要覆盖；后者单独开配置验收。

### A.1 PyTorch 接口

| Python 入口 | SGLang 的调用点 / 触发条件 | MORI 要交付什么 |
|---|---|---|
| `dist.init_process_group`、`dist.new_group`、`dist.destroy_process_group` | `distributed/bootstrap.py`、`distributed/parallel_state.py`：默认 WORLD、框架的 world 组、TP / EP 等子组 | 注册 `mori`（GPU）和 `mori-cpu`（CPU）；支持 `pg_options`、`timeout`、`group_desc`、`use_local_synchronization` 和有界销毁 |
| `dist.is_available`、`dist.is_initialized`、`dist.get_backend`、`dist.get_rank`、`dist.get_world_size`、`dist.get_process_group_ranks`、`dist.get_global_rank` | 建组、调度、EPLB、子组根和 peer 换算 | 沿用 PyTorch 查询与映射；size 是在岗座位上界，不是人数，见 2.1 |
| `dist.all_reduce` | `utils/device.py` 启动时 CPU `MIN` 求最小可用显存；`scheduler_components/dp_attn.py`、`layers/dp_attention.py`、`eplb/expert_distribution.py` 用 `SUM`；部分错误同步用 `MAX` | `allreduce` 覆盖 `SUM/MIN/MAX`，包括标量和整数；启用需要位运算的路径时补整数 `BAND` |
| `dist.all_gather`、`dist.all_gather_single`（旧版 `dist.all_gather_into_tensor`） | `GroupCoordinator`、MLP 同步、DP Attention 的 `MAX_LEN`、扩容后 graph 配置校验 | `allgather` 列表和 `_allgather_base` 单缓冲区两个入口，复用同一个收集过程 |
| `dist.gather`、`dist.broadcast`、`dist.barrier` | `exchange_sync_rows` 对 CPU 组大于 2 且输出宽度匹配时走 gather + broadcast；加载模型后同步、分发元数据 | `gather`、`broadcast`、`barrier`；支持非零根、子组、异步广播 |
| `dist.reduce` | `expert_distribution.py` 启用负载均衡指标时按 `SUM` 归约到 0 | `reduce`，只有目标 rank 使用输出 |
| `dist.reduce_scatter`、`dist.reduce_scatter_single`（旧版 `dist.reduce_scatter_tensor`） | `parallel_state.py` 的列表和单缓冲区路径；例如 attention TP 大于 1 时的分片 | `reduce_scatter`、`_reduce_scatter_base`，按目标切分归约结果 |
| `dist.all_to_all_single`、`dist.all_to_all` | 特定模型或 TP 通信走通用 PG 时使用，不是 MORI EP 的 token 路径 | `alltoall_base`、`alltoall`，校验每一对收发长度，覆盖不等长和零长分片 |
| `dist.broadcast_object_list`、`dist.all_gather_object`、`dist.gather_object` | CCO 唯一 ID、故障接回标记、部分缓存和权重同步 | 稠密组复用 PyTorch 对象序列化和上述张量操作；有空位时走 B.1 的适配层 |
| `dist.send`、`dist.recv`、`dist.isend`、`dist.irecv`、`dist.P2POp`、`dist.batch_isend_irecv`、`Work.wait()` | `eplb/expert_location_updater.py` 将同一批 expert 的收发排好序后整批提交，再逐个 `wait()` | `send`、`recv`、`Work` 及目标 PyTorch 版本要求的批提交接口；只有指定两端参加 |

`distributed/utils.py` 按 PyTorch 版本选用 `*_single` 或旧名字。上表 C++ 名称按 c10d 的常见入口列出，按目标 PyTorch 头文件适配。用真实 `dist.*` 调用验证注册、分派、`async_op` 和批量收发，不只测 C++ 通信器。未覆盖的操作、设备或 dtype 在提交前明确报错，不能静默换后端或只算本地。

### A.2 mori.pg

| 拟新增 API | 契约 |
|---|---|
| `MoriBackendOptions(active_ranks, is_extension, max_group_size, …)` | 同时提供 `world_id`、稳定的 `group_key` 和初始成员 `initial_ranks`。`active_ranks` 是 PG 写入的连续 `int32` 镜像，1 表示在岗，框架只能读，改了也不会触发变更 |
| `mori.pg.get_view(pg)`、`get_active_ranks(pg)`、`get_current_epoch(pg)` | `get_view` 一次返回已提交的成员、世代、版本和放行状态。后两者是单项查询，不能用两次独立查询拼一致快照 |
| `mori.pg.get_peer_state(pg, ranks)` | 区分登记、就绪、在岗、隔离和已退出。就绪不等于在岗；本地 mask 清零也不证明对端已退出 |
| `mori.pg.join_group(pg)`、`activate_ranks(pg, ranks)`、`deactivate_ranks(pg, ranks)` | `join_group` 声明就绪；另两个保留 Mooncake 的名字，但只是向 Coordinator 提请求。由它检查、补齐后发起，也可能拒绝。实际名单以返回的 `Change` 为准，可能比 `ranks` 多。`ranks` 用组内编号 |
| `mori.pg.recover_ranks(pg, ranks)` | 兼容 SGLang 的接回入口，同样只是请求，与 `activate_ranks` 共用接纳协议。替换时必须校验新世代和旧写隔离证明 |
| 上述变更传 `async_op=True`，其他参与者用 `mori.pg.next_change(pg)` | 返回同一变更的本地 `Change` 句柄，供框架在提交和放行之间工作，见第 4 节。它不是张量通信的 `Work` |

### A.3 Elastic EP

| API | 用法 |
|---|---|
| `EpDispatchCombineOp(cfg, comm)` | 沿用构造入口，`comm` 是支持空座位的 CCO 通信器。`cfg.world_size` 按容量设置，建一次对象，预留窗口和计数器 |
| `ep.connect_ranks(ranks, activate=False)` | Prepare 时双向建连并试通，新座位仍被屏蔽 |
| `ep.update_mask_buffer(rank, masked)` | `True` 屏蔽，`False` 解除屏蔽。计划变更时按已提交视图更新，不能靠本地翻位接纳新成员 |
| `ep.disconnect_ranks(ranks)` | 退出方已屏蔽、旧操作已排空后，断开对应连接和映射 |
| `ep.dispatch(…, return_routing=True)`、`ep.combine(…, routing=handle)` | dispatch 返回路由句柄，配对的 combine 使用同一视图。切换后拒绝旧句柄 |

框架适配层的 `update_memory_buffers(num_ranks=…, …)` 对应按容量建一次 `ep`，`set_tcp_store_group(store)` 只换元数据交换用的 Store。vLLM manager 用 `stage_ep_size()` 预连接、`mask_remote_ranks()` 隔离预热、`commit_ep_size()` 提交扩缩容。

### A.4 Fault Tolerance

| API | 用法 |
|---|---|
| `EpDispatchCombineConfig(…, peer_wait_timeout_ms=…)` | 启用 FT 时设正值，限制设备等待时间。超时作废本步，不在本地摘人 |
| `ep.query_mask_buffer(out)`、`ep.any_peer_masked()` | 读本地屏蔽位（`1` 表示屏蔽）或检查是否有屏蔽。判断新故障时要排除本来就屏蔽的座位 |
| `work.wait()`、`mori.pg.get_local_success(work)`、`mori.pg.get_failed_ranks_hint(work)` | `async_op=True` 返回的 `Work` 在操作中止时由 `wait()` 报错。另可查本地成败和可疑 rank；后者不是摘除名单。名单来源见 2.3 |
| `mori.pg.begin_step(pg, …)`、`finish_step(ticket, status)` | 领取同一 forward 的执行编号，汇报本地结果，等待整步交付或作废的裁决，见第 6 节 |
| `mori.pg.sync_after_failure(pg, async_op=True)` | 经控制通道取得恢复 `Change` 或明确的重建错误。按第 4 节完成安装和放行后才算恢复 |
| `ep.recover()` | 幸存者排空并隔离旧写后，各自复位本地握手和计数，保留 mask，不等旧组的 barrier |
| `ep.clean_mask_buffer()` | 清理本地故障标记，不得解除已停用座位的屏蔽 |

vLLM manager 对应的四个钩子是 `query_fault()`、`query_active_mask()`、`clean_buffers()`、`update_mask()`。EP 接口名参考 [MORI 的节点内容错方案](https://github.com/ROCm/mori/pull/1134)，这里还要求覆盖跨节点发送、接收、`flush` 和 barrier，见第 6 节。

## 附录 B. PG 细节

![mori-pg 内部的线程、Agent 和 Coordinator，以及换进程时的身份](figures/moriplan/mp_pg_runtime.svg)

**建组。** `init_process_group(backend="mori", world_size=容量, …)`，Store 用 `wait_for_workers=False`，只等初始成员。会等空位的组合（建组后 barrier、调试包装等）启动前就拒绝。新进程带 `is_extension=True`，只读现有视图。同一个组用 `(world_id, group_key, CPU/GPU, rank_order, 实例号)` 对齐，不靠第几次 `new_group`。

**控制面。** Agent 从 Store 拿到 Coordinator 地址，建独立 TCP 会话。Coordinator 串行处理消息。断线重连要先对账，不能直接恢复发包。没确认的裁决不能丢；记录满了就停止接新工作。

### B.1 集合通信：主机 TCP，根归约

![三个 rank 求和，rank 1 单独传权重给 rank 2](figures/moriplan/mp_collective.svg)

- **收集：** 编号最小的在岗 rank 做根。消息带组、`epoch`、`seq` 和世代；根去重，并核对操作、类型和形状。
- **归约：** 根收齐后计算并发回，各 rank 先暂存，再回执。
- **交付：** 需要全员收齐才写回的（见 2.3），Coordinator 收齐回执才发 `RELEASE`，然后写回用户张量。已放行只能重发；没放行可以 `ABORT`；查不到裁决就停发。

各操作的要求（三种传输都适用）：

- **根和目标：** 必须在岗，不能自动换。
- **all_gather、gather：** 按座位输出，空位清零。对象收集由适配层先换长度再换内容，空位返回 `None`，不能反序列化零字节。
- **reduce_scatter、all_to_all：** 分片按座位排，空位长度为 0，先核对双方长度。
- **类型：** `uint8/int32/int64/bool/fp16/bf16/fp32`；低精度求和先转 FP32。缺席者不参加 MIN / MAX。
- **异步：** `Work` 持有输入、输出和暂存；`wait()` 成功才能用结果。先等 GPU 流事件再拷贝；限制在途字节数。

### B.2 点对点

- **配对：** 按组、视图、两端座位和世代、方向、`tag` 及顺序。整批先投递再等待，不能在第一个 `isend` 里等对端。
- **传输：** 写进接收方的暂存区。接收方用 `EngineKey + id` 查 `PopInboundTransferStatus()`，确认全部到达后才拷到目标并回执。
- **失败：** 通知丢失、重复或世代不符，都不交付。没确认的暂存区先隔离。
- **选路：** `SelectBackend()` 对 CPU 缓冲区会跳过 XGMI 和 FABRIC。容错先限定在能按 peer 围栏的 RDMA，不能悄悄回退。

## 附录 C. 故障细节

### C.1 整步裁决

- 每步领一个 `ticket = (world_id, group_id, epoch, step_id, attempt_id)`，空批次也要领。
- EP、`Work` 和 GPU 事件都成功，才经控制通道报 `STEP_OK`。不能用正在等故障 rank 的 `all_reduce` 来表决。
- 收齐就 `STEP_RELEASE`，失败或到期就 `STEP_ABORT`。放行后不能改判；查不到裁决就停发。
- 作废后恢复请求进度、KV 和采样状态，能重算才用新 `attempt_id` 重试。已发出的 token 不重复发。

`RELEASE` 只允许写回张量，`RESUME` 只允许新视图通信，都不代表可以发 token。

### C.2 判断谁能留下

- 设备超时要通知所有线程块一起退出。设备卡死由主机看门狗报错，不能当作已排空。
- 点对点的接收方没有请求可超时，所以 `PopPeerFailure()` 没事件不等于健康。RAS 目前也不能确认进程已退出。
- 区分单链路、整机、本地设备和控制面失联。链路恢复且旧操作能安全结束，可以原名单升 `epoch` 继续。
- 证据不足就返回 `REBUILD_REQUIRED`，不猜。

### C.3 旧写隔离

| 路径 | 怎么隔离 | 容易漏的 |
|---|---|---|
| PG 集合通信 | 关旧连接，丢旧消息 | 异步拷贝结束后才能释放暂存 |
| MORI-IO | `FenceRemoteEngine()` 返回 `Ok()` | 只 `DeregisterRemoteEngine()` 不会断开连接 |
| CCO 的 RDMA | 按 peer 断 QP，等在途写结束 | IO 的围栏管不到；要覆盖所有 comm |
| SDMA | 停止入队，核对完成信号 | 不能确认消费到哪里，队列和窗口都不能复用 |
| 同机映射 | 确认旧进程退出，或换物理内存 | 信号和计数器也要换；世代号挡不住 `atomicAdd` |

所有幸存者都确认后才提交。围栏切下的 IO 端点会一直保留，确认旧进程不能重连后再调 `UnfenceRemoteEngine()` 回收。

### C.4 原位替换

- 旧世代已隔离，才分配原座位和新世代；换新的 RuntimeUuid、`EngineKey` 和 CCO 端点。
- 跨节点时，rank 11 不用退出；停发后从旧的完整名单直接切到新的完整名单，中间不提交缺 rank 3 的名单。
- 验收时注入旧世代的回执、故障报告和迟到写，都不能影响新数据。
