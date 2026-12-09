# Fault Tolerance、Elastic EP、RAS 调研：NCCL、Mooncake、NIXL 的做法及对 MORI 的启示

日期：2026-12-08

**一段话版本**：EP 的每一步都要等所有 rank 的数据到齐，所以一个 rank 挂了，其余的都会卡死。通信库的解法是给 kernel 的等待加超时，超时后把对端在本地 mask 里屏蔽掉，之后跳过它。但超时只能说明“我没等到”，不能说明“它死了”，所以还需要一个独立的信号来确认，并让所有幸存者达成一致；这一步各家差别最大。计划内的扩缩容用的是同一个 mask，只是由框架来改。RAS 负责观测和诊断，可以提供那个独立的信号，但目前没有哪一家把它接进容错。

**怎么读**：第 1 节交代背景、概念和结论。第 2、3、4 节分别讲 Fault Tolerance、Elastic EP、RAS，每节先是一张总览图，再依次是 NCCL、Mooncake 与 NIXL、框架（vLLM / SGLang）。第 5 节是各项目在推进的 RFC、issue、PR 和评论要点。第 6 节是对 MORI 的建议。版本和对比对象见附录 A。

---

## 1. 背景、概念和结论

### 1.1 背景：要解决什么问题

MoE 模型做 expert parallelism（EP）时，expert 分散在多个 rank 上（一个 rank 是一个占着一张 GPU 的进程）。每一层 MoE 都有两次全员通信：dispatch 把 token 发到 expert 所在的 rank，combine 把结果收回来。两步都要等所有 rank 的数据到齐。

所以只要有一个 rank 挂掉或卡住，其余 rank 的 kernel 就会一直等下去，整个服务停摆，只能整体重启。由此引出三个问题，对应本文的三个主题：

1. 一个 rank 意外没了，其余的怎么不被拖死，这一步的结果怎么办？（Fault Tolerance）
2. 能不能在不停服的情况下加减 rank？（Elastic EP）
3. 怎么知道现在哪里不健康、原因是什么？（RAS）

后面会用到的几个词：

| 词 | 含义 |
|---|---|
| 通信库 | 实现 dispatch / combine 的库：Mooncake EP、NIXL EP、MORI EP。NCCL 不是 EP 库，作为参照 |
| 框架 | 调用通信库的推理引擎：vLLM、SGLang |
| 进程组（PG） | `torch.distributed` 的后端，负责 `all_reduce` 这类集合通信，也记录组里有哪些 rank |
| EPLB | 框架里的 expert 负载均衡。它带冗余 expert，成员变化后靠它把 expert 重新摆到还在的 rank 上 |
| 带外 | 不走 EP 数据通路的独立通道，例如单独的 TCP 连接 |
| 第二信号 | kernel 超时之外，用来确认对端真的死了的独立证据，例如带外心跳 |

### 1.2 三个主题的定义

| | 回答的问题 | 触发方式 | 是否改变系统行为 |
|---|---|---|---|
| **Fault Tolerance** | 一个 rank 意外挂了或卡住，其余 rank 怎么不被拖死，这一步怎么处理 | 意外，被动 | 是：退出等待、隔离故障 rank、让上层重做 |
| **Elastic EP** | EP 组的成员怎么在运行时增减 | 计划内，主动 | 是：改成员集合、改 expert 布局 |
| **RAS** | 现在哪里不健康，根因是什么 | 持续 | 否：只观测、诊断、上报 |

### 1.3 核心机制：mask

Fault Tolerance 和 Elastic EP 都建立在 mask 上，先说明它是什么。

![mask 是什么](ep_mask_concept.svg)

mask 是 EP 通信库里的一个数组，每个 rank 一位，表示“这个 rank 现在要不要参与通信”。dispatch 和 combine 的 kernel 每次都会查它：

- 某一位被屏蔽，kernel 就不向这个 rank 发 token，也不等它回数据，当它不存在。
- 没被屏蔽，就照常收发。

以 4 个 rank 为例，rank 3 被屏蔽：

```
rank:   0  1  2  3
mask:   0  0  0  1      1 表示屏蔽
```

之后 rank 0、1、2 之间照常通信，原本要发给 rank 3 上 expert 的 token 被丢掉。

谁来改这一位，决定了它是哪个主题：

| 谁改 mask | 什么时候 | 属于 |
|---|---|---|
| kernel 自己 | 等某个 rank 的数据等超时了，把它屏蔽，避免一直卡住 | Fault Tolerance |
| 框架 | 计划内加入或移除 rank：预留的空位先屏蔽，新 rank 准备好再解除；要移除的 rank 先屏蔽再断开 | Elastic EP |

RAS 不用 mask，它只观测。

有三点要记住：

- **mask 是每个 rank 各自的本地状态**，不会自动同步。rank 0 屏蔽了 rank 3，rank 1 不一定知道。让所有 rank 的 mask 一致是框架或上层的事。
- **屏蔽后结果是不完整的**。被丢掉的 token 没有 expert 处理，通信库不会报错，调用方要自己查 mask 才知道。
- **各家叫法和极性不同**。NIXL 叫 mask，1 表示屏蔽；Mooncake 叫 `active_ranks`，1 表示活跃，含义相反但是同一个东西。

NCCL 没有 mask，成员一变就新建 communicator。

### 1.4 各库的分层

![各库的分层](ep_layers.svg)

图的每一行是一层，每一列是一个库。最右一列标出这一层和哪个主题有关。

三个主题不是三层，它们和层的关系是：

| 主题 | 落在哪几层 | 在这些层里做什么 |
|---|---|---|
| Fault Tolerance | 数据面、成员与一致性、使用方，并用到存活探测 | 数据面：kernel 超时后置 mask。存活探测：确认对端真的死了。成员与一致性：让幸存者达成一致。使用方：重排 expert，重做这一步 |
| Elastic EP | 使用方、成员与一致性、数据面、传输 | 使用方：决定扩缩。成员与一致性：谁在组里。数据面：预留槽位，用 mask 表达成员。传输：连接和断开 peer |
| RAS | 只在存活探测这一层 | 观测、判断、上报；判定结果可以给 Fault Tolerance 当第二信号 |

所以 Fault Tolerance 和 Elastic EP 是两条贯穿多层的纵线，在数据面共用同一个 mask；RAS 是最下面单独的一层，不改变上面几层的行为。

各家的差别也能从图里读出来：Mooncake 的成员管理、一致性和存活探测都在它的进程组层（PG）里；NIXL 和 MORI 只有数据面，这些都留给调用方。

**Mooncake PG 是什么**。后面多次提到它，这里先交代。`mooncake-pg` 是一个 `torch.distributed` 后端，定位相当于“会处理成员变化的 NCCL”；它不是 EP 库，EP 库是 `mooncake-ep`。

- **固定座位，占座可变**：建组时按 `max_group_size` 预留 rank 槽位，谁在参与由 `active_ranks` 记录。rank 离开后槽位留空，其他 rank 不重新编号，之后可以再坐回来。
- **一个协调者**：固定在 global rank 0，没有高可用。只有它能改成员，变更以带 epoch 的视图下发给所有 rank。
- **每个进程一个 Agent**：每 1 秒向协调者发心跳，并上报本地看到的链路成败。
- **故障判定**：集合通信等某个 peer 超过 10 秒后先探活，确认不在了才记为失败并上报。协调者等 30 秒收齐各方报告，算出两两连通的健康集合，再统一摘除不在集合里的成员。

也就是说，成员管理、幸存者一致、存活探测这三件事，Mooncake 在库里做完了；NIXL 没有这一层，都留给框架。

### 1.5 三个主题的重合点

三个主题可以分开讨论，但有三处共用机制，设计时需要一起考虑：

| 重合点 | 涉及 | 说明 |
|---|---|---|
| mask | FT + Elastic | 屏蔽一个死掉的 rank 等于一次被动缩容；对预留槽位解除屏蔽等于加入。Mooncake 和 NIXL 都是同一个 mask 兼做两件事 |
| 故障 rank 重新加入 | FT + Elastic | 没有哪一家为它单独做机制，都是走扩容路径（NIXL 的断开再连接、Mooncake PG 的 `join_group`、NCCL 的 `ncclCommGrow`） |
| 判定对端是否真的死了 | FT + RAS | kernel 超时只能说明“我等不到”，不能说明“它死了”。确认需要第二个独立信号。Mooncake PG 在库内做了（超时后探活，加协调者心跳），NIXL 没有，SGLang 在框架里补了一个 |

NCCL 是把 FT 和 Elastic 合并得最彻底的：`ncclCommShrink` 既是故障恢复手段也是缩容手段。它的 RAS 则完全独立，不参与前两者。

### 1.6 结论

每个主题一条，最后一条是框架侧的现状。社区里在推进的条目见第 5 节。

1. **Fault Tolerance**
   - 通信库要做的事：等待有界、把故障暴露出来、能跳过故障 rank。Mooncake EP 和 NIXL EP 做法基本一致：kernel 接收侧超时后写本地 mask，本次调用照常返回。
   - 遗留的问题：kernel 的 mask 是单边判定，会误判慢 rank。已有四种解法：Mooncake PG 超时后先探活再标记，并由协调者统一改成员；SGLang 对 NIXL 用带外心跳确认；vLLM 取并集后停服并投票；NCCL 完全交给应用。
2. **Elastic EP**
   - Mooncake 和 NIXL 用同一组接口做到不重建：按最大规模预留、`connect_ranks` / `disconnect_ranks`、mask。差别在于 Mooncake 额外有一个进程组层（`mooncake-pg`）管理成员和集合通信，NIXL 只有 dispatch/combine。
3. **RAS**
   - NCCL 的 RAS 纯观测，不触发任何恢复。Mooncake PG 的心跳和协调者会直接改成员，观测和动作合一。NIXL EP 没有任何存活探测。
4. **框架侧的现状**
   - vLLM 的容错后端白名单是 `deepep_low_latency`、`nixl_ep`、`mooncake_ep`；SGLang 的 elastic 后端只接受 `mooncake` 和 `nixl`。Mooncake EP 和 NIXL EP 都不支持 ROCm。
   - 两个框架都把决策放在引擎外：引擎负责发现、上报和执行，外部编排器决定剔除谁、何时扩缩。
   - ROCm 上 Elastic EP 的扩缩容已进 vLLM 的 CI；EP 容错还没有任何 ROCm 后端能通过端到端测试，在途的是 vLLM #72156 / #72104 加 MORI #1134。详见 5.6。

---

## 2. Fault Tolerance

### 2.0 总览：框架和 EP 通信库怎么配合

![EP 通信的 Fault Tolerance 流程](ep_ft_flow.svg)

图分三块，上下对齐到同一组步骤：上面是 ①–⑧ 的流程，中间是各通信库在相关步骤上的做法，下面是 vLLM 和 SGLang 在 ④–⑧ 的做法。

以 rank 3 挂掉为例。分工只有一条线：①–③ 是通信库的事，④–⑧ 是框架的事。

- **通信库（①–③）**：kernel 等对端数据时带超时；超时后把本地 `mask[3]` 置 1；这次调用照常返回，之后跳过 rank 3。mask 只在本 rank，不会通知别的 rank。返回的结果是幸存 expert 的加权和，没有错误码。
- **框架（④–⑧）**：每步查 mask 发现变化；用不走数据面的第二信号确认 rank 3 真的死了；让幸存者达成一致；屏蔽故障 rank、清 buffer、把它的 expert 重排到存活的 rank；重做出故障的这一步。
- **⑤ 不能省**：kernel 超时只说明“我没等到”，不说明“它死了”。只是卡了几秒的 rank 醒来后会继续跑，而别的 rank 已经不认它的数据，两边都会算错。
- **⑧ 不能省**：③ 返回的是不完整的结果，通信库不会报错，只有框架查了 mask 才知道。

下表是图中“通信库的对比”的文字版，按环节列出各家在通信库这一侧的做法：

| 环节 | NCCL | Mooncake EP | NIXL EP |
|---|---|---|---|
| 让 kernel 不无限等 | 主机置 abort 标志 | kernel 接收侧超时 | kernel 接收侧超时 |
| 把故障告知上层 | 轮询 `ncclCommGetAsyncError` | 读 `active_ranks` / mask | 轮询 `query_mask_buffer` |
| 判定谁死了 | 应用 | PG：超时后探活，协调者裁决 | 无（各 rank 自判） |
| 幸存者一致 | 应用 | PG 协调者（rank 0） | 调用方 |
| 这一步怎么办 | 集合通信失败 | 静默丢 token | 静默丢 token |

“判定谁死了”这一步各家差别最大，下图把四种做法并排列出。通信库一侧的细节见 2.1 和 2.2，框架补的部分见 2.3 和 2.4：

![谁来确认 rank 真的死了](ep_ft_judge.svg)

### 2.1 NCCL

![NCCL 的故障处理](ep_ft_nccl.svg)

**kernel 内没有超时，靠主机置位的 abort 标志退出。**

- 标志有两份：`abortFlag`（主机内存）和 `abortFlagDev`（host-pinned，指针传给 kernel）（`src/include/comm.h:715-719`，`src/init.cc:3008`）。
- 每个等待对端的循环调用 `checkAbort`，每 10000 次自旋读一次（`src/device/primitives.h:16, 154-164`）：

  ```c
  if (++spins < NCCL_SPINS_BEFORE_CHECK_ABORT) return 0;
  spins = 0;
  int abort = *ncclShmem.comm.abortFlag;
  if (abort) { ncclShmem.aborted = abort; ... }
  ```

- abort 后拷贝长度强制为 0，主循环退出（`src/device/prims_simple.h:232`，`src/device/common.h:481`）。
- proxy 线程遇到传输错误只写 `asyncResult`，不置 abort 标志（`src/proxy.cc:983-987`）。所以 kernel 会一直自旋到应用轮询到错误并调用 abort 或 shrink。
- 例外：较新的 device API（GIN、LSA barrier）有可选的调用方传入的 `timeoutCycles`，超时返回 `ncclTimeout`（`src/include/nccl_device/impl/gin__funcs.h:85-103`）。

**故障发现全靠应用轮询。**

- `ncclCommGetAsyncError` 是唯一的错误通道（`src/init.cc:4085-4110`）。
- IB 上对端死亡要等 RC 重试耗尽：`NCCL_IB_TIMEOUT=20`、`NCCL_IB_RETRY_CNT=7`，文档给出约 30 秒（`src/transport/net_ib/connect.cc:26-34`）。
- IB 端口级 failover（`NCCL_IB_RESILIENCY_PORT_FAILOVER`，默认关）只处理链路故障，不处理 peer 死亡（`src/transport/net_ib/p2p_resiliency.cc:13-50`）。
- 用户手册的示例依赖应用自己实现的 `checkTimeout()` 和 `reportErrorGlobally()`（`docs/userguide/source/usage/communicators.rst:484-512`）。

**恢复**：全体幸存者以相同的排除列表调用 `ncclCommShrink(..., NCCL_SHRINK_ABORT)`，得到新 communicator。机制细节见 3.1。

### 2.2 Mooncake EP 与 NIXL EP

两者的 kernel 行为几乎相同，都沿用 DeepEP 低延迟 kernel 的协议（NIXL 的文件头有 DeepSeek 版权声明，`examples/device/ep/csrc/kernels/nixl_ep_ll.cu:2-5`；Mooncake 文档写的是 “follows the DeepEP low-latency programming model”，`docs/source/design/mooncake-ep.md:4-5`）。差别在 kernel 之外。

![kernel 超时加本地 mask](ep_ft_mask.svg)

**kernel 内的检测与处理**

| | Mooncake EP | NIXL EP |
|---|---|---|
| 有界的等待 | dispatch 接收、combine 接收、barrier（`mooncake-ep/include/mooncake_ep_dispatch.cuh:495-510`，`mooncake_ep_combine.cuh:289-299`，`mooncake-ep/src/mooncake_ep_kernel.cu:382-389`） | dispatch 接收、combine 接收、barrier（`nixl_ep_ll.cu:317-324, 849-856, 1160-1171`） |
| 无界的等待 | 本 GPU 内的计数器自旋 | 本 GPU 内的自旋（`nixl_ep_ll.cu:264, 816`）；发送侧 `nixlPut` 没有超时 |
| 计时 | `clock64()`，主机用 `cudaDevAttrClockRate` 换算 | 同左 |
| 超时如何给定 | legacy：每次调用传 `timeout_us`，`-1` 表示永远等；elastic：`create_elastic(timeout_ms=30000)`，不接受负值 | `Buffer(timeout_ms=30_000)`，构造时定，之后无 setter |
| 是否编进 kernel | 否，运行时参数 | 否，运行时参数 |
| 超时后 | 写 `active_ranks[src] = 0`，不打印，不 trap | `printf` 警告，然后 `atomicExch(mask_buffer_ptr + src, 1)`，不 trap |
| mask 的极性和归属 | `active_ranks`，1 表示活跃；legacy 模式下张量由调用方持有 | mask，1 表示屏蔽；库内私有分配 |
| mask 是否传播 | 否，每个 rank 本地 | 否，每个 rank 本地 |

Mooncake elastic 模式的 mask API 只是同一个 `active_ranks` 数组取反后的视图（`mooncake_ep_kernel.cu:347`）。

**对被屏蔽 rank 的行为**（两者一致）

| 位置 | 行为 |
|---|---|
| dispatch 发送 | 跳过 token 写入和计数信号 |
| dispatch 接收 | 不等待，按 0 个 token |
| combine 发送 | 跳过数据和完成标志 |
| combine 接收 | 不等待；归约时跳过 owner 已屏蔽的 top-k 项 |
| barrier | 跳过已屏蔽的 rank，超时则屏蔽对端 |

调用方拿到的是只含幸存 expert 的加权和，不重新归一化，不是 NaN，没有错误码。两边的测试都是按这个预期断言的（Mooncake `python/tests/ep/test_ep_grid.py:111-116`；NIXL `examples/device/ep/tests/elastic/elastic.py:359-387`）。

**kernel 之外：这是两者的主要差别**

| | Mooncake | NIXL |
|---|---|---|
| EP 库自己是否协调各 rank 的 mask | 否。文档：“Integrations should propagate health updates”（`mooncake-ep.md:283-286`） | 否。主机侧的活跃状态和设备 mask 可以不一致（`nixl_ep.hpp:115-117`） |
| 是否有配套的成员管理层 | 有，`mooncake-pg` | 无 |
| 误判防护 | PG：集合通信超时（默认 10 秒）后先 `probePeerAliveByID`，不是 Alive 才 `markFailed`（`mooncake-pg/src/mooncake_worker_thread.cpp:659-669`） | 无，mask 置位即视为故障 |
| 谁改成员 | PG 协调者（rank 0）在 30 秒窗口内汇总各方上报，再统一摘除成员并更新 `active_ranks` 及其设备镜像（`:820-827`） | 调用方 |
| 故障注入测试 | 有：rank 在 dispatch 前或 dispatch 与 combine 之间退出（`test_ep_grid.py:130-167, 352-392`）；PG 有 LD_PRELOAD 链路故障注入 | 有：rank 在 dispatch 中自杀，幸存者核对 mask 后断开（`tests/elastic/elastic.py:205-212, 592-617`），在 CI 中运行 |

Mooncake PG 的协调者不是高可用的，固定在 rank 0（`docs/source/design/mooncake-backend-pg.md:218`）。

**各自的限制**

- Mooncake：不支持 HIP，`update_memory_buffers` 显式拒绝 `torch.version.hip`（`python/mooncake/mooncake_ep_buffer.py:265-275`）；elastic `Buffer` 只支持 CUDA 和 XPU；不支持 zero-copy combine。支持的后端是 CUDA、MUSA、MACA、Intel XPU。
- NIXL：只支持 CUDA，要求 SM90+；hidden size 是编译期固定列表；top-k 不超过 16；只有两个 buffer，最多同时持有两个 kernel 的结果；UCX 错误处理是关闭的（`ucx_error_handling_mode = "none"`，`nixl_ep.cpp:981`）。

### 2.3 vLLM

跟踪 RFC 是 [#27866](https://github.com/vllm-project/vllm/issues/27866)，下面描述的实现来自 #43637、#44428、#46370、#50265（见 5.1）。

**后端契约**（`vllm/distributed/device_communicators/base_device_communicator.py:111-141`）：`query_active_mask()`、`query_fault()`、`clean_buffers()`、`update_mask()`。

- 白名单 `FT_BACKEND_SET = {"deepep_low_latency", "nixl_ep", "mooncake_ep"}`，其它后端启动时报错（`vllm/v1/worker/sentinel/gpu_worker_sentinel.py:48, 92-96`）。其中 `deepep_low_latency` 依赖的 mask API 在 DeepEP 上游已不存在。
- `MoriAll2AllManager`、`MoriEPv2All2AllManager`、`DeepEPV2All2AllManager` 都没实现这四个方法（`all2all.py:968, 1123, 1222`）。
- vLLM 对 Mooncake 用的是 elastic 模式（`Buffer.create_elastic` 加 mask API），不经过 `mooncake-pg`（`mooncake_ep.py:55-100`）。所以 Mooncake PG 的探活和协调者在 vLLM 里没有被用到。
- `clean_buffers()` 的注释说明了为什么要清 RDMA buffer：撞上死 peer 或超时的 dispatch/combine 会留下写了一半或过期的 token。

**发现**：每步算 `query_fault()`，为真则抛 `RuntimeError("Fault detected in EP all2all communication...")`（`vllm/v1/worker/gpu/async_utils.py:148, 251-257`）。

**处理流程**（`vllm/v1/fault_tolerance/engine_core_sentinel.py`）：

1. `on_fault`：清掉可能被写脏的 KV block；在跑的请求按策略抢占重算或中止；状态置 DIAGNOSING（`:142-195`）。
2. `_query_mask`：对所有 worker 的 mask 取并集，“A rank is excluded if any worker suspects it”（`:296-307`）。状态变 UNHEALTHY。
3. 等外部通过 `POST /v1/fault_tolerance/apply` 下发 `retry` 或 `scale_down`（`vllm/v1/fault_tolerance/utils.py:10`）。vLLM 不自己决定剔除谁。
4. `_recover_and_vote`：重建引擎组，下发命令，幸存引擎在重建的 DP 组上 `all_reduce(MIN)` 投票，一起提交或一起失败（`:469-511`）。

**worker 侧**（`gpu_worker_sentinel.py`）：

- `retry`：`clean_buffers()`，重建各 gloo 组，再对累计死亡集合重放 `update_mask(rank, True)`（`:134-187`）。
- `scale_down`：要求 EPLB 且 `num_redundant_experts > 0`；先 `retry`，再重新分配 expert 布局并从磁盘加载缺失的 expert（`:189-281`）。

**防误判**：CPU 侧 gloo 超时要进入稳态后才启用，因为各 rank 启动不齐会误触发（`vllm/config/parallel.py:871-880`）。

**在途的改动**（见 5.1）：`--all2all-timeout-seconds` 统一设置 kernel 超时（#69792，接近合入）；缩容恢复之后补回容量（#68379，草稿）；ROCm 走 MoRI 的容错（#72104，草稿）。

### 2.4 SGLang

SGLang 的容错只在 `mooncake` 和 `nixl` 两个 elastic 后端上（`python/sglang/srt/arg_groups/fields/exec_.py:1118-1122`）。两条路径的差别正好对应 2.2 里两个库的差别。

下面是 main 上已有的行为。另有一个独立的容错框架在评审中（PR #40078，watchdog 心跳加 `/v1/fault_tolerance/*` 接口，形态接近 vLLM 的 sentinel），尚未合入，见 5.2。

**Mooncake 路径：依赖库**

- 同一个 `active_ranks` 张量既交给 Mooncake 的进程组后端，也随每次 `dispatch/combine(..., active_ranks, timeout_us)` 传入。`timeout_us` 为 10 秒，首次执行传 -1（`layers/moe/token_dispatcher/mooncake.py:165-166, 234-285`）。
- 判定和成员变更由 Mooncake PG 完成，SGLang 只读结果。

**NIXL 路径：框架自己补判定**（`layers/moe/token_dispatcher/nixl.py:103-198`）

- forward 之后由主机轮询传输层的 mask，间隔 1 秒。
- 被标记的 rank 只是嫌疑。再读 TCP store 上的心跳计数，心跳 10 秒没变才剔除；心跳还在就保留。注释：“Both sides of a stall mark each other, so a mark alone would partition the cohort.”
- 被标记的 rank 达到半数时一个都不剔除，认为是本 rank 自己的传输有问题。
- 成员宽度变化后 30 秒内不读 mask，到点先清一次，因为建连期间的标记是锁存的。
- 本 rank 自己停顿超过 10 秒则丢弃已有的心跳观测。
- 这条路径只会把 rank 从活跃集合里清掉，不会自动加回来；重新接纳要走伸缩路径。

**发现故障后怎么处理这一步**（两条路径相同；`elastic_ep/elastic_ep.py:1391-1417`，`model_executor/model_runner.py:2160-2164, 2872-2880`）：

- 每次 forward 后比较 `active_ranks` 和上次快照，有变化就 `eplb_manager.rebalance()` 并重跑这次 forward。
- 发现被清掉的是自己的 bit 则不参与，等待恢复。

**一致性**：

- 全员表决走 TCP store 而不是设备上的 `all_reduce(MIN)`，后者会把已离开的槽位读成反对票。超时让整轮中止并递增 epoch（`elastic_ep.py:1133-1180`）。
- barrier 带 cycle id，失败后重置并让所有 rank 重新读取（`:701-727`）。

---

## 3. Elastic EP

### 3.0 总览：运行时怎么加入一个 rank

![Elastic EP 流程](ep_elastic_flow.svg)

图的结构和 2.0 的图相同：上面是 ①–⑧ 的流程，中间是各通信库在相关步骤上的做法，下面是 vLLM 和 SGLang 的做法。

以扩容为例。Mooncake EP 和 NIXL EP 走的是图中这条路，三件事让现有 rank 的数据面不中断：

- **按最大规模预留（①）**：启动时就按最大 rank 数分配 buffer 和 kernel 的循环上界，空槽位预先屏蔽。之后加入 rank 不需要重建 buffer，也不需要重编译 kernel。
- **先连接后激活（④ 和 ⑥ 分开）**：新 rank 先以屏蔽状态连进来，现有 rank 不向它发 token。等所有 rank 都连好，再在提交点 ⑤ 一起解除屏蔽。这样不会出现一部分 rank 认为它已加入、另一部分认为没有的中间状态。
- **成员变化靠 mask 表达**：缩容是反向过程（先屏蔽再断开）；故障 rank 重新加入走的也是这条路。这里用的 mask 和 Fault Tolerance 用的是同一个，所以两个主题在通信库里共用一套接口。

NCCL 走另一条路：communicator 不可变，每次成员变化都新建一个。下图把两种模型放在一起：

![成员变化的两种模型](ep_elastic_models.svg)

成员变化有三种：缩容、扩容、故障 rank 重新加入。下表是图中“通信库的对比”的文字版：

| | 缩容 | 扩容 | 故障 rank 重新加入 | 是否重建数据面 |
|---|---|---|---|---|
| NCCL | `ncclCommShrink` | `ncclCommGrow` | 走 grow | 是，每次新建 communicator |
| Mooncake | `disconnect_ranks`；PG `deactivate_ranks` | `connect_ranks`；PG `join_group` + `recover_ranks` | PG `join_group`，支持原地重新加入 | 否 |
| NIXL | `disconnect_ranks` | `connect_ranks` | 断开后用同一 rank 号重新连接 | 否 |

### 3.1 NCCL：communicator 不可变，变化即新建

**`ncclCommShrink`**（2.27.3，`src/init.cc:3804-3830`）

- 实现是“成员集合在本地计算的 `ncclCommSplit`”。
- 不做一致性协商：split 会在父环上 allgather 对齐成员，shrink 跳过。`getParentRanks` 在本地跳过被排除的 rank 并压紧编号（`src/init.cc:2213-2227`）。每个幸存者必须传入相同的排除列表。
- 不联系死掉的 rank，只和新的前后邻居交换环连接信息（`src/bootstrap.cc:987-1017`）。
- `NCCL_SHRINK_ABORT`：置 abort 标志，等 kernel 退出，再清标志。`NCCL_SHRINK_DEFAULT` 要求父 communicator 上没有未完成操作（`docs/userguide/source/api/comms.rst:134`）。
- 重建范围：新的 comm 结构、bootstrap 环、peerInfo、拓扑、通道、全部传输连接（`src/init.cc:2320`）。资源共享默认关闭（`src/init.cc:3720-3722, 2900`）。
- 必须由新 communicator 的全部成员集体调用（`comms.rst:127-128`）。

**`ncclCommRevoke`**（2.28.7，`src/init.cc:3518-3576`）

- 置 abort 标志和 `revokedFlag`，停掉 proxy 线程，再清标志。
- 之后新的集合通信返回 `ncclInvalidUsage`；允许 destroy、split、shrink。
- 与 `ncclCommAbort` 的区别：abort 释放全部资源，revoke 只静默并保留资源供之后的 shrink 使用。

**`ncclCommGrow`**（2.29.2，`src/init.cc:3832-4025`）

- 一个现有 rank 调用 `ncclCommGetUniqueId` 充当协调者，id 一次性使用，由应用带外发给新 rank（`src/nccl.h.in:348-363`）。
- 现有 rank 调用 `ncclCommGrow(comm, nRanks, NULL, -1, ...)`，编号不变；新 rank 调用 `ncclCommGrow(NULL, nRanks, &id, rank, ...)`，编号在父规模之后。
- 所有人分配新 comm 并跑完整的 `initTransportsRank`，数据面没有复用。
- 父 communicator 上不能有未完成操作，grow 后应销毁父 communicator（`comms.rst:147, 173-174`）。

**特点**：语义干净，不存在“部分 rank 认为 X 已死”的状态被数据面使用。代价是每次变化都重建传输层。代码和博客都没给出耗时数字。

### 3.2 Mooncake 与 NIXL

两者的 elastic 接口同名同参。Mooncake 没有在文档里声明与 NIXL 兼容，但它对未实现的参数报的错是 “Mooncake EP does not implement NIXL round_scale” 和 “...the NIXL LogFMT combine format”（`python/mooncake/mooncake_ep_buffer.py:960, 1266`），说明这套接口是照着 NIXL 的签名做的。

**接口**

| | Mooncake `Buffer`（elastic 模式） | NIXL `nixl_ep.Buffer` |
|---|---|---|
| 创建 | `Buffer.create_elastic(rank, tcp_store_group, timeout_ms=30000, metadata_timeout_ms=300000, ...)` | `Buffer(rank, tcp_store_group, timeout_ms=30_000, ...)` |
| 定容量 | `update_memory_buffers(num_ranks, num_experts_per_rank, num_rdma_bytes)` | 同名同参，只能调用一次（`nixl_ep.cpp:209-217`） |
| 连接 | `connect_ranks(remote_ranks, activate=True)` | 同 |
| 断开 | `disconnect_ranks(remote_ranks)` | 同，且隐式屏蔽该 rank（`nixl_ep.cpp:534-539`） |
| mask | `update_mask_buffer` / `query_mask_buffer` / `clean_mask_buffer` | 同 |
| 其它 | `barrier()`、`set_tcp_store_group` | `barrier()` |

Mooncake 还保留一套 legacy 接口（SGLang 用的）：`Buffer(group, num_ep_buffer_bytes)` 依附于进程组，每次调用传 `active_ranks` 和 `timeout_us`，成员变化后调 `update_ep_member()`。

**内部做法**

| | Mooncake | NIXL |
|---|---|---|
| 预留 | buffer 按容量 rank 数分配；QP 为所有容量槽位预先创建（`mooncake-ep/src/mooncake_ep_buffer.cpp:137`） | 布局始终按 `max_num_ranks` 构建；未连接的槽位初始即屏蔽（`nixl_ep.cpp:298-299, 593-594`） |
| 元数据交换 | TCPStore，键 `MOONCAKE_EP/{src}/{dst}`，交换后删除（`python/mooncake/mooncake_ep_tcpstore.py:79-95`） | TCPStore，键 `NIXL_EP/{rank}`；或 etcd（`nixl_ep/buffer.py:452-468`） |
| 连接一个 peer | 只重置并连接该 peer 的 QP 切片（`mooncake_ep_buffer.cpp:379-411, 467-523`） | `loadRemoteMD` 加内存视图；端点创建在 NIXL/UCX 内部 |
| 生效时机 | `update_mask_buffer(rank, False)` 时提交：设备同步，发布 P2P 槽位，清零 barrier 计数（`:583-628`） | 下一次 `update_mask_buffer` / `clean_mask_buffer` 时提交：设备同步，替换视图（`nixl_ep.cpp:906-922`） |
| `activate=False` | 连上但保持屏蔽，之后显式解除 | 同 |
| 断开 | 设备同步，屏蔽，QP 置零，解除 P2P 映射，清 barrier 字 | 屏蔽，重排视图并提交，`invalidateRemoteMD` |
| 并发要求 | 调用方串行化 connect / disconnect | `connect_ranks` 可与 dispatch / combine 并发（`buffer.py:477-479`） |
| 传输 | 节点间 IBGDA，节点内 CUDA-IPC / NVLink | NIXL 设备 API 经 UCX：有指针走 NVLink 直接读写，否则 RDMA |

**CUDA graph 能否保留**

成员变化后要想不重新捕获 graph，kernel 的输入位置和形状就不能变。两个库都做到了这一点，但框架的开放程度不同：vLLM 对两者都保留 graph（见 3.3），SGLang 只对 NIXL 开放。

- NIXL：kernel 是预编译的，成员变化不重编译。与成员相关的输入都在固定的设备指针后面（mask、内存视图表、按最大容量的布局）。dispatch 的宽度可以取当前活跃上界到容量之间的任意值，通过 `num_experts` 参数给定（`nixl_ep.cpp:236-256`）。
- Mooncake：elastic 模式同样有 `num_experts` 选择每次调用的 rank 上界（`mooncake_ep_buffer.cpp:746-755`）。但 SGLang 的 `--elastic-ep-reuse-cuda-graph` 只接受 NIXL（`sglang/.../arg_groups/parallel_hook.py:681-696`）。

**故障 rank 重新加入**

| | Mooncake | NIXL |
|---|---|---|
| 机制 | `mooncake-pg`：固定的 rank 槽位加 `active_ranks`，rank 0 上有协调者 | 幸存者 `disconnect_ranks([r])` 之后 `connect_ranks([r])`，新进程复用 rank 号 |
| 加入方 | `join_group`：静默，排空任务，重新发布端点，等待被激活，最长 300 秒（`mooncake-pg/src/mooncake_communicator.cpp:1721-1762`） | 新建 Buffer 后 `connect_ranks` |
| 幸存方 | `get_peer_state` 查看是否可激活；`recover_ranks` 向协调者提议激活 | `connect_ranks` 会清零该 rank 的 barrier 计数并解除屏蔽（`nixl_ep.cpp:500-501`） |
| 集合通信 | PG 的集合通信跳过非活跃 rank（`mooncake_worker_thread.cpp:606, 644`） | 没有集合通信层 |
| 状态再同步 | PG 负责 | dispatch / combine 标志不需要再同步（每次调用清理下一个 buffer） |
| 已知问题 | 协调者单点 | 测试在断开后 sleep 5 秒，以避开元数据失效和重新加入之间的竞争（`tests/elastic/elastic.py:570-572, 617`） |

**一句话的差别**：两者的 EP 数据面接口相同。Mooncake 多一个进程组层，把成员、集合通信、重新加入都管了，接入方必须用它的进程组；NIXL 只有 dispatch / combine，成员协调全部留给调用方，但也因此耦合更少。

### 3.3 vLLM

- 入口 `POST /scale_elastic_ep`。要求 EPLB，不支持 PP（`vllm/config/parallel.py:1232-1245`）。
- 状态机分现有引擎和新引擎两侧，扩容和缩容各有一个会阻塞 forward 的提交阶段（`vllm/distributed/elastic_ep/elastic_state.py:35-58`）。
- 只有 `nixl_ep` 和 `mooncake_ep` 能在成员变化时保留 MoE kernel 和 CUDA graph（`elastic_execute.py:71-77`）。其它后端要重建。
- 对这两个后端的用法完全相同（`mooncake_ep.py:55-160`，`all2all.py:441-590`）：
  - buffer 按 `elastic_ep_max_dp_size` 对应的最大 rank 数分配。
  - `stage_ep_size()`：扩容时先 `connect_ranks(..., activate=False)`。
  - `commit_ep_size()`：缩容在这里才 `disconnect_ranks`；扩容在这里解除屏蔽。
  - 预热时 `mask_remote_ranks()` 把所有远端 rank 临时屏蔽，本 rank 单独跑 dummy forward 重新捕获 CUDA graph。

### 3.4 SGLang

- **状态**：`active_ranks` 按 `--max-ep-size` 预留，预留槽位在对应 rank 加入前保持非活跃（`elastic_ep/elastic_ep.py:134-170`）。
- **扩容**：新 rank 以 `--elastic-ep-join-mode scale` 加 `--elastic-ep-join-rank-offset` 追加在末尾。等待加入有 `--elastic-ep-scale-timeout`，超时则回退到已协调好的宽度（`model_executor/model_runner.py:2718-2730, 2792-2800`）。
- **缩容**：独立状态机（`elastic_ep/scale_down_*.py`）。幸存者各自按确定性规则修复 expert 映射，不交换映射（`elastic_ep/expert_map_repair.py:1-2`）。
- **故障 rank 重新加入**：只有 Mooncake 后端支持，“nixl only reports the fault”（`model_runner.py:2770-2783`）。走的是 Mooncake PG 的 `join_group` / `get_peer_state` / `recover_ranks`，之后刷新 EP 成员、从健康 rank 广播 expert 位置、重置 barrier（`elastic_ep.py:1210-1325`，`model_runner.py:2901-2916`）。NIXL 库本身支持断开后重连，但 SGLang 没有用它做故障恢复。
- **a2a 后端的限制**：扩容目前要求 a2a 是 NIXL、进程组是 Mooncake。让 Mooncake EP 也能扩容的 PR #47859 在评审中，合入后它仍不支持缩容和 recover（见 5.2）。
- **CUDA graph 复用**：只有 NIXL 支持（`arg_groups/parallel_hook.py:681-696`，`nixl.py:250-275, 384-390`）。
- **限制**：PP 必须为 1；运行时伸缩不支持 `--enable-elastic-expert-backup`、Ray 和多 tokenizer worker（`parallel_hook.py:622, 753-765`）。
- **效果**（LMSYS 博客，2026-03，讲的是故障恢复）：256 个冗余 expert 时可容忍最多 16 个 rank 故障，恢复约 6-7 秒，对比整体重启 2-3 分钟。

---

## 4. RAS

### 4.0 总览：从证据到诊断

![RAS 流程](ep_ras_flow.svg)

图的结构和 2.0 的图相同：上面是 ①–⑦ 的流程，中间是各通信库的做法，下面是框架自己做的部分。

RAS 在后台持续运行，走独立的带外链路，不在数据通路上。

- **证据有两个来源（①②）**：带外心跳说明对端进程和带外网络还在；数据面留下的痕迹（kernel 的进度计数、传输层错误、EP 等待超时）说明数据通路是否在前进。
- **判断要组合多种证据（③–⑤）**：单一信号会误判。心跳停了可能只是带外网络断了，进度停了可能只是在等别的 rank。
- **①–⑥ 只观测，不改变数据面的行为**。⑦ 是 RAS 和 Fault Tolerance 的交点：RAS 的判定可以当作 2.0 图里步骤 ⑤ 要的第二信号。
- **各家差别最大的是 ⑦**：NCCL 止步于 ⑥，应用拿不到 RAS 的判定；Mooncake PG 的协调者直接据此摘除成员，但协调者是单点；NIXL EP 没有 RAS，SGLang 在框架里自己补了心跳。

下表是图中“通信库的对比”的文字版：

| | 心跳 / 存活探测 | 进度观测 | 诊断 | 是否驱动动作 |
|---|---|---|---|---|
| NCCL RAS | 带外 TCP 保活环 | GPU 进度计数器（默认关） | 配置一致性检查（初始化时或按需）；`ncclras` 客户端 | 否 |
| Mooncake | PG：agent 到协调者的心跳；传输层探活 | 无 | 链路事件上报 | 是，协调者据此摘除成员 |
| NIXL EP | 无 | 每个来源的等待周期统计 | 超时时的 `printf` | 否 |

三种结构画出来是这样：

![存活探测的三种结构](ep_ras_arch.svg)

### 4.1 NCCL：纯观测

- 每进程一个线程，带外 TCP 保活环，从 2.24 起默认开启。
- 定时器（`src/ras/ras_internal.h:215-249`，统一乘 `NCCL_RAS_TIMEOUT_FACTOR`）：

  | 定时器 | 值 |
  |---|---|
  | 保活间隔 | 1 s |
  | 告警 | 5 s |
  | socket 判定卡死 | 20 s |
  | peer 判定死亡 | 60 s |

- 判定死亡后广播 `RAS_BC_DEADPEER`，更新死亡列表，向 `ncclras` 客户端发 `PEER_DEAD` 事件（`src/ras/rasnet.cc:246-262`，`src/ras/peers.cc:807-826`）。
- **不触发任何恢复**：`src/ras/` 下没有代码写 abort 标志或 `asyncResult`，也没有进程内回调或查询 API（`src/include/ras.h:22-25`）。应用拿不到 RAS 的判定结果，除非自己去连 `localhost:28028`。
- **进度计数器**（2.32 新增，默认关）：kernel 把每通道完成计数写进 GPU 内存，每 GPU 一个主机线程用 DMA 拷到主机镜像，1 秒轮询，5 秒判陈旧。陈旧时只打 INFO 日志（`src/ras/progress_monitor.cc:25-27, 144-151`）。
- **诊断**是配置和硬件状态的一致性检查（GPU 型号、驱动版本、ECC、Xid、NVLink、环境变量、PCI 配置），不走 NCCL 的数据通路。可以在 communicator 初始化时跑（`NCCL_RUN_RAS_DIAGNOSTICS=1`，默认关），也可以运行中用 `ncclras -D` 按需触发。

**输出长什么样**（节选自 [NCCL 用户手册的 RAS 一节](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)，`[...]` 是我省略的部分）

状态查询（`ncclras`）。一个进程失联 60 秒后被判死：

```
Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors
    #  in group  per comm  per node  per comm  in group
    0         1         4       7-8        32        32   RUNNING  INCOMPLETE

Errors
======

DEAD
  1 job process is considered dead (unreachable via the RAS network)
  Process 3487984 on node 172.16.64.213 managing GPU 5

#0-0 (cf264af53edbe986) INCOMPLETE
  Missing communicator data from 1 rank
  The missing rank: 21
```

监控模式（`ncclras -m`，2.29 起）。同样的事件以一行推送：

```
[2025-12-19 13:07:07] PEER_DEAD: Process 1524345 on node 172.16.64.245 managing GPU 1
```

诊断（`ncclras -D`）：

```
node042:12345 NCCL DIAG === RAS Diagnostics ===
node042:12345 NCCL DIAG [OK]   ECC: no uncorrected volatile errors across 8 ranks in comm 0x1234
node042:12345 NCCL DIAG [OK]   Xid/SXid: no events requiring immediate attention across 2 hosts
[...]
node042:12345 NCCL DIAG RAS diagnostics completed in 12.3 ms across 8 RAS peers
```

三种输出回答的都是“谁不见了”和“配置是否一致”，没有一种给出根因。文本和 JSON（2.28.7 起）两种格式都有；JSON 是原始数据的转储，分析留给使用方。

### 4.2 Mooncake 与 NIXL

| | Mooncake | NIXL EP |
|---|---|---|
| EP 库内 | 无，检测完全靠数据面超时 | 无，同左 |
| 心跳 | PG：agent 每 1 秒向协调者心跳（`mooncake-pg/include/control_plane/agent_host.h:130`） | 无 |
| 心跳超时的后果 | 30 秒后该 rank 置 Offline，在开启 `auto_deactivate` 的组里被自动摘除（`mooncake-pg/src/control_plane/coordinator.cpp:803-810, 907-937`） | 不适用 |
| 探活 | 集合通信超时后 `probePeerAliveByID`（`mooncake_worker_thread.cpp:659-669`） | 无；`barrier()` 可当作按需探测 |
| 上报 | worker 把故障 rank 提示和链路事件发给协调者，协调者在 30 秒窗口内汇总 | 只有每个来源的等待周期累计（`nixl_ep_ll.cu:349-350, 868-870`） |
| 可调 | `set_collective_timeout_us`、`set_p2p_timeout_us`、`set_fault_reconciliation_window_us`（`mooncake-pg/torch/src/pg_py.cpp:265-289`） | 无 |

Mooncake PG 的这一套不叫 RAS，但承担了存活判定的职责，并且直接驱动成员变更。它没有根因诊断，也不区分进程退出、链路故障和 GPU 卡死。

### 4.3 框架侧

- **SGLang**：每个 rank 在 TCP store 上递增心跳计数（`elastic_ep/elastic_ep.py:1100-1130`），只在 NIXL 路径的故障判定里被读取。这是为了补 NIXL 没有存活探测的缺口；Mooncake 路径不需要它。
- **vLLM**：引擎有健康状态机（HEALTHY / DIAGNOSING / UNHEALTHY / DEAD）并推给客户端（`vllm/v1/fault_tolerance/engine_core_sentinel.py:142-195, 280-295`），`query_mask` 可供外部查询。没有独立的心跳。

两个框架都没有根因诊断。

在途的条目（见 5.1、5.2）：vLLM 有 GPU 故障分类（#66650 / #71460，含 ROCm 实现）和按 rank 的健康指标（#55915），都未合入；SGLang 的 #40078 带一个每节点的 watchdog 心跳，未合入。

---

## 5. 社区动态：在推进的 RFC、issue 和 PR

本节只列 2026-12-08 仍在推进的条目（open 且近期有更新，或近期已合入），每个项目末尾单列已关闭或被取代的条目，避免引用到过时的讨论。

状态和日期：带 ✓ 的条目当天用 GitHub API 核对过。评论要点来自页面摘要，不是逐字引用，引用前应回原页面核对。

### 5.1 vLLM

**主线**：容错由 fangyuchu 的 sentinel 方案落地，Elastic EP 由 itayalroy 以 `nixl_ep` 为第一后端推进。两者都把决策交给外部编排器。

| 条目 | 状态 | 主题 | 内容 | 评论要点 |
|---|---|---|---|---|
| RFC [#27866](https://github.com/vllm-project/vllm/issues/27866) Internal Process-level Fault Tolerance ✓ | open，2026-11-06 重新打开并挂上 PR 清单 | FT | 当前的跟踪 RFC。定义 pause / retry / scale_down 和 `/fault_tolerance/status`、`/apply`。三个里程碑：暂停并上报、靠缩容隔离、生产加固 | 前两个里程碑已通过 #44428、#46370 合入 |
| PR [#43637](https://github.com/vllm-project/vllm/pull/43637)、[#44428](https://github.com/vllm-project/vllm/pull/44428)、[#46370](https://github.com/vllm-project/vllm/pull/46370) ✓、[#50265](https://github.com/vllm-project/vllm/pull/50265) | 已合入（2026-06 至 2026-11） | FT | 依次是：查 mask 发现故障并阻止错误输出；sentinel 框架；靠缩容恢复；恢复后续跑未完成的请求 | #43637 上有人要求支持 DeepEP V2，作者答复 V2 后端本身没有容错。#46370 报告发现约 30 秒，恢复约 1 秒 |
| PR [#69792](https://github.com/vllm-project/vllm/pull/69792) `--all2all-timeout-seconds` ✓ | open，两个批准 | FT | 统一设置 all2all kernel 超时。对 `nixl_ep` 是屏蔽对端，对 `deepep_v2` 是 trap | 接近合入 |
| PR [#68379](https://github.com/vllm-project/vllm/pull/68379) Fault tolerant scale up ✓ | open，草稿 | FT + Elastic | 缩容恢复之后把容量补回来，也就是故障 rank 重新加入的那一半 | 尚未做 GPU 测试 |
| PR [#65200](https://github.com/vllm-project/vllm/pull/65200) Pause healthy engines | open，已批准 | FT | 空闲的部署不会进入集合通信，幸存者一直显示健康并拒绝恢复指令。让编排器能主动暂停 | 对应 issue [#64249](https://github.com/vllm-project/vllm/issues/64249) |
| PR [#72487](https://github.com/vllm-project/vllm/pull/72487)、[#72690](https://github.com/vllm-project/vllm/pull/72690) | open，草稿（12 月 7–8 日） | FT | 恢复表决的超时与 Gloo 超时解耦；给 `/apply` 加 epoch，拒绝过期编排器的指令 | — |
| RFC [#20323](https://github.com/vllm-project/vllm/issues/20323) Elastic Expert Parallelism ✓ | open，2026-06 之后无更新 | Elastic | Elastic EP 的总跟踪。里程碑 1、2 已交付，里程碑 3（多节点、TP>1）部分完成 | 没有勾选清单，进度要看 PR |
| PR [#54985](https://github.com/vllm-project/vllm/pull/54985)、[#47288](https://github.com/vllm-project/vllm/pull/47288)、[#43202](https://github.com/vllm-project/vllm/pull/43202) | 已合入（2026-07 至 2026-10） | Elastic | 成员变化时复用 CUDA graph；准备阶段改异步；不依赖 Ray 的 external-LB 模式 | #54985：24 张 GB200 上扩容停顿从 40.3 秒降到 1.0 秒；代价是按最大容量分配 dispatch buffer，某些 expert 实现的 decode 吞吐掉 13–77% |
| RFC [#42515](https://github.com/vllm-project/vllm/issues/42515) External Elastic EP Scaling ✓ | open，讨论最活跃 | Elastic | 给外部编排器（K8s）用的扩缩容契约 | julienmancuso 列出 K8s 的需求：operation id 和阶段状态、新 rank 的启动约定、可安全删除的状态、重试语义、摘除非末尾的 rank。tzulingk 指出 rank 0 挂了就无法继续 |
| PR [#62082](https://github.com/vllm-project/vllm/pull/62082)、[#62973](https://github.com/vllm-project/vllm/pull/62973) | open | Elastic | #42515 的实现：非阻塞调用加 operation id；外部 rank 从共享启动模板引导 | — |
| RFC [#66650](https://github.com/vllm-project/vllm/issues/66650) ✓ 和 PR [#71460](https://github.com/vllm-project/vllm/pull/71460) | open | RAS | 在容错状态里给 GPU 故障分类，不可恢复的 CUDA 错误直接标记为 dead。PR 同时实现了 CUDA 和 ROCm（HIP 错误码加 AMD SMI ECC） | 维护者要求把和加速器相关的逻辑放进 `WorkerSentinel` 子类 |
| PR [#55915](https://github.com/vllm-project/vllm/pull/55915) | open，一个批准 | RAS | 按 rank 的健康指标 `vllm:engine_healthy`，让路由层能摘掉不健康的 rank | 等代码所有者三个月 |
| Issue [#72156](https://github.com/vllm-project/vllm/issues/72156) ROCm EP 容错 ✓ | open，2026-12-06 提出 | FT，ROCm | 注入故障的端到端测试在 AMD 上跑不了，因为它依赖 `nixl_ep`。后端需要三样：设备侧等待有界（测试期望 75 秒内发现）、超时后屏蔽 rank、四个 manager 方法 | 给出两条路径：A 走 MoRI，B 走 ROCm 的 DeepEP 分支。Rohan138 于 12 月 7 日认领路径 A |
| PR [#72104](https://github.com/vllm-project/vllm/pull/72104) ✓ | open，草稿 | FT，ROCm | 给 MoRI 的 manager 加容错方法并加入 `FT_BACKEND_SET`。peer 等待超时取 `--cpu-distributed-timeout-seconds`（默认 30 秒） | 依赖 [ROCm/mori#1134](https://github.com/ROCm/mori/pull/1134)，还没有人评审 |
| PR [#63134](https://github.com/vllm-project/vllm/pull/63134) | 已合入（2026-12-05） | Elastic，ROCm | Elastic EP 扩缩容在 MI355X 上通过并进了 CI | 需要 NIXL 1.6.0 |
| RFC [#69590](https://github.com/vllm-project/vllm/issues/69590) Fault Tolerance for RL Workloads | open，活跃 | FT | 发现、安全重试、摘除、快速重启。最后一个里程碑是大规模 EP 的原地缩容恢复，明确要覆盖 CUDA、ROCm、Ascend | — |

**已关闭或被取代**（不要再引用）：

- RFC [#27774](https://github.com/vllm-project/vllm/issues/27774) Fault-Tolerant EP ✓：2026-03 关闭，未实施。它按延迟判断 expert 是否健康，评审认为这只能发现慢 rank，分不清慢和故障。
- RFC #27908、#30112、#39760、#39942、#40567：都是 stale 关闭，没有合入的 PR。其中 #40567 想用 TCPStore 心跳替代集合通信，被批评为层次错位和引入单点。
- PR #28296、#34833、#38534：第一版 sentinel 实现，关闭未合入，被简化后的 #44428 取代。
- PR [#41438](https://github.com/vllm-project/vllm/pull/41438)：另一套架构（hook 加注册表加 supervisor），草稿，自 2026-05 起停滞。

### 5.2 SGLang

**主线**：Mooncake 进程组管成员，all2all 传输（Mooncake EP 或 NIXL EP）负责屏蔽死掉的 peer，再加上感知弹性的 EPLB 和重跑 forward。扩容、缩容、graph 复用都先在 NIXL 路径上做出来。

| 条目 | 状态 | 主题 | 内容 | 评论要点 |
|---|---|---|---|---|
| PR [#40078](https://github.com/sgl-project/sglang/pull/40078) fault-tolerance framework (1/N) ✓ | open，12 月 8 日仍在更新，无批准 | FT + RAS | RFC [#22344](https://github.com/sgl-project/sglang/issues/22344) 的实现：每节点一个 watchdog 发心跳和退出报告，中心 FT manager，`GET /v1/fault_tolerance/status`、`POST /v1/fault_tolerance/apply`（retry / scale_down）。要求两个后端都用 Mooncake | ch-wan 于 11 月 25 日提了六个阻塞问题，例如 watchdog 租约过期后进程被永久标死、缩容指令发给已死的 DP。作者称 12 月 2 日全部修复 |
| RFC [#35376](https://github.com/sgl-project/sglang/issues/35376) Orchestrator-facing Elastic EP lifecycle contract ✓ | open，12 月 2 日有更新 | Elastic + FT | 给 K8s reconciler 用的契约：操作 id 和状态、主进程死亡时的行为、拒绝过期的加入者、把引导 / 成员提交 / 可服务分成三个里程碑、区分计划内退役和意外丢失、上报可安全终止 | 提出方来自 Dynamo。里程碑 1 是固定槽位的替换恢复，明确不含自动故障检测。12 月 2 日请维护者确认，未见答复 |
| PR [#39834](https://github.com/sgl-project/sglang/pull/39834) orchestrator-safe scale-up bootstrap ✓ | open，已被 zackyoray 批准 | Elastic | #35376 的第一步：操作和运行时标识、拓扑 token、拒绝未授权的加入者 | 等代码所有者 |
| PR [#33111](https://github.com/sgl-project/sglang/pull/33111) 运行时缩容 ✓ | 已合入（2026-11-27），89 条评论 | Elastic | 退役的 rank 调 Mooncake 的 `deactivate_ranks` 主动宣告离开，重配置从 11–12 秒降到 2 秒以内。GB200 上 32→16 rank：重启 101 秒，重建 graph 11.4 秒，复用 graph 0.74 秒 | ch-wan 找出多个分布式一致性的问题，例如表决超时会让 cohort 分裂、从没发过心跳的 rank 让心跳检查失效。缩容期间故障检测被关闭 |
| PR [#45560](https://github.com/sgl-project/sglang/pull/45560) 扩容期间不停服并复用 graph ✓ | open，无批准 | Elastic | 现有 rank 在新 rank 准备期间继续服务。EP32→EP40 最长输出间隙从 36.21 秒降到 1.37 秒 | — |
| PR [#47859](https://github.com/sgl-project/sglang/pull/47859) Mooncake a2a 的扩容 ✓ | open，评审中 | Elastic | 目前扩容要求 a2a 是 NIXL，这个 PR 让 Mooncake EP 也能扩容 | ShangmingCai 指出缩容和 recover 会挂住，所以改成显式拒绝。合入后 Mooncake a2a 只有扩容 |
| 已合入的扩容系列 [#30164](https://github.com/sgl-project/sglang/pull/30164)、[#30553](https://github.com/sgl-project/sglang/pull/30553)、[#33723](https://github.com/sgl-project/sglang/pull/33723)、[#33728](https://github.com/sgl-project/sglang/pull/33728) | 已合入（2026-07 至 2026-10） | Elastic | `/scale_elastic_ep`、扩容后重开 EPLB、重新捕获 decode graph、按 DP-attention 副本粒度扩缩 | 对应 RFC [#22788](https://github.com/sgl-project/sglang/issues/22788)（已关闭，已实现） |
| PR [#15771](https://github.com/sgl-project/sglang/pull/15771)、[#31744](https://github.com/sgl-project/sglang/pull/31744) 故障 rank 重新加入 | 已合入（2026-04、2026-07） | FT + Elastic | 重启的进程重新加入，健康 rank 不停服 | #15771 评审了四个月 |
| 路线图 [#42473](https://github.com/sgl-project/sglang/issues/42473) 2026 Q4 ✓ | open | 全部 | EP 一栏：统一 MoE 后端、扩展弹性伸缩和恢复、MoonEP 生产支持。容错一栏讲的是权重缓存和快速重启，不是 rank 级容错 | AMD 一栏只有 MoRI-EP 的硬件适配，没有容错或弹性 |
| PR [#54375](https://github.com/sgl-project/sglang/pull/54375) | 已合入（2026-12-08） | 测试 | 把 NIXL EP 和扩容测试注册进 CI | 跳过了已知不稳定的 NIXL / Mooncake 故障用例；Mooncake 故障测试在 CI 里是禁用的 |

**已关闭或被取代**：

- PR [#8961](https://github.com/sgl-project/sglang/pull/8961)：最初的概念验证，从未合入，拆成了后来的 1/N 到 6/N 系列。原参考里引用的是它。
- PR #11837（Elastic EP 支持 DeepEP 后端）：放弃。
- PR #22872（异步的 active-rank 快照）：stale 关闭。
- RFC #22344：被机器人关闭，但实现在 #40078 继续。

**AMD / MORI**：SGLang 里没有任何关于 MORI 或 ROCm 的容错或弹性的 issue 或 PR。AMD 路线图 [#46462](https://github.com/sgl-project/sglang/issues/46462) 和 MoRI 跟踪 issue [#44206](https://github.com/sgl-project/sglang/issues/44206) 都不含这类条目。

### 5.3 Mooncake

| 条目 | 状态 | 主题 | 内容 | 评论要点 |
|---|---|---|---|---|
| RFC [#5202](https://github.com/kvcache-ai/Mooncake/issues/5202) Mooncake PG on AMD ROCm (HIP) for elastic EP ✓ | open，2026-11-04 之后无更新 | Elastic，ROCm | AMD 提出。用 HIP 构建 `mooncake-pg`，明确不含 `mooncake-ep`。MI355X 上有原型，多节点的恢复和扩展已验证。问是否把 active-rank 查询接口稳定下来“给外部的 EP dispatcher 用” | 维护者 UNIDY2002 支持把 `get_active_ranks` 做成公开契约，并反问为什么需要 TE 的多协议路由，未见答复。没有对应的 PR |
| PR [#6013](https://github.com/kvcache-ai/Mooncake/pull/6013) ✓ | open，12 月 8 日有更新 | FT | 给移植自 DeepEP V2 的 `ElasticBuffer` 加容错：设备侧超时和 abort、原地恢复、TCPStore 上的 mask 共识。需要 NCCL 2.31.2 以上 | 只有命名方面的评审意见 |
| PR [#6032](https://github.com/kvcache-ai/Mooncake/pull/6032) ✓ | open，草稿 | FT + Elastic | 同一个目标的另一种做法：走 NCCL 的原地 shrink / grow | 和 #6013 重叠，两边都没有人协调 |
| PR [#4853](https://github.com/kvcache-ai/Mooncake/pull/4853)、[#5376](https://github.com/kvcache-ai/Mooncake/pull/5376) | 已合入（2026-10-29、2026-11-13） | Elastic | #4853 就是本文 3.2 对比的 elastic `Buffer` 接口（`create_elastic`、`connect_ranks`、`update_mask_buffer`），对应 RFC [#4852](https://github.com/kvcache-ai/Mooncake/issues/4852)。#5376 给 `ElasticBuffer` 加计划内的扩缩 | 接口和 NIXL EP v1 同名 |
| RFC [#2454](https://github.com/kvcache-ai/Mooncake/issues/2454) ✓ 和 PR [#2455](https://github.com/kvcache-ai/Mooncake/pull/2455) | 已合入（2026-07-28） | FT + Elastic + RAS | PG 的协调者控制面，即本文 4.2 描述的心跳、协调者和 `auto_deactivate`。RFC 指出旧设计的三个问题：集合通信一失败就摘除 rank、没有中间的就绪状态、去中心化的成员管理有脑裂风险 | — |
| PR [#1808](https://github.com/kvcache-ai/Mooncake/pull/1808) | 已合入（2026-04-08） | RAS | 专门的探活接口 `probePeerAliveByID`，取代从通知里间接推断存活 | — |
| Issue [#4660](https://github.com/kvcache-ai/Mooncake/issues/4660) | open，无人回应 | Elastic | 离开的 peer 每个泄漏约 181 MiB 的 pinned 内存 | — |

**已关闭或被取代**：PR #2182（外部贡献的 PG rank 容错，关闭未合入）；RFC #3007（末尾 rank 的优雅移除，并入 #2454）。

### 5.4 NIXL

| 条目 | 状态 | 主题 | 内容 | 评论要点 |
|---|---|---|---|---|
| 路线图 [#2383](https://github.com/ai-dynamo/nixl/issues/2383) NIXL EP Roadmap ✓ | open，置顶 | FT + Elastic | “Elasticity and Fault Tolerance” 一节有三项，都未勾选。其中一项是容错：一个 rank 失败后，其余 rank 有明确的方式继续，失败的 rank 不会让集合通信 trap | 相关 PR 已合入但清单没更新，它不反映真实进度 |
| PR [#2647](https://github.com/ai-dynamo/nixl/pull/2647)、[#2733](https://github.com/ai-dynamo/nixl/pull/2733) EP v2 | 已合入（2026-11-24、2026-12-01） | Elastic | `runtime/ep` 的 `ElasticBuffer`，标为 experimental。支持计划内的成员变化和跨变化的 graph 重放 | 它的 README 写明不支持非计划的 rank 失败，失败后进程终止 |
| PR [#1584](https://github.com/ai-dynamo/nixl/pull/1584)、[#2095](https://github.com/ai-dynamo/nixl/pull/2095)、[#2138](https://github.com/ai-dynamo/nixl/pull/2138) | 已合入（2026-04 至 2026-08） | Elastic | EP v1 的 `connect_ranks(activate=...)`、成员变化后复用 graph、带流量时安全连接 | 动机都写明是 vLLM 的 Elastic EP 和容错 |
| PR [#1520](https://github.com/ai-dynamo/nixl/pull/1520) | 已合入（2026-04-15） | FT | GPU 超时改成构造参数，默认 30 秒，之前硬编码 100 秒 | — |
| PR [#2818](https://github.com/ai-dynamo/nixl/pull/2818) | 已合入（2026-12-04） | FT | UCX 错误处理模式可由环境变量选择 | CI 报告打开错误处理后 UCX 慢 10–25 倍，建议默认保持关闭 |
| PR [#2780](https://github.com/ai-dynamo/nixl/pull/2780) | open，无维护者评审 | 缺陷 | 每次调用的容量变化时，v1 低延迟的槽位可能重叠，快的 rank 会覆盖慢的 rank 还在读的数据 | — |
| RFC [#2039](https://github.com/ai-dynamo/nixl/issues/2039) | 已关闭（2026-11-24） | ROCm | 想加 HIP IPC 插件，被引导去修 UCX。根因是 UCX 的 `rocm_ipc` 缺少 peer 失败的能力标志，修复计划进 UCX 1.23.x | 讨论里没有涉及 NIXL EP 或设备 API 在 AMD 上的支持 |

EP v1 已修复的弹性相关缺陷可以当作检查清单：全局 barrier 计数在 rank 可进出后失效（#1189）、信令区按当前而不是最大 expert 数分配（#1451）、连接时重建了 kernel 正在用的内存视图（#2138）、断开后每个 peer 残留约 1 GiB 映射（#2552）。

### 5.5 NCCL 和 DeepEP

| 条目 | 状态 | 主题 | 内容 | 评论要点 |
|---|---|---|---|---|
| RFE [#2501](https://github.com/NVIDIA/nccl/issues/2501) Native per-operation timeouts ✓ | open，维护者 lrbison 已认领 | FT | 要求集合通信和 P2P 有原生的按操作超时，用来替掉 PyTorch 里约 1500 行的 watchdog | lrbison 的顾虑：通知不在数据流里，下游 kernel 分不清自己读到的数据是否有效。这和本文 2.0 里“⑧ 不能省”是同一个问题 |
| Issue [#2483](https://github.com/NVIDIA/nccl/issues/2483) GIN：失败的 put 对设备代码不可见 ✓ | open，无维护者回应 | FT | put 失败后，不带超时的 flush 照常返回，对端什么也没收到；带超时的 flush 返回超时而不是错误；`ncclCommAbort` 15 秒没返回 | 用 GIN 做 EP kernel 的库会直接受影响，包括 Mooncake #6013 |
| Issue [#2506](https://github.com/NVIDIA/nccl/issues/2506) ✓ | open，已复现 | FT | 同节点的 peer 死后，`ncclCommFinalize` / `Destroy` 永远等下去（2.31 起） | — |
| Issue [#2567](https://github.com/NVIDIA/nccl/issues/2567)、[#2555](https://github.com/NVIDIA/nccl/issues/2555) | open，维护者称有修复在路上 | 链路恢复 | IB 端口恢复成功后仍有 2–7% 的运行挂住 | — |
| Issue [#1873](https://github.com/NVIDIA/nccl/issues/1873)、[#2531](https://github.com/NVIDIA/nccl/issues/2531) | open | FT | 维护者对用法的说明 | shrink 是集体调用，主要用途是计划内缩容；让 GPU 上下文失效的故障不可恢复；网络错误的恢复路径是 revoke 之后 shrink 或重新 init，没有任何自动恢复 |
| 路线图 [#2486](https://github.com/NVIDIA/nccl/issues/2486) 2026-11 至 2027-01 ✓ | open，置顶 | RAS | RAS 进度计数器扩展到对称 kernel 和被 graph 捕获的操作；常开的设备侧 profiling 用于定位挂死和慢 rank | 没有新的 shrink / grow 条目；`ncclCommReshape` 在“考虑中” |
| DeepEP [#851](https://github.com/deepseek-ai/DeepEP/issues/851) ✓ | open，2026-12-06 提出 | FT | 请求 V2.6 在 dispatch / combine 中支持 rank 丢失后的恢复 | 无维护者回应 |

版本线索（release notes）：RAS 2.24.3；`ncclCommShrink` 2.27.3；`ncclCommRevoke` 2.28.7；`ncclCommGrow` 2.29.2；IB 端口恢复 2.30.3；GIN 阻塞调用的设备侧超时 2.31.2；GPU 进度计数器 2.32.3。

### 5.6 讨论里的共识、分歧和空白

**共识**

- 策略在引擎外。vLLM 和 SGLang 的在途设计都是引擎提供机制（发现、上报、执行 retry / scale_down），由外部编排器决定剔除谁、何时扩缩。扩缩容接口的调用方是 K8s 上的 reconciler，两边都有面向编排器的契约 RFC（vLLM #42515、SGLang #35376），SGLang 那份的提出者也在 vLLM 那份里列了 K8s 的需求。
- kernel 侧的有界等待加屏蔽是前提。应用层救不了一个挂在 all2all 里的 kernel（vLLM #27774 的评论、#72156 的需求都是这个意思）。
- 恢复和伸缩共用一套机制。故障恢复是缩容加扩容。
- 计划内的离开应当主动宣告，不要等超时（SGLang #33111 的 `deactivate_ranks`）。
- 成员变化后保住 CUDA graph 是硬需求，两个库和两个框架都为它做了专门的改动。

**分歧**

- 故障后默认暂停还是降级继续。SGLang #22344 和 #40078 默认暂停并等指令；有评论者希望 kernel 能屏蔽时就继续降级服务。目前的折中是一个策略开关。
- 谁来协调。vLLM 合入的是 rank 0 上的临时 TCPStore，rank 0 是单点，这一点被承认但没解决。Mooncake PG 的协调者同样固定在 rank 0。
- 用什么判定故障。按延迟的启发式和应用层的 TCPStore 心跳在 vLLM 的评审里都被否定；SGLang 的 NIXL 路径却正是用 TCPStore 心跳。

**空白**

- DeepEP V2 风格的 EP 路径上，非计划的 rank 失败没有任何一家合入了处理：Mooncake 是两个 12 月才开的 PR，NIXL v2 写明不支持，DeepEP 是两天前的请求。已合入的容错都在 DeepEP 低延迟协议这一支（Mooncake EP `Buffer`、NIXL EP v1）。
- 故障路径的测试很薄。SGLang 的 Mooncake 故障测试被禁用，NIXL 故障用例被跳过。
- 超时的分层没有定论：Gloo 超时、all2all kernel 超时、恢复表决超时互相牵连（vLLM #69792、#72487、#67293），冷启动的 JIT 超过 30 秒会误判。
- 针对 EP 健康的观测几乎没有。vLLM 有两个未合入的 PR（GPU 故障分类、按 rank 的健康指标），SGLang 没有，NCCL 的路线图只扩展 RAS 进度计数器。没有哪个项目把 RAS 的判定接进容错。

**和 ROCm 相关的在途条目**

| 条目 | 说明 |
|---|---|
| vLLM [#72156](https://github.com/vllm-project/vllm/issues/72156) 和 [#72104](https://github.com/vllm-project/vllm/pull/72104) | ROCm 上 EP 容错的需求和实现，依赖 MORI PR #1134 |
| vLLM [#63134](https://github.com/vllm-project/vllm/pull/63134) | Elastic EP 扩缩容已在 MI355X 的 CI 里 |
| vLLM [#71460](https://github.com/vllm-project/vllm/pull/71460) | GPU 故障分类含 ROCm 实现 |
| Mooncake [#5202](https://github.com/kvcache-ai/Mooncake/issues/5202) | `mooncake-pg` 移植到 HIP，不含 `mooncake-ep` |
| NIXL [#2039](https://github.com/ai-dynamo/nixl/issues/2039) | 只解决了同机 VRAM 传输，NIXL EP 仍只支持 CUDA |

---

## 6. 对 MORI 的建议

前面各节只描述别家的做法，建议集中放在这里。

建议针对的是 MORI 的两个在途条目，先交代它们目前的样子：

- **PR #1134**（open）：给节点内的 kernel 加 peer 等待超时、本地 mask（`peerFaultMask`）和 `recover()`。默认超时是 0，也就是不超时；只覆盖节点内。评审中实测到一个问题：mask 是单边判定，一个只是迟到的 rank（主机卡顿或首次 JIT 编译）会继续跑，并产生错误的结果。PR 目前的处理是在文档里约定：任一 rank 置位后，由调用方通知所有 rank 并全员调用 `recover()`。
- **RFC #811**（open）：MORI RAS，定位是检测、定位、上报，不做恢复。带外心跳已合入；和 EP 相关的设备进度计数在 P4-E 阶段，供恢复用的钩子在 P8 阶段，都还没实现。

### 6.1 汇总

每条的理由和参照见 6.2 至 6.4。

| 主题 | 建议 | 详见 |
|---|---|---|
| Fault Tolerance | mask 只作嫌疑，剔除要有第二信号 | 6.2(1) |
| Fault Tolerance | 加世代号；去掉对全员 `recover()` 的依赖 | 6.2(2)(3) |
| Fault Tolerance | 超时和静默期成体系，启动和预热期不判故障 | 6.2(4) |
| Fault Tolerance | 补跨节点路径 | 6.2(5) |
| Fault Tolerance | 先接 vLLM：路径最短，vLLM #72104 已在做 | 6.2(6) |
| Elastic EP | 对齐 Mooncake / NIXL 共用的接口，走 NIXL 的形态，不补进程组层 | 6.3(1)(2) |
| Elastic EP | 按最大规模预留对称内存，kernel 按最大宽度构建 | 6.3(3)(4) |
| Elastic EP | expert 布局修复留给框架 | 6.3(5) |
| RAS | 由 RAS 提供第二信号，并给出进程内查询接口 | 6.4(1)(2) |
| RAS | EP kernel 的超时作为 RAS 的事件源，定时器与 kernel 超时一起定 | 6.4(4)(5) |

### 6.2 Fault Tolerance

**(1) mask 只作嫌疑，剔除要有第二信号。**
#1134 评审实测到的错误结果，根因是把“我等超时了”直接当成“它死了”。NIXL 有同样的问题，SGLang 不得不在框架里补心跳；Mooncake 则在 PG 层超时后先探活。可选的落点：

- 留给框架做，像 NIXL 那样。要求 mask 语义对框架明确，#1134 的文档已经是这个口径。代价是每个框架都要各自实现一遍。
- 在库内做，像 Mooncake PG 那样。MORI 没有进程组层，对应的位置是 RAS，见 6.4。

**(2) 加世代号。** `recover()` 递增，握手时携带，世代不一致的数据被拒收而不是当成有效 token。这能把“迟到 rank 产生错误行”变成“迟到 rank 被明确拒绝”。SGLang 的 barrier cycle id 和表决 epoch 是同一思路。

**(3) 考虑去掉对全员 `recover()` 的依赖。** Mooncake 和 NIXL 的协议在每次调用时清理下一个 buffer，故障后不需要显式的全员恢复步骤。#1134 要求所有存活 rank 在静默状态下调用 `recover()`，这本身就需要调用方先解决一致性问题。

**(4) 超时和静默期要成体系。** 现有量级：

![各家的超时和判定时间](ep_timers.svg)

图中数值的出处和其余几项见下表：

| 来源 | 值 |
|---|---|
| Mooncake EP elastic 模式 | 默认 30 s |
| NIXL EP | 默认 30 s；NIXL 的 CI 用 10 s |
| SGLang 给 Mooncake 的 `timeout_us` | 10 s，首次执行不设 |
| Mooncake PG 集合通信超时 | 默认 10 s，之后探活 |
| Mooncake PG 协调者心跳超时 | 30 s |
| SGLang 对 NIXL 的心跳判停 | 10 s |
| SGLang 对 NIXL 的成员变化静默期 | 30 s |
| vLLM 测试期望的发现时间（vllm#72156） | 75 s 内 |
| NCCL IB 重试耗尽 | 约 30 s |

框架都单独处理了启动和预热期不能判故障的问题。MORI 值得提供明确的状态（例如首次 dispatch 完成前不计时），而不是让每个框架各自绕。

**(5) 补跨节点路径。** #1134 只覆盖节点内，而整节点失效更常见，Mooncake 和 NIXL 都覆盖了跨节点。跨节点还要处理 RDMA 状态：

- vLLM 恢复时清零整个 RDMA 接收 buffer。#1134 的 `recover()` 清的是握手状态，没有清 token buffer。
- NIXL 和 Mooncake 断开时都重置或失效该 peer 的 QP。
- NIXL 发送侧没有超时，且关闭了 UCX 错误处理。
- MORI-IO 侧 #732/#716 已有 `PeerFailureTracker` 和 QP 拆除（#1037），EP 的 QP 能否复用需要确认。

**(6) 接入 vLLM 的路径最短，且已经有人在做。** vLLM issue #72156 列出了后端要满足的三个条件：设备侧等待有界、超时后屏蔽 rank、实现四个 manager 方法。草稿 PR #72104 给 MoRI 的 manager 加了这些方法并加入 `FT_BACKEND_SET`，依赖 #1134。它的端到端测试期望 75 秒内发现故障；peer 等待超时取 `--cpu-distributed-timeout-seconds`（默认 30 秒），而首次 JIT 编译可能超过 30 秒造成误判，这一点需要和 (4) 一起解决。

### 6.3 Elastic EP

**(1) 对齐 Mooncake / NIXL 共用的那组接口。** 两个库和两个框架已经收敛到同一组：

- `update_memory_buffers(num_ranks, ...)`：按最大 rank 数预留，之后容量固定；
- `connect_ranks(ranks, activate=False)`：连上但保持屏蔽；
- `update_mask_buffer(rank, False)`：提交时解除屏蔽；
- `disconnect_ranks(ranks)`：断开并隐式屏蔽；
- dispatch 可以按容量宽度运行，缺席的 rank 由 mask 遮住。

#1134 已有 mask 读写，缺的是连接/断开、按最大规模预留、以及按容量宽度运行。对齐之后 vLLM 侧几乎可以照搬 `nixl_ep` 和 `mooncake_ep` 的 manager。

**(2) 走 NIXL 的形态，不走 Mooncake PG 的形态。** Mooncake 的重新加入和成员协调依赖它自己的进程组后端，MORI 没有对应的层，补一个的工作量和耦合都很大。NIXL 的形态（只做 dispatch / combine，成员协调留给调用方）与 MORI 现状更接近。代价是判定要靠框架或 RAS，见 6.2(1) 和 6.4。

**(3) 最连续的实现方案**：按最大 `worldSize` 预留对称内存，对未加入的 rank 预置 mask，加入时清 mask。需要验证进程重启后对称内存的重新映射（shmem 堆、跨设备 barrier 对象）。NIXL 在重连时清零该 rank 的 barrier 计数，Mooncake 在提交时清零，MORI 的握手计数也需要一个按 rank 清零的入口，而不是 #1134 那种全员 `recover()`。

**(4) kernel 按最大宽度构建。** DeepEP V2 把 rank 数做成 JIT 模板常量，是它不支持弹性的直接原因。MORI v2 flydsl 同样在构建 op 时特化。要在成员变化时不重编译、复用 CUDA graph，kernel 需要按最大宽度构建并靠 mask 跳过未加入的 rank。

**(5) expert 布局修复留给框架。** 两个框架都靠 EPLB 冗余 expert 自己处理，Mooncake 和 NIXL 也都不介入。

**(6) 接入 SGLang 的工作量明显大于 vLLM。** SGLang 的故障恢复绑在 Mooncake PG 上。如果目标是 SGLang，NIXL 路径是更可行的参照，因为它只需要 mask 查询、连接/断开和预留宽度。MORI 已关闭的 PR #175 那种按调用传入 `active_ranks` 的形态只在想复用 SGLang 的 Mooncake 路径时才有意义。

### 6.4 RAS

**(1) RAS 可以承担 Mooncake PG 在判定上的角色。** 6.2(1) 需要一个独立于数据面的存活判断。Mooncake 用 PG 的探活和协调者心跳做，NIXL 没有而由 SGLang 补。RFC #811 已有的带外心跳、同节点 pidfd 退出确认和 P4-E 的等待依赖链，比这两者都更准：能区分进程退出、心跳超时和 GPU 进度停滞。

**(2) 观测和动作保持分离，但要给出进程内查询接口。** Mooncake PG 把判定和摘除合在协调者里，简单但带来单点。NCCL 把两者彻底分开，结果是 RAS 的判定应用拿不到。MORI RFC 的四者分离原则更接近 NCCL，要避免同样的结果，需要让框架或 EP op 能在进程内问“rank X 现在是什么状态”。

**(3) 时间上对不上。** P4-E 在第一个里程碑之后，P8 更晚，而 #1134 现在就在评审。短期内 #1134 只能像 NIXL 那样把判定留给框架；可以先约定好 mask 的语义和 RAS 事件名（`PROGRESS.PEER_WAIT_TIMEOUT`），让两边之后能接上。

**(4) EP kernel 的超时应当成为 RAS 的事件源。** #1134 的 kernel 置 mask 时，本身就是一条高价值的证据。Mooncake 的 worker 在超时后会主动向协调者上报链路事件。P4-E 的 `PROGRESS.PEER_WAIT_TIMEOUT` 目前设计为由进度计数推断，直接读 `peerFaultMask` 会更直接。

**(5) 定时器要与 6.2(4) 的超时一起定。** MORI RAS 链路超时 20 秒、判死 60 秒；Mooncake 是集合通信 10 秒加探活、协调者心跳 30 秒。如果 EP kernel 超时短于 RAS 的判定时间，置 mask 时 RAS 还没有结论。各家数值的对比见 6.2(4) 的时间轴图。

---

## 7. 未验证事项

- 所有结论来自读代码，没有编译或运行任何一个库。
- MORI RFC #811 只读了正文前半和评论中 P4-E、P7/P8 的片段，Architecture、Compatibility rules、F0-F3 和各阶段完整规格未读。6.4 节的建议需要对照原文。
- MORI PR #1134 的 v2 flydsl kernel diff 和测试文件未读。
- Mooncake：
  - 传输引擎内部未读：`mc_rdma_put` 等对已死 peer 的 QP 的行为、`probePeerAliveByID` 的实现。
  - 仓库里没有在 CUDA 上测试 `Buffer.create_elastic` / `connect_ranks` / `update_mask_buffer` 的用例，只有 XPU 测试引用它们。
  - 被屏蔽的慢 rank 之后又写入接收 buffer 时是否安全，没有分析，只看到有 `test_combine_stale_data`。
  - 源自 DeepEP 低延迟 kernel 是从结构和文档推断的，文件没有相应的版权头。
- NIXL：
  - NIXL core 和 UCX 内部的端点 / QP 创建与拆除未跟踪；`invalidateRemoteMD` 是否立即销毁 QP 未核实。
  - 发送侧向已死 RDMA peer 持续 `nixlPut` 时的行为未核实；发送侧没有超时，返回值异常会触发设备断言并 trap（`nixl_ep_ll.cu:202, 270`）。
  - `disconnect_ranks` 的文档说只能断开末尾的 rank（`buffer.py:493`），代码实际允许任意顺序（`nixl_ep.cpp:543`），以哪个为准不确定。
- SGLang 的缩容状态机和 vLLM 的 `external_elastic_ep.py`、`elastic_execute.py` 只读了结构和关键片段。
- NCCL shrink/grow 的实际耗时：代码和博客都没有数字。
- NVIDIA 博客和 release notes 经摘要工具获取，版本号（Shrink 2.27.3、Revoke 2.28.7、Grow 2.29.2）应以原页面为准。
- 第 5 节：带 ✓ 的 28 个条目的状态、日期、标题用 GitHub API 核对过；其余条目的状态来自页面摘要或搜索列表。所有评论要点都来自摘要工具对页面的概括，长讨论串（例如 SGLang #33111、vLLM #54985）的后半部分可能没读到。第 5 节里的性能数字是 PR 作者自报的，没有复现。
- 第 5 节没有覆盖：各 RFC 链接的外部设计文档（Google Doc、GitLab），Dynamo 仓库的设计提案（ai-dynamo/dynamo#13121），以及 ROCm/DeepEP 分支上的 issue。
- “EP 动态加入和剔除”对应的 issue 未在 ROCm/mori 公开搜索中找到。

## 8. 参考

- NCCL 容错博客：https://developer.nvidia.com/blog/building-scalable-and-fault-tolerant-nccl-applications/
- NCCL 2.24 RAS 博客：https://developer.nvidia.com/blog/networking-reliability-and-observability-at-scale-with-nccl-2-24/
- NCCL release notes：https://docs.nvidia.com/deeplearning/nccl/pdf/NCCL-Release-Notes.pdf
- DeepEP：https://github.com/deepseek-ai/DeepEP （`091d508`）
- Mooncake：https://github.com/kvcache-ai/Mooncake （`08c4b64`；`docs/source/design/mooncake-ep.md`、`mooncake-backend-pg.md`）
- NIXL：https://github.com/ai-dynamo/nixl （`e91ddbc`；`examples/device/ep/`、`runtime/ep/README.md`）
- vLLM 容错跟踪 RFC：https://github.com/vllm-project/vllm/issues/27866 （早先引用的 #27774 已关闭且被取代）
- vLLM Elastic EP 跟踪 RFC：https://github.com/vllm-project/vllm/issues/20323
- vLLM ROCm EP 容错需求：https://github.com/vllm-project/vllm/issues/72156
- vLLM Elastic EP 博客：https://vllm.ai/blog/2026-05-14-elastic-expert-parallelism
- SGLang Elastic EP 博客：https://www.lmsys.org/blog/2026-03-25-eep-partial-failure-tolerance/
- SGLang Elastic EP 最初的 PR（未合入，已拆分）：https://github.com/sgl-project/sglang/pull/8961
- SGLang 2026 Q4 路线图：https://github.com/sgl-project/sglang/issues/42473
- NIXL EP 路线图：https://github.com/ai-dynamo/nixl/issues/2383
- NCCL 路线图：https://github.com/NVIDIA/nccl/issues/2486
- 其余 issue、RFC、PR 的链接见第 5 节。
- MORI PR #1134：https://github.com/ROCm/mori/pull/1134
- MORI RFC #811：https://github.com/ROCm/mori/issues/811
- MORI PR #175：https://github.com/ROCm/mori/pull/175
- MORI PR #521：https://github.com/ROCm/mori/pull/521

---

## 附录 A. 范围与版本

| 项目 | 版本 | 路径 |
|---|---|---|
| NCCL | v2.32.7 | `/apps/qizzhang/nccl/` |
| Mooncake | main `08c4b64`（2026-12-08） | `/tmp/qizzhang_survey/Mooncake` |
| NIXL | main `e91ddbc`（2026-12-08） | `/tmp/qizzhang_survey/nixl` |
| vLLM | main `eea6499`（2026-12-08） | `/tmp/qizzhang_survey/vllm` |
| SGLang | main `1e14b05`（2026-12-08） | `/tmp/qizzhang_survey/sglang` |
| MORI | 分支 `origin/ep-intranode-fault-tolerance`（PR #1134，HEAD `791ecd85e`） | `/apps/qizzhang/mori/` |

Mooncake、NIXL、vLLM、SGLang 读的是 2026-12-08 克隆的最新 main。所有结论来自读代码和文档，没有编译或运行。

DeepEP（V2.6，HEAD `091d508`）不列入对比：它三个主题都不支持。等待超时后直接 trap，没有 mask，也没有跳过故障 rank 的路径；rank 数是 JIT 模板常量，运行时不能改成员；没有心跳和进度观测。名字里的 “Elastic” 指 GPU/CPU 混合内存，不是成员弹性。

**Mooncake 和 NIXL 各有不止一套 EP 库，本文对比的是框架实际使用的那一套：**

| | 本文对比的对象 | 仓库里的另一套 |
|---|---|---|
| Mooncake | `mooncake-ep` 的 `Buffer`（含 legacy 和 elastic 两种调用方式），加上 `mooncake-pg` 进程组后端 | `ElasticBuffer`：移植自 DeepEP V2，超时 trap，文档写明不提供 rank 故障恢复（`python/mooncake/mooncake_elastic_buffer.py:640`） |
| NIXL | `examples/device/ep/` 的 `nixl_ep.Buffer`，SGLang 和 vLLM 导入的是它 | `runtime/ep/` 的 `ElasticBuffer`：DeepEP V2 的分支，标为 experimental，只支持计划内成员变更，超时 trap（`runtime/ep/README.md:148-149`） |

对应的 MORI 条目：

| 主题 | 条目 | 状态 |
|---|---|---|
| Fault Tolerance | PR [#1134](https://github.com/ROCm/mori/pull/1134) peer-wait timeout、fault mask、recovery（节点内，v1 和 v2 flydsl） | open |
| Elastic EP | “EP 动态加入和剔除”。公开搜索没找到同名 issue；唯一的相关历史是 PR [#175](https://github.com/ROCm/mori/pull/175)（已关闭未合入） | 无在途实现 |
| RAS | RFC [#811](https://github.com/ROCm/mori/issues/811) MORI RAS | open，P0 进行中 |
