# EP 通信库的 Fault Tolerance、Elastic EP、RAS 调研

日期：2026-12-08

**一段话版本**：EP 的每一步都要等所有 rank 的数据到齐，所以一个 rank 挂了，其余的都会卡死。通信库的解法是给 kernel 的等待加超时，超时后把对端在本地 mask 里屏蔽掉，之后跳过它。但超时只能说明“我没等到”，不能说明“它死了”，所以还需要一个独立的信号来确认，并让所有幸存者达成一致；这一步各家差别最大。计划内的扩缩容用的是同一个 mask，只是由框架来改。RAS 负责观测和诊断，可以提供那个独立的信号，但目前没有哪一家把它接进容错。

**怎么读**：第 1 节交代背景、概念和结论，其中 1.3 末尾说明 rank 被屏蔽后丢掉的专家怎么补回来。第 2、3、4 节分别讲 Fault Tolerance、Elastic EP、RAS，每节先是一张总览图，再依次是 NCCL、Mooncake 与 NIXL（第 2 节讲 NCCL 本体和 NCCL EP 的容错，第 3 节讲 NCCL EP 的弹性，第 4 节讲 NCCL 本体的 RAS），最后用一小节列出通信库留给调用方的部分（第 4 节的最后一小节是 MORI 在途的 RAS RFC）。框架（vLLM / SGLang）自己的实现正文不展开，只在图的“框架的对比”一栏和少数几处提到；这些内容来自读框架的接入代码，核对程度见第 7 节。第 5 节是对 MORI 的建议。第 6 节是各通信库在推进的 RFC、issue、PR 和评论要点。版本和对比对象见附录 A。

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
| 通信库 | 实现 dispatch / combine 的库：Mooncake EP、NIXL EP、NCCL EP、MORI EP。NCCL 本体不是 EP 库，第 2、4 节拿它作参照 |
| 框架 | 调用通信库的推理引擎：vLLM、SGLang |
| 进程组（PG） | `torch.distributed` 的后端，负责 `all_reduce` 这类集合通信，也记录组里有哪些 rank |
| EPLB | 框架里的 expert 负载均衡。它带冗余 expert，成员变化后靠它把 expert 重新摆到还在的 rank 上 |
| 带外 | 不走 EP 数据通路的独立通道，例如单独的 TCP 连接 |
| 第二信号 | kernel 超时之外，用来确认对端真的死了的独立证据，例如带外心跳 |

### 1.2 三个主题的定义

RAS 是 Reliability, Availability, Serviceability 的缩写。广义的 RAS 包含容错；本文沿用 NCCL 的用法，只指其中“观测、诊断、上报”的部分，改变系统行为的部分归到 Fault Tolerance 和 Elastic EP。

| | 回答的问题 | 触发方式 | 是否改变系统行为 |
|---|---|---|---|
| **Fault Tolerance** | 一个 rank 意外挂了或卡住，其余 rank 怎么不被拖死，这一步怎么处理 | 意外，被动 | 是：退出等待、隔离故障 rank、让上层重做 |
| **Elastic EP** | EP 组的成员怎么在运行时增减 | 计划内，主动 | 是：改成员集合、改 expert 布局 |
| **RAS** | 现在哪里不健康，根因是什么（目标；现有实现大多只做到“谁不见了”，见第 4 节） | 持续 | 否：只观测、诊断、上报 |

### 1.3 核心机制：mask

Fault Tolerance 和 Elastic EP 都建立在 mask 上，先说明它是什么。

![同一个 mask 的两种用法](ep_mask_concept.svg)

图的左右两栏是同一个 mask 的两种用法：左边是 Fault Tolerance，kernel 等超时后自己把故障 rank 屏蔽；右边是 Elastic EP，框架按计划把预留的空位解除屏蔽。下半部分的表列出两者的区别。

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
- **各家叫法不同，1 和 0 的含义也相反**。NIXL 叫 mask，1 表示屏蔽；Mooncake 叫 `active_ranks`，1 表示活跃；NCCL EP 和 Mooncake 一样，1 表示活跃。存的是同一个信息，只是取值方向相反：同样是 rank 3 被屏蔽，NIXL 里是 `[0, 0, 0, 1]`，Mooncake 和 NCCL EP 里是 `[1, 1, 1, 0]`。本文的例子统一用 NIXL 的写法，1 表示屏蔽。

NCCL 本体没有 mask，成员一变就新建 communicator。NCCL EP 的 LL 模式有 mask，但只用于容错，见 2.1。

**屏蔽之后：丢掉的专家怎么补回来**

一个 rank 被屏蔽，丢的不是一个专家，而是这个 rank 上的全部专家。通信库只负责跳过它，补专家是框架的事，靠 EPLB 的冗余槽位。这一部分是读 vLLM 和 SGLang 代码得到的（版本见附录 A）。

**前提：物理槽位比逻辑专家多。** 每个 rank 有固定数量的物理槽位，槽位总数大于逻辑专家数，多出来的槽位放热门专家的副本。框架维护一张“物理槽位 → 逻辑专家”的映射表。以 4 个 rank、8 个逻辑专家、每个 rank 3 个槽位为例：

```
           rank 0      rank 1      rank 2      rank 3
故障前:   [0, 1, 2]   [3, 4, 5]   [6, 0, 1]   [7, 2, 3]     12 个槽位，专家 0–3 各有 2 份
rank 3 挂: [0, 1, 2]   [3, 4, 5]   [6, 0, 1]   [-, -, -]     专家 2、3 少一份副本，专家 7 没有了
修复后:   [0, 1, 2]   [3, 4, 5]   [6, 7, 1]   [-, -, -]     把专家 0 的一个副本槽改给专家 7
```

**分三种情况：**

| 死 rank 上的专家 | 怎么办 | 要不要搬权重 |
|---|---|---|
| 在幸存 rank 上还有副本（例子里的 2、3） | 路由自然落到剩下的副本上 | 不用 |
| 没有副本了（例子里的 7），幸存 rank 上有别的专家存着两份以上 | 从副本多的专家那里让出一个槽位，改映射表 | 要：这个槽位里现在是别的专家的权重，必须换成孤儿专家的 |
| 没有副本，幸存 rank 上也没有可让的槽位 | 修不了，报错 | — |

**孤儿专家的权重从哪来。** 持有它的 rank 已经死了，不能从它那里传，所以只能重新加载：

| | vLLM | SGLang |
|---|---|---|
| 新映射怎么算 | 把死 rank 的槽位标成 -1，孤儿专家从副本数大于 1 的专家那里拿槽位，按 rank 轮流取，让各 rank 要加载的量大致相等（`vllm/v1/worker/sentinel/eplb_redistribute.py:46-144`） | EPLB 只在活跃 rank 上重新算一遍布局，死 rank 的槽位留空（`eplb/eplb_algorithms/elasticity_aware.py:35-88`） |
| 幸存 rank 之间是否协商 | 不协商。算法是确定性的，每个幸存 rank 用相同输入各算一遍，结果相同 | 不协商，同样靠确定性规则（`elastic_ep/expert_map_repair.py:1-2`） |
| 孤儿专家的权重来源 | 从磁盘重新加载。受影响的 MoE 层整层重载，不是只载一个专家（`eplb_redistribute.py:146-262`） | 幸存 rank 之间能传的走 P2P；源在死 rank 上的，从专家备份服务取，没开备份就从磁盘加载（`eplb/expert_location_updater.py:546-560`，`eplb/eplb_manager.py:485-519`） |
| 冗余不够时 | 抛 `RuntimeError`：“EPLB redundancy insufficient” | 抛 `RuntimeError`，提示加大 `--ep-num-redundant-experts`；重载失败则判定该 rank 不能继续服务 |

**对部署的含义：**

- **冗余槽位数决定能扛几个 rank 故障。** 幸存 rank 上的槽位总数必须不少于逻辑专家数，否则一定修不了。vLLM 的 `num_redundant_experts` 默认取“让专家数能被 rank 数整除”的最小值，可能是 0（`vllm/config/parallel.py:39-41, 193-199`）；这时一个 rank 都扛不住。开容错时 vLLM 是否另外检查冗余数，没有查到。
- **恢复时间里有一段是读磁盘。** 只要出现孤儿专家，就要从磁盘（或 SGLang 的备份服务）加载权重，这段时间不在 kernel 超时和存活判定的时间里，5.2(4) 和 5.4(5) 的时间账没有算它。
- **修复后模型输出恢复正确，但容量变小。** 专家一个不少，只是副本变少、少了一张 GPU。等故障 rank 换进程回来（走扩容路径），EPLB 再把专家摊回去。

出故障的那一步本身不在此列：那一步返回的是只含幸存专家的加权和，不重新归一化也不报错，框架发现 mask 变化后要丢弃并重做（见 2.0 的 ⑧）。

### 1.4 各库的分层

![各库的分层](ep_layers.svg)

图的每一行是一层，每一列是一个库。最右一列标出这一层和哪个主题有关。

三个主题不是三层，它们和层的关系是：

| 主题 | 落在哪几层 | 在这些层里做什么 |
|---|---|---|
| Fault Tolerance | 数据面、成员与一致性、使用方，并用到存活探测 | 数据面：kernel 超时后置 mask。存活探测：确认对端真的死了。成员与一致性：让幸存者达成一致。使用方：重排 expert，重做这一步 |
| Elastic EP | 使用方、成员与一致性、数据面、传输 | 使用方：决定扩缩。成员与一致性：谁在组里。数据面：预留槽位，用 mask 表达成员。传输：连接和断开 peer |
| RAS | 运行在存活探测这一层 | 观测、判断、上报；会读取数据面留下的痕迹（进度计数、超时），但不改数据面；判定结果可以给 Fault Tolerance 当第二信号 |

所以 Fault Tolerance 和 Elastic EP 是两条贯穿多层的纵线，在数据面共用同一个 mask；RAS 是最下面单独的一层，只读上面几层留下的证据，不改变它们的行为。

各家的差别也能从图里读出来：Mooncake 的成员管理、一致性和存活探测都在它的进程组层（PG）里；NIXL 和 MORI 只有数据面，这些都留给调用方。

**Mooncake PG 是什么**。后面多次提到它，这里先交代。`mooncake-pg` 是一个 `torch.distributed` 后端，定位相当于“会处理成员变化的 NCCL”；它不是 EP 库，EP 库是 `mooncake-ep`。

- **固定座位，占座可变**：建组时按 `max_group_size` 预留 rank 槽位，谁在参与由 `active_ranks` 记录。rank 离开后槽位留空，其他 rank 不重新编号，之后可以再坐回来。
- **一个协调者**：固定在 global rank 0，没有高可用。只有它能改成员，变更以带 epoch 的视图下发给所有 rank。
- **每个进程一个 Agent**：每 1 秒向协调者发心跳，并上报本地看到的链路成败。
- **故障判定**：集合通信等某个 peer 超过 10 秒后先探活，确认不在了才记为失败并上报。协调者等 30 秒收齐各方报告，算出两两连通的健康集合，再统一摘除不在集合里的成员。

也就是说，成员管理、幸存者一致、存活探测这三件事，Mooncake 在 PG 里做完了；NIXL 没有这一层，留给调用方。

“留给调用方”不等于框架要自己从头实现。进程组层和 EP 库可以分开搭配：SGLang 的运行时扩容用的就是 Mooncake PG 管成员、NIXL EP 做数据面（启动参数 `--elastic-ep-backend mooncake --moe-a2a-backend nixl`）。

### 1.5 三个主题的重合点

三个主题可以分开讨论，但有三处共用机制，设计时需要一起考虑：

| 重合点 | 涉及 | 说明 |
|---|---|---|
| mask | FT + Elastic | 屏蔽一个死掉的 rank 等于一次被动缩容；对预留槽位解除屏蔽等于加入。Mooncake 和 NIXL 都是同一个 mask 兼做两件事 |
| 故障 rank 重新加入 | FT + Elastic | 换了进程的 rank 重新加入，各家都走扩容路径（NIXL 的断开再连接、Mooncake PG 的 `join_group`、NCCL 的 `ncclCommGrow`）。只有 NCCL EP 的 `ncclEpMaskClean` 是单独的机制，但它只能让原来的进程回来 |
| 判定对端是否真的死了 | FT + RAS | kernel 超时只能说明“我等不到”，不能说明“它死了”。确认需要第二个独立信号。Mooncake PG 在库内做了（超时后探活，加协调者心跳），NIXL 没有，留给调用方 |

NCCL 本体是把 FT 和 Elastic 合并得最彻底的：`ncclCommShrink` 既是故障恢复手段也是缩容手段。它的 RAS 则完全独立，不参与前两者。

### 1.6 结论

每行是一个主题，每列是一个库。Fault Tolerance（FT）分成两行：“超时处理”是 kernel 等不到对端时怎么退出，“故障确认”是谁来确认对端真的死了并让幸存者达成一致。社区里在推进的条目见第 6 节。

| | NCCL 本体 | NCCL EP | Mooncake | NIXL EP |
|---|---|---|---|---|
| **FT 超时处理** | kernel 没有超时，靠主机置 abort 标志退出，集合通信失败 | 仅 LL 模式：超时后写本地 mask，本次调用照常返回；另有一个主机可读的错误标志 | 接收侧超时后写本地 mask，本次调用照常返回 | 同 Mooncake |
| **FT 故障确认** | 完全交给应用 | 留给调用方 | PG 超时后先探活再标记，由协调者统一改成员 | 留给调用方，要自己用带外心跳之类的第二信号确认 |
| **Elastic EP** | 每次成员变化都新建 communicator，太重，不适合在线扩缩容 | 能用 mask 屏蔽和恢复已有的 rank；加入新 rank 要 `ncclCommGrow` 加重建 EP group。弹性在 v0.4 路线图里，还没有设计 | 不重建：按最大规模预留、`connect_ranks` / `disconnect_ranks`、mask。另有进程组层 `mooncake-pg` 管成员和集合通信 | 不重建，接口和 Mooncake 相同。只有 dispatch / combine，没有进程组层 |
| **RAS** | 纯观测，不触发任何恢复 | 库内没有 | PG 的心跳和协调者直接改成员，观测和动作合一 | 没有任何存活探测 |

表里有两点要补充：

- **mask 是单边判定**。三家 EP 库的 kernel 超时都只说明“我没等到”，会误判慢 rank，所以“FT 故障确认”这一步不能省。
- **NCCL EP 一列来自头文件和文档**，kernel 没读，见第 7 节。

---

## 2. Fault Tolerance

### 2.0 总览：框架和 EP 通信库怎么配合

![EP 通信的 Fault Tolerance 流程](ep_ft_flow.svg)

图分三块，上下对齐到同一组步骤：上面是 ①–⑧ 的流程，中间是各通信库在相关步骤上的做法，最下面是两个框架的做法。框架那一栏正文不展开，只在第 5 节讨论接入时引用。

以 rank 3 挂掉为例。分工只有一条线：①–③ 是通信库的事，④–⑧ 是框架的事。

- **通信库（①–③）**：kernel 等对端数据时带超时；超时后把本地 `mask[3]` 置 1；这次调用照常返回，之后跳过 rank 3。mask 只在本 rank，不会通知别的 rank。返回的结果是幸存 expert 的加权和，没有错误码。
- **框架（④–⑧）**：每步查 mask 发现变化；用不走数据面的第二信号确认 rank 3 真的死了；让幸存者达成一致；屏蔽故障 rank、清 buffer、把它的 expert 重排到存活的 rank；重做出故障的这一步。
- **⑤ 不能省**：kernel 超时只说明“我没等到”，不说明“它死了”。只是卡了几秒的 rank 醒来后会继续跑，而别的 rank 已经不认它的数据，两边都会算错。
- **⑧ 不能省**：③ 返回的是不完整的结果，通信库不会报错，只有框架查了 mask 才知道。

下表是图中“通信库的对比”的文字版，按环节列出各家在通信库这一侧的做法：

| 环节 | NCCL 本体 | NCCL EP（LL 模式） | Mooncake EP | NIXL EP |
|---|---|---|---|---|
| 让 kernel 不无限等 | 主机置 abort 标志 | kernel 超时，默认约 100 秒 | kernel 接收侧超时 | kernel 接收侧超时 |
| 把故障告知上层 | 轮询 `ncclCommGetAsyncError` | 轮询 `ncclEpGetAsyncError`，再用 `ncclEpMaskQuery` 查是谁 | 读 `active_ranks` / mask | 轮询 `query_mask_buffer` |
| 判定谁死了 | 应用 | 无（各 rank 自判） | PG：超时后探活，协调者裁决 | 无（各 rank 自判） |
| 幸存者一致 | 应用 | 调用方 | PG 协调者（rank 0） | 调用方 |
| 这一步怎么办 | 集合通信失败 | 跳过被屏蔽的 rank，结果不完整 | 静默丢 token | 静默丢 token |

图里没有 NCCL EP 这一列，它的细节见 2.1 末尾。

“判定谁死了”这一步各家差别最大，下图把几种做法并排列出，其中框架的两格是“留给调用方”时调用方怎么补的例子。两个框架补法不同：SGLang 在框架里用带外心跳确认；vLLM 自己不确认，发现 mask 变化就暂停服务，把各 worker 的 mask 取并集后交给外部编排器决定。通信库的细节见 2.1 和 2.2：

![谁来确认 rank 真的死了](ep_ft_judge.svg)

### 2.1 NCCL 本体和 NCCL EP

先讲 NCCL 本体，NCCL EP 的容错在本小节末尾。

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

**恢复**：全体幸存者以相同的排除列表调用 `ncclCommShrink(..., NCCL_SHRINK_ABORT)`，得到新 communicator。shrink 的机制见 3.1 末尾。

**NCCL EP 的容错（仅 LL 模式）。** NCCL EP 是 NVIDIA 自己的 EP 库，建在 NCCL communicator 之上（介绍见 3.1）。它另有一套 kernel 内超时加 mask 的容错，做法和 2.2 的两家相同。以下来自头文件、API 文档和主机侧实现，kernel 没读：

- 建组时设 `enable_mask=1`。kernel 等对端超时后把该 rank 置为 masked 并跳过，同时置一个主机可读的错误标志（`include/nccl_ep.h:301-307`）。
- 超时由 `timeout_ns` 给出，默认约 100 秒，可用 `ncclEpGroupSetTimeout` 在运行时改。
- 接口是 `ncclEpMaskQuery` / `ncclEpMaskUpdate` / `ncclEpMaskClean` / `ncclEpGetAsyncError` / `ncclEpErrorClear`（`include/nccl_ep.h:1217-1287`）。mask 的取值是 1 = active，和 Mooncake 相同，和 NIXL 相反。
- mask 是各 rank 本地的，库不做存活判定，也不做幸存者一致，这两件事留给调用方。
- 被屏蔽的 rank 怎么回来、能不能换进程，属于成员变化，见 3.1。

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
| mask 的取值含义和归属 | `active_ranks`，1 表示活跃；legacy 模式下张量由调用方持有 | mask，1 表示屏蔽；库内私有分配 |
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
| 误判防护 | PG：集合通信超时（默认 10 秒）后先 `probePeerAliveByID`，不是 Alive 才 `markFailed`（`mooncake-pg/src/mooncake_worker_thread.cpp:659-669`） | 库内没有，kernel 超时就置 mask；要不要据此剔除由调用方决定 |
| 谁改成员 | PG 协调者（rank 0）在 30 秒窗口内汇总各方上报，再统一摘除成员并更新 `active_ranks` 及其设备镜像（`mooncake_worker_thread.cpp:820-827`） | 调用方 |
| 故障注入测试 | 有：rank 在 dispatch 前或 dispatch 与 combine 之间退出（`test_ep_grid.py:130-167, 352-392`）；PG 有 LD_PRELOAD 链路故障注入 | 有：rank 在 dispatch 中自杀，幸存者核对 mask 后断开（`tests/elastic/elastic.py:205-212, 592-617`），在 CI 中运行 |

Mooncake PG 的协调者不是高可用的，固定在 rank 0（`docs/source/design/mooncake-backend-pg.md:218`）。

**各自的限制**

- Mooncake：不支持 HIP，`update_memory_buffers` 显式拒绝 `torch.version.hip`（`python/mooncake/mooncake_ep_buffer.py:265-275`）；elastic `Buffer` 只支持 CUDA 和 XPU；不支持 zero-copy combine。支持的后端是 CUDA、MUSA、MACA、Intel XPU。
- NIXL：只支持 CUDA，要求 SM90+；hidden size 是编译期固定列表；top-k 不超过 16；只有两个 buffer，最多同时持有两个 kernel 的结果；UCX 错误处理是关闭的（`ucx_error_handling_mode = "none"`，`nixl_ep.cpp:981`）。

### 2.3 留给调用方的部分

Mooncake EP 和 NIXL EP 的 kernel 只做到“超时、置 mask、返回”。下面这些事通信库不做，调用方必须自己补：

| 调用方要做的事 | 原因 |
|---|---|
| 每步之后查 mask | 库不返回错误码，不查就不知道这一步的结果不完整 |
| 用第二信号确认对端真的死了 | mask 是单边判定。停顿的两侧会互相标记对方，只凭 mask 剔除会把一组 rank 拆成两半 |
| 让所有幸存者的 mask 一致 | mask 不传播，各 rank 看到的可能不同 |
| 清 buffer | 撞上死 peer 或超时的 dispatch / combine 会在 RDMA buffer 里留下写了一半或过期的 token |
| 建连和预热期间不判故障 | 各 rank 启动不齐会触发超时；NIXL 在建连期间置的标记是锁存的，成员变化后要先清一次再读 |
| 重排 expert，重做这一步 | 库只丢 token，不补结果。重排的做法见 1.3 末尾 |

第二信号这一项有个容易忽略的地方：Mooncake 的探活和协调者在 `mooncake-pg` 里，不在 `mooncake-ep` 里。调用方如果只用 `mooncake-ep` 的 elastic 模式而不用它的进程组，拿到的保护和 NIXL 一样，只有 kernel 超时。

上表各项是从 vLLM 和 SGLang 接入这两个库的代码里归纳的（`vllm/distributed/device_communicators/base_device_communicator.py:111-141`，`sglang/srt/layers/moe/token_dispatcher/nixl.py:103-198`）。框架自己的恢复流程本文不展开。

---

## 3. Elastic EP

### 3.0 总览：运行时怎么加入一个 rank

![Elastic EP 流程](ep_elastic_flow.svg)

图里的流程是 Mooncake EP 和 NIXL EP 的做法。NCCL EP 目前做不到这个流程：它建在不可变的 NCCL communicator 上，加入新 rank 要新建 communicator 和 EP group，见 3.1。下图把“新建”和“预留加 mask”两种模型放在一起：

![成员变化的两种模型](ep_elastic_models.svg)

成员变化有三种：缩容、扩容、故障 rank 重新加入。下表是第一张图中“通信库的对比”的文字版：

| | 缩容 | 扩容 | 故障 rank 重新加入 | 是否重建数据面 |
|---|---|---|---|---|
| NCCL EP | `ncclEpMaskUpdate` 屏蔽，连接不释放 | 没有，要 `ncclCommGrow` 加新建 EP group | 原进程：`ncclEpMaskClean`；换了进程：走 grow | 屏蔽和恢复不重建；加入新 rank 要重建 |
| Mooncake | `disconnect_ranks`；PG `deactivate_ranks` | `connect_ranks`；PG `join_group` + `recover_ranks` | PG `join_group`，支持原地重新加入 | 否 |
| NIXL | `disconnect_ranks` | `connect_ranks` | 断开后用同一 rank 号重新连接 | 否 |

### 3.1 NCCL EP

NCCL EP 是 NVIDIA 自己的 EP 库，建在 NCCL communicator 之上，代码在 `NVIDIA/nccl-extensions` 的 `nccl_ep/`（NCCL 主仓库的 `contrib/nccl_ep` 只剩一个指路的 README）。本节只讨论它。NCCL 本体的 `ncclCommShrink` / `ncclCommGrow` 每次都新建 communicator，太重，不适合在线服务的扩缩容，只在本节末尾作为底层机制简述。

**结论：NCCL EP 目前没有 Elastic EP。** 它有 mask，但只覆盖容错；能屏蔽和恢复已有的 rank，不能加入新 rank。

- **mask（仅 LL 模式）**：容错用的 mask、超时和接口见 2.1 末尾。这里只看它能不能用来改成员。
- **能做的：屏蔽和恢复已有的 rank。** `ncclEpMaskUpdate` 是一次本地的主机到设备拷贝（`nccl_ep.cc:9433-9443`），框架可以用它主动屏蔽一个 rank，相当于轻量缩容，但连接和 buffer 不释放。`ncclEpMaskClean` 让被屏蔽的 rank 回到同一个 communicator，它是集体调用，带跨 rank 的 barrier，并重置 RDMA 缓冲区（`nccl_ep.cc:9445-9514`）。这两步都不重建 communicator。
- **不能做的：扩容和换 rank。** EP group 从一个已有的 communicator 创建（`ncclEpCreateGroup(ep_group, comm, config)`），rank 数就是 communicator 的 rank 数。没有“按最大规模预留空位”的参数，也没有 `connect_ranks` / `disconnect_ranks` 这类接口。头文件写明：`ncclEpMaskClean` 只用于让同一个 communicator 里延迟的 rank 回来，替换 rank 需要新的 communicator（例如 `ncclCommGrow`）和新的 EP group（`include/nccl_ep.h:1248-1250`）。
- **在途**：NCCL EP v0.4 路线图里有一条 “Elastic expert parallelism”，内容是支持通信组的增长和收缩，以及在 GPU 资源变化时重新映射 expert（nccl-extensions [#41](https://github.com/NVIDIA/nccl-extensions/issues/41)，2026-11-17，没有给日期和设计）。另有一个未合入的 PR [#33](https://github.com/NVIDIA/nccl-extensions/pull/33)（`nccl_ft`）给普通集合通信加超时和 active-rank mask，用 `ft_converge` 协商幸存集合、`ft_rejoin` 让卡住但还活着的 rank 回来，都不重建 communicator。它不是 EP 库，也不处理新进程加入。

注意：NCCL EP 文档里的 “elastic buffer” 指 GPU 加 CPU 混合的接收缓冲区，和扩缩容无关。

**底层：NCCL 本体的 shrink / grow。** NCCL EP 要加入新 rank 时只能走这条路，所以简述它重在哪：

- communicator 不可变。`ncclCommShrink`（2.27.3）和 `ncclCommGrow`（2.29.2）都返回一个新的 communicator，旧的要销毁。
- 传输层全部重建。grow 时所有 rank（包括没变的）都跑一遍完整的 `initTransportsRank`；shrink 重建 comm 结构、bootstrap 环、拓扑、通道和全部传输连接（`src/init.cc:2320, 3832-4025`）。
- 要先静默，而且是集体调用。父 communicator 上不能有未完成的操作（`NCCL_SHRINK_ABORT` 模式除外）；shrink 不做协商，每个幸存者必须传入相同的排除列表（`docs/userguide/source/api/comms.rst:127-134`）。
- 新建 communicator 之后，EP group 也要重新创建。
- 没有耗时数据，“重”是从重建范围推出来的。NCCL 维护者自己把 shrink 定位成计划内缩容的手段，面向成员很少变的训练场景。

### 3.2 Mooncake 与 NIXL

两者的 elastic 接口同名同参。Mooncake 没有在文档里声明与 NIXL 兼容，但它对未实现的参数报的错是 “Mooncake EP does not implement NIXL round_scale” 和 “...the NIXL LogFMT combine format”（`python/mooncake/mooncake_ep_buffer.py:960, 1266`），说明这套接口是照着 NIXL 的签名做的。

**API 长什么样**

接口分两层，对应 1.4 图里的两层：

| 层 | 管什么 | NIXL | Mooncake |
|---|---|---|---|
| EP 库（数据面） | dispatch / combine，连接和断开 peer，mask | `nixl_ep.Buffer` | `mooncake-ep` 的 `Buffer`，接口和 NIXL 同名 |
| 进程组（成员） | 谁在组里，谁能加入，谁被摘除 | 没有 | `mooncake.pg` |

下面两段代码各对应一层。它们是按源码里的函数签名拼出来的示意，展示调用顺序，不是可以直接运行的例子，省略了与成员变化无关的参数。

**第一层：EP 库。** 两个库共用同一套接口，以 8 个槽位、先启动 4 个 rank、再加入 rank 4 为例。把 `nixl_ep.Buffer(...)` 换成 `mooncake` 的 `Buffer.create_elastic(...)`，后面的调用一样（签名见 `nixl_ep/buffer.py:50-57, 182-195, 372-497` 和 `mooncake_ep_buffer.py:157-165, 246-450, 944-956`）。

```python
# ---- 每个 rank 启动时 ----
buf = nixl_ep.Buffer(rank=my_rank, tcp_store_group=store, timeout_ms=30_000)
buf.update_memory_buffers(num_ranks=8,              # 按最大规模预留，之后不能再改
                          num_experts_per_rank=E,
                          num_rdma_bytes=nbytes)
buf.connect_ranks([0, 1, 2, 3])                     # 连上当前已有的 rank；没连的槽位默认是屏蔽的

# ---- 每一层 MoE ----
recv_x, recv_count, handle, event, hook = buf.dispatch(
    x, topk_idx, num_max_dispatch_tokens_per_rank,
    num_experts=8 * E)                              # 可以一直按容量宽度跑，缺席的 rank 由 mask 遮住
out, event, hook = buf.combine(expert_out, topk_idx, topk_weights, handle)

# ---- 扩容：rank 4 加入（现有 rank 上执行）----
buf.connect_ranks([4], activate=False)              # 连上但保持屏蔽，不向它发 token
# ……等所有 rank 都连好，由调用方挡住 forward……
buf.update_mask_buffer(4, False)                    # 提交：解除屏蔽，从下一次 dispatch 起生效

# ---- 缩容：rank 4 离开 ----
buf.update_mask_buffer(4, True)                     # 先屏蔽
buf.disconnect_ranks([4])                           # 再断开（NIXL 的 disconnect 本身也会隐式屏蔽）

# ---- 查询 mask（Fault Tolerance 用的也是它）----
status = torch.zeros(8, dtype=torch.int)
buf.query_mask_buffer(status)                       # 1 表示屏蔽，0 表示参与
buf.clean_mask_buffer()                             # 复位：已连接的解除屏蔽，未连接的屏蔽
```

**第二层：进程组。** 只有 Mooncake 有，都是 `mooncake.pg` 模块里的函数，第一个参数是进程组后端（`mooncake-pg/torch/src/pg_py.cpp:307-315`）：

```python
from mooncake.pg import (get_active_ranks, get_peer_state, extend_group_size_to,
                         join_group, recover_ranks, activate_ranks, deactivate_ranks)

get_active_ranks(pg)            # 当前成员张量
get_peer_state(pg, [4])         # 这些 rank 是否已经准备好被激活
join_group(pg)                  # 新 rank 或重启的 rank 调用：发布端点，等待被激活
recover_ranks(pg, [4])          # 现有 rank 调用：向协调者提议激活（和 activate_ranks 是同一个实现）
deactivate_ranks(pg, [4])       # 计划内离开：主动宣告，不等超时
```

两层怎么配合：进程组决定“rank 4 现在算不算成员”，调用方据此去调 EP 库的 `connect_ranks` / `update_mask_buffer`。只用第一层也可以，这时成员由调用方自己管。SGLang 的扩容是第二层用 Mooncake PG、第一层用 NIXL EP。

**接口对照**

| | Mooncake `Buffer`（elastic 模式） | NIXL `nixl_ep.Buffer` |
|---|---|---|
| 创建 | `Buffer.create_elastic(rank, tcp_store_group, timeout_ms=30000, metadata_timeout_ms=300000, ...)` | `Buffer(rank, tcp_store_group, timeout_ms=30_000, ...)` |
| 定容量 | `update_memory_buffers(num_ranks, num_experts_per_rank, num_rdma_bytes)` | 同名同参，只能调用一次（`nixl_ep.cpp:209-217`） |
| 连接 | `connect_ranks(remote_ranks, activate=True)` | 同 |
| 断开 | `disconnect_ranks(remote_ranks)` | 同，且隐式屏蔽该 rank（`nixl_ep.cpp:534-539`） |
| mask | `update_mask_buffer` / `query_mask_buffer` / `clean_mask_buffer` | 同 |
| 其它 | `barrier()`、`set_tcp_store_group` | `barrier()` |

Mooncake 的 EP 库另有一套旧的调用方式（legacy，SGLang 的 Mooncake 路径在用）：`Buffer(group, num_ep_buffer_bytes)` 依附于进程组，没有 connect / disconnect，每次 `dispatch` / `combine` 都传入进程组维护的 `active_ranks` 和 `timeout_us`，成员变化后调 `update_ep_member()`。它和上面的 elastic 接口是同一个库的两种用法。

**内部做法**

| | Mooncake | NIXL |
|---|---|---|
| 预留 | buffer 按容量 rank 数分配；QP 为所有容量槽位预先创建（`mooncake-ep/src/mooncake_ep_buffer.cpp:137`） | 布局始终按 `max_num_ranks` 构建；未连接的槽位初始即屏蔽（`nixl_ep.cpp:298-299, 593-594`） |
| 元数据交换 | TCPStore，键 `MOONCAKE_EP/{src}/{dst}`，交换后删除（`python/mooncake/mooncake_ep_tcpstore.py:79-95`） | TCPStore，键 `NIXL_EP/{rank}`；或 etcd（`nixl_ep/buffer.py:452-468`） |
| 连接一个 peer | 只重置并连接该 peer 的 QP 切片（`mooncake_ep_buffer.cpp:379-411, 467-523`） | `loadRemoteMD` 加内存视图；端点创建在 NIXL/UCX 内部 |
| 生效时机 | `update_mask_buffer(rank, False)` 时提交：设备同步，发布 P2P 槽位，清零 barrier 计数（`mooncake_ep_buffer.cpp:583-628`） | 下一次 `update_mask_buffer` / `clean_mask_buffer` 时提交：设备同步，替换视图（`nixl_ep.cpp:906-922`） |
| `activate=False` | 连上但保持屏蔽，之后显式解除 | 同 |
| 断开 | 设备同步，屏蔽，QP 置零，解除 P2P 映射，清 barrier 字 | 屏蔽，重排视图并提交，`invalidateRemoteMD` |
| 并发要求 | 调用方串行化 connect / disconnect | `connect_ranks` 可与 dispatch / combine 并发（`buffer.py:477-479`） |
| 传输 | 节点间 IBGDA，节点内 CUDA-IPC / NVLink | NIXL 设备 API 经 UCX：有指针走 NVLink 直接读写，否则 RDMA |

**CUDA graph 能否保留**

成员变化后如果 graph 用不了，只能退回 eager 执行。[SGLang 扩容博客](https://www.lmsys.org/blog/2026-10-21-elastic-ep-scaling-nixl)给出的对比是：扩容后 eager 约 370 tok/s，用 graph 约 1200 tok/s，差 3 倍多。

要想不重新捕获 graph，kernel 的输入位置和形状就不能变。在库这一层，两个库都做到了这一点；框架用不用是另一回事，SGLang 目前只在 NIXL 路径上保留 graph（见 3.0 图的“框架的对比”）。

- NIXL：kernel 是预编译的，成员变化不重编译。与成员相关的输入都在固定的设备指针后面（mask、内存视图表、按最大容量的布局）。dispatch 的宽度可以取当前活跃上界到容量之间的任意值，通过 `num_experts` 参数给定（`nixl_ep.cpp:236-256`）。
- Mooncake：elastic 模式同样有 `num_experts` 选择每次调用的 rank 上界（`mooncake_ep_buffer.cpp:746-755`）。

**故障 rank 重新加入**

| | Mooncake | NIXL |
|---|---|---|
| 机制 | `mooncake-pg`：固定的 rank 槽位加 `active_ranks`，rank 0 上有协调者 | 幸存者 `disconnect_ranks([r])` 之后 `connect_ranks([r])`，新进程复用 rank 号 |
| 加入方 | `join_group`：静默，排空任务，重新发布端点，等待被激活，最长 300 秒（`mooncake-pg/src/mooncake_communicator.cpp:1721-1762`） | 新建 Buffer 后 `connect_ranks` |
| 幸存方 | `get_peer_state` 查看是否可激活；`recover_ranks` 向协调者提议激活 | `connect_ranks` 会清零该 rank 的 barrier 计数并解除屏蔽（`nixl_ep.cpp:500-501`） |
| 集合通信 | PG 的集合通信跳过非活跃 rank（`mooncake_worker_thread.cpp:606, 644`） | 没有集合通信层 |
| 状态再同步 | PG 负责 | dispatch / combine 标志不需要再同步（每次调用清理下一个 buffer） |
| 已知问题 | 协调者单点 | 测试在断开后 sleep 5 秒，以避开元数据失效和重新加入之间的竞争（`tests/elastic/elastic.py:570-572, 617`） |

**一句话的差别**：两者的 EP 数据面接口相同。Mooncake 多一个进程组层，把成员、集合通信、重新加入都管了；NIXL 只有 dispatch / combine，成员协调留给调用方，耦合更少。调用方可以自己做成员协调，也可以给 NIXL EP 配一个进程组层，SGLang 的扩容就是 Mooncake PG 加 NIXL EP。

### 3.3 留给调用方的部分

Mooncake 和 NIXL 提供的是预留、连接、断开、改 mask 这几个动作。下面这些事由调用方负责：

- **什么时候扩缩、扩缩谁**：库没有策略，由框架或更外层的编排器决定。
- **提交点的一致**：所有 rank 都连好之后才能一起解除屏蔽，这段时间调用方要挡住 forward。Mooncake 还要求调用方把 connect / disconnect 串行化。
- **expert 布局**：成员变化后 expert 怎么重新分布，库不介入，靠框架的 EPLB。
- **新 rank 的预热**：新 rank 可以先把所有远端 rank 屏蔽，自己单独跑一次 forward 来捕获 CUDA graph，再加入。
- **故障 rank 重新加入**：NIXL 只提供断开再连接，谁来发起、何时算恢复完成由调用方定；Mooncake 这一步在 PG 里做完了。

这套做法的代价和限制：

- **预留占显存**：上限定得越高，现有 GPU 上预留的通信 buffer 越多，留给 KV cache 的显存越少。
- **按最大容量跑会变慢**：vLLM #54985 报告，复用 CUDA graph 后 24 张 GB200 上的扩容停顿从 40.3 秒降到 1.0 秒，但 dispatch buffer 按最大容量分配，某些 expert 实现的 decode 吞吐下降 13–77%（PR 作者自报，未复现）。
- **第一次变宽的 dispatch 较慢**：博客说 NIXL 的新连接是惰性完成的，第一次按新宽度 dispatch 时才付建连成本。这一点没有在代码里核对。
- **不能回滚**：SGLang 的实现里，新 rank 进入进程组之后不支持自动回滚，收尾阶段失败可能要整体重启。

---

## 4. RAS

### 4.0 总览：从证据到诊断

![RAS 流程](ep_ras_flow.svg)

图的结构和 2.0 的图相同：上面是 ①–⑦ 的流程，中间是各通信库的做法，最下面是框架自己做的部分，正文不展开。

RAS 在后台持续运行，走独立的带外链路，不在数据通路上。

- **证据有两个来源（①②）**：带外心跳说明对端进程和带外网络还在；数据面留下的痕迹（kernel 的进度计数、传输层错误、EP 等待超时）说明数据通路是否在前进。
- **判断要组合多种证据（③–⑤）**：单一信号会误判。心跳停了可能只是带外网络断了，进度停了可能只是在等别的 rank。
- **①–⑥ 只观测，不改变数据面的行为**。⑦ 是 RAS 和 Fault Tolerance 的交点：RAS 的判定可以当作 2.0 图里步骤 ⑤ 要的第二信号。
- **各家差别最大的是 ⑦**：NCCL 止步于 ⑥，应用拿不到 RAS 的判定；Mooncake PG 的协调者直接据此摘除成员，但协调者是单点；NIXL EP 没有 RAS，存活判断留给调用方。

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

NIXL 的这个缺口要调用方自己补，例如在 TCP store 上做带外心跳。

### 4.3 MORI：RFC #811（在途）

[ROCm/mori#811](https://github.com/ROCm/mori/issues/811) 是 i-chaochen 于 2026-10-20 提的 RFC，目前 open。它提议给 MORI 加一个每进程一个的 RAS 运行时，只做检测、定位、上报，不做恢复。设计照着 RCCL（AMD 版 NCCL）的 RAS 来，所以形态最接近 4.1 的 NCCL。

- **定时器**：心跳 1 秒，5 秒告警，20 秒判不可达，重连被拒 60 秒后放弃。和 NCCL 的 1 / 5 / 20 / 60 秒一致。
- **三种证据组合判断**：带外心跳、数据面进度计数、传输层已有的错误。RFC 明确不凭单一信号下结论，例如“心跳没了但数据还在走”判为带外网络问题，而不是对端死亡。
- **判死很保守**：超时不会改成员状态。同节点靠 pidfd 确认进程退出，跨节点只报“疑似退出”。也就是说跨节点时它给的是证据，不是结论，剔除与否仍要有人决定（见 5.4(1)）。
- **和 NCCL 的差别**：有给框架用的进程内事件轮询 API，NCCL 没有（见 4.1）；指标接进 MORI 现有的 Prometheus / Grafana。
- **EP 部分（P4-E 阶段）**：dispatch / combine kernel 写设备进度计数，主机线程镜像出来；按 rank 比较操作序号找出落后的 rank，再沿“谁在等谁”找根因。计数不动只报“执行停滞”，有 GPU 故障证据才报“疑似挂死”。
- **进度**：先做的是 MORI-IO，不是 EP。运行时、心跳链路、链路往返时间和时钟偏移这三个 PR（#908、#909、#910）已合入 main；EP 部分排在第一个里程碑之后，还没开始；供恢复用的钩子在最后一期（P8），只有计划。

---

## 5. 对 MORI 的建议

前面各节只描述别家的做法，建议集中放在这里。

建议针对的是 MORI 的两个在途条目，先交代它们目前的样子：

- **PR #1134**（open）：给节点内的 kernel 加 peer 等待超时、本地 mask（`peerFaultMask`）和 `recover()`。默认超时是 0，也就是不超时；只覆盖节点内。评审中实测到一个问题：mask 是单边判定，一个只是迟到的 rank（主机卡顿或首次 JIT 编译）会继续跑，并产生错误的结果。PR 目前的处理是在文档里约定：任一 rank 置位后，由调用方通知所有 rank 并全员调用 `recover()`。
- **RFC #811**（open）：MORI RAS，定位是检测、定位、上报，不做恢复，内容见 4.3。带外心跳已合入（#908 至 #910）；和 EP 相关的设备进度计数在 P4-E 阶段，供恢复用的钩子在 P8 阶段，都还没实现。

### 5.1 汇总

每条的理由和参照见 5.2 至 5.4。

| 主题 | 建议 | 详见 |
|---|---|---|
| Fault Tolerance | mask 只作嫌疑，剔除要有第二信号 | 5.2(1) |
| Fault Tolerance | 加世代号；去掉对全员 `recover()` 的依赖 | 5.2(2)(3) |
| Fault Tolerance | 超时和静默期成体系，启动和预热期不判故障 | 5.2(4) |
| Fault Tolerance | 补跨节点路径 | 5.2(5) |
| Fault Tolerance | 先接 vLLM：路径最短，vLLM #72104 已在做；要先确认 vLLM 路径上谁来确认故障 | 5.2(6) |
| Fault Tolerance | 超时置 mask 时同时置一个主机可读的错误标志 | 5.2(7) |
| Fault Tolerance | 幸存者一致不在库里做，但要写明由谁做 | 5.2(8) |
| Elastic EP | 对齐 Mooncake / NIXL 共用的接口，走 NIXL 的形态，自己不做进程组层，可搭配 Mooncake PG | 5.3(1)(2) |
| Elastic EP | 按最大规模预留对称内存，kernel 按最大宽度构建 | 5.3(3)(4) |
| Elastic EP | expert 布局修复留给框架 | 5.3(5) |
| Elastic EP | 接入 SGLang 的工作量明显大于 vLLM，参照 NIXL 路径 | 5.3(6) |
| RAS | 由 RAS 提供第二信号（跨节点时只是证据，不是结论），并给出进程内查询接口 | 5.4(1)(2) |
| RAS | EP kernel 的超时作为 RAS 的事件源，定时器与 kernel 超时一起定 | 5.4(4)(5) |

### 5.2 Fault Tolerance

**(1) mask 只作嫌疑，剔除要有第二信号。**
#1134 评审实测到的错误结果，根因是把“我等超时了”直接当成“它死了”。NIXL 有同样的问题，SGLang 不得不在框架里补心跳；Mooncake 则在 PG 层超时后先探活。可选的落点：

- 留给框架做，像 NIXL 那样。要求 mask 语义对框架明确，#1134 的文档已经是这个口径。代价是每个框架都要各自实现一遍，而且两个框架的补法不同：SGLang 在框架里补了带外心跳；vLLM 自己没有独立心跳，判定交给外部编排器（见 5.2(6)）。
- 在库内做，像 Mooncake PG 那样。MORI 没有进程组层，对应的位置是 RAS，见 5.4。

**(2) 加世代号。** `recover()` 递增，握手时携带，世代不一致的数据被拒收而不是当成有效 token。这能把“迟到 rank 产生错误行”变成“迟到 rank 被明确拒绝”。SGLang 的 barrier cycle id 和表决 epoch 是同一思路。世代号只有各 rank 一致才有用，所以它要么由调用方在成员变更时统一下发（Mooncake PG 的带 epoch 视图是这个做法），要么按 peer 维护并在握手时交换；只靠各 rank 本地各自递增是不够的。

**(3) 考虑去掉对全员 `recover()` 的依赖。** Mooncake 和 NIXL 的协议在每次调用时清理下一个 buffer，故障后不需要显式的全员恢复步骤。#1134 要求所有存活 rank 在静默状态下调用 `recover()`，这本身就需要调用方先解决一致性问题。这一条和 (2) 要一起设计：如果去掉全员 `recover()`、改成按 rank 清零，世代号就不能再靠 `recover()` 递增，要换成上面说的下发或握手交换。

**(4) 超时和静默期要成体系。** 现有量级：

![各家的超时和判定时间](ep_timers.svg)

图中数值的出处和其余几项见下表：

| 来源 | 值 |
|---|---|
| Mooncake EP elastic 模式 | 默认 30 s |
| NIXL EP | 默认 30 s；NIXL 的 CI 用 10 s |
| NCCL EP | 默认约 100 s，可用 `ncclEpGroupSetTimeout` 在运行时改 |
| SGLang 给 Mooncake 的 `timeout_us` | 10 s，首次执行不设 |
| Mooncake PG 集合通信超时 | 默认 10 s，之后探活 |
| Mooncake PG 协调者心跳超时 | 30 s |
| SGLang 对 NIXL 的心跳判停 | 10 s |
| SGLang 对 NIXL 的成员变化静默期 | 30 s |
| vLLM 测试期望的发现时间（vllm#72156） | 75 s 内 |
| NCCL IB 重试耗尽 | 约 30 s |

框架都单独处理了启动和预热期不能判故障的问题。MORI 值得提供明确的状态（例如首次 dispatch 完成前不计时），而不是让每个框架各自绕。

**(5) 补跨节点路径。** #1134 只覆盖节点内。多节点部署里，整节点失效（掉电、内核崩溃、网络断开）表现为跨节点的 peer 同时不可达，节点内的超时覆盖不到；Mooncake 和 NIXL 都覆盖了跨节点。节点内和跨节点故障哪个更常见，本文没有数据。跨节点还要处理 RDMA 状态：

- vLLM 恢复时清零整个 RDMA 接收 buffer。#1134 的 `recover()` 清的是握手状态，没有清 token buffer。
- NIXL 和 Mooncake 断开时都重置或失效该 peer 的 QP。
- NIXL 发送侧没有超时，且关闭了 UCX 错误处理。
- MORI-IO 侧 #732/#716 已有 `PeerFailureTracker` 和 QP 拆除（#1037），EP 的 QP 能否复用需要确认。

**(6) 接入 vLLM 的路径最短，且已经有人在做。** vLLM issue #72156 列出了后端要满足的三个条件：设备侧等待有界、超时后屏蔽 rank、实现四个 manager 方法。草稿 PR #72104 给 MoRI 的 manager 加了这些方法并加入 `FT_BACKEND_SET`，依赖 #1134。它的端到端测试期望 75 秒内发现故障；peer 等待超时取 `--cpu-distributed-timeout-seconds`（默认 30 秒），而首次 JIT 编译可能超过 30 秒造成误判，这一点需要和 (4) 一起解决。

接 vLLM 之前要先确认一件事：vLLM 路径上谁来做 (1) 里的第二信号。按 2.0 图里读到的 vLLM 做法，它每步查故障标志，为真就抛异常并暂停服务，把各 worker 的 mask 取并集（任一怀疑即排除），然后等外部编排器下发 retry 或 scale_down；它自己没有独立心跳。这带来两个后果：

- 一个只是迟到的 rank 也会让服务暂停，并可能被排除。误判的代价从“算错”变成“停一次服”，是否可接受取决于编排器怎么决定。
- 被排除的迟到 rank 醒来后是否会被通知、会不会继续往别人的 buffer 里写，vLLM 侧的代码没有核对。(2) 的世代号在这条路径上尤其需要。

所以“先接 vLLM”成立的前提是：要么编排器有可靠的存活信息（例如 pod 状态），要么 MORI RAS 的判定能交给它。这一点应在 #72104 的评审里问清楚。

**(7) 超时置 mask 时同时置一个主机可读的错误标志。** NCCL EP 的 kernel 在屏蔽一个 rank 时会写一个 pinned 的主机标志，调用方用 `ncclEpGetAsyncError` 读它，不需要 GPU 同步（`include/nccl_ep.h:1261-1273`）。Mooncake 和 NIXL 要调用方每步把 mask 拷回主机才知道有没有变化。#1134 可以照 NCCL EP 的做法加一个，框架每步的检查就只是一次主机内存读。

**(8) 幸存者一致不在库里做，但要写明由谁做。** 前面把“确认对端死了”和“让幸存者达成一致”分成两件事。(1) 和 5.4 只安排了前者。后者 MORI 没有对应的层，按 5.3(2) 也不建议自己做，目前的落点是：

- vLLM 路径：框架把各 worker 的 mask 取并集，幸存者投票后一起提交。
- SGLang 路径：框架在 TCP store 上表决。
- 搭配 Mooncake PG：由 PG 协调者做，但 Mooncake PG 在 ROCm 上只有原型（Mooncake #5202，没有 PR），短期内指望不上。

#1134 的文档应当写明：库只保证每个 rank 本地的 mask，一致性是调用方的责任，以及调用方在达成一致之前不能读哪些结果。

### 5.3 Elastic EP

**(1) 对齐 Mooncake / NIXL 共用的那组接口。** 两个库和两个框架已经收敛到同一组：

- `update_memory_buffers(num_ranks, ...)`：按最大 rank 数预留，之后容量固定；
- `connect_ranks(ranks, activate=False)`：连上但保持屏蔽；
- `update_mask_buffer(rank, False)`：提交时解除屏蔽；
- `disconnect_ranks(ranks)`：断开并隐式屏蔽；
- dispatch 可以按容量宽度运行，缺席的 rank 由 mask 遮住。

#1134 已有 mask 读写，缺的是连接/断开、按最大规模预留、以及按容量宽度运行。对齐之后 vLLM 侧几乎可以照搬 `nixl_ep` 和 `mooncake_ep` 的 manager。

**(2) 走 NIXL 的形态，MORI 自己不做进程组层。** Mooncake 的重新加入和成员协调依赖它自己的进程组后端，MORI 没有对应的层，补一个的工作量和耦合都很大。NIXL 的形态（只做 dispatch / combine，成员协调留给调用方）与 MORI 现状更接近。代价是判定要靠框架或 RAS，见 5.2(1) 和 5.4。

不自己做，不等于用不上。SGLang 的扩容是 Mooncake PG 加 NIXL EP 的组合，MORI EP 可以站在 NIXL EP 的位置上。前提是 Mooncake PG 能在 ROCm 上跑，这正是 Mooncake #5202 在做的事（把 `mooncake-pg` 移植到 HIP，并把 active-rank 查询接口稳定下来给外部的 EP dispatcher 用），目前只有原型，没有 PR。

NCCL EP 走的是另一条路，目前不值得跟：它建在不可变的 communicator 上，所以扩容绕不开 grow 和重建 EP group（见 3.1）。MORI EP 没有这个约束。

**(3) 最连续的实现方案**：按最大 `worldSize` 预留对称内存，对未加入的 rank 预置 mask，加入时清 mask。需要验证进程重启后对称内存的重新映射（shmem 堆、跨设备 barrier 对象）。NIXL 在重连时清零该 rank 的 barrier 计数，Mooncake 在提交时清零，MORI 的握手计数也需要一个按 rank 清零的入口，而不是 #1134 那种全员 `recover()`。

**(4) kernel 按最大宽度构建。** DeepEP V2 把 rank 数做成 JIT 模板常量，是它不支持弹性的直接原因。MORI v2 flydsl 同样在构建 op 时特化。要在成员变化时不重编译、复用 CUDA graph，kernel 需要按最大宽度构建并靠 mask 跳过未加入的 rank。

**(5) expert 布局修复留给框架。** 两个框架都靠 EPLB 冗余 expert 自己处理，Mooncake 和 NIXL 也都不介入。

**(6) 接入 SGLang 的工作量明显大于 vLLM。** SGLang 的故障恢复绑在 Mooncake PG 上。如果目标是 SGLang，NIXL 路径是更可行的参照，因为它只需要 mask 查询、连接/断开和预留宽度。MORI 已关闭的 PR #175 那种按调用传入 `active_ranks` 的形态只在想复用 SGLang 的 Mooncake 路径时才有意义。

### 5.4 RAS

**(1) RAS 可以承担 Mooncake PG 在判定上的角色。** 5.2(1) 需要一个独立于数据面的存活判断。Mooncake 用 PG 的探活和协调者心跳做，NIXL 没有而由 SGLang 补。RFC #811 已有的带外心跳、同节点 pidfd 退出确认和 P4-E 的等待依赖链，在设计上比这两者能区分更多情况：进程退出、心跳超时和 GPU 进度停滞。这是设计和已运行的实现相比，RFC 的这部分还没有实现，准不准要等实测。

有一处限制要说清楚：RFC 的判死很保守（见 4.3），同节点能靠 pidfd 确认进程退出，跨节点只报“疑似退出”，而且超时不改成员状态。所以跨节点时 RAS 给的是证据，不是结论。把“疑似”变成“剔除”的决定仍然要有人做：框架、外部编排器，或 P8 的恢复钩子。建议在 RFC 里明确这一步由谁做、按什么规则做（例如“心跳停止加 kernel 超时加进度停滞，三者同时成立即可剔除”），否则 RAS 接上之后跨节点故障仍然没有人下结论。

**(2) 观测和动作保持分离，但要给出进程内查询接口。** Mooncake PG 把判定和摘除合在协调者里，简单但带来单点。NCCL 把两者彻底分开，结果是 RAS 的判定应用拿不到。MORI RFC 的四者分离原则更接近 NCCL，但它设计了给框架用的进程内事件轮询 API（见 4.3），这一点比 NCCL 好。还缺的是按 rank 的查询：让框架或 EP op 能问“rank X 现在是什么状态”，而这要等 P4-E。

**(3) 时间上对不上。** P4-E 在第一个里程碑之后，P8 更晚，而 #1134 现在就在评审。短期内 #1134 只能像 NIXL 那样把判定留给框架；可以先约定好 mask 的语义和 RAS 事件名（`PROGRESS.PEER_WAIT_TIMEOUT`），让两边之后能接上。

**(4) EP kernel 的超时应当成为 RAS 的事件源。** #1134 的 kernel 置 mask 时，本身就是一条高价值的证据。Mooncake 的 worker 在超时后会主动向协调者上报链路事件。P4-E 的 `PROGRESS.PEER_WAIT_TIMEOUT` 目前设计为由进度计数推断，直接读 `peerFaultMask` 会更直接。

**(5) 定时器要与 5.2(4) 的超时一起定。** MORI RAS 链路超时 20 秒、判死 60 秒；Mooncake 是集合通信 10 秒加探活、协调者心跳 30 秒。如果 EP kernel 超时短于 RAS 的判定时间，置 mask 时 RAS 还没有结论。按现在的默认值算：kernel 超时 30 秒，RAS 判死 60 秒，vLLM 的测试期限 75 秒，从故障发生到 RAS 给出结论要 60 秒，留给一致和修复的只有 15 秒。可选的方向是让 RAS 在收到 kernel 超时事件后加速判定（见 (4)），或者把 20 秒的“不可达”当作足够的第二信号。各家数值的对比见 5.2(4) 的时间轴图。

---

## 6. 社区动态：在推进的 RFC、issue 和 PR

本节只列 2026-12-08 仍在推进的条目（open 且近期有更新，或近期已合入）。

状态和日期：带 ✓ 的条目当天用 GitHub API 核对过。评论要点来自页面摘要，不是逐字引用，引用前应回原页面核对。

### 6.1 框架侧和通信库直接有关的条目

框架自己的容错和弹性设计不在本文范围内，这里只列对通信库提出要求、或暴露通信库问题的条目。

| 条目 | 状态 | 和通信库的关系 |
|---|---|---|
| vLLM Issue [#72156](https://github.com/vllm-project/vllm/issues/72156) ROCm EP 容错 ✓ | open，2026-12-06 提出 | 列出后端要满足的三个条件：设备侧等待有界（测试期望 75 秒内发现）、超时后屏蔽 rank、四个 manager 方法（查 mask、查故障、清 buffer、改 mask）。给出两条路径：走 MoRI，或走 ROCm 的 DeepEP 分支 |
| vLLM PR [#72104](https://github.com/vllm-project/vllm/pull/72104) ✓ | open，草稿 | 给 MoRI 的 manager 加上这四个方法。依赖 [ROCm/mori#1134](https://github.com/ROCm/mori/pull/1134)，还没有人评审 |
| vLLM PR [#69792](https://github.com/vllm-project/vllm/pull/69792) ✓ | open，两个批准 | 统一设置 all2all kernel 超时。同一个超时在不同库上后果不同：`nixl_ep` 是屏蔽对端，`deepep_v2` 是 trap |
| vLLM PR [#63134](https://github.com/vllm-project/vllm/pull/63134) | 已合入（2026-12-05） | 标题是修 EPLB 的 NIXL agent 复用，并启用 MI355 上的扩缩容测试。这里的 NIXL 用来传 EPLB 的 expert 权重，不是 NIXL EP；PR 写明用到 NIXL EP 的那个用例在 ROCm 上跳过，因为镜像里没装。NIXL 要求升到 1.6.0。2026-12-09 用 GitHub API 读了 PR 正文 |
| vLLM RFC [#42515](https://github.com/vllm-project/vllm/issues/42515) ✓、SGLang RFC [#35376](https://github.com/sgl-project/sglang/issues/35376) ✓ | open | 面向外部编排器（K8s）的扩缩容契约。对通信库的含义：扩缩容的发起方在引擎之外，库只需要提供机制 |
| SGLang PR [#47859](https://github.com/sgl-project/sglang/pull/47859) ✓ | open，评审中 | 让 Mooncake EP 也能做扩容。评审指出缩容和 recover 在这条路径上会挂住，所以改成显式拒绝 |
| SGLang PR [#54375](https://github.com/sgl-project/sglang/pull/54375) | 已合入（2026-12-08） | 把 NIXL EP 和扩容测试注册进 CI，但跳过了已知不稳定的 NIXL / Mooncake 故障用例 |

### 6.2 Mooncake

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

### 6.3 NIXL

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

### 6.4 NCCL、NCCL EP 和 DeepEP

| 条目 | 状态 | 主题 | 内容 | 评论要点 |
|---|---|---|---|---|
| RFE [#2501](https://github.com/NVIDIA/nccl/issues/2501) Native per-operation timeouts ✓ | open，维护者 lrbison 已认领 | FT | 要求集合通信和 P2P 有原生的按操作超时，用来替掉 PyTorch 里约 1500 行的 watchdog | lrbison 的顾虑：通知不在数据流里，下游 kernel 分不清自己读到的数据是否有效。这和本文 2.0 里“⑧ 不能省”是同一个问题 |
| Issue [#2483](https://github.com/NVIDIA/nccl/issues/2483) GIN：失败的 put 对设备代码不可见 ✓ | open，无维护者回应 | FT | put 失败后，不带超时的 flush 照常返回，对端什么也没收到；带超时的 flush 返回超时而不是错误；`ncclCommAbort` 15 秒没返回 | 用 GIN 做 EP kernel 的库会直接受影响，包括 Mooncake #6013 |
| Issue [#2506](https://github.com/NVIDIA/nccl/issues/2506) ✓ | open，已复现 | FT | 同节点的 peer 死后，`ncclCommFinalize` / `Destroy` 永远等下去（2.31 起） | — |
| Issue [#2567](https://github.com/NVIDIA/nccl/issues/2567)、[#2555](https://github.com/NVIDIA/nccl/issues/2555) | open，维护者称有修复在路上 | 链路恢复 | IB 端口恢复成功后仍有 2–7% 的运行挂住 | — |
| Issue [#1873](https://github.com/NVIDIA/nccl/issues/1873)、[#2531](https://github.com/NVIDIA/nccl/issues/2531) | open | FT | 维护者对用法的说明 | shrink 是集体调用，主要用途是计划内缩容；让 GPU 上下文失效的故障不可恢复；网络错误的恢复路径是 revoke 之后 shrink 或重新 init，没有任何自动恢复 |
| 路线图 [#2486](https://github.com/NVIDIA/nccl/issues/2486) 2026-11 至 2027-01 ✓ | open，置顶 | RAS | RAS 进度计数器扩展到对称 kernel 和被 graph 捕获的操作；常开的设备侧 profiling 用于定位挂死和慢 rank | 没有新的 shrink / grow 条目；`ncclCommReshape` 在“考虑中” |
| nccl-extensions 路线图 [#41](https://github.com/NVIDIA/nccl-extensions/issues/41) ✓ | open，2026-11-17 | Elastic | NCCL EP v0.4 计划做 “Elastic expert parallelism”：通信组的增长和收缩，以及 expert 重新映射 | 没有日期和设计。当前 NCCL EP 只有 LL 模式的容错 mask，见 2.1 和 3.1 |
| nccl-extensions Issue [#32](https://github.com/NVIDIA/nccl-extensions/issues/32) / PR [#33](https://github.com/NVIDIA/nccl-extensions/pull/33) Fault Tolerant Collectives ✓ | open，未合入 | FT | 新库 `nccl_ft`：带超时和 active-rank mask 的集合通信，超时后返回部分结果和贡献者 mask；`ft_converge` 协商幸存集合，`ft_rejoin` 让卡住的 rank 回来，都不重建 communicator | 作者称已在 vLLM 上演示，计划上游。面向普通集合通信，不是 EP |
| DeepEP [#851](https://github.com/deepseek-ai/DeepEP/issues/851) ✓ | open，2026-12-06 提出 | FT | 请求 V2.6 在 dispatch / combine 中支持 rank 丢失后的恢复 | 无维护者回应 |

版本线索（release notes）：RAS 2.24.3；`ncclCommShrink` 2.27.3；`ncclCommRevoke` 2.28.7；`ncclCommGrow` 2.29.2；IB 端口恢复 2.30.3；GIN 阻塞调用的设备侧超时 2.31.2；GPU 进度计数器 2.32.3。

### 6.5 讨论里的共识、分歧和空白

**共识**

- 策略在通信库之外。库提供机制（发现、屏蔽、连接、断开），由框架和外部编排器决定剔除谁、何时扩缩。
- kernel 侧的有界等待加屏蔽是前提。应用层救不了一个挂在 all2all 里的 kernel（vLLM #72156 对后端的要求就是这个意思）。
- 恢复和伸缩共用一套机制。故障恢复是缩容加扩容。
- 计划内的离开应当主动宣告，不要等超时（SGLang #33111 的 `deactivate_ranks`）。
- 成员变化后保住 CUDA graph 是硬需求，Mooncake 和 NIXL 都为它做了专门的改动。
- 三家 EP 库（Mooncake EP、NIXL EP、NCCL EP）的容错都是 kernel 超时加本地 mask，都不在库里做幸存者一致（NCCL EP 这一条按头文件和文档，kernel 没读）。

**分歧**

- 谁来协调。Mooncake PG 的协调者固定在 rank 0，是单点；框架侧自己做协调的方案同样落在 rank 0 上，这一点被承认但没解决。
- 用什么判定故障。应用层的 TCPStore 心跳在 vLLM 的评审里被否定（层次错位、引入单点），SGLang 给 NIXL 补的第二信号却正是它。

**空白**

- DeepEP V2 风格的 EP 路径上，非计划的 rank 失败没有任何一家合入了处理：Mooncake 是两个 12 月才开的 PR，NIXL v2 写明不支持，DeepEP 是两天前的请求。已合入的容错都在低延迟这一支（Mooncake EP `Buffer`、NIXL EP v1、NCCL EP 的 LL 模式）。
- 故障路径的测试很薄。Mooncake 和 NIXL 各有故障注入测试，但在框架的 CI 里 Mooncake 和 NIXL 的故障用例都被跳过或禁用。
- 超时的分层没有定论：kernel 超时和上层的各种超时互相牵连（vLLM #69792），冷启动的 JIT 超过 30 秒会误判。
- 针对 EP 健康的观测几乎没有。NCCL 的路线图只扩展 RAS 进度计数器，Mooncake 和 NIXL 没有相关条目。没有哪个项目把 RAS 的判定接进容错。

**和 ROCm 相关的在途条目**

| 条目 | 说明 |
|---|---|
| vLLM [#72156](https://github.com/vllm-project/vllm/issues/72156) 和 [#72104](https://github.com/vllm-project/vllm/pull/72104) | ROCm 上 EP 容错的需求和实现，依赖 MORI PR #1134 |
| vLLM [#63134](https://github.com/vllm-project/vllm/pull/63134) | Elastic EP 扩缩容测试已在 MI355X 的 CI 里；NIXL 只用于 EPLB 权重传输，NIXL EP 的用例在 ROCm 上跳过 |
| vLLM [#71460](https://github.com/vllm-project/vllm/pull/71460) | GPU 故障分类含 ROCm 实现 |
| Mooncake [#5202](https://github.com/kvcache-ai/Mooncake/issues/5202) | `mooncake-pg` 移植到 HIP，不含 `mooncake-ep` |
| NIXL [#2039](https://github.com/ai-dynamo/nixl/issues/2039) | 只解决了同机 VRAM 传输，NIXL EP 仍只支持 CUDA |

---

## 7. 未验证事项

- 所有结论来自读代码，没有编译或运行任何一个库。
- 1.3 末尾的专家修复是 2026-12-10 重新克隆两个框架后读的（vLLM `a7969e7`，SGLang `c00c79d`），读了映射修复和权重重载的函数，没有运行。SGLang 的故障路径和计划内缩容路径用的是不同的函数，冗余不够时的报错只在缩容路径的代码里确认了；备份服务的实现没读。
- 框架（vLLM、SGLang）的其余做法出现在图的“框架的对比”一栏、2.0、5.2(6)、5.2(8) 里。两个框架的代码只读了结构和关键片段，这些说法的可靠程度低于通信库部分。
- vLLM #63134 通过的 MI355X 用例用的是哪个 all2all 后端，没有核对；只确认了不是 NIXL EP。
- MORI RFC #811 的正文已读完；评论里的分期计划只读了 P4-E 和 P7/P8，其余各阶段的完整规格未读。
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
- 2.3 和 3.3 的“留给调用方”是从 vLLM 和 SGLang 的接入代码归纳的，两个框架的代码只读了结构和关键片段。
- SGLang 扩容博客（2026-10-21）经摘要工具获取，引用的数字（eager 与 graph 的吞吐）和“惰性建连”“不能回滚”两点应以原文为准。
- NCCL EP：只读了头文件、API 文档和 mask 相关的主机侧实现（`ncclEpMaskUpdate`、`ncclEpMaskClean`）。kernel 里超时和跳过的具体行为、HT 模式下超时的后果都没读。“没有预留空位和 connect / disconnect 接口”是按头文件和关键词搜索得出的。
- NCCL shrink/grow 的实际耗时：代码和博客都没有数字。
- NVIDIA 博客和 release notes 经摘要工具获取，版本号（Shrink 2.27.3、Revoke 2.28.7、Grow 2.29.2）应以原页面为准。
- 第 6 节：带 ✓ 的条目的状态、日期、标题用 GitHub API 核对过；其余条目的状态来自页面摘要或搜索列表。所有评论要点都来自摘要工具对页面的概括，长讨论串的后半部分可能没读到。第 6 节里的性能数字是 PR 作者自报的，没有复现。
- 第 6 节没有覆盖：各 RFC 链接的外部设计文档（Google Doc、GitLab），Dynamo 仓库的设计提案（ai-dynamo/dynamo#13121），以及 ROCm/DeepEP 分支上的 issue。
- “EP 动态加入和剔除”对应的 issue 未在 ROCm/mori 公开搜索中找到。

## 8. 参考

- NCCL 容错博客：https://developer.nvidia.com/blog/building-scalable-and-fault-tolerant-nccl-applications/
- NCCL 2.24 RAS 博客：https://developer.nvidia.com/blog/networking-reliability-and-observability-at-scale-with-nccl-2-24/
- NCCL release notes：https://docs.nvidia.com/deeplearning/nccl/pdf/NCCL-Release-Notes.pdf
- DeepEP：https://github.com/deepseek-ai/DeepEP （`091d508`）
- Mooncake：https://github.com/kvcache-ai/Mooncake （`08c4b64`；`docs/source/design/mooncake-ep.md`、`mooncake-backend-pg.md`）
- NIXL：https://github.com/ai-dynamo/nixl （`e91ddbc`；`examples/device/ep/`、`runtime/ep/README.md`）
- SGLang Elastic EP 扩容博客：https://www.lmsys.org/blog/2026-10-21-elastic-ep-scaling-nixl
- vLLM ROCm EP 容错需求：https://github.com/vllm-project/vllm/issues/72156
- NIXL EP 路线图：https://github.com/ai-dynamo/nixl/issues/2383
- NCCL 路线图：https://github.com/NVIDIA/nccl/issues/2486
- NCCL EP：https://github.com/NVIDIA/nccl-extensions （`4a78a91`；`nccl_ep/include/nccl_ep.h`、`nccl_ep/docs/documentation/api_reference.md`）
- 其余 issue、RFC、PR 的链接见第 6 节。
- MORI PR #1134：https://github.com/ROCm/mori/pull/1134
- MORI RFC #811：https://github.com/ROCm/mori/issues/811
- MORI PR #175：https://github.com/ROCm/mori/pull/175
- MORI PR #521：https://github.com/ROCm/mori/pull/521

---

## 附录 A. 范围与版本

| 项目 | 版本 | 路径 |
|---|---|---|
| NCCL | v2.32.7 | `/apps/qizzhang/nccl/` |
| NCCL EP | nccl-extensions main `4a78a91`（2026-12-08） | `/tmp/qizzhang_survey/nccl-extensions` |
| Mooncake | main `08c4b64`（2026-12-08） | `/tmp/qizzhang_survey/Mooncake` |
| NIXL | main `e91ddbc`（2026-12-08） | `/tmp/qizzhang_survey/nixl` |
| vLLM | main `eea6499`（2026-12-08） | `/tmp/qizzhang_survey/vllm` |
| SGLang | main `1e14b05`（2026-12-08） | `/tmp/qizzhang_survey/sglang` |
| vLLM、SGLang（仅 1.3 的专家修复） | vLLM main `a7969e7`、SGLang main `c00c79d`（2026-12-10） | 重新克隆 |
| MORI | 分支 `origin/ep-intranode-fault-tolerance`（PR #1134，HEAD `791ecd85e`） | `/apps/qizzhang/mori/` |

Mooncake、NIXL、vLLM、SGLang 读的是 2026-12-08 克隆的最新 main。“路径”一列是调研时的本地位置，只为作者复查方便；`/tmp` 下的克隆是临时的，复查时按版本号重新克隆。所有结论来自读代码和文档，没有编译或运行。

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
| RAS | RFC [#811](https://github.com/ROCm/mori/issues/811) MORI RAS | open，P0 阶段：运行时和心跳已合入（#908 至 #910） |
