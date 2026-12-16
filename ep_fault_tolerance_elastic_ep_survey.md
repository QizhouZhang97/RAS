# EP 通信库的 Fault Tolerance、Elastic EP、RAS 调研

日期：2026-12-08（2026-12-16 修订）

**一段话版本**：EP 的每一步都要等所有 rank 的数据到齐，所以一个 rank 挂了，其余的都会卡死。通信库的解法是给 kernel 的等待加超时，超时后把对端在本地 mask 里屏蔽掉，之后跳过它。但超时只能说明“我没等到”，不能说明“它死了”，所以还需要一个独立的信号来确认，并让所有幸存者达成一致；这一步各家差别最大。计划内的扩缩容用的是同一个 mask，只是由框架来改。RAS 负责观测和诊断，可以提供那个独立的信号，但目前没有哪一家把它接进容错。

**怎么读**：正文是第 1 至 5 节。第 1 节讲背景、概念和结论；第 2、3、4 节分别讲 Fault Tolerance、Elastic EP、RAS，每节先是一张总览图，再讲各通信库，最后说明留给调用方的部分，其中 2.4 和 3.4 以 SGLang 为例概述框架做什么；第 5 节是对 MORI 的建议。第 6 节起是参考材料：社区动态、未验证事项、版本，以及从正文移出的实现细节（附录 B）。第 9 节记录分享之后提出的问题和分析。

---

## 目录

- [1. 背景、概念和结论](#1-背景概念和结论)
  - [1.1 背景：要解决什么问题](#11-背景要解决什么问题)
  - [1.2 三个主题的定义](#12-三个主题的定义)
  - [1.3 核心机制：mask](#13-核心机制mask)
  - [1.4 各库的分层](#14-各库的分层)
  - [1.5 为什么 Fault Tolerance 和 Elastic EP 需要 Mooncake PG](#15-为什么-fault-tolerance-和-elastic-ep-需要-mooncake-pg)
  - [1.6 结论](#16-结论)
- [2. Fault Tolerance](#2-fault-tolerance)
  - [2.0 总览：框架和 EP 通信库怎么配合](#20-总览框架和-ep-通信库怎么配合)
  - [2.1 NCCL EP](#21-nccl-ep)
  - [2.2 Mooncake EP 与 NIXL EP](#22-mooncake-ep-与-nixl-ep)
  - [2.3 留给调用方的部分](#23-留给调用方的部分)
  - [2.4 框架在故障之后做什么：以 SGLang 为例](#24-框架在故障之后做什么以-sglang-为例)
- [3. Elastic EP](#3-elastic-ep)
  - [3.0 总览：运行时怎么加入一个 rank](#30-总览运行时怎么加入一个-rank)
  - [3.1 NCCL EP](#31-nccl-ep)
  - [3.2 Mooncake 与 NIXL](#32-mooncake-与-nixl)
  - [3.3 留给调用方的部分](#33-留给调用方的部分)
  - [3.4 框架在扩缩容时做什么：以 SGLang 为例](#34-框架在扩缩容时做什么以-sglang-为例)
- [4. RAS](#4-ras)
  - [4.0 总览：从证据到诊断](#40-总览从证据到诊断)
  - [4.1 NCCL RAS：只报告，不动作](#41-nccl-ras只报告不动作)
  - [4.2 Mooncake PG：协调者看链路矩阵，直接摘人](#42-mooncake-pg协调者看链路矩阵直接摘人)
  - [4.3 NIXL EP 与 NCCL EP：库里没有 RAS](#43-nixl-ep-与-nccl-ep库里没有-ras)
  - [4.4 MORI：RFC #811（在途）](#44-morirfc-811在途)
- [5. 对 MORI 的建议](#5-对-mori-的建议)
  - [5.1 汇总](#51-汇总)
  - [5.2 Fault Tolerance](#52-fault-tolerance)
  - [5.3 Elastic EP](#53-elastic-ep)
  - [5.4 RAS](#54-ras)
- [6. 社区动态：在推进的 RFC、issue 和 PR](#6-社区动态在推进的-rfcissue-和-pr)
  - [6.1 框架侧和通信库直接有关的条目](#61-框架侧和通信库直接有关的条目)
  - [6.2 Mooncake](#62-mooncake)
  - [6.3 NIXL](#63-nixl)
  - [6.4 NCCL EP、NCCL RAS 和 DeepEP](#64-nccl-epnccl-ras-和-deepep)
  - [6.5 讨论里的共识、分歧和空白](#65-讨论里的共识分歧和空白)
- [7. 未验证事项](#7-未验证事项)
- [8. 参考](#8-参考)
- [9. 分享后的问题与分析](#9-分享后的问题与分析)
  - [9.1 一个 op 出错后，怎么保证残留状态不影响下一次调用](#91-一个-op-出错后怎么保证残留状态不影响下一次调用)
  - [9.2 Mooncake PG 的功能、作用和关键 API](#92-mooncake-pg-的功能作用和关键-api)
  - [9.3 MORI 不依赖外部库做扩缩容，需要做什么](#93-mori-不依赖外部库做扩缩容需要做什么)
  - [9.4 SGLang 和 vLLM 在框架侧怎么实现容错和扩缩容，MORI 接进去要提供什么](#94-sglang-和-vllm-在框架侧怎么实现容错和扩缩容mori-接进去要提供什么)
- [附录 A. 范围与版本](#附录-a-范围与版本)
- [附录 B. 实现细节](#附录-b-实现细节)
  - [B.4 Mooncake PG 实现与接口细节](#b4-mooncake-pg-实现与接口细节对应-92)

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
| 通信库 | 实现 dispatch / combine 的库：Mooncake EP、NIXL EP、NCCL EP、MORI EP。NCCL 本体不是 EP 库，Fault Tolerance 和 Elastic EP 不拿它对比，只在第 4 节 RAS 作参照 |
| 框架 | 调用通信库的推理引擎：vLLM、SGLang |
| 进程组（PG） | `torch.distributed` 的后端，负责 `all_reduce` 这类集合通信，也记录组里有哪些 rank |
| EPLB | 框架里的 expert 负载均衡。它带冗余 expert，成员变化后靠它把 expert 重新摆到还在的 rank 上，见 1.3 末尾 |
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

Fault Tolerance 和 Elastic EP 都建立在 mask 上。

![同一个 mask 的两种用法](ep_mask_concept.svg)

mask 是通信库里的一个数组，每个 rank 一位。被屏蔽的 rank，kernel 不向它发 token，也不等它回数据。kernel 超时后自己屏蔽是 Fault Tolerance（图左），框架按计划改是 Elastic EP（图右）。

```
rank:   0  1  2  3
mask:   0  0  0  1      rank 3 被屏蔽，发给它的 token 被丢掉
```

三点要记住：

- **mask 是各 rank 本地的**，不会自动同步。让所有 rank 一致是框架的事。
- **屏蔽后结果不完整**，通信库不报错，调用方要自己查 mask。
- **各家取值方向相反**。NIXL 是 1 表示屏蔽，Mooncake 和 NCCL EP 是 1 表示活跃。本文统一用 NIXL 的写法。

**屏蔽之后：丢掉的 expert 怎么补回来**

一个 rank 被屏蔽，它显存里的 expert 权重就全没了。通信库只负责跳过它，把 expert 装回来是框架（EPLB）的事：模型文件在磁盘上还有，框架从磁盘把丢失的 expert 重新读出来，装进幸存 rank 上原本放副本的槽位，再改路由表。

![丢失的 expert 怎么补回来](ep_expert_recover.svg)

| | vLLM | SGLang |
|---|---|---|
| 权重从哪来 | 磁盘，受影响的 MoE 层整层重载 | expert 备份服务，没开就读磁盘 |
| 冗余不够时 | 报错 | 报错 |
| 代码 | `vllm/v1/worker/sentinel/eplb_redistribute.py:46-262` | `eplb/eplb_algorithms/elasticity_aware.py:35-88`，`eplb/eplb_manager.py:485-519` |

三点要注意：

- **通信库不用改。** 框架在调用 dispatch 之前就把 expert 编号换成了槽位号，槽位号在每个 rank 上始终是连续的一段。所以通信库按“槽位号 ÷ 每 rank 槽位数”算目标 rank 的做法不受影响，只要每 rank 槽位数按含冗余的数配置。
- **vLLM 的冗余 expert 数默认可能是 0**（`vllm/config/parallel.py:39-41`），这时一个 rank 故障都修不了。
- **重载权重要读磁盘**，这段时间没有算进 5.2(4) 和 5.4(5) 的时间账。

### 1.4 各库的分层

![各库的分层](ep_layers.svg)

竖着看一列，就是一家库有哪几层：

| 层 | 管什么 | 和哪个主题有关 |
|---|---|---|
| 成员管理层 | 谁在组里，确认谁死了，让幸存者一致 | Fault Tolerance、Elastic EP |
| EP 数据面 | dispatch / combine 的 kernel，超时，mask，连接和断开 peer | Fault Tolerance、Elastic EP |
| 带外观测 | 心跳、进度计数；不在数据通路上，只读不改 | RAS，判定结果可以给 Fault Tolerance 当第二信号 |

三个主题不是三层：Fault Tolerance 和 Elastic EP 都同时用到上面两层，在数据面共用同一个 mask；RAS 是旁路的一层。

各家的差别：Mooncake 三层都有，成员管理和存活探测都在它的进程组层（PG）里；NIXL 只有数据面，其余留给调用方。图里 NCCL 一列，成员管理和数据面指 NCCL EP，带外观测指 NCCL 本体的 RAS。

### 1.5 为什么 Fault Tolerance 和 Elastic EP 需要 Mooncake PG

EP 库只管 dispatch / combine。框架里还有很多“所有 rank 一起做”的事走的是进程组：广播 expert 位置表、汇总负载统计、rank 之间传 expert 权重、各种 barrier。所以成员一变，光让 EP 库知道还不够，进程组也得跟着变。

PyTorch 默认的进程组（NCCL 后端）成员在创建时就固定了，做不到这一点。`mooncake-pg` 是另一个 `torch.distributed` 后端，定位相当于“会处理成员变化的 NCCL”。它不是 EP 库，EP 库是 `mooncake-ep`。

| 需要的能力 | 用在哪 | 默认进程组（NCCL 后端） | Mooncake PG |
|---|---|---|---|
| 一个 rank 死了，其余的继续做集合通信 | Fault Tolerance | 不行。集合通信要等所有 rank | 可以。集合通信跳过不在岗的 rank |
| 确认谁死了，并让幸存者一致 | Fault Tolerance | 没有 | 超时后先探活，协调者汇总后统一摘除 |
| 故障 rank 重启后回到原位 | Fault Tolerance | 不行。只能全部重建 | 可以。位置保留，新进程 `join_group`，现有成员 `recover_ranks` |
| 运行时加入新 rank | Elastic EP | 不行。rank 数在创建时固定，`ncclCommGrow` 要重建全部连接（见 3.1） | 可以。建组时按最大规模预留位置 |
| 计划内离开 | Elastic EP | 不行 | 可以。`deactivate_ranks` 主动宣告 |
| 查询成员状态 | 两者 | 没有 | `get_active_ranks`、`get_peer_state` |

Mooncake PG 的做法：

- **固定座位，占座可变**：建组时按 `max_group_size` 定容量（上限 64），谁在参与由 `active_ranks` 记录。rank 离开后槽位留空，其他 rank 不重新编号，之后可以再坐回来。
- **一个协调者**：固定在 global rank 0，没有高可用。只有它能改成员，变更以带 epoch 的视图下发给所有 rank。
- **每个进程一个 Agent**：每 1 秒向协调者发心跳；本地看到的链路成败有变化时上报。
- **故障判定**：集合通信等某个 peer 超过 10 秒后先探活，确认不在了才记为失败并上报。协调者等 30 秒收齐各方报告，算出两两连通的健康集合，再统一摘除不在集合里的成员。心跳 30 秒没到的 rank 不等这个窗口，直接摘除。裁决步骤见 4.2，整体流程和 API 见 9.2。

**“需要”的范围。** 不是所有情况都要换进程组。以 SGLang 为例：

| 想做的事 | 默认进程组 | Mooncake PG |
|---|---|---|
| 故障后重排 expert，继续服务 | 可以。框架绕开进程组，在 TCP store 上做表决和广播 | 可以 |
| 接回故障 rank | 不行 | 可以 |
| 扩容、缩容 | 不行 | 可以 |

三点补充：

- **进程组和 EP 库可以分开搭配。** SGLang 的扩容用的是 Mooncake PG 管成员、NIXL EP 做数据面（`--elastic-ep-backend mooncake --moe-a2a-backend nixl`）。NIXL 自己没有进程组这一层。
- **代价是单点。** 协调者固定在 rank 0，它所在的进程出问题时没有接替者，其余 rank 按最后一份成员视图继续跑，但不能再改成员。
- **目前只有它接进了框架。** NCCL 一侧对应的 `nccl_ft` 还没合入（见 6.4）；Mooncake PG 只能在 CUDA、MUSA、MACA 上构建，ROCm 上只有原型（见 6.2 的 #5202）。

### 1.6 结论

按主题和库列出三方的分工：kernel 是 GPU 上的 dispatch / combine，host 是库在主机侧的部分，框架是调用库的 vLLM / SGLang。Fault Tolerance 和 Elastic EP 只比三家 EP 库；RAS 多列一行 NCCL 本体作参照。

| 主题 | 库 | kernel 做什么 | host 做什么 | 框架需要做什么 |
|---|---|---|---|---|
| **Fault Tolerance** | NCCL EP | 等对端超时（默认约 100 秒）后屏蔽它并跳过，置一个主机可读的错误标志 | 提供查询、修改、清除 mask 的接口；不判存活，不做一致 | 轮询错误标志；确认故障；让幸存者一致；重排 expert；重做这一步 |
| | Mooncake | 接收侧超时（默认 30 秒）后写本地 mask，照常返回，之后跳过 | PG：超时后先探活，协调者汇总后统一摘除成员 | 用 PG 时：发现成员变化后重排 expert、重做这一步。不用 PG 时同 NIXL |
| | NIXL EP | 同 Mooncake；发送侧没有超时 | 只提供 mask 的查询和修改接口 | 每步查 mask；用带外心跳确认故障；让幸存者一致；清 buffer；重排 expert；重做这一步 |
| **Elastic EP** | NCCL EP | 跳过被屏蔽的 rank | 能屏蔽和恢复已有的 rank；加入新 rank 要新建 communicator 和 EP group | 决定扩缩；加入新 rank 时负责重建 |
| | Mooncake | 按最大 rank 数运行，跳过被屏蔽的槽位，成员变化不重编译 | 按最大规模预留；连接、断开、改 mask；PG 管谁在组里 | 决定扩缩谁；全员连好后挡住 forward 再一起解除屏蔽；重排 expert |
| | NIXL EP | 同 Mooncake | 按最大规模预留；连接、断开、改 mask；没有进程组层 | 同 Mooncake，另外要自己管谁在组里，或搭配 Mooncake PG |
| **RAS** | NCCL 本体（参照） | 可选：写进度计数器（默认关） | 带外心跳，60 秒判死，只上报给 `ncclras` 客户端，不触发恢复 | 拿不到判定结果，除非自己去连 RAS 的端口 |
| | NCCL EP | 无 | 库内没有 | 自己做存活探测 |
| | Mooncake | 无 | PG：每秒心跳，30 秒判离线，可直接摘除成员 | 不用另做；协调者固定在 rank 0，是单点 |
| | NIXL EP | 只累计等待时间，超时时打印 | 无 | 自己补带外心跳 |

表里有两点要补充：

- **mask 是单边判定**。三家 EP 库的 kernel 超时都只说明“我没等到”，会误判慢 rank，所以“确认故障”这一步不能省：要么 host 做（Mooncake PG），要么框架做。
- **NCCL EP 的几行来自头文件和文档**，kernel 没读，见第 7 节。

---

## 2. Fault Tolerance

### 2.0 总览：框架和 EP 通信库怎么配合

![EP 通信的 Fault Tolerance 流程](ep_ft_flow.svg)

图分三块，上下对齐到同一组步骤：上面是 ①–⑧ 的流程，中间是各通信库在相关步骤上的做法，最下面是两个框架的做法。框架那一栏的概述见 2.4。

以 rank 3 挂掉为例。分工只有一条线：①–③ 是通信库的事，④–⑧ 是框架的事。

- **通信库（①–③）**：kernel 等对端数据时带超时；超时后把本地 `mask[3]` 置 1；这次调用照常返回，之后跳过 rank 3。mask 只在本 rank，不会通知别的 rank。返回的结果是幸存 expert 的加权和，没有错误码。
- **框架（④–⑧）**：每步查 mask 发现变化；用不走数据面的第二信号确认 rank 3 真的死了；让幸存者达成一致；屏蔽故障 rank、清 buffer、把它的 expert 重排到存活的 rank；重做出故障的这一步。
- **⑤ 不能省**：kernel 超时只说明“我没等到”，不说明“它死了”。只是卡了几秒的 rank 醒来后会继续跑，而别的 rank 已经不认它的数据，两边都会算错。
- **⑧ 不能省**：③ 返回的是不完整的结果，通信库不会报错，只有框架查了 mask 才知道。

下表是图中“通信库的对比”的文字版，按环节列出各家在通信库这一侧的做法：

| 环节 | NCCL EP（LL 模式） | Mooncake EP | NIXL EP |
|---|---|---|---|
| 让 kernel 不无限等 | kernel 超时，默认约 100 秒 | kernel 接收侧超时 | kernel 接收侧超时 |
| 把故障告知上层 | 轮询 `ncclEpGetAsyncError`，再用 `ncclEpMaskQuery` 查是谁 | 读 `active_ranks` / mask | 轮询 `query_mask_buffer` |
| 判定谁死了 | 无（各 rank 自判） | PG：超时后探活，协调者裁决 | 无（各 rank 自判） |
| 幸存者一致 | 调用方 | PG 协调者（rank 0） | 调用方 |
| 这一步怎么办 | 跳过被屏蔽的 rank，结果不完整 | 静默丢 token | 静默丢 token |

“判定谁死了”这一步各家差别最大，下图把几种做法并排列出，其中框架的两格是“留给调用方”时调用方怎么补的例子。两个框架补法不同：SGLang 在框架里用带外心跳确认；vLLM 自己不确认，发现 mask 变化就暂停服务，把各 worker 的 mask 取并集后交给外部编排器决定。通信库的细节见 2.1 和 2.2：

![谁来确认 rank 真的死了](ep_ft_judge.svg)

### 2.1 NCCL EP

NCCL EP 是 NVIDIA 自己的 EP 库，建在 NCCL communicator 之上（介绍见 3.1）。它只在 LL 模式下有容错：kernel 内超时加 mask，做法和 2.2 的两家相同。以下来自头文件、API 文档和主机侧实现，kernel 没读：

- 建组时设 `enable_mask=1`。kernel 等对端超时后把该 rank 置为 masked 并跳过，同时置一个主机可读的错误标志（`include/nccl_ep.h:301-307`）。
- 超时由 `timeout_ns` 给出，默认约 100 秒，可用 `ncclEpGroupSetTimeout` 在运行时改。
- 接口是 `ncclEpMaskQuery` / `ncclEpMaskUpdate` / `ncclEpMaskClean` / `ncclEpGetAsyncError` / `ncclEpErrorClear`（`include/nccl_ep.h:1217-1287`）。mask 的取值是 1 = active，和 Mooncake 相同，和 NIXL 相反。
- mask 是各 rank 本地的，库不做存活判定，也不做幸存者一致，这两件事留给调用方。
- 被屏蔽的 rank 怎么回来、能不能换进程，属于成员变化，见 3.1。

### 2.2 Mooncake EP 与 NIXL EP

两者的 kernel 行为几乎相同，都沿用 DeepEP 低延迟 kernel 的协议（NIXL 的文件头有 DeepSeek 版权声明，`examples/device/ep/csrc/kernels/nixl_ep_ll.cu:2-5`；Mooncake 文档写的是 “follows the DeepEP low-latency programming model”，`docs/source/design/mooncake-ep.md:4-5`）。差别在 kernel 之外。

![kernel 超时加本地 mask](ep_ft_mask.svg)

**kernel 内：两者一致**

- **哪些等待有超时**：dispatch 接收、combine 接收、barrier。本 GPU 内的自旋没有超时；NIXL 的发送侧也没有超时。
- **超时是运行时参数**，默认 30 秒，不编进 kernel。
- **超时之后**：把对端写进本地 mask，照常返回，不 trap。之后对这个 rank 不发、不等，归约时跳过它的 top-k 项。
- **调用方拿到什么**：只含幸存 expert 的加权和，不重新归一化，不是 NaN，没有错误码。两边的测试都按这个预期断言。

逐项对照和代码位置见附录 B.1。

**kernel 之外：这是两者的主要差别**

| | Mooncake | NIXL |
|---|---|---|
| EP 库自己是否协调各 rank 的 mask | 否。文档：“Integrations should propagate health updates”（`mooncake-ep.md:283-286`） | 否。主机侧的活跃状态和设备 mask 可以不一致（`nixl_ep.hpp:115-117`） |
| 是否有配套的成员管理层 | 有，`mooncake-pg` | 无 |
| 误判防护 | PG：集合通信超时（默认 10 秒）后先 `probePeerAliveByID`，不是 Alive 才 `markFailed`（`mooncake-pg/src/mooncake_worker_thread.cpp:659-669`） | 库内没有，kernel 超时就置 mask；要不要据此剔除由调用方决定 |
| 谁改成员 | PG 协调者（rank 0）在 30 秒窗口内汇总各方上报，再统一摘除成员并更新 `active_ranks` 及其设备镜像（`mooncake_worker_thread.cpp:820-827`） | 调用方 |
| 故障注入测试 | 有：rank 在 dispatch 前或 dispatch 与 combine 之间退出（`test_ep_grid.py:130-167, 352-392`）；PG 有 LD_PRELOAD 链路故障注入 | 有：rank 在 dispatch 中自杀，幸存者核对 mask 后断开（`tests/elastic/elastic.py:205-212, 592-617`），在 CI 中运行 |

Mooncake PG 的协调者不是高可用的，固定在 rank 0（`docs/source/design/mooncake-backend-pg.md:218`）。

### 2.3 留给调用方的部分

三家 EP 库的 kernel 都只做到“超时、置 mask、返回”。下面这些事通信库不做，调用方必须自己补（NCCL EP 同样适用；Mooncake 配上 PG 时，第二信号和一致性由 PG 承担）：

| 调用方要做的事 | 原因 |
|---|---|
| 每步之后查 mask | 库不返回错误码，不查就不知道这一步的结果不完整 |
| 用第二信号确认对端真的死了 | mask 是单边判定。停顿的两侧会互相标记对方，只凭 mask 剔除会把一组 rank 拆成两半 |
| 让所有幸存者的 mask 一致 | mask 不传播，各 rank 看到的可能不同 |
| 清 buffer | 撞上死 peer 或超时的 dispatch / combine 会在 RDMA buffer 里留下写了一半或过期的 token |
| 建连和预热期间不判故障 | 各 rank 启动不齐会触发超时；NIXL 在建连期间置的标记是锁存的，成员变化后要先清一次再读 |
| 重排 expert，重做这一步 | 库只丢 token，不补结果。重排的做法见 1.3 末尾 |

第二信号这一项有个容易忽略的地方：Mooncake 的探活和协调者在 `mooncake-pg` 里，不在 `mooncake-ep` 里。调用方如果只用 `mooncake-ep` 的 elastic 模式而不用它的进程组，拿到的保护和 NIXL 一样，只有 kernel 超时。

上表各项是从 vLLM 和 SGLang 接入 Mooncake EP 和 NIXL EP 的代码里归纳的（`vllm/distributed/device_communicators/base_device_communicator.py:111-141`，`sglang/srt/layers/moe/token_dispatcher/nixl.py:103-198`）。框架自己的恢复流程不逐行展开，2.4 给一个概述。

### 2.4 框架在故障之后做什么：以 SGLang 为例

2.3 列的是调用方要补的事。这一小节以 SGLang 为例，说明框架把它们串成了什么流程。只说做了什么，不展开代码。

| 阶段 | 框架做什么 | 谁触发 |
|---|---|---|
| 发现 | 每步 forward 之后，把 mask 和上一次的快照比较。有变化就说明这一步有 rank 被屏蔽 | 自动 |
| 止血 | 把全部 expert 重新摆到存活的 rank 上，缺的权重从备份或磁盘重载，然后把这一步重跑 | 自动 |
| 等待 | 以缩小后的规模继续服务。每步之后问一次进程组：故障 rank 的新进程到了没有 | 自动 |
| 接回 | 批准新进程加入各个进程组，把 mask 改回，向所有 rank 广播 expert 位置表 | 外部重启进程之后自动 |

几点说明：

- **框架不判定谁死了。** mask 是通信层改的，框架只发现“mask 变了”。Mooncake 路径的判定在 PG 里，NIXL 路径由框架补心跳来确认（2.3 的第二信号）。
- **止血不等新 rank。** 服务靠存活的 rank 继续，前提是启动时配了足够的冗余槽位，否则放不下全部 expert。
- **框架不拉进程。** 重启故障 rank 是运维或编排器的事，新进程用原来的参数加一个“恢复”标志启动。框架只负责发现它到了并接纳。
- **接回依赖 Mooncake PG。** 进程组是默认后端时，流程停在“止血”，之后一直以缩小的规模运行。做过扩容的部署也不能接回。
- **没有后台线程，也没有独立的容错开关。** 四个阶段都挂在“每步 forward 之后”。容错和扩缩容共用一个开关 `--elastic-ep-backend`，只开它不设最大规模就是只要容错。

---

## 3. Elastic EP

### 3.0 总览：运行时怎么加入一个 rank

![Elastic EP 流程](ep_elastic_flow.svg)

**谁发起扩容。** 两个框架都只提供一个 HTTP 接口 `POST /scale_elastic_ep`（带目标规模），自己没有自动扩缩的逻辑，要有人或外部系统来调：

| | 谁调接口 | 谁拉起新 rank 的进程 | 状态 |
|---|---|---|---|
| vLLM，Ray 路径 | 运维或脚本（示例 `examples/ray_serving/elastic_ep/scale.py`） | vLLM 自己，经 Ray 创建 placement group 和 actor（`vllm/v1/engine/utils.py:962`） | 已合入，要求 `--data-parallel-backend ray` |
| vLLM，外部路径 | 外部编排器，对每个旧 rank 调接口 | 外部编排器 | RFC [#42515](https://github.com/vllm-project/vllm/issues/42515)，代码里已有 `external_elastic_ep.py`；RFC 没有点名具体的编排器 |
| SGLang | 运维或外部编排器 | 外部拉起，新 rank 启动后自己加入 | 扩容已合入；由 Kubernetes 编排的方案是 Dynamo 在设计（RFC [#35376](https://github.com/sgl-project/sglang/issues/35376)，Dynamo DEP #13121），未合入 |

也就是说，目前真正在用的调度器只有 Ray（vLLM 用它拉起新 rank），Kubernetes 一侧两家都还在定接口。

图里的流程是 Mooncake EP 和 NIXL EP 的做法。NCCL EP 目前做不到这个流程：它建在不可变的 NCCL communicator 上，加入新 rank 要新建 communicator 和 EP group，见 3.1。下图把“新建”和“预留加 mask”两种模型放在一起：

![成员变化的两种模型](ep_elastic_models.svg)

成员变化有三种：缩容、扩容、故障 rank 重新加入。下表是第一张图中“通信库的对比”的文字版：

| | 缩容 | 扩容 | 故障 rank 重新加入 | 是否重建数据面 |
|---|---|---|---|---|
| NCCL EP | `ncclEpMaskUpdate` 屏蔽，连接不释放 | 没有，要 `ncclCommGrow` 加新建 EP group | 原进程：`ncclEpMaskClean`；换了进程：走 grow | 屏蔽和恢复不重建；加入新 rank 要重建 |
| Mooncake | `disconnect_ranks`；PG `deactivate_ranks` | `connect_ranks`；PG `join_group` + `recover_ranks` | PG `join_group`，支持原地重新加入 | 否 |
| NIXL | `disconnect_ranks` | `connect_ranks` | 断开后用同一 rank 号重新连接 | 否 |

### 3.1 NCCL EP

NCCL EP 是 NVIDIA 自己的 EP 库，建在 NCCL communicator 之上，代码在 `NVIDIA/nccl-extensions` 的 `nccl_ep/`（NCCL 主仓库的 `contrib/nccl_ep` 只剩一个指路的 README）。

**结论：NCCL EP 目前没有 Elastic EP。** 它有 mask，但只覆盖容错；能屏蔽和恢复已有的 rank，不能加入新 rank。

- **mask（仅 LL 模式）**：容错用的 mask、超时和接口见 2.1。这里只看它能不能用来改成员。
- **能做的：屏蔽和恢复已有的 rank。** `ncclEpMaskUpdate` 是一次本地的主机到设备拷贝（`nccl_ep.cc:9433-9443`），框架可以用它主动屏蔽一个 rank，相当于轻量缩容，但连接和 buffer 不释放。`ncclEpMaskClean` 让被屏蔽的 rank 回到同一个 communicator，它是集体调用，带跨 rank 的 barrier，并重置 RDMA 缓冲区（`nccl_ep.cc:9445-9514`）。这两步都不重建 communicator。
- **不能做的：扩容和换 rank。** EP group 从一个已有的 communicator 创建（`ncclEpCreateGroup(ep_group, comm, config)`），rank 数就是 communicator 的 rank 数。没有“按最大规模预留空位”的参数，也没有 `connect_ranks` / `disconnect_ranks` 这类接口。头文件写明：`ncclEpMaskClean` 只用于让同一个 communicator 里延迟的 rank 回来，替换 rank 需要新的 communicator（例如 `ncclCommGrow`）和新的 EP group（`include/nccl_ep.h:1248-1250`）。
- **在途**：NCCL EP v0.4 路线图里有 “Elastic expert parallelism” 一条，没有日期和设计。另有未合入的 `nccl_ft`，面向普通集合通信，不是 EP。两者见 6.4。

注意：NCCL EP 文档里的 “elastic buffer” 指 GPU 加 CPU 混合的接收缓冲区，和扩缩容无关。

**加入新 rank 为什么重。** NCCL 的 communicator 不可变，`ncclCommGrow` 返回一个新的 communicator，所有 rank（包括没变的）的传输连接都要重建（`src/init.cc:2320, 3832-4025`），之后 EP group 也要重新创建。没有耗时数据，“重”是从重建范围推出来的。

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
from mooncake.pg import (get_active_ranks, get_peer_state,
                         join_group, recover_ranks, activate_ranks, deactivate_ranks)

get_active_ranks(pg)            # 当前成员张量
get_peer_state(pg, [4])         # 这些 rank 是否已经准备好被激活
join_group(pg)                  # 新 rank 或重启的 rank 调用：发布端点，等待被激活
recover_ranks(pg, [4])          # 现有 rank 调用：向协调者提议激活（和 activate_ranks 是同一个实现）
deactivate_ranks(pg, [4])       # 计划内离开：主动宣告，不等超时
```

两层怎么配合：进程组决定“rank 4 现在算不算成员”，调用方据此去调 EP 库的 `connect_ranks` / `update_mask_buffer`。只用第一层也可以，这时成员由调用方自己管。

接口逐项对照、Mooncake 的 legacy 调用方式、两个库的内部做法、故障 rank 重新加入的对比，见附录 B.2。

**CUDA graph 能否保留**

成员变化后如果 graph 用不了，只能退回 eager 执行。[SGLang 扩容博客](https://www.lmsys.org/blog/2026-10-21-elastic-ep-scaling-nixl)给出的对比是：扩容后 eager 约 370 tok/s，用 graph 约 1200 tok/s，差 3 倍多。

要想不重新捕获 graph，kernel 的输入位置和形状就不能变。在库这一层，两个库都做到了这一点；框架用不用是另一回事，SGLang 目前只在 NIXL 路径上保留 graph（见 3.0 图的“框架的对比”）。

- NIXL：kernel 是预编译的，成员变化不重编译。与成员相关的输入都在固定的设备指针后面（mask、内存视图表、按最大容量的布局）。dispatch 的宽度可以取当前活跃上界到容量之间的任意值，通过 `num_experts` 参数给定（`nixl_ep.cpp:236-256`）。
- Mooncake：elastic 模式同样有 `num_experts` 选择每次调用的 rank 上界（`mooncake_ep_buffer.cpp:746-755`）。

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

### 3.4 框架在扩缩容时做什么：以 SGLang 为例

和 2.4 对应，这一小节说明 SGLang 把 3.3 的事项串成了什么流程。只说做了什么，不展开代码。

**扩容**

| 阶段 | 框架做什么 | 谁触发 |
|---|---|---|
| 预留 | 启动时按最大规模分配 EP buffer 和 mask，只连接当前已有的 rank | 启动参数 |
| 收到请求 | 记下目标规模，照常服务 | 外部调 `POST /scale_elastic_ep` |
| 等新 rank | 新 rank 启动后登记自己并申请加入进程组。现有 rank 表决“是否都看到了登记”，全票才继续，超时则判失败 | 外部启动新进程 |
| 接纳 | 现有 rank 批准加入，把 mask 对应的位打开 | 自动 |
| 收尾 | 把 expert 位置表扩到新规模并广播，通知 EP 库新的宽度，需要时重新捕获 CUDA graph，提交新规模，所有 rank 过一次 barrier | 自动 |
| 之后 | 现有 rank 在下一次调用 EP 库时才连接新 rank，然后按新宽度 dispatch | 自动 |

**缩容**（只读了结构）

排空要离开的 rank 上的请求；离开的 rank 向进程组主动宣告；留下的 rank 关掉它的 mask，等进程组确认它走了，再重排 expert。

几点说明：

- **框架不决定何时扩缩，也不拉进程。** 和容错一样，进程由运维或编排器启动，见 3.0。
- **运行期改成员不影响结果。** 成员只在两次 forward 之间变，所有 rank 靠表决和 barrier 一起切换；token 发到哪由 expert 位置表决定，而位置表是收尾时统一广播的。扩容测试比较的就是扩容前后同一请求的 token 和 logprob 是否一致。
- **和容错共用一套机制。** 同一个 mask、同一份状态、同样挂在“每步 forward 之后”推进。区别是扩缩容有表决和超时，故障后的接回没有期限。
- **各组合能做的事不同。** 扩缩容都要求进程组是 Mooncake PG。数据面用 Mooncake EP 的 elastic 接口时能扩，不能缩，故障 rank 也不能接回；数据面用 NIXL EP 时能扩能缩。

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

| | 结构 | 证据 | 怎么判死 | 应用拿到什么 | 是否驱动动作 |
|---|---|---|---|---|---|
| NCCL RAS | 环，每进程一个线程 | 带外保活；各 rank 的操作次数 | 邻居 60 秒连不上，广播 | 无进程内接口，只有 `ncclras` 客户端 | 否 |
| Mooncake PG | 星型，协调者在 rank 0 | 心跳；每次集合操作后的链路成败 | 30 秒窗口汇总，踢掉连通最少的 | `get_active_ranks` 等查询接口 | 是，协调者摘除成员 |
| NIXL EP | 无 | kernel 等待超时 | 不判 | `printf` 和等待周期统计 | 否 |
| NCCL EP | 借用 NCCL RAS | kernel 等待超时 | 不判 | `ncclEpGetAsyncError()` | 否 |

三种结构画出来是这样：

![存活探测的三种结构](ep_ras_arch.svg)

### 4.1 NCCL RAS：只报告，不动作

以下按 [NCCL 用户手册的 RAS 一节](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html) 和 v2.32.7-1 的代码（`src/ras/`，写作时上游最新的 tag）整理。

**概览**

| 项目 | 内容 |
|---|---|
| 目的 | 在作业运行期间查询健康状态，帮助诊断崩溃和挂死；给出全局视图，找出离群者（例如不响应的进程） |
| 定位 | 给运维和排障的人用的工具，不是给应用用的容错机制 |
| 形态 | 每个进程一个后台线程，进程之间用独立的 TCP 连接互相保活，不走数据通路；2.24 起默认开 |
| 入口 | 每个进程在 `localhost:28028` 开一个文本协议端口，`ncclras`、telnet、netcat 都能连；连上任意一个进程就能看到整个作业 |

**功能**：状态查询（`ncclras`）、JSON 输出、监控模式、配置和硬件一致性诊断，以及默认关闭的 GPU 进度计数器。逐项见附录 B.3。

**判死规则**（时间统一乘 `NCCL_RAS_TIMEOUT_FACTOR`）

| 没收到消息 | 做什么 |
|---|---|
| 1 s | 发保活 |
| 5 s | 告警，绕开它 |
| 20 s | 断开重连 |
| 60 s | 判死，通知所有进程 |

由发现问题的那个邻居单独判定，其他进程直接接受，没有投票。

**不做什么**

| 不做 | 说明 |
|---|---|
| 不驱动动作 | 不中止 kernel，不向应用报错，不改成员 |
| 没有进程内 API | 没有回调或查询接口（`src/include/ras.h:22-25`）；应用要拿判定结果，只能自己去连 `localhost:28028` |
| 不给根因 | 回答的是“谁不见了”“谁落后了”“配置是否一致” |

### 4.2 Mooncake PG：协调者看链路矩阵，直接摘人

Mooncake 没有叫 RAS 的模块，承担这个职责的是 PG 的控制面。EP 库自己不参与，只靠数据面超时。

**结构**

- 星型：协调者跑在 rank 0 的进程里（`mooncake_communicator.cpp:296`），其余每个进程一个 agent，用 RPC 连协调者。
- 协调者是单点。

**两种证据**

| 证据 | 谁报 | 什么时候 | 说明什么 |
|---|---|---|---|
| 心跳 | agent → 协调者 | 每 1 秒（`agent_host.h:130`） | 进程和控制面网络还在 |
| 链路事件 | worker → agent → 协调者 | worker 在每次集合操作结束后，对每个参与的 peer 记成功或失败（`mooncake_worker_thread.cpp:787-806`）；agent 只在观察有变化时上报，之后每秒重发到协调者确认 | 我到这个 peer 的数据通路通不通 |

“失败”的判法：传输返回 FAILED，或者等了 10 秒（集合操作超时）且 `probePeerAliveByID` 探不到对端（`mooncake_worker_thread.cpp:659-669`）。10 秒到了但探活成功，不算失败，会继续等下去，没有上限。

**裁决**（`coordinator.cpp`）

1. 心跳 30 秒没到 → 该 rank 立刻置 `Offline` 并从自动摘除的组里停用，不走下面的窗口（`:803-810`）。
2. 协调者维护一张 N×N 的表：`link_status[a][b]` 表示 a 报告的到 b 的链路好坏（`:628-688`）。
3. 某条链路从“通”变成“不通” → 开一个**汇总窗口**，默认 30 秒（3 倍集合操作超时，为的是让靠超时发现问题的 rank 也来得及报，`mooncake_communicator.h:38-46`）。窗口长度固定，窗口内只收证据，不下结论。
4. 窗口关闭 → 算健康集合：从当前健康的 rank 出发，**反复踢掉连通数最少的那个，直到剩下的两两互通**，并列时踢 rank 号大的；然后把能和集合里所有成员互通的 rank 补回来（`:1115-1192`）。健康集合是全局算的，不分组。
5. 不在健康集合里的 rank 从 `Healthy` 降为 `Synced`；在开了 `auto_deactivate` 的组里被置为非活跃，组的 epoch 加一，新视图推给所有 agent（`:1217-1250`）。

第 4 步解决的是“A 说 B 坏了，B 说 A 坏了，到底踢谁”：谁和其他人连得少就踢谁，一样多就踢 rank 号大的。

**应用拿得到什么**（`torch/src/pg_py.cpp:307-332`）

`get_active_ranks`、`get_peer_state`、`get_failed_ranks_hint`、`get_current_epoch`。发现失败的 rank 调 `sync_after_failure`，阻塞到窗口关闭，拿回新视图。

**可调**：`set_collective_timeout_us`、`set_p2p_timeout_us`、`set_fault_reconciliation_window_us`（`pg_py.cpp:265-289`）。

**限制**：没有根因诊断，不区分进程退出、链路故障和 GPU 卡死；协调者所在的 rank 0 出问题时没有接替者。PG 的作用、加入流程和 API 见 9.2。

### 4.3 NIXL EP 与 NCCL EP：库里没有 RAS

| | NIXL EP | NCCL EP |
|---|---|---|
| 心跳 / 存活探测 | 无；`barrier()` 可当作按需探测 | 自己没有。它建在 NCCL communicator 上，所以 4.1 的 RAS 线程在跑，进程死亡能被 RAS 看到 |
| kernel 超时时留下什么 | 一行 `printf`（`nixl_ep_ll.cu:330-331, 858-859`） | 一个主机可读的错误标志，`ncclEpGetAsyncError()` 轮询，不用同步 GPU（`nccl_ep.h:1261-1272`） |
| 统计 | 可选：按来源 rank 累计的等待周期数，调用方传一个 tensor 进去接（`nixl_ep_ll.cu:349-350, 868-870`） | 未见 |
| 和 RAS 的连接 | 无 | 未见：`nccl_ep/` 里没有引用 RAS 的操作计数或进度计数器，RAS 的 `MISMATCH` 看不到 EP kernel |

两家的缺口都要调用方自己补，例如在 TCP store 上做带外心跳。

### 4.4 MORI：RFC #811（在途）

[ROCm/mori#811](https://github.com/ROCm/mori/issues/811) 是 i-chaochen 于 2026-10-20 提的 RFC，目前 open。它提议给 MORI 加一个每进程一个的 RAS 运行时，只做检测、定位、上报，不做恢复。设计照着 RCCL（AMD 版 NCCL）的 RAS 来，所以形态最接近 4.1 的 NCCL。

- **定时器**：心跳 1 秒，5 秒告警，20 秒判不可达，重连被拒 60 秒后放弃。和 NCCL 的 1 / 5 / 20 / 60 秒一致。
- **三种证据组合判断**：带外心跳、数据面进度计数、传输层已有的错误。RFC 明确不凭单一信号下结论，例如“心跳没了但数据还在走”判为带外网络问题，而不是对端死亡。
- **判死很保守**：超时不会改成员状态。同节点靠 pidfd 确认进程退出，跨节点只报“疑似退出”。也就是说跨节点时它给的是证据，不是结论，剔除与否仍要有人决定（见 5.4(1)）。
- **和 NCCL 的差别**：有给框架用的进程内事件轮询 API，NCCL 没有（见 4.1）；指标接进 MORI 现有的 Prometheus / Grafana。
- **EP 部分（P4-E 阶段）**：dispatch / combine kernel 写设备进度计数，主机线程镜像出来；按 rank 比较操作序号找出落后的 rank，再沿“谁在等谁”找根因。计数不动只报“执行停滞”，有 GPU 故障证据才报“疑似挂死”。
- **进度**：先做的是 MORI-IO，不是 EP。运行时、心跳链路、链路往返时间和时钟偏移这三个 PR（#908、#909、#910）已合入 main。EP 部分排在第一个里程碑之后，还没开始；供恢复用的钩子在最后一期（P8），只有计划。

---

## 5. 对 MORI 的建议

前面各节只描述别家的做法，建议集中放在这里。

建议针对的是 MORI 的两个在途条目，先交代它们目前的样子：

- **PR #1134**（open）：给节点内的 kernel 加 peer 等待超时、本地 mask（`peerFaultMask`）和 `recover()`。默认超时是 0，也就是不超时；只覆盖节点内。评审中实测到一个问题：mask 是单边判定，一个只是迟到的 rank（主机卡顿或首次 JIT 编译）会继续跑，并产生错误的结果。PR 目前的处理是在文档里约定：任一 rank 置位后，由调用方通知所有 rank 并全员调用 `recover()`。
- **RFC #811**（open）：MORI RAS，定位是检测、定位、上报，不做恢复，内容见 4.4。带外心跳已合入（#908 至 #910）；和 EP 相关的设备进度计数在 P4-E 阶段，供恢复用的钩子在 P8 阶段，都还没实现。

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
| Elastic EP | 接入 SGLang 的工作量明显大于 vLLM；接回和扩缩容要搭配 Mooncake PG，MORI EP 只做数据面 | 5.3(6) |
| RAS | 由 RAS 提供第二信号（跨节点时只是证据，不是结论），并给出进程内查询接口 | 5.4(1)(2) |
| RAS | 短期内 #1134 把判定留给框架，先约定 mask 语义和 RAS 事件名 | 5.4(3) |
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

不自己做，不等于用不上。SGLang 的扩容是 Mooncake PG 加 NIXL EP 的组合：NIXL 自己没有进程组，成员管理借的是 Mooncake PG。MORI EP 可以站在 NIXL EP 的位置上。前提是 Mooncake PG 能在 ROCm 上跑，这正是 Mooncake #5202 在做的事（把 `mooncake-pg` 移植到 HIP，并把 active-rank 查询接口稳定下来给外部的 EP dispatcher 用），目前只有原型，没有 PR。

NCCL EP 走的是另一条路，目前不值得跟：它建在不可变的 communicator 上，所以扩容绕不开 grow 和重建 EP group（见 3.1）。MORI EP 没有这个约束。

**(3) 最连续的实现方案**：按最大 `worldSize` 预留对称内存，对未加入的 rank 预置 mask，加入时清 mask。需要验证进程重启后对称内存的重新映射（shmem 堆、跨设备 barrier 对象）。NIXL 在重连时清零该 rank 的 barrier 计数，Mooncake 在提交时清零，MORI 的握手计数也需要一个按 rank 清零的入口，而不是 #1134 那种全员 `recover()`。

**(4) kernel 按最大宽度构建。** DeepEP V2 把 rank 数做成 JIT 模板常量，是它不支持弹性的直接原因。MORI v2 flydsl 同样在构建 op 时特化。要在成员变化时不重编译、复用 CUDA graph，kernel 需要按最大宽度构建并靠 mask 跳过未加入的 rank。

**(5) expert 布局修复留给框架。** 两个框架都靠 EPLB 冗余 expert 自己处理，Mooncake 和 NIXL 也都不介入（做法见 1.3 末尾）。MORI 不需要为此改接口：它收到的 `indices` 已经是槽位号，`destPe = destExpert / numExpertPerRank` 照常成立，只要 `numExpertPerRank` 按含冗余的槽位数配置。

**(6) 接入 SGLang 的工作量明显大于 vLLM，而且接回和扩缩容绕不开 Mooncake PG。** 按目标分三种情况：

| 目标 | 不依赖 Mooncake PG 能不能做 |
|---|---|
| vLLM 上的容错和扩缩容 | 能。成员由 vLLM 加外部编排器管，MORI 只需要 mask 查询、连接/断开和预留宽度 |
| SGLang 上故障后缩小规模继续服务 | 能。用默认进程组即可，框架在 TCP store 上做表决和广播 |
| SGLang 上接回故障 rank、扩缩容 | 目前不能。这部分流程绑在 Mooncake PG 的成员接口上 |

SGLang 的 NIXL 路径不是反例：NIXL 库本身没有进程组，但 SGLang 给它配的成员管理就是 Mooncake PG（`--elastic-ep-backend mooncake --moe-a2a-backend nixl`）。它说明的是 EP 库可以不带进程组，不是 SGLang 的弹性可以不要 Mooncake PG。

所以目标是 SGLang 时，参照 NIXL 路径的含义是：MORI EP 只做数据面（mask 查询、连接/断开、预留宽度），成员管理仍用 Mooncake PG，前提见 (2) 的 ROCm 移植。如果第三行坚持不依赖 Mooncake PG，只有两条路：MORI 自己做一个能替换它的 `torch.distributed` 后端，既要实现 `all_reduce` 这类集合通信，也要实现 `join_group`、`recover_ranks`、`get_active_ranks` 这组成员接口；或者改 SGLang，让弹性流程不绑定某个进程组后端，这不在 MORI 手里。

MORI 已关闭的 PR #175 那种按调用传入 `active_ranks` 的形态只在想复用 SGLang 的 Mooncake EP 路径时才有意义。

### 5.4 RAS

**(1) RAS 可以承担 Mooncake PG 在判定上的角色。** 5.2(1) 需要一个独立于数据面的存活判断。Mooncake 用 PG 的探活和协调者心跳做，NIXL 没有而由 SGLang 补。RFC #811 已有的带外心跳、同节点 pidfd 退出确认和 P4-E 的等待依赖链，在设计上比这两者能区分更多情况：进程退出、心跳超时和 GPU 进度停滞。这是设计和已运行的实现相比，RFC 的这部分还没有实现，准不准要等实测。

有一处限制要说清楚：RFC 的判死很保守（见 4.4），同节点能靠 pidfd 确认进程退出，跨节点只报“疑似退出”，而且超时不改成员状态。所以跨节点时 RAS 给的是证据，不是结论。把“疑似”变成“剔除”的决定仍然要有人做：框架、外部编排器，或 P8 的恢复钩子。建议在 RFC 里明确这一步由谁做、按什么规则做（例如“心跳停止加 kernel 超时加进度停滞，三者同时成立即可剔除”），否则 RAS 接上之后跨节点故障仍然没有人下结论。

**(2) 观测和动作保持分离，但要给出进程内查询接口。** Mooncake PG 把判定和摘除合在协调者里，简单但带来单点。NCCL 把两者彻底分开，结果是 RAS 的判定应用拿不到。MORI RFC 把数据面、测量、健康判断、恢复四件事分开，这一点更接近 NCCL，但它设计了给框架用的进程内事件轮询 API（见 4.4），这一点比 NCCL 好。还缺的是按 rank 的查询：让框架或 EP op 能问“rank X 现在是什么状态”，而这要等 P4-E。

**(3) 时间上对不上。** P4-E 在第一个里程碑之后，P8 更晚，而 #1134 现在就在评审。短期内 #1134 只能像 NIXL 那样把判定留给框架；可以先约定好 mask 的语义和 RAS 事件名（`PROGRESS.PEER_WAIT_TIMEOUT`），让两边之后能接上。

**(4) EP kernel 的超时应当成为 RAS 的事件源。** #1134 的 kernel 置 mask 时，本身就是一条高价值的证据。Mooncake 的 worker 在超时后会主动向协调者上报链路事件。P4-E 的 `PROGRESS.PEER_WAIT_TIMEOUT` 目前设计为由进度计数推断，直接读 `peerFaultMask` 会更直接。

**(5) 定时器要与 5.2(4) 的超时一起定。** MORI RAS 链路超时 20 秒、判死 60 秒；Mooncake 是集合通信 10 秒加探活、协调者心跳 30 秒。如果 EP kernel 超时短于 RAS 的判定时间，置 mask 时 RAS 还没有结论。按现在的默认值算：kernel 超时 30 秒，RAS 判死 60 秒，vLLM 的测试期限 75 秒，从故障发生到 RAS 给出结论要 60 秒，留给一致和修复的只有 15 秒。可选的方向是让 RAS 在收到 kernel 超时事件后加速判定（见 (4)），或者把 20 秒的“不可达”当作足够的第二信号。各家数值的对比见 5.2(4) 的时间轴图。

---

## 6. 社区动态：在推进的 RFC、issue 和 PR

本节是参考材料，结论性的内容在 6.5。只列 2026-12-08 仍在推进的条目（open 且近期有更新，或近期已合入）。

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
| SGLang PR [#47859](https://github.com/sgl-project/sglang/pull/47859) ✓ | 已合入（2026-12-11） | 让 Mooncake EP 也能做扩容。评审指出缩容和 recover 在这条路径上会挂住，所以改成显式拒绝 |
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

### 6.4 NCCL EP、NCCL RAS 和 DeepEP

| 条目 | 状态 | 主题 | 内容 | 评论要点 |
|---|---|---|---|---|
| Issue [#2483](https://github.com/NVIDIA/nccl/issues/2483) GIN：失败的 put 对设备代码不可见 ✓ | open，无维护者回应 | FT | put 失败后，不带超时的 flush 照常返回，对端什么也没收到；带超时的 flush 返回超时而不是错误；`ncclCommAbort` 15 秒没返回 | 用 GIN 做 EP kernel 的库会直接受影响，包括 Mooncake #6013 |
| 路线图 [#2486](https://github.com/NVIDIA/nccl/issues/2486) 2026-11 至 2027-01 ✓ | open，置顶 | RAS | RAS 进度计数器扩展到对称 kernel 和被 graph 捕获的操作；常开的设备侧 profiling 用于定位挂死和慢 rank | `ncclCommReshape` 在“考虑中” |
| nccl-extensions 路线图 [#41](https://github.com/NVIDIA/nccl-extensions/issues/41) ✓ | open，2026-11-17 | Elastic | NCCL EP v0.4 计划做 “Elastic expert parallelism”：通信组的增长和收缩，以及 expert 重新映射 | 没有日期和设计。当前 NCCL EP 只有 LL 模式的容错 mask，见 2.1 和 3.1 |
| nccl-extensions Issue [#32](https://github.com/NVIDIA/nccl-extensions/issues/32) / PR [#33](https://github.com/NVIDIA/nccl-extensions/pull/33) Fault Tolerant Collectives ✓ | open，未合入 | FT | 新库 `nccl_ft`：带超时和 active-rank mask 的集合通信，超时后返回部分结果和贡献者 mask；`ft_converge` 协商幸存集合，`ft_rejoin` 让卡住的 rank 回来，都不重建 communicator | 作者称已在 vLLM 上演示，计划上游。面向普通集合通信，不是 EP |
| DeepEP [#851](https://github.com/deepseek-ai/DeepEP/issues/851) ✓ | open，2026-12-06 提出 | FT | 请求 V2.6 在 dispatch / combine 中支持 rank 丢失后的恢复 | 无维护者回应 |

版本线索（release notes）：RAS 2.24.3；`ncclCommGrow` 2.29.2；GIN 阻塞调用的设备侧超时 2.31.2；GPU 进度计数器 2.32.3。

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
- 1.3 末尾的 expert 修复是 2026-12-10 重新克隆两个框架后读的（vLLM `a7969e7`，SGLang `c00c79d`），读了映射修复和权重重载的函数，没有运行。SGLang 的故障路径和计划内缩容路径用的是不同的函数，冗余不够时的报错只在缩容路径的代码里确认了；备份服务的实现没读。
- 框架（vLLM、SGLang）的其余做法出现在图的“框架的对比”一栏、2.0、5.2(6)、5.2(8) 里。两个框架的代码只读了结构和关键片段，这些说法的可靠程度低于通信库部分。
- 1.5 的对比表里，默认进程组一列是按 NCCL communicator 不可变这一点写的，没有逐项实验；“框架绕开进程组”只在 SGLang 里确认了表决和 expert 位置表广播这两处有 TCP store 的替代路径，其余集合通信在有 rank 死掉后的行为没有核对。
- 3.4 和 2.4 读的是同一版本。扩容读了预留、表决、接纳、收尾、惰性建连的代码和扩容测试脚本；缩容只读了状态机的阶段名和与进程组有关的三步；“能扩不能缩”等组合限制来自启动参数的校验代码。都没有运行。
- 2.4 是 2026-12-14 读 SGLang main `4e7e837706` 得出的，读了 forward 之后的检查、expert 重排、接回这几段代码和恢复测试脚本，没有运行。Mooncake PG 内部怎么判定故障、怎么接纳新进程后来读了，见 9.2；rank 0 故障时的行为只读了代码，没有运行。
- 3.0 的“谁发起扩容”读了 vLLM 的接口、Ray 拉起新 rank 的函数和两个 RFC 的正文；vLLM 外部路径的代码和 SGLang 新 rank 的加入流程没有逐行读，SGLang 一行主要依据 RFC #35376 的描述。
- 第 4 节：NCCL RAS 读了保活、判死、查询收集和比对的代码，环在 peer 增减时的重建没有逐行读，诊断的 12 项是按 `diagnostics_checks.h` 的函数名数的，各项的具体判据没读；Mooncake PG 的全部代码后来读完了（见 9.2），没有运行；“NCCL EP 没有接 RAS”是在 `nccl_ep/` 里按关键词搜索得出的。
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
- `ncclCommGrow` 的实际耗时：代码和博客都没有数字。
- NVIDIA 博客和 release notes 经摘要工具获取，版本号（Grow 2.29.2 等）应以原页面为准。
- 第 6 节：带 ✓ 的条目的状态、日期、标题用 GitHub API 核对过；其余条目的状态来自页面摘要或搜索列表。所有评论要点都来自摘要工具对页面的概括，长讨论串的后半部分可能没读到。第 6 节里的性能数字是 PR 作者自报的，没有复现。
- 第 6 节没有覆盖：各 RFC 链接的外部设计文档（Google Doc、GitLab），Dynamo 仓库的设计提案（ai-dynamo/dynamo#13121），以及 ROCm/DeepEP 分支上的 issue。
- “EP 动态加入和剔除”对应的 issue 未在 ROCm/mori 公开搜索中找到。

## 8. 参考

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

## 9. 分享后的问题与分析

分享之后提出的问题，按提出的顺序记录。每个问题先给结论，再给依据。

### 9.1 一个 op 出错后，怎么保证残留状态不影响下一次调用

**问题**：某次 dispatch / combine 出错（超时或对端故障）之后，kernel 和框架各自要清理什么，才能保证下一次调用不受影响。

**结论**：在 Mooncake EP legacy 加 SGLang 的 peer 接收等待超时路径中，幸存者不需要额外清零整个 EP buffer：常规调用清理信号，mask 阻止读取故障来源的残留，框架重排 expert 并重跑 forward。这个结论要求 kernel 正常完成、调用顺序和 buffer 布局保持一致，而且故障来源继续被屏蔽。重新接纳 rank 的安全性要另外分析。

本节只讨论 SGLang 不配置扩容上限时的 Mooncake EP legacy 路径，不涵盖 kernel trap、GPU 故障或任意位置中断，也不涵盖 elastic Buffer 的重新加入流程。

#### 思路

![超时后如何避免读取故障来源的残留](ep_clean_idea.svg)

出错后会留下三样东西，每样各有一道防线：

| 残留 | 防线 | 谁做 |
|---|---|---|
| 信号：对端“发了多少、发完没有”的标记 | 两个 buffer 轮流用，用其中一个时清另一个的接收信号。清零后仍可能有迟到写入，故障来源还要靠 mask 排除 | EP kernel |
| 数据：对端发来的 token | 不额外清零。dispatch 对被屏蔽来源记 0 个 token；combine 归约跳过该来源的 expert | EP kernel |
| 算错的结果：这一步缺了故障 rank 的那部分 | 丢掉。挪 expert，整个 forward 重跑 | SGLang |

这套做法成立的前提：

- **等待超时后仍完成调用。** peer 接收等待超时会置 mask，然后继续执行；幸存者仍按相同顺序完成 dispatch / combine。两个 buffer 的选择由各进程本地的调用顺序决定，不会自动校准。本节的图按顺序成对调用示意。
- **布局稳定，来源保持屏蔽。** dispatch 的接收位置按来源 rank 分区，combine 按 expert 分区；expert 所属 rank 决定是否参与归约。在布局不变且来源一直被屏蔽时，迟到写入落在被跳过的区域。
- **解除屏蔽要另做恢复。** 清零不是阻止旧写的屏障，不能保证“旧信号最多活一次调用”。重新接纳前还要处理旧连接和在途写，并保证下一次读取使用的是新一轮的信号；双 buffer 加 mask 本身不能证明这些条件。

#### 一次故障从头到尾

![一次故障从头到尾](ep_clean_timeline.svg)

- ①②③ 发生在同一次 forward 里，都是 EP kernel 做的。
- ④ 在这次 forward 结束时，由 SGLang 做。
- ⑤ 要等外部把 rank 3 的进程重新拉起来。新进程的 buffer 初始化为零，幸存者沿用原来的 buffer。SGLang 更新成员 mask 并调用 `update_ep_member()` 刷新连接，随后复位框架的 mask 快照和 TCPStore barrier 状态。RDMA 路径会销毁并重建 QP；这不能单独证明幸存者 buffer 中已经到达的旧信号不会被误读。
- SGLang 给这条 EP 路径的等待超时是 10 秒，首次执行不设超时。故障处理还可能包含 PG 等待、expert 权重重载和 forward 重跑，因此 10 秒不是恢复总耗时，也不是上界。

#### 对应的代码

Mooncake 的路径相对 `mooncake-ep/`，SGLang 的路径相对 `python/sglang/srt/`。

| 做的事 | 代码 |
|---|---|
| 两个 buffer 轮流用，把另一个的信号区交给 kernel 清 | `src/mooncake_ep_buffer.cpp:778-780, 851, 961-963, 999` |
| kernel 清另一个 buffer 的信号 | `include/mooncake_ep_dispatch.cuh:340-344`；`include/mooncake_ep_combine.cuh:133-137` |
| 等待超时后写 mask，按 0 个 token 处理 | `mooncake_ep_dispatch.cuh:494-513`；`mooncake_ep_combine.cuh:289-297` |
| 发送和归约跳过已屏蔽的 rank | `mooncake_ep_dispatch.cuh:251, 425`；`mooncake_ep_combine.cuh:174, 250, 399-402` |
| SGLang 传入 mask 和 10 秒超时 | `layers/moe/token_dispatcher/mooncake.py:283, 373-384` |
| forward 结束后比较 mask、挪 expert、重跑 | `model_executor/model_runner.py:2220-2224, 2936-2944`；`elastic_ep/elastic_ep.py:1411-1437` |
| 接回：重新建连，复位框架状态 | `elastic_ep/elastic_ep.py:1334-1343`；`model_runner.py:2966-2980` |
| 新进程的 buffer 建时清零 | `src/mooncake_ep_buffer.cpp:178` |

重新建连继续追到 Mooncake 仓库里的 `python/mooncake/mooncake_ep_buffer.py:652-669, 878-879`：`update_ep_member()` 调 `connect(True)`，其中 `update_local_qpns()` 经 `mooncake-ep/src/mooncake_ep_buffer.cpp:1043-1046` 调到 `mooncake-transfer-engine/src/transport/device/ibgda_device_transport.cpp:392-395`，先销毁旧 QP，再创建新 QP。

现有的 `python/tests/ep/test_ep_grid.py:274-392` 用两轮调用检查 combine 不读取上一轮的故障来源数据：第一轮正常，第二轮 rank 1 在 dispatch 后、combine 前退出。它覆盖了旧数据被 mask 跳过，没有覆盖迟到进程恢复执行或重新加入。

#### 其他库的做法

| | 做法 | 区别 |
|---|---|---|
| NIXL EP | 同样轮换 buffer、清下一个的信号，并在接收和归约时跳过被屏蔽来源 | 这是 kernel 机制相似，不代表框架重跑和重新接纳流程相同 |
| MORI #1134 | 提供 `recover()`，重置握手状态并保留 mask | API 契约要求任一 rank 发现故障后，由调用方通知各 rank，所有存活 rank 静默并调用恢复。不能据此推断每次超时都会跳过常规清理 |
| NCCL EP | 可保持故障 rank 被屏蔽并继续降级运行；重新接纳时用 `ncclEpMaskClean` | `MaskClean` 是集体调用，重置信号及相关状态并解除屏蔽；不是每次超时后的必调步骤 |
| vLLM（NIXL 路径） | 故障后暂停并等待外部指令；处理 `retry` 时清整个本地 RDMA buffer、复位 mask，再重新屏蔽累计的故障 rank | 显式清理发生在重试流程里，不是先清 buffer 再等外部决定 |

NCCL EP 的 `ncclEpErrorClear` 注释明确允许在幸存者继续降级运行时单独调用（`nccl_ep/include/nccl_ep.h:1275-1279`）。vLLM 的顺序见 `vllm/v1/worker/sentinel/gpu_worker_sentinel.py:133-166`，NIXL buffer 的清理见 `vllm/distributed/device_communicators/all2all.py:654-664`。

MORI #1134 的 intranode kernel 里，恢复时要对齐的状态有两类（`src/ops/dispatch_combine/intranode.hpp`，`791ecd85e`）：

| 状态 | 正常情况 | 故障后需要考虑什么 |
|---|---|---|
| barrier 轮次 `crossDeviceBarrierFlag` | 每次 combine 加一，常规调用不归零；等待对方写来的值等于本地轮次（第 66-77 行） | 有 rank 少跑或多跑后，继续以相同频率执行不会消除轮次差；重新接纳前需要对齐 |
| token 数信号、槽位偏移、本地 token 计数、grid barrier | 在调用过程中使用并按正常路径复位（第 274-302、531-535 行；带 routing handle 时 token 计数由调用方持有） | peer 等待超时本身不会跳过这些复位；中途终止或迟到写入仍可能留下状态。槽位偏移还由多个来源共享，不能直接按来源忽略 |

`WaitForPeer()` 超时返回 `false`，kernel 继续执行（`src/ops/dispatch_combine/common.hpp:68-84`）。测试里也有故障 rank 停止参与后，幸存者不先调用 `recover()` 就再跑一步、校验部分结果的路径（`tests/python/ops/test_dispatch_combine_fault_tolerance.py:113-126`）。但这不覆盖迟到 rank 继续写入，不能替代 API 要求的全员静默恢复（`python/mori/ops/dispatch_combine.py:1792-1798, 1852-1859`）。

Mooncake 的区别是接收信号由另一次调用清理、数据按来源隔离，legacy dispatch / combine 也没有上述累加 barrier 轮次；并不是所有状态都不依赖本次调用完成。它的 dispatch workspace 计数器仍在本次调用里清零（`mooncake_ep_dispatch.cuh:444-449`）。显式恢复还要求调用方安排全员静默和一致的恢复边界，见 5.2(3)。

#### 对 MORI 的含义

- 可以借鉴接收信号的轮换清理和来源隔离，减少需要全员重置的状态；能否取消 `recover()`，要结合 MORI 的共享槽位分配、迟到写入、调用顺序和重新接纳协议验证，不能由两项计数规则直接推出。
- 保持屏蔽时，接收和归约都跳过该来源；解除屏蔽时，要保证旧连接、在途写和旧信号不会被当成新一轮数据。世代号或等效的隔离机制见 5.2(2)。
- 对可处理的 peer 等待超时，置 mask 后继续完成本地清理；kernel trap 或 GPU 故障需要另外的恢复路径。
- “这一步作废并重跑”交给框架；库要明确结果有效性与 buffer 可复用的条件。

#### 没有核对的地方

- 全部来自读代码和测试，没有编译或运行故障注入。Mooncake 是 `08c4b64`，SGLang 是 `4e7e837706`，MORI 是 `791ecd85e`；NIXL、NCCL EP、vLLM 的版本同附录 A。
- buffer 轮换只核对了本地实现，没有验证跨 rank 在并发、交错调用或不同 CUDA graph 路径下始终一致。
- RDMA QP 的销毁与重建已核对，但旧连接的在途写、已经落进幸存者 buffer 的旧信号，以及 P2P 映射失效和解除屏蔽之间的完整顺序，没有端到端验证。
- MORI 只核对了 v1 intranode 的 kernel、恢复函数、API 契约和上述测试，没有核对 internode 和 v2 flydsl。
- Mooncake 的 RDMA 发送已追到提交 WQE 的函数，未验证死 peer、QP 错误或本地自旋时整次调用能否有界返回；本文的 buffer 分析以调用正常完成为前提。

### 9.2 Mooncake PG 的功能、作用和关键 API

**问题**：Mooncake PG 在容错和弹性里起什么作用，提供哪些功能，框架要用到哪些 API。

**结论**：Mooncake PG 是一个成员可以在运行时变化的 `torch.distributed` 进程组后端。它不做 dispatch / combine（那是 EP 库的事），而是让框架里其余“所有 rank 一起做”的操作在成员变化之后还能继续。具体是三件事：

1. **故障摘除**：有 rank 出问题时把它从组里摘掉，让所有幸存者拿到同一份成员名单，之后的集合通信跳过它。
2. **原位接回**：故障 rank 换一个进程重启后，回到原来的 rank 号。
3. **扩缩容**：运行时加入新 rank，或者让 rank 计划内离开。

PyTorch 默认的 NCCL 后端在建组时就固定了成员，这三件事都做不到；逐项对照和“哪些场景不需要换进程组”见 [1.5](#15-为什么-fault-tolerance-和-elastic-ep-需要-mooncake-pg)。PG 只保证成员名单一致，不补齐缺失的数据，也不管 EP 库的状态，这两块仍由框架负责。

以下按 Mooncake `08c4b64` 的代码整理，没有运行验证。实现位置、状态定义和完整 API 见[附录 B.4](#b4-mooncake-pg-实现与接口细节对应-92)。

#### 它在框架里的位置

框架里走进程组的操作有：广播 expert 位置表、汇总负载统计、rank 之间传 expert 权重、各种 barrier。这些操作要求所有参与者对“现在组里有谁”看法一致，否则就会有 rank 一直等一个已经不在的 peer。PG 提供的就是这份一致的名单，以及按名单执行的集合通信。

![Mooncake PG 的位置、成员视图和固定槽位](ep_pg_role.svg)

PG 内部有三个角色：

- **协调者**：跑在 global rank 0 的进程里，只有它能改成员。每次变更产生一份带版本号（epoch）的成员视图，下发给所有进程。
- **Agent**：每个进程一个。每秒向协调者发心跳，上报本地看到的链路通断，接收并应用成员视图。
- **通信器和 worker**：通信器是集合通信的入口，每个组一个，持有成员名单；它把任务交给 worker 执行。默认每个设备有一个共享的主机线程做 worker（下文称 host worker），本节的流程以这条默认路径为准。

成员用固定槽位表示。建组时按 `max_group_size` 定容量，最多 64 个槽位；谁在参与由 `active_ranks` 记录，1 表示参与，0 表示空槽。rank 离开后槽位留空，其他 rank 不重新编号，所以之后可以回到原位。

**PG 的成员视图和 EP 的 mask 是两份状态，要靠框架衔接。** 在 SGLang `4e7e837706` 中，两者是分别分配的张量。EP kernel 超时后只改本地 mask，不会通知 PG；PG 摘除成员后，也要由框架去安排 EP 连接、mask 和 expert 布局。

#### 正常时：dispatch / combine 和 PG 各角色各做什么

![正常运行时 EP 的 dispatch / combine 与 PG 各角色的分工](ep_pg_normal.svg)

**正常的 dispatch / combine 不经过 PG。** token 由 Mooncake EP 的 kernel 在 GPU 之间直接收发，PG 的四个角色都不在这条路径上。PG 管的是框架的其它集合通信（`all_reduce`、`broadcast`、barrier 等）：调用先进通信器，通信器检查本 rank 能否发起操作，再把任务交给 host worker 执行。此外 Agent 每秒向协调者发心跳；协调者只记录，不裁决。

两者的交点只有成员名单：EP kernel 每次调用都带一份 `active_ranks`，值为 0 的 rank 被跳过。Mooncake EP 默认从 PG 的通信器取这份名单；SGLang `4e7e837706` 传入的是框架自己分配的张量，和 PG 的视图靠框架对齐。下面两张图讲的就是这份名单怎么变。

#### 故障摘除：8 个 rank，rank 3 的进程退出

下图上半部分是每个进程里的 PG 角色，下半部分以一个幸存进程为例，画出它的 worker、通信器、Agent 和 rank 0 上的协调者各自做了什么。

![8 个 rank 的组摘除 rank 3：各进程的 PG 角色与交互时序](ep_pg_remove.svg)

一句话：**worker 发现，Agent 上报，协调者裁决，Agent 和通信器落地。** 裁决算法的逐步说明见 [4.2](#42-mooncake-pg协调者看链路矩阵直接摘人)。有四点容易误解：

- **10 秒和 30 秒管的是两件事。** 10 秒是 worker 等一个 peer 多久之后去探活；30 秒是协调者从第一条链路失败起，等多久再下结论，为的是让靠超时才发现问题的 rank 也来得及报告。
- **探活发现对端还活着，worker 就继续等。** 之后还会再探，但只要对端一直活着，等待就没有上限。所以进程活着但不推进集合通信时，PG 不会摘除它。点对点 `send` / `recv` 的超时不探活，直接返回失败。
- **协调者裁决的是成员，不是死因。** 它选的是“两两互通的健康集合”。只有一条链路坏掉时，被摘除的可能是两端中编号较大的那个，不能据此认定它是故障源。
- **成员一致不等于数据完整。** 视图更新后，失败那次操作的结果不会补齐：`all_reduce` 少一份贡献，`all_gather` 等操作的缺席位置可能保留旧值。调用方仍要判断结果是否可用、是否重试，框架后续的处理见 2.4。

默认模式下，失败的操作要等图中第 8 步之后才返回。等待发生在共用的 host worker 上，同设备上其他组的任务会一起停顿。另有两种模式，分别由调用方延后同步、由框架自己决定摘除谁；SGLang 没有使用，见附录 B.4。

#### 接回和扩缩容：新进程顶替 rank 3

接着上面的例子。故障 rank 重新加入和扩容走同一条路径。

![rank 3 重新加入：加入方、协调者和现有成员各角色的交互时序](ep_pg_rejoin.svg)

一句话：**加入方声明准备好，现有成员提议，协调者检查后提交。** 框架只调三个 API：加入方的 `join_group`，现有成员的 `get_peer_state` 和 `recover_ranks`。几点说明：

- **`recover_ranks` 是提议激活成员，不是 9.1 中 MORI 的本地 `recover()`。** 它和 `activate_ranks` 是同一个实现。
- **换进程时复用原 rank 号。** 协调者仍认为旧进程健康时，新进程的注册会被拒绝。
- **提交之后不回滚。** 视图在第 8 步检查通过时就提交。之后 20 秒内没有确认的 rank 会被置为离线，`recover_ranks` 返回 `AppliedWithDroppedRanks`，由调用方处理。
- **缩容**由现有成员调用 `deactivate_ranks(pg, ranks)`，走的也是“提议、协调者提交、各 Agent 应用”；会话和链路可以保留，之后仍可重新加入。
- **子组**要分别 join 和激活，接口里的 rank 是组内编号。
- **PG 接纳只是第一步。** 框架还要衔接 EP 数据面和 expert 布局，不能仅凭 PG 成员变更就恢复 forward。

#### 关键 API

`pg` 是进程组后端对象，`work` 是一次操作的句柄；接口都在 `mooncake.pg`。

| 用途 | API | 调用时机 |
|---|---|---|
| 建组、预留容量 | `MooncakeBackendOptions(max_group_size, is_extension, ...)` | 传给 `init_process_group` / `new_group`；新加入的进程用扩展模式 |
| 看当前成员 | `get_active_ranks(pg)` | 读 PG 的成员张量 |
| 看 peer 是否可激活 | `get_peer_state(pg, ranks)` | 现有成员轮询，查的是本地缓存 |
| 申请加入 | `join_group(pg)` | 加入方调用，等待协调者激活 |
| 接纳 / 停用 | `recover_ranks(pg, ranks)` / `deactivate_ranks(pg, ranks)` | 现有成员提议；要检查返回状态和被丢掉的 rank |
| 看本次操作的失败证据 | `get_local_success(work)` / `get_failed_ranks_hint(work)` | 操作完成后读取；不能只看 `Work.wait()` 是否返回 |
| 同步故障裁决 | `sync_after_failure(pg)` | 默认模式由 PG 调用；延后同步模式由调用方安排 |

SGLang 使用建组、两个成员查询以及 join / recover / deactivate；没有直接使用本次操作的失败证据和 `sync_after_failure`。返回状态、调参接口和代码位置见附录 B.4。

#### 限制

- **rank 0 是控制面单点。** 它退出后没有接替者；其余进程保留最后一份视图，但成员变更无法完成，不能据此保证服务继续可用。
- **容量固定。** 建组后不能增大容量；旧的 CUDA graph 也不会自动覆盖捕获时上界之外的新 rank。
- **加入失败没有自动回滚。** `join_group` 失败后，加入方可能停在“不接收新操作”的状态；接纳后的部分失败也需要调用方处理。
- **平台与测试范围有限。** PG 构建支持 CUDA、MUSA、MACA，没有 HIP / ROCm 分支；CI 以 CPU + TCP 为主，GPU 卡住、网络分区和协调者故障等场景未覆盖。
- **操作返回不等于同步成功。** Release 构建可能移除自动同步路径中的 `PG_ASSERT` 检查，调用方不能把“操作返回”当成“新视图已同步成功”。

### 9.3 MORI 不依赖外部库做扩缩容，需要做什么

**问题**：如果 MORI 不依赖 Mooncake PG、NIXL 这类外部库，自己支持运行时扩缩容（加入新 rank、计划内离开、故障 rank 换进程接回），需要做哪些东西。

**结论**：要补四层，下层是上层的前提。

1. **启动、对称内存和连接能按 rank 增减。** 这是最大的缺口：MORI 现在在初始化时把 rank 数固定，所有映射和连接靠一次全员交换建好。
2. **EP kernel 按最大宽度构建，靠 mask 跳过未加入的 rank**，并提供连接、断开、改 mask 的接口。
3. **成员控制面**：让所有 rank 对“现在有谁”一致，并能接纳和停用成员。MORI RAS 可以作基础，但现在只有心跳，没有成员视图。
4. **成员可变的集合通信**：MORI 有集合通信，但参与者固定，也不是 `torch.distributed` 后端。

前两层是不重建数据面就能扩缩容的前提。第 3 层可以留给框架，第 4 层只有 SGLang 的接回和扩缩容需要。所以**接 vLLM 最多需要前两层；在 SGLang 上做接回和扩缩容而不用 Mooncake PG，四层都要做，或者改 SGLang。** vLLM 还有一条不需要前两层的慢路径：提交时把数据面销毁后按新规模重建，见 9.4。

以下 MORI 的现状按 `d4b97b80f`（分支 `dev/ep_telemety`，不含 #1134）的代码整理，mask 部分按 #1134；没有运行验证。“要补什么”是本文的建议，不是 MORI 的既有计划。

![MORI 自己做扩缩容时四层各自的现状和缺口](ep_mori_elastic.svg)

#### 为什么是这四层

9.2 里 Mooncake 的做法可以拆成四件事，MORI 自己做就要逐件接过来：

| 要做的事 | SGLang 现在由谁做 | 对应 MORI 的哪一层 |
|---|---|---|
| 新进程和现有成员交换地址、密钥，建立连接 | EP 库经 TCPStore 按 peer 交换（见附录 B.2） | ① |
| dispatch / combine 按容量宽度运行，跳过缺席的 rank | Mooncake EP 或 NIXL EP 的 mask | ② |
| 所有 rank 对成员名单一致；接纳、停用、确认存活 | Mooncake PG 的协调者和 Agent | ③ |
| 成员变化后框架还能广播位置表、做 barrier | Mooncake PG 的通信器和 host worker | ④ |

“不依赖外部库”指不依赖别家的通信库。新进程总要有一个地方找到现有成员，这个汇合点可以用 MORI 自己的 TCP 启动方式，也可以用框架自带的 TCPStore。

#### 逐层：现状和要补的

**① 启动、对称内存和连接**

- **现状**：
  - 启动接口只有全员参与的 `Allgather` / `AllToAll` / `Barrier`，rank 和 world size 设一次就不变（`include/mori/application/bootstrap/base_bootstrap.hpp`）。实现有 MPI、TCP socket 和本地 Unix socket 三种。
  - 每个对称内存对象的 peer 指针、IPC handle、rkey 数组都按 world size 分配，用一次全员 `Allgather` 填好（`src/application/memory/symmetric_memory.cpp:110-354`）。
  - 跨节点的 QP 按 world size 一次建全，用一次 `AllToAll` 交换（`src/application/context/context.cpp:124-192`）。之后可以补建 QP，但覆盖所有 peer，而且仍是全员操作（`context.cpp:579-622`）。
  - 没有增删单个 peer 的接口。重新初始化只能全员拆掉重来。
- **要补**：
  - 按最大规模初始化，允许槽位为空。5.3(3) 建议“按最大 world size 预留”，但现在的初始化靠全员交换完成，缺席的 rank 会让它无法完成（按代码推断，没有运行）。
  - 单个 peer 的路径：发布和读取一个 peer 的元数据，只映射它的内存，只连它的 QP；离开时反过来。
  - 进程重启后的重新映射：旧进程的 IPC handle 和 QP 失效，要能只替换这一个 peer。
- **可以借鉴的**：MORI-IO 的点对点引擎已经能在运行时增删 peer（`RegisterRemoteEngine` / `DeregisterRemoteEngine`，`include/mori/io/engine.hpp:90-91`），RDMA 后端里也有 epoch 和世代计数。EP 和对称内存这条路径没有用到它。

**② EP kernel 和接口**

- **现状**：
  - v1 的 world size 在配置里，buffer 按它分配（`include/mori/ops/dispatch_combine/dispatch_combine.hpp:136`）。
  - v2 把 world size 编进了 kernel（`#define MORI_EP_WORLD_SIZE`，`src/ops/dispatch_combine_v2/ep_spec.cpp:308`），成员数一变就要重新编译。
  - mask 只在 #1134 里，覆盖节点内，语义是“这个 peer 超时了”。
- **要补**：
  - kernel 按最大宽度构建，mask 的语义扩成“未加入或已离开的也屏蔽”，并补跨节点路径。
  - 对齐 5.3(1) 那组接口：`update_memory_buffers`、`connect_ranks(activate=False)`、`update_mask_buffer`、`disconnect_ranks`。
  - 按 rank 清零握手计数的入口，以及区分新旧进程的世代号（5.2(2)）。#1134 现在靠全员 `recover()`，扩容时不能要求全员静默。

**③ 成员控制面**

- **现状**：
  - RAS 是每进程一个的运行时，自己建 TCP 链路发心跳，有链路状态和进程身份（boot id 加启动时间），能区分同一 rank 号的新旧进程（`include/mori/ras/types.hpp:39,89-156`）。
  - 协议只实现了 HELLO、LEAVE、HEARTBEAT 和它的应答；JOIN、PEER_SUSPECT 等类型已预留，但会被拒绝（`src/ras/protocol.hpp:41-43`）。
  - peer 列表只来自 MORI-IO 的引擎事件，对称内存、EP、集合通信都没有接 RAS。
  - 没有协调者、成员视图和 epoch，也没有 Python 绑定。
- **要补**：
  - 一个裁决者和带 epoch 的成员视图。9.2 的教训是单点：协调者固定在 rank 0，它退出后成员无法再变更。
  - 加入和离开的协议：加入方声明准备好，现有成员都连好之后才提交，提交后各 rank 一起解除 mask。
  - 把 EP 的 peer 接进 RAS，并给出按 rank 查询状态的接口（5.4(2)）。
- **归属可选**：这一层可以留给框架。vLLM 路径上成员由 vLLM 和外部编排器管，MORI 只要把第 ② 层的接口给全。

**④ 成员可变的集合通信**

- **现状**：
  - `mori.ccl` 有 all-to-all、all-gather、broadcast、all-reduce（`python/mori/ccl/collective.py`），`mori.cco` 是 NCCL 风格的 communicator，有 barrier。
  - 参与者在构造时固定，没有 split、grow、shrink。
  - 只是 MORI 自己的接口，不是 `torch.distributed` 后端。
- **要补**（只在需要时）：
  - 按成员视图跳过缺席的 rank。
  - 包成 `torch.distributed` 后端，并提供 SGLang 用到的成员接口：`join_group`、`recover_ranks`、`deactivate_ranks`、`get_active_ranks`、`get_peer_state`（见 9.2 的 API 表）。
- **什么时候不需要**：框架自己绕开进程组时就不需要。SGLang 在默认进程组上的故障处理走的是 TCP store。

#### 一次扩容落在哪几层

对照 9.2 的接回流程，MORI 自己做时每一步由哪一层承担：

| 步骤 | 做什么 | 层 |
|---|---|---|
| 1 | 新进程启动，发布自己的地址和密钥，读到现有成员的 | ① |
| 2 | 现有成员逐个连接新 rank，保持屏蔽 | ①② |
| 3 | 确认所有成员都连好，提交新的成员视图 | ③，或由框架表决 |
| 4 | 各 rank 解除 mask，清零该 rank 的握手计数 | ② |
| 5 | 框架广播新的 expert 位置表，按新宽度 dispatch | ④，或框架走 TCP store |

缩容反过来：先停用成员并屏蔽，再断开连接。

#### 按目标取舍

| 目标 | 需要的层 | 说明 |
|---|---|---|
| 接 vLLM 的扩缩容，快路径 | ①② | 成员由 vLLM 和外部编排器管；接口对齐后可参照 `nixl_ep` 的接法（5.3(1)） |
| 接 vLLM 的扩缩容，慢路径 | 都不需要 | vLLM 按新规模新建进程组和 EP manager；MORI 只要能销毁后重新初始化，代价是停顿长（9.4） |
| SGLang 上故障后降级运行 | ② 的 mask 部分 | 不涉及扩缩容，用默认进程组即可 |
| SGLang 上接回和扩缩容 | ①②③④ | 第 ④ 层要做成 Mooncake PG 接口形态的后端；另一条路是改 SGLang，让弹性流程不绑定进程组后端 |

建议的顺序：先做 ① 和 ②，它们对任何框架都是前提，而且互相依赖。第 ③ 层等 RAS 的成员状态机（代码注释里的 P3）时一起设计。第 ④ 层只在确定要独立支持 SGLang 时再做。

#### 没有核对的地方

- MORI 现状来自读代码，其中启动、对称内存、集合通信和 RAS 的部分是先做了一遍全仓检索，再抽查了关键位置（world size 编进 kernel、按 world size 分配的 peer 数组、RAS 协议只实现四种消息、MORI-IO 的增删 peer 接口、没有 `torch.distributed` 后端）。没有逐行通读。
- 读的是 `dev/ep_telemety` 分支，不是 main；#1134 的内容沿用 5 节和 9.1 的结论，没有重新读。
- “要补什么”和“一次扩容落在哪几层”是按别家做法推出来的建议，没有原型验证。特别是对称内存按 peer 重新映射在 HIP 上是否可行，5.3(3) 已经列为需要验证。
- vLLM 路径只需要前两层，依据是调研里已有的 vLLM 描述，没有重新读 vLLM 代码。

### 9.4 SGLang 和 vLLM 在框架侧怎么实现容错和扩缩容，MORI 接进去要提供什么

**问题**：两个框架各自怎么实现容错（Fault Tolerance）和扩缩容（Elastic EP），哪些事在框架里做、哪些要求 EP 库提供，据此评估 MORI 要做什么。

**结论**：

1. **两个框架的模型不同。** vLLM 把判定和决策放在外部编排器，库只管 mask；规模变化时按新规模新建一套进程组，暂停后整体切换。SGLang 在框架里自己闭环，逐步推进不整体暂停；接回故障 rank 和扩缩容都绑定 Mooncake PG。
2. **两个框架里都已有 MORI 的 dispatch / combine 接入，但都没接容错和扩缩容。** vLLM 的容错还有后端白名单，MORI 不在其中。
3. **接 vLLM 的门槛低。** 容错只要 MORI 提供四个方法；扩缩容有一条“销毁后按新规模重建”的慢路径，不需要按 rank 增减的能力。
4. **接 SGLang 分两档。** 故障后缩小规模继续跑，只要 MORI 提供 mask 查询；接回和扩缩容要么搭配 Mooncake PG，要么改 SGLang。

以下 vLLM 按 `7918d71537`（2026-12-16）、SGLang 按 `4e7e837706` 的代码整理，没有运行验证。第 2、3 节描述过的内容这里只列要点，新读到的部分写细一些。

![vLLM 与 SGLang 在容错和扩缩容上的职责划分](ep_fw_roles.svg)

#### 容错：两个框架各怎么做

| 环节 | vLLM | SGLang |
|---|---|---|
| 发现 | 每步对 EP 库查一次故障标志，为真就抛异常（`v1/worker/gpu/async_utils.py:149-256`）。没有心跳 | 每步 forward 之后把 mask 和上一次的快照比较（`elastic_ep.py:1417-1418`） |
| 确认 | 框架不确认。kernel 超时置了 mask 就算故障 | NIXL 路径加一道 TCP store 心跳，心跳过期才摘除（`elastic_ep.py:1117-1150`）；Mooncake 路径由 PG 判定 |
| 幸存者一致 | 每个 engine 把自己 worker 的 mask 取并集并上报；engine 之间不合并，由外部编排器汇总后统一下发 | 在 TCP store 上表决，并经 store 共享 expert 位置表 |
| 谁决定下一步 | 外部编排器，经 `POST /v1/fault_tolerance/apply` 下发 `pause`、`retry` 或 `scale_down` | 框架自己 |
| 处置 | `retry`：全员清 buffer，重建进程组，把累计的故障 rank 重新屏蔽。`scale_down`：在此基础上重排 expert 并从磁盘重载，NIXL 路径还断开故障 rank（`gpu_worker_sentinel.py:150-274`） | 重排 expert，把这一步重跑 |
| 请求怎么办 | 默认中止，可配成重算 | 重跑，对请求透明 |
| 接回故障 rank | 不支持。文档写明 scale-down 不会重启被摘除的 engine | 支持，但只在进程组是 Mooncake PG 时（`model_runner.py:2838`） |
| 等待上限 | engine 等恢复指令最多 120 秒（默认值），超时则重新抛出异常 | 接回没有期限 |
| 允许的 EP 后端 | 白名单：`deepep_low_latency`、`nixl_ep`、`mooncake_ep`，其它在 worker 初始化时报错（`gpu_worker_sentinel.py:54,98`） | 只给 `nixl` 和 `mooncake` 注册了故障钩子（`elastic_ep.py:220-224`） |

vLLM 的 `retry` 是“全员暂停后一起清理”。MORI #1134 约定“任一 rank 置位后全员调用 `recover()`”，在 5.2 里是个负担，放到 vLLM 这套流程里反而正好对得上（按流程推断，没有验证）。

#### 扩缩容：两个框架各怎么做

| 环节 | vLLM | SGLang |
|---|---|---|
| 模型 | 新建再切换：按新规模建一套备用进程组，和旧组并存，提交时整体替换 | 改成员：进程组不变，按预留的槽位激活或停用成员 |
| 进程组 | 默认后端的无状态组，靠 TCP store 建组（`standby_state.py:41-113`） | Mooncake PG；`max_ep_size` 大于启动规模时强制要求（`parallel_hook.py:792-796`） |
| 谁拉新进程 | vLLM 经 Ray，或外部编排器 | 外部 |
| 准备（不停服务） | 现有 rank 建备用组、把非 expert 权重传给新 rank；EP 库连上新 rank 但保持屏蔽；各 rank 往 TCP store 写就绪标记 | 新 rank 登记并 `join_group`；现有 rank 表决，然后 `recover_ranks` 接纳 |
| 提交 | 暂停调度，广播 expert 位置表，换组，EP 库解除屏蔽，在新组上同步状态，销毁旧组，恢复 | 打开 mask，广播 expert 位置表，EP 库连接新 rank，过 barrier；不整体暂停 |
| 缩容 | 对称：EPLB 先把 expert 迁到留下的 rank，再换组，离开的 engine 退出 | 排空，EP 库断开，改 mask，离开的 rank 调 `deactivate_ranks` |
| CUDA graph | `nixl_ep`、`mooncake_ep` 保留（名单写死，`elastic_execute.py:71-77`）；其它后端释放后在提交时重新捕获 | 复用 graph 的开关只支持 NIXL |
| 允许的 EP 后端 | 任意。测试覆盖 `allgather_reducescatter`、`nixl_ep`、`mooncake_ep` | 扩容：Mooncake EP 的 elastic 接口或 NIXL；缩容：只有 NIXL |

vLLM 的做法说明：成员可变的进程组不是扩缩容的必要条件。它用“新建一套”换掉了“改成员”，代价是提交时要整体暂停。

#### 框架对 EP 库的接口约定

**vLLM**（基类 `All2AllManagerBase`，`base_device_communicator.py:35-194`）：

| 用途 | 方法 | 基类默认 | 谁实现了 |
|---|---|---|---|
| 收发 | `dispatch`、`combine`、`get_handle` | 抛未实现 | 所有后端，含 MORI |
| 容错 | `support_fault_tolerance` | `False` | DeepEP LL、NIXL、Mooncake |
| 容错 | `query_active_mask()`：返回各 rank 是否被屏蔽 | 抛未实现 | 同上 |
| 容错 | `query_fault()`：这一步有没有新故障 | 抛未实现 | 同上 |
| 容错 | `clean_buffers()`：`retry` 时清本地 buffer | 抛未实现 | 同上 |
| 容错 | `update_mask(rank, masked)`：重新屏蔽累计的故障 rank | 抛未实现 | 同上 |
| 容错 | `disconnect_failed_ranks(ranks)` | 不在基类里 | 只有 NIXL |
| 扩缩容 | `stage_ep_size()`：准备阶段连接新 rank，保持屏蔽 | 空操作 | NIXL、Mooncake |
| 扩缩容 | `commit_ep_size()`：提交时解除屏蔽，或断开离开的 rank | 空操作 | NIXL、Mooncake |
| 扩缩容 | `mask_remote_ranks()`：新 rank 屏蔽所有远端后单独预热 | 空操作 | NIXL、Mooncake |
| 扩缩容 | `destroy()` | 空操作 | NIXL、Mooncake 只解绑 store，buffer 跨 manager 保留 |

**SGLang**（没有统一基类，按 dispatcher 各自接）：

| 用途 | Mooncake legacy | Mooncake elastic | NIXL |
|---|---|---|---|
| 建 buffer | `Buffer(group, bytes)` | `create_elastic` + `update_memory_buffers` | `Buffer(rank, store)` + `update_memory_buffers` |
| 收发时带什么 | 每次传 `active_ranks` 和 `timeout_us`（首次执行传 -1） | 不带 | 不带 |
| 读 mask | 看传入的张量 | `query_mask_buffer` | `query_mask_buffer` |
| 写 mask | 改张量 | — | `update_mask_buffer` |
| 成员变化 | `update_ep_member()` | `connect_ranks` | `connect_ranks`、`disconnect_ranks` |
| 换汇合点 | — | `set_tcp_store_group` | `set_tcp_store_group` |

两个框架要的东西基本是同一组：查 mask、改 mask、连接、断开、按最大规模预留。这和 5.3(1) 建议对齐的接口一致。

#### MORI 在两个框架里的现状

| | vLLM | SGLang |
|---|---|---|
| 收发接入 | 有：`MoriAll2AllManager`（v1）和 `MoriEPv2All2AllManager`（v2），后端名 `mori` | 有：`token_dispatcher/moriep.py`，后端名 `mori` |
| 容错钩子 | 没有，`support_fault_tolerance` 为 `False`，不在白名单 | 没有，故障钩子只注册了 nixl 和 mooncake |
| 扩缩容钩子 | 没有 | 没有 |
| 初始化 | v1 在构造时做一次 `shmem_torch_process_group_init`，没有 `destroy`；v2 每个实例自建 CCO 窗口，有 `destroy` | 同样在初始化时按当时的 EP 规模建一次 |

vLLM 扩缩容时会为备用 EP 组新建一个 manager。v1 的 manager 会对新组再做一次对称内存初始化，而 MORI 在已初始化时会跳过（见 9.3），所以按现状推断 v1 接不进扩缩容。v2 每实例自建窗口并能销毁，离慢路径更近。两条都是推断，没有运行。

#### MORI 要做的事

按“先易后难”排列。每一行分 MORI 库里要做的和框架里要改的。

| 目标 | MORI 库 | 框架侧 |
|---|---|---|
| vLLM 容错 | kernel 超时后置 mask（#1134，并补跨节点）；主机能读到 mask 和“这一步有新故障”的标志；清本地 buffer 的入口；按 rank 置位和清除 mask | MORI 的 manager 实现四个容错方法并打开 `support_fault_tolerance`；把 `mori` 加进容错白名单和 `all2all_timeout_seconds` 支持的后端名单 |
| vLLM 扩缩容，慢路径 | 对称内存和 EP 能销毁后按新规模重新初始化 | manager 实现真正的 `destroy()`，新建 manager 时重新初始化 |
| vLLM 扩缩容，快路径 | 9.3 的 ①② 两层：按最大规模预留、按 rank 连接和断开、kernel 按最大宽度构建 | manager 实现 `stage_ep_size`、`commit_ep_size`、`mask_remote_ranks`；把 `mori` 加进可复用 graph 的名单 |
| SGLang 故障后降级运行 | 同 vLLM 容错里的 mask 部分 | 给 `moriep` 注册故障钩子；补第二信号，可以复用 NIXL 路径的 TCP store 心跳，或接 MORI RAS |
| SGLang 接回和扩缩容 | 同 vLLM 快路径 | 搭配 Mooncake PG（依赖它的 ROCm 移植），或者改 SGLang 让弹性流程不绑定 Mooncake PG |

几点判断：

- **第一步做 vLLM 容错最划算。** 库里要的就是 #1134 已经在做的 mask，加上主机可读的故障标志（5.2(7) 已建议）；判定和决策都不用 MORI 管。
- **vLLM 的慢路径让扩缩容不必等 9.3 的 ①② 两层。** 代价是每次扩缩容都要重建对称内存、重新捕获 graph，停顿长。vLLM #54985 报告过复用 graph 前后的停顿是 40.3 秒和 1.0 秒（NVIDIA 平台，见 3.3）。
- **SGLang 的两档差距很大。** 降级运行只差一个钩子和第二信号；接回和扩缩容卡在进程组上，不是 MORI 库能单独解决的。
- **vLLM 没有第二信号。** 它信任 kernel 的超时。5.2(1) 说的“迟到的 rank 被误判”在 vLLM 上没有框架兜底，MORI 的超时取值和 RAS 的第二信号在这里更重要。

#### 没有核对的地方

- 两个框架的流程是先各做一遍检索，再抽查关键位置：vLLM 的容错白名单、三种指令、基类的钩子和默认值；SGLang 的 `moriep.py`、接回只走 Mooncake 的判断、扩容对 Mooncake PG 的断言、故障钩子只注册两个后端。没有逐行通读，也没有运行。
- vLLM 的外部编排器路径、编排器怎么汇总各 engine 的 mask，没有读代码；“由编排器汇总”是按文档和接口推断的。
- SGLang 在 EPLB 里的表决语义没有细读。SGLang 没有校验禁止“弹性后端加 `mori`”这个组合，实际跑起来会怎样没有验证。
- MORI 的 manager 在扩缩容时的行为（v1 接不进、v2 更接近）是把两边代码对起来推断的。
- “MORI 要做的事”是本文的评估，不是任何一方的既有计划；工作量没有估算。

---

## 附录 A. 范围与版本

| 项目 | 版本 | 路径 |
|---|---|---|
| NCCL（只用于第 4 节的 RAS 和 3.1 的 `ncclCommGrow`） | v2.32.7 | `/apps/qizzhang/nccl/` |
| NCCL EP | nccl-extensions main `4a78a91`（2026-12-08） | `/tmp/qizzhang_survey/nccl-extensions` |
| Mooncake | main `08c4b64`（2026-12-08） | `/tmp/qizzhang_survey/Mooncake` |
| NIXL | main `e91ddbc`（2026-12-08） | `/tmp/qizzhang_survey/nixl` |
| vLLM | main `eea6499`（2026-12-08） | `/tmp/qizzhang_survey/vllm` |
| SGLang | main `1e14b05`（2026-12-08） | `/tmp/qizzhang_survey/sglang` |
| SGLang（仅 2.4、3.4、附录 B.2 的 legacy 说明、6.1 的 #47859 状态） | main `4e7e837706`（2026-12-14） | `/apps/qizzhang/sglang` |
| vLLM、SGLang（仅 1.3 的 expert 修复） | vLLM main `a7969e7`、SGLang main `c00c79d`（2026-12-10） | 重新克隆 |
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

---

## 附录 B. 实现细节

正文里移出的逐项对照和代码位置，供复查用。

### B.1 Mooncake EP 与 NIXL EP 的 kernel（对应 2.2）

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

**各自的限制**

- Mooncake：不支持 HIP，`update_memory_buffers` 显式拒绝 `torch.version.hip`（`python/mooncake/mooncake_ep_buffer.py:265-275`）；elastic `Buffer` 只支持 CUDA 和 XPU；不支持 zero-copy combine。支持的后端是 CUDA、MUSA、MACA、Intel XPU。
- NIXL：只支持 CUDA，要求 SM90+；hidden size 是编译期固定列表；top-k 不超过 16；只有两个 buffer，最多同时持有两个 kernel 的结果；UCX 错误处理是关闭的（`ucx_error_handling_mode = "none"`，`nixl_ep.cpp:981`）。

### B.2 Mooncake 与 NIXL 的 elastic 接口（对应 3.2）

**接口对照**

| | Mooncake `Buffer`（elastic 模式） | NIXL `nixl_ep.Buffer` |
|---|---|---|
| 创建 | `Buffer.create_elastic(rank, tcp_store_group, timeout_ms=30000, metadata_timeout_ms=300000, ...)` | `Buffer(rank, tcp_store_group, timeout_ms=30_000, ...)` |
| 定容量 | `update_memory_buffers(num_ranks, num_experts_per_rank, num_rdma_bytes)` | 同名同参，只能调用一次（`nixl_ep.cpp:209-217`） |
| 连接 | `connect_ranks(remote_ranks, activate=True)` | 同 |
| 断开 | `disconnect_ranks(remote_ranks)` | 同，且隐式屏蔽该 rank（`nixl_ep.cpp:534-539`） |
| mask | `update_mask_buffer` / `query_mask_buffer` / `clean_mask_buffer` | 同 |
| 其它 | `barrier()`、`set_tcp_store_group` | `barrier()` |

Mooncake 的 EP 库另有一套旧的调用方式（legacy）。SGLang 的 Mooncake 路径两种都用：配了大于启动规模的 `--max-ep-size` 时用上面的 elastic 接口，否则用 legacy。legacy 的做法是：`Buffer(group, num_ep_buffer_bytes)` 依附于进程组，没有 connect / disconnect，每次 `dispatch` / `combine` 都传入进程组维护的 `active_ranks` 和 `timeout_us`，成员变化后调 `update_ep_member()`。它和上面的 elastic 接口是同一个库的两种用法。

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

**故障 rank 重新加入**

| | Mooncake | NIXL |
|---|---|---|
| 机制 | `mooncake-pg`：固定的 rank 槽位加 `active_ranks`，rank 0 上有协调者 | 幸存者 `disconnect_ranks([r])` 之后 `connect_ranks([r])`，新进程复用 rank 号 |
| 加入方 | `join_group`：静默，排空任务，重新发布端点，等待被激活，最长 300 秒（`mooncake-pg/src/mooncake_communicator.cpp:1721-1762`） | 新建 Buffer 后 `connect_ranks` |
| 幸存方 | `get_peer_state` 查看是否可激活；`recover_ranks` 向协调者提议激活 | `connect_ranks` 会清零该 rank 的 barrier 计数并解除屏蔽（`nixl_ep.cpp:500-501`） |
| 集合通信 | PG 的集合通信跳过非活跃 rank（`mooncake_worker_thread.cpp:606, 644`） | 没有集合通信层 |
| 状态再同步 | PG 负责 | dispatch / combine 标志不需要再同步（每次调用清理下一个 buffer） |
| 已知问题 | 协调者单点 | 测试在断开后 sleep 5 秒，以避开元数据失效和重新加入之间的竞争（`tests/elastic/elastic.py:570-572, 617`） |

### B.3 NCCL RAS 的功能（对应 4.1）

| 功能 | 版本 | 用法 | 给出什么 | 备注 |
|---|---|---|---|---|
| 状态查询 | 2.24 | `ncclras` | 作业概览，以及按 communicator 分组的状态和错误：<br>`DEAD`：进程被判死<br>`INCOMPLETE`：有 rank 没交数据<br>`MISMATCH`：各 rank 做过的集合操作次数不一致，即有 rank 落后或卡住<br>`ERROR`：有 rank 报了初始化错误或异步错误 | |
| JSON 输出 | 2.28.7 | `-f json` | 同样的数据，机器可读：每个 rank 每种操作的次数、状态、是否不响应、是否被判死 | 只是原始数据，分析留给使用方 |
| 监控模式 | 2.29 | `-m` | 保持连接，事件发生时推送一行；分 `lifecycle`（加入、离开、死亡）和 `trace`（连接、超时、重试）两组 | |
| 控制命令 | 2.31 | `CONTROL PROFILER_MASK` | 运行中对整个作业开关 profiler 事件 | 目前只有这一条，和容错无关 |
| 诊断 | — | `ncclras -D`，或启动时 `NCCL_RUN_RAS_DIAGNOSTICS=1` | 各 rank 的配置和硬件状态是否一致，共 12 项，每项报 `[OK]` 或 `[INFO]`：<br>GPU：型号、CUDA 驱动版本、NVIDIA 驱动版本、ECC 错误、Xid 事件、NVLink 状态<br>网络和主机：网卡、rank 之间的路径类型、PCI 配置、IOMMU、ATS<br>软件：NCCL 环境变量 | 不跑数据通路，查不出“配置都对但数据不通” |
| GPU 进度计数器 | 2.32.3 | `NCCL_PROGRESS_COUNTERS`，默认关 | kernel 的完成计数，主机线程每秒从 GPU 内存拷一份；GPU 挂死时主机侧还能看到停在哪 | 还没有接进状态查询和判死 |


### B.4 Mooncake PG 实现与接口细节（对应 9.2）

从 9.2 移出的实现索引和 API 补充，供复查。Mooncake 路径相对 `mooncake-pg/`，版本 `08c4b64`。

**实现分布**

| 部分 | 位置 | 职责 |
|---|---|---|
| 协调者 | `src/control_plane/coordinator.cpp` | rank 状态、链路矩阵、组成员视图；统一提交成员变更 |
| Agent | `src/control_plane/agent.cpp`、`agent_host.cpp` | 每进程一个；注册、心跳、报告链路观察、应用视图 |
| 链路管理 | `src/control_plane/link_manager.cpp` | 按全局 rank 建连、探测、重连 |
| 通信器 | `src/mooncake_communicator.cpp` | 每组一个；管理成员、操作准入及 join |
| 默认集合通信 | `src/mooncake_worker_thread.cpp` | 每设备一个共享 worker，实现九种集合通信 |
| 可选设备路径 | `src/device_comm/` | CUDA kernel 执行 AllReduce；Ring、Tree、OneShot、TwoShot，由环境变量开启 |
| 点对点 | `src/p2p_proxy.cpp` | `send` / `recv`，收方驱动的主机协议 |
| 接口 | `include/mooncake_pg.h`、`torch/src/pg_py.cpp` | C API、PyTorch 后端和 Python 绑定 |

**编号、状态与版本**

| 概念 | 含义 |
|---|---|
| 全局 / 组内 rank | 协调者的状态和链路矩阵用全局编号；成员 API 与 `failed_ranks_hint` 用组内编号 |
| 容量 / 当前规模 | 容量建组后固定，最多 64；`get_world_size()` 是最大的在岗组内 rank 加一，不一定等于参与者数量，后者要数 `active_ranks` |
| 进程状态 | `Offline`：无可用会话；`Synced`：已注册但未进入健康集合；`Healthy`：在健康集合中 |
| 组成员状态 | `Inactive` → `AwaitingActivation` → `Active`；停用后回到 `Inactive`。Healthy 不等于已经加入某个组 |
| 本地模式 | 扩展建组后 `Isolated`（只有自己）；join 时 `Quiescing`（停止接收新操作）；激活后 `Normal` |
| 三个 epoch | 组视图 epoch 标识成员版本；rank epoch 区分同 rank 号的不同进程，丢弃旧进程证据；端点 epoch 区分同进程重新发布的端点 |
| 协调者地址 | global rank 0 创建，写入 Store 的 `coordinator_addr`；状态仅在内存，Agent 没有切换协调者的机制 |

**故障流程的细节**

Agent 保存每个 peer 最新的链路观察及 rank epoch，有变化时上报快照，之后每秒随心跳重发直到确认。worker 在操作结束时报告尝试过的 peer 的成功或失败；PG 不直接消费 EP kernel 的 mask。

链路从通变不通时开启固定的汇总窗口，默认 30 秒，窗口内新证据不会延长它。只有变通的变化且没有窗口时可立即处理。心跳 30 秒未到，或视图下发 20 秒未确认，会置 Offline，不走汇总窗口。

协调者全局计算健康集合（`coordinator.cpp:1115-1192`）：先从当前 Healthy 且本地数据面就绪的 rank 中，反复移除互通邻居最少的成员，并列时移除编号大的；孤立的单成员集合会清空；再按编号尝试补入本地就绪、能与集合全部成员互通的非 Offline rank。只有一条链路失败时，规则可能摘除两端中编号较大的那个，不能据此认定它是物理故障源。自动摘除只作用于已 Ready 且开启 `auto_deactivate` 的组。

Agent 按 epoch 应用视图，通信器维护主机侧成员数组及调用方提供的镜像张量。SGLang `4e7e837706` 的 PG 镜像分配在 `python/sglang/srt/distributed/parallel_state.py:459-472`，EP 使用的张量另在 `elastic_ep/elastic_ep.py:266-283` 分配，经 `layers/moe/token_dispatcher/mooncake.py:444-447` 传入；不能把二者视为同一份自动同步的 mask。

| 操作 | 缺席 rank 的影响 |
|---|---|
| `all_reduce` | 只归约参与者，不为缺失贡献做缩放或补偿 |
| `all_gather` / `all_to_all` / `gather` / `scatter` | 缺席位置不写，可能是未初始化或旧数据（代码推断） |
| `broadcast` | 未见根 rank 必须在岗的检查（代码推断） |
| `send` / `recv` | 不按 `active_ranks` 跳过目标，靠失败或超时返回 |
| 本地 rank 已停用 | 集合操作在发起时被拒绝 |

默认模式的 worker 在失败后调用 `sync_after_failure`（`mooncake_worker_thread.cpp:819-827`）。同步失败的检查使用 `PG_ASSERT`，可能在 `NDEBUG` 构建中被移除（代码推断）。成员视图更新不修复操作结果；调用方仍需处理缺失数据。

**加入和停用的细节**

`join_group` 先切换为 Quiescing，分别排空点对点和集合任务（各 5 秒预算）；原进程原地重新加入时重新发布端点，再声明准备好，最多等 300 秒被激活（`mooncake_communicator.cpp:1721-1762`）。失败不回滚本地模式。全新进程用相同 rank 号重新注册，不需要额外容量，但旧进程仍 Healthy 时注册会被拒绝。

激活要求变更后的参与者 Healthy、两两互通并已发布端点。条件未满足时，提议可在队首等待至多 20 秒，期间同组后续请求也被阻塞。激活已经完成时重复调用可返回 Applied。接纳提交后，未确认视图的 rank 会被丢掉而非回滚。子组需要分别操作，各进程创建子组的顺序应一致。

**三种故障处理模式**

![Mooncake PG 的三种故障处理模式与调用方责任](ep_pg_modes.svg)

两个开关分别控制“是否自动摘除”和“失败操作是否等待同步”，默认都开。SGLang 使用张量形式的 `MooncakeBackendOptions`，这种构造方式不暴露这两个开关，走默认模式。

**API 和配置补充**（`torch/src/pg_py.cpp:259-400`）

| 接口 / 配置 | 语义 |
|---|---|
| `MooncakeBackendOptions(...)` | 可传镜像张量，附带 `is_extension`、`max_group_size`；也可传容量并设置两个故障处理开关。张量构造未暴露这些开关，使用默认值 |
| `auto_deactivate_on_failure` / `auto_sync_on_failure` | 默认开 / 开；开 / 关为延后同步；关 / 关由调用方决定摘除；关 / 开不合法。自动摘除策略由创建组的 rank 定下 |
| `get_num_synced_ranks(pg)` | 本地缓存中可激活的槽位数；名字中的 synced 不等于进程的 Synced 状态 |
| `get_current_epoch(pg)` | 本地最后应用的组视图 epoch |
| `activate_ranks` / `recover_ranks` / `deactivate_ranks` 返回值 | `Rejected`、`Applied` 或 `AppliedWithDroppedRanks`，附 `new_epoch`、`dropped_ranks`、拒绝原因 |
| `get_local_success(work)` / `get_failed_ranks_hint(work)` | 本次操作的本地证据；hint 全零时 local_success 为真，失败不会仅靠 `Work.wait()` 返回体现 |
| `sync_after_failure(pg)` | 上报证据、等待当前汇总窗口、应用返回视图；状态为 `Reconciled` / `NoPending` / `Rejected`，仍需检查结果 |
| `set_collective_timeout_us(us)` | 默认 10 秒，控制集合通信的探活触发阈值；Alive 后继续等待并可再次探活。旧 worker 路径直接比较耗时与阈值，0 不是禁用超时 |
| `set_p2p_timeout_us(us)` | 点对点超时，默认 10 秒 |
| `set_fault_reconciliation_window_us(us)` | 汇总窗口，默认 30 秒；注释要求大于集合超时但代码不检查，实际裁决窗口由协调者进程的设置控制 |
| `set_transfer_engine` / `set_host_ip` / `set_device_filter` | 初始化前设置传输引擎、主机地址、网卡过滤；SGLang 使用第一个 |
| `extend_group_size_to(...)` | 已废弃的空函数，仅打印警告 |

集合超时的依据是 `mooncake_communicator.cpp:394-398` 与 `mooncake_worker_thread.cpp:663-709`；后者在探活后重置计时器，并没有只探一次或 0 表示无限等待的分支。

**验证边界**

以上来自静态代码与测试阅读，没有编译或运行。新设备集合通信路径默认关闭，其与点对点路径的部分行号未逐项抽查；RPC 连接断开后底层是否自动重连未读。建组期不自动摘除未就绪成员，可能等待到 300 秒期限。CI 只覆盖 CPU + TCP，故障注入主要是非 0 号进程退出和单链路传输失败；协调者故障、多 rank 故障、网络分区、加入中失败、GPU 卡住、延后同步模式及多节点未覆盖。
