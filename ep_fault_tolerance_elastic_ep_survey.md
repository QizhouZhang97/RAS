# EP 通信库的 Fault Tolerance、Elastic EP、RAS 调研

日期：2026-12-08（2026-12-16 修订）

**一段话版本**：一个 rank 退出，可能让其它 rank 一直等。EP kernel 可以在等待超时后用本地 mask 跳过对端，但超时只能说明“我没等到”，不能说明“它死了”，也不能补齐结果。要恢复服务，框架还得确定参与者、保证其余通信能完成、恢复 expert 并处理受影响的请求。计划扩缩容可以预留槽位再改 mask，也可以预建新组后切换。RAS 提供观测和诊断证据；是否摘除、如何恢复要另有机制。

**怎么读**：正文是第 1 至 5 节。第 1 节讲背景、概念和结论；第 2、3、4 节分别讲 Fault Tolerance、Elastic EP、RAS，每节先是一张总览图，再讲各通信库，最后说明留给调用方的部分，其中 2.4 和 3.4 以 SGLang 为例概述框架做什么；第 5 节是对 MORI 的建议。第 6 节起是参考材料：社区动态、未验证事项、版本，以及从正文移出的实现细节（附录 B）。第 9 节记录分享之后提出的问题和分析。

---

## 目录

- [1. 背景、概念和结论](#1-背景概念和结论)
  - [1.1 背景：要解决什么问题](#11-背景要解决什么问题)
  - [1.2 三个主题的定义](#12-三个主题的定义)
  - [1.3 核心机制：mask](#13-核心机制mask)
  - [1.4 各库的分层](#14-各库的分层)
  - [1.5 哪些场景需要 Mooncake PG](#15-哪些场景需要-mooncake-pg)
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

如果没有超时或隔离机制，一个 rank 挂掉或卡住，就可能让其余 rank 的 kernel 一直等下去。由此引出三个问题，对应本文的三个主题：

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
| 第二信号 | kernel 超时之外，用来复核对端状态的独立证据，例如带外心跳；也可能受网络分区或调度停顿影响 |

### 1.2 三个主题的定义

RAS 是 Reliability, Availability, Serviceability 的缩写。广义的 RAS 包含容错；本文沿用 NCCL 的用法，只指其中“观测、诊断、上报”的部分，改变系统行为的部分归到 Fault Tolerance 和 Elastic EP。

| | 回答的问题 | 触发方式 | 是否改变系统行为 |
|---|---|---|---|
| **Fault Tolerance** | 一个 rank 意外挂了或卡住，其余 rank 怎么不被拖死，这一步怎么处理 | 意外，被动 | 是：退出等待、隔离故障 rank、让上层重做 |
| **Elastic EP** | EP 组的成员怎么在运行时增减 | 计划内，主动 | 是：改成员集合、改 expert 布局 |
| **RAS** | 现在哪里不健康，根因是什么（目标；现有实现大多只做到“谁不见了”，见第 4 节） | 持续 | 否：只观测、诊断、上报 |

### 1.3 核心机制：mask

在不重建 EP 数据面的方案中，故障屏蔽和计划扩缩容可以共用 mask。

![同一个 mask 的两种用法](ep_mask_concept.svg)

mask 是通信库里的一个数组，每个 rank 一位。被屏蔽的 rank，kernel 不向它发 token，也不等它回数据。kernel 超时后自己屏蔽是 Fault Tolerance（图左），框架按计划改是 Elastic EP（图右）。

```
rank:   0  1  2  3
mask:   0  0  0  1      rank 3 被屏蔽，发给它的 token 被丢掉
```

三点要记住：

- **mask 是各 rank 本地的**，不会自动同步。让所有 rank 一致是框架的事。
- **屏蔽后结果不完整**，通信库不报错，调用方要自己查 mask。
- **注意取值方向**。NIXL 和 Mooncake elastic 的 `query_mask_buffer` 返回 1 表示屏蔽；Mooncake 内部及 SGLang 的 `active_ranks`、NCCL EP 的活跃位则是 1 表示活跃。示意图统一用 1 表示屏蔽，代码和接口说明保留实际语义。

**屏蔽之后：丢掉的 expert 怎么补回来**

一个 rank 被屏蔽后，它持有的 expert 不能再参与计算。若某个逻辑 expert 已没有可用副本，框架要在幸存 rank 上腾出冗余槽位、补载权重并更新路由。下图以从磁盘重载为例。

![丢失的 expert 怎么补回来](ep_expert_recover.svg)

| | vLLM | SGLang |
|---|---|---|
| 权重从哪来 | FT `scale_down` 有重分配时，从磁盘整层重载受影响的 MoE 层 | 优先在存活 rank 间传输；缺的从备份服务或磁盘补载 |
| 冗余不够时 | 重分配报错 | 不能保证覆盖全部 expert；计划缩容有显式容量检查 |
| 代码 | `vllm/v1/worker/sentinel/eplb_redistribute.py:46-262` | `eplb/eplb_algorithms/elasticity_aware.py:35-88`，`eplb/eplb_manager.py:485-519` |

三点要注意：

- **通信库不用改。** 框架在调用 dispatch 之前就把 expert 编号换成了槽位号，槽位号在每个 rank 上始终是连续的一段。所以通信库按“槽位号 ÷ 每 rank 槽位数”算目标 rank 的做法不受影响，只要每 rank 槽位数按含冗余的数配置。
- **vLLM 默认只补到可整除**，冗余可能是 0（`vllm/config/parallel.py:193-199`）。FT `scale_down` 要额外确保剩余槽位放得下所有逻辑 expert。
- **补载权重需要时间**。5.2(4) 和 5.4(5) 的故障检测阈值不包含这段时间。

### 1.4 各库的分层

![各库的分层](ep_layers.svg)

竖着看一列，就是一家库有哪几层：

| 层 | 管什么 | 和哪个主题有关 |
|---|---|---|
| 成员管理层 | 谁在组里，确认谁死了，让幸存者一致 | Fault Tolerance、Elastic EP |
| EP 数据面 | dispatch / combine 的 kernel，超时，mask，连接和断开 peer | Fault Tolerance、Elastic EP |
| 带外观测 | 心跳、进度计数；不在数据通路上，只读不改 | RAS，判定结果可以给 Fault Tolerance 当第二信号 |

三个主题不是三层：Fault Tolerance 和 Elastic EP 都涉及成员管理和数据面，但未必走同一条路径；RAS 是旁路的一层。

各家的差别：Mooncake 三层都有，成员管理和存活探测都在它的进程组层（PG）里；NIXL 只有数据面，其余留给调用方。图里 NCCL 一列，成员管理和数据面指 NCCL EP，带外观测指 NCCL 本体的 RAS。

### 1.5 哪些场景需要 Mooncake PG

EP 库只管 dispatch / combine。框架还会通过进程组汇总负载、传 expert 权重等。一个进程退出后，光让 EP 库跳过它还不够：框架要让其它通信也能跳过它，或者重建相关组、改用其它通信方式。

PyTorch 默认的进程组（NCCL 后端）成员在创建时就固定了，做不到这一点。`mooncake-pg` 是另一个 `torch.distributed` 后端，定位相当于“会处理成员变化的 NCCL”。它不是 EP 库，EP 库是 `mooncake-ep`。

| 需要的能力 | 用在哪 | 默认进程组（NCCL 后端） | Mooncake PG |
|---|---|---|---|
| 一个 rank 死了，其余的继续做集合通信 | Fault Tolerance | 不行。集合通信要等所有 rank | 可以。集合通信跳过不在岗的 rank |
| 裁决 PG 成员，并让幸存者一致 | Fault Tolerance | 没有 | 协调者根据心跳和链路证据统一摘除，不直接处理 EP mask |
| 故障 rank 重启后回到原位 | Fault Tolerance | 不行。只能全部重建 | 可以。位置保留，新进程 `join_group`，现有成员 `recover_ranks` |
| 运行时加入新 rank | Elastic EP | 不行。rank 数在创建时固定，`ncclCommGrow` 要重建全部连接（见 3.1） | 可以。建组时按最大规模预留位置 |
| 计划内离开 | Elastic EP | 不行 | 可以。`deactivate_ranks` 主动宣告 |
| 查询成员状态 | 两者 | 没有 | `get_active_ranks`、`get_peer_state` |

Mooncake PG 的做法：

- **固定座位，占座可变**：建组时按 `max_group_size` 定容量（上限 64），谁在参与由 `active_ranks` 记录。rank 离开后槽位留空，其他 rank 不重新编号，之后可以再坐回来。
- **一个协调者**：固定在 global rank 0，没有高可用。只有它能改成员，变更以带 epoch 的视图下发给所有 rank。
- **每个进程一个 Agent**：每 1 秒向协调者发心跳；本地看到的链路成败有变化时上报。
- **故障判定**：集合通信等某个 peer 超过 10 秒后先探活，确认不在了才记为失败并上报。协调者等 30 秒收齐各方报告，算出两两连通的健康集合，再统一摘除不在集合里的成员。心跳 30 秒没到的 rank 不等这个窗口，直接摘除。裁决步骤见 4.2，整体流程和 API 见 9.2。

**框架的选择不同。** vLLM 的计划扩缩容用备用组切换，故障恢复另建相关 CPU 组，不依赖 Mooncake PG。下表专指 SGLang，详见 [9.4](#94-sglang-和-vllm-在框架侧怎么实现容错和扩缩容mori-接进去要提供什么)。

| 想做的事 | 默认进程组 | Mooncake PG |
|---|---|---|
| 进程退出后重排 expert，继续服务 | 不能仅凭 mask 保证。EPLB 仍在 WORLD 上做 `all_reduce` | 可跳过已摘除的成员；还需 EPLB、足够的槽位和一致的 EP 布局 |
| 故障 rank 原位接回 | 没有这条接回路径 | 仅限未提交过扩缩容且数据面支持恢复的组合 |
| 计划扩容、缩容 | 当前实现不支持 | 扩容可配 NIXL 或 Mooncake elastic；缩容仅限符合条件的 NIXL |

三点补充：

- **进程组和 EP 库可以分开搭配。** 例如 `--elastic-ep-backend mooncake --moe-a2a-backend nixl` 用 Mooncake PG 管成员、NIXL EP 做数据面。`--elastic-ep-backend nixl` 则保留平台默认 PG，并不创建一个 NIXL 进程组（`distributed/bootstrap.py:252-256`）。
- **代价是单点。** 协调者固定在 rank 0，它所在的进程出问题时没有接替者，不能保证继续服务。
- **目前只有它接进了框架。** NCCL 一侧对应的 `nccl_ft` 还没合入（见 6.4）；Mooncake PG 只能在 CUDA、MUSA、MACA 上构建，ROCm 上只有原型（见 6.2 的 #5202）。

### 1.6 结论

按主题和库列出三方的分工：kernel 是 GPU 上的 dispatch / combine，host 是库在主机侧的部分，框架是调用库的 vLLM / SGLang。Fault Tolerance 和 Elastic EP 只比三家 EP 库；RAS 多列一行 NCCL 本体作参照。

| 主题 | 库 | kernel 做什么 | host 做什么 | 框架需要做什么 |
|---|---|---|---|---|
| **Fault Tolerance** | NCCL EP | 等对端超时（默认约 100 秒）后屏蔽它并跳过，置一个主机可读的错误标志 | 提供查询、修改、清除 mask 的接口；不判存活，不做一致 | 轮询错误标志；确认故障；让幸存者一致；重排 expert；重做这一步 |
| | Mooncake | 接收侧超时（elastic 默认 30 秒）后写本地 mask，照常返回，之后跳过 | PG 独立探活、裁决 PG 成员 | 衔接 EP mask 和 PG 视图，恢复 expert，重算或中止 |
| | NIXL EP | 同 Mooncake；发送侧没有超时 | 提供 mask 查询和修改等接口，不裁决成员 | 复核故障、协调幸存者、处理残留，恢复 expert，重算或中止 |
| **Elastic EP** | NCCL EP | 跳过被屏蔽的 rank | 能屏蔽和恢复已有的 rank；加入新 rank 要新建 communicator 和 EP group | 决定扩缩；加入新 rank 时负责重建 |
| | Mooncake | 可按容量宽度运行，跳过被屏蔽的槽位，成员变化不重编译 | 按最大规模预留；连接、断开、改 mask；PG 管谁在组里 | 协调连接、激活和 expert 布局的切换，避免新旧布局交错 |
| | NIXL EP | 同 Mooncake | 按最大规模预留；连接、断开、改 mask；没有进程组层 | 同 Mooncake，另外要自己管谁在组里，或搭配 Mooncake PG |
| **RAS** | NCCL 本体（参照） | 可选：写进度计数器（默认关） | 带外心跳，60 秒判死，只上报给 `ncclras` 客户端，不触发恢复 | 拿不到判定结果，除非自己去连 RAS 的端口 |
| | NCCL EP | 无 | 库内没有 | 自己做存活探测 |
| | Mooncake | 无 | PG：每秒心跳，30 秒判离线，可直接摘除成员 | 区分 PG 和 EP 的状态；协调者固定在 rank 0，是单点 |
| | NIXL EP | 只累计等待时间，超时时打印 | 无 | 自己补带外心跳 |

表里有两点要补充：

- **mask 是单边判定**。三家 EP 库的 kernel 超时都只说明“我没等到”。Mooncake PG 的探活针对自己的通信，不能当作已经对 EP 标记做过复核。
- **NCCL EP 的几行来自头文件和文档**，kernel 没读，见第 7 节。

---

## 2. Fault Tolerance

### 2.0 总览：框架和 EP 通信库怎么配合

![EP 通信的 Fault Tolerance 流程](ep_ft_flow.svg)

以 rank 3 挂掉为例。图上方是处理这类故障需要考虑的 ①–⑧，不是两个框架都已实现的固定时序。中间比较通信库，最下面比较框架，详见 2.4 和 9.4。

- **通信库（①–③）**：kernel 等对端数据时带超时；超时后把本地 `mask[3]` 置 1；这次调用照常返回，之后跳过 rank 3。mask 只在本 rank，不会通知别的 rank。返回的结果是幸存 expert 的加权和，没有错误码。
- **框架和编排器（④–⑧）**：检测异常，复核可疑 peer，协调幸存名单；按库的契约处理残留，必要时重排 expert，再决定重算或中止请求。
- **⑤ 不能省**：kernel 超时只说明“我没等到”，不说明“它死了”。只是卡了几秒的 rank 醒来后会继续跑，而别的 rank 已经不认它的数据，两边都会算错。
- **⑧ 不能省**：③ 返回的结果可能不完整，不能当成正常输出交付。重新计算和中止请求都是处理方式。

下表是图中“通信库的对比”的文字版，按环节列出各家在通信库这一侧的做法：

| 环节 | NCCL EP（LL 模式） | Mooncake EP | NIXL EP |
|---|---|---|---|
| 让 kernel 不无限等 | kernel 超时，默认约 100 秒 | kernel 接收侧超时 | kernel 接收侧超时 |
| 把故障告知上层 | 轮询 `ncclEpGetAsyncError`，再用 `ncclEpMaskQuery` 查是谁 | 读 `active_ranks` / mask | 轮询 `query_mask_buffer` |
| 复核故障 | 无（各 rank 自判） | EP 自身没有；PG 独立探活 | 无（各 rank 自判） |
| 幸存者一致 | 调用方 | PG 协调者统一组视图；EP mask 仍由调用方衔接 | 调用方 |
| 这一步怎么办 | 跳过被屏蔽的 rank，结果不完整 | 静默丢 token | 静默丢 token |

下图并列的是三种不同范围的判断：Mooncake PG 裁决自己的成员；SGLang 在 NIXL 路径上用 TCPStore 心跳过滤 EP 标记；vLLM 在引擎内汇总可用的 worker mask 作为诊断信息，由外部编排器决定是否移除 DP rank。

![谁复核故障、谁决定摘除](ep_ft_judge.svg)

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
- **超时是运行时参数**，不编进 kernel。NIXL 和 Mooncake elastic 默认 30 秒；Mooncake legacy 由调用方逐次传入。
- **超时之后**：把对端写进本地 mask，照常返回，不 trap。之后对这个 rank 不发、不等，归约时跳过它的 top-k 项。
- **调用方拿到什么**：只含幸存 expert 的加权和，不重新归一化，不是 NaN，没有错误码。两边的测试都按这个预期断言。

逐项对照和代码位置见附录 B.1。

**kernel 之外：这是两者的主要差别**

| | Mooncake | NIXL |
|---|---|---|
| EP 库自己是否协调各 rank 的 mask | 否。文档：“Integrations should propagate health updates”（`mooncake-ep.md:283-286`） | 否。主机侧的活跃状态和设备 mask 可以不一致（`nixl_ep.hpp:115-117`） |
| 是否有配套的成员管理层 | 有，`mooncake-pg` | 无 |
| 误判防护 | PG：集合通信超时（默认 10 秒）后先 `probePeerAliveByID`，不是 Alive 才 `markFailed`（`mooncake-pg/src/mooncake_worker_thread.cpp:659-669`） | 库内没有，kernel 超时就置 mask；要不要据此剔除由调用方决定 |
| 谁改成员 | 协调者裁决 PG 成员，Agent 和通信器更新 PG 的 `active_ranks` 及其镜像；SGLang 另有 EP 活跃张量（见 9.2） | 调用方 |
| 故障注入测试 | 有：rank 在 dispatch 前或 dispatch 与 combine 之间退出（`test_ep_grid.py:130-167, 352-392`）；PG 有 LD_PRELOAD 链路故障注入 | 有：rank 在 dispatch 中自杀，幸存者核对 mask 后断开（`tests/elastic/elastic.py:205-212, 592-617`），在 CI 中运行 |

Mooncake PG 的协调者不是高可用的，固定在 rank 0（`docs/source/design/mooncake-backend-pg.md:218`）。

### 2.3 留给调用方的部分

三个库的 EP kernel 都不会为缺失的 expert 补算结果。以下是调用方的检查清单；即使配了 Mooncake PG，也要单独看 EP mask 如何和 PG 成员视图衔接。

| 调用方要做的事 | 原因 |
|---|---|
| 每步之后查 mask | 库不返回错误码，不查就不知道这一步的结果不完整 |
| 用第二信号确认对端真的死了 | mask 是单边判定。停顿的两侧会互相标记对方，只凭 mask 剔除会把一组 rank 拆成两半 |
| 让所有幸存者的 mask 一致 | mask 不传播，各 rank 看到的可能不同 |
| 隔离或清理残留 | vLLM 的 NIXL 重试显式清 RDMA buffer；持续屏蔽来源时，Mooncake legacy 可依赖来源隔离和信号轮换，见 9.1 |
| 建连和预热期间不判故障 | 各 rank 启动不齐会触发超时；NIXL 在建连期间置的标记是锁存的，成员变化后要先清一次再读 |
| 处理不完整的结果 | 继续服务可能需要重排 expert；受影响的请求需要中止或重算。重排的做法见 1.3 末尾 |

第二信号这一项有个容易忽略的地方：Mooncake 的探活和协调者在 `mooncake-pg` 里，不在 `mooncake-ep` 里。调用方如果只用 `mooncake-ep` 的 elastic 模式而不用它的进程组，拿到的保护和 NIXL 一样，只有 kernel 超时。

上表各项是从 vLLM 和 SGLang 接入 Mooncake EP 和 NIXL EP 的代码里归纳的（`vllm/distributed/device_communicators/base_device_communicator.py:111-141`，`sglang/srt/layers/moe/token_dispatcher/nixl.py:103-198`）。框架自己的恢复流程不逐行展开，2.4 给一个概述。

### 2.4 框架在故障之后做什么：以 SGLang 为例

以下是 SGLang 在未进行扩缩容、启用 EPLB 时的处理路径。要区分 EP 库屏蔽 peer、框架改变活跃名单、PG 改变组成员这三件事。

| 阶段 | 框架做什么 | 谁触发 |
|---|---|---|
| 发现 | forward 收尾比较框架 `active_ranks` 和上次快照。NIXL 还要限频轮询、检查心跳和标记数量 | 框架 |
| 重排 | 活跃名单变化且本 rank 仍在岗时触发 EPLB，必要时补载权重，再执行一次当前 forward | 幸存 rank |
| 等待 | 具备接回条件时，检查 PG 是否已看到失活槽位对应的进程 | 框架随推理推进 |
| 接回 | 向 WORLD 及相关子组提议激活，更新 mask、刷新 legacy 连接并同步位置表 | 外部重启进程，框架执行接回 |

几点说明：

- **发现有延迟。** NIXL 的设备 mask 和框架活跃位可能暂时不同。Mooncake EP 的标记可直接触发框架重排，没看到 PG 先复核该标记的步骤。
- **重排有前提。** 除了冗余槽位，WORLD 上的负载汇总和存活 peer 之间的权重传输也要能完成。TCPStore 心跳不能保证固定进程组丢失进程后仍能重排。
- **接回有限制。** 新进程用 `--elastic-ep-join-mode recover` 启动。普通故障接回要求 Mooncake PG、未提交过扩缩容且数据面支持恢复，不等同于让计划退役的尾部槽位重新加入。详见 9.4。

---

## 3. Elastic EP

### 3.0 总览：运行时怎么加入一个 rank

![Elastic EP 流程](ep_elastic_flow.svg)

**谁发起扩容。** 两个框架都有 `POST /scale_elastic_ep`，由运维或外部系统指定目标规模。vLLM 传 `new_data_parallel_size`，SGLang 传 `new_ep_size`，两者单位不同。

| | 谁调接口 | 谁拉起新 rank 的进程 | 状态 |
|---|---|---|---|
| vLLM，Ray 路径 | 运维或脚本（示例 `examples/ray_serving/elastic_ep/scale.py`） | vLLM 自己，经 Ray 创建 placement group 和 actor（`vllm/v1/engine/utils.py:962`） | 已合入，要求 `--data-parallel-backend ray` |
| vLLM，外部路径 | 外部编排器，对每个旧 rank 调接口 | 外部编排器 | RFC [#42515](https://github.com/vllm-project/vllm/issues/42515)，代码里已有 `external_elastic_ep.py`；RFC 没有点名具体的编排器 |
| SGLang | 运维或外部编排器 | 外部拉起，新 rank 启动后自己加入 | 扩容已合入；由 Kubernetes 编排的方案是 Dynamo 在设计（RFC [#35376](https://github.com/sgl-project/sglang/issues/35376)，Dynamo DEP #13121），未合入 |

图的上半部分以 vLLM 复用 NIXL EP / Mooncake EP 数据面为例：旧 rank 先连新 peer，提交时再激活。SGLang 按需建连，顺序见 3.4。NCCL EP 加入新 rank 要新建 communicator 和 EP group，见 3.1。下图比较的是 **EP 数据面**；框架能否换进程组是另一个问题。

![成员变化的两种模型](ep_elastic_models.svg)

成员变化有三种：缩容、扩容、故障 rank 重新加入。下表是第一张图中“通信库的对比”的文字版：

| | 缩容 | 扩容 | 故障 rank 重新加入 | 是否重建数据面 |
|---|---|---|---|---|
| NCCL EP | `ncclEpMaskUpdate` 屏蔽，连接不释放 | 没有，要 `ncclCommGrow` 加新建 EP group | 原进程：`ncclEpMaskClean`；换了进程：走 grow | 屏蔽和恢复不重建；加入新 rank 要重建 |
| Mooncake | `disconnect_ranks`；PG `deactivate_ranks` | `connect_ranks`；PG `join_group` + `recover_ranks` | PG 可原位接回，框架还需处理 EP 连接和 mask | 可保留 buffer；legacy 接回会刷新连接 |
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

两者的 elastic 接口大体相似，但不完全兼容。例如 Mooncake 对 `round_scale` 和 NIXL LogFMT combine 格式显式报错（`python/mooncake/mooncake_ep_buffer.py:960, 1266`）。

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
status = torch.zeros(8, dtype=torch.int32, device=x.device)
buf.query_mask_buffer(status)                       # 1 表示屏蔽，0 表示参与
buf.clean_mask_buffer()                             # 复位：已连接的解除屏蔽，未连接的屏蔽
```

**第二层：进程组。** 只有 Mooncake 有，都是 `mooncake.pg` 模块里的函数，第一个参数是进程组后端（`mooncake-pg/torch/src/pg_py.cpp:307-315`）：

```python
from mooncake.pg import (get_active_ranks, get_peer_state,
                         join_group, recover_ranks, activate_ranks, deactivate_ranks)

get_active_ranks(pg)            # 当前成员张量
join_group(pg)                  # 加入方：声明就绪，等待被激活
get_peer_state(pg, [4])         # 现有成员：查询本地缓存，达到可激活状态后再提议
resp = recover_ranks(pg, [4])   # 现有成员：提议激活（同 activate_ranks），检查 status 和 dropped_ranks
resp = deactivate_ranks(pg, [4])  # 计划内离开：提议停用，同样要检查返回值
```

两层怎么配合：进程组决定“rank 4 现在算不算成员”，调用方据此去调 EP 库的 `connect_ranks` / `update_mask_buffer`。只用第一层也可以，这时成员由调用方自己管。

接口逐项对照、Mooncake 的 legacy 调用方式、两个库的内部做法、故障 rank 重新加入的对比，见附录 B.2。

**CUDA graph 能否保留**

成员变化后，旧 graph 不能复用时可以重新捕获，或退回 eager 执行。[SGLang 扩容博客](https://www.lmsys.org/blog/2026-10-21-elastic-ep-scaling-nixl)给出的对比是：扩容后 eager 约 370 tok/s，用 graph 约 1200 tok/s，差 3 倍多。

要想不重新捕获 graph，kernel 引用的地址和形状必须保持有效。vLLM 对 `nixl_ep` 和 `mooncake_ep` 复用原有 worker 的 kernel；SGLang 只允许 NIXL 在缩容时选择保留 decode graph，扩容仍重捕获（`arg_groups/fields/exec_.py:1168-1174`）。

- NIXL：kernel 是预编译的，成员变化不重编译。与成员相关的输入都在固定的设备指针后面（mask、内存视图表、按最大容量的布局）。dispatch 的宽度可以取当前活跃上界到容量之间的任意值，通过 `num_experts` 参数给定（`nixl_ep.cpp:236-256`）。
- Mooncake：elastic 模式同样有 `num_experts` 选择每次调用的 rank 上界（`mooncake_ep_buffer.cpp:746-755`）。

**一句话的差别**：两者的 EP 数据面接口相似。Mooncake 另有可选的进程组层；NIXL EP 把成员协调留给调用方。SGLang 运行时扩容要求 Mooncake PG，数据面可以选 NIXL EP 或 Mooncake EP。

### 3.3 留给调用方的部分

Mooncake 和 NIXL 提供的是预留、连接、断开、改 mask 这几个动作。下面这些事由调用方负责：

- **什么时候扩缩、扩缩谁**：库没有策略，由框架或更外层的编排器决定。
- **提交点的一致**：不能让不同 rank 用不同的连接和布局执行同一轮 forward。可以预连接、提交时解除屏蔽，也可以在切换宽度后、首次使用前完成建连。Mooncake 还要求调用方把 connect / disconnect 串行化。
- **expert 布局**：成员变化后 expert 怎么重新分布，库不介入，靠框架的 EPLB。
- **新 rank 的预热**：新 rank 可以先把所有远端 rank 屏蔽，自己单独跑一次 forward 来捕获 CUDA graph，再加入。
- **故障 rank 重新加入**：NIXL 提供断开、重连；Mooncake PG 可以接回组成员。两者都需要框架安排 EP 数据面的恢复，不能用 PG 激活代替。

这套做法的代价和限制：

- **预留占显存**：上限定得越高，现有 GPU 上预留的通信 buffer 越多，留给 KV cache 的显存越少。
- **按最大容量跑可能变慢**：vLLM [#54985](https://github.com/vllm-project/vllm/pull/54985) 报告，复用 CUDA graph 后 24 张 GB200 上的扩容停顿从 40.3 秒降到 1.0 秒，但 dispatch buffer 按最大容量分配，某些 expert 实现的 decode 吞吐下降 13–77%（PR 作者自报，未复现）。
- **惰性建连的成本**：SGLang 在后续取 buffer 时才连接新 peer。首次变宽的 dispatch 会多慢，取决于重捕获等步骤是否已触发建连，未实测。
- **不能回滚**：SGLang 的实现里，新 rank 进入进程组之后不支持自动回滚，收尾阶段失败可能要整体重启。

### 3.4 框架在扩缩容时做什么：以 SGLang 为例

和 2.4 对应，这一小节说明 SGLang 把 3.3 的事项串成了什么流程。只说做了什么，不展开代码。

**扩容：追加新 rank**

| 阶段 | 框架做什么 | 谁触发 |
|---|---|---|
| 预留 | 启动时按最大规模分配 EP buffer 和 mask，只连接当前已有的 rank | 启动参数 |
| 收到请求 | 记下目标规模，照常服务 | 外部调 `POST /scale_elastic_ep` |
| 等新 rank | 新 rank 启动后登记自己并申请加入进程组。现有 rank 表决“是否都看到了登记”，全票才继续，超时则判失败 | 外部启动新进程 |
| 接纳 | 现有成员向 Mooncake PG 提议把新 rank 加入 WORLD，更新框架活跃位 | forward 收尾 |
| 收尾 | 扩展位置表，优先经 TCPStore 分发；通知 dispatcher 新宽度，按需重捕获 graph，提交新规模，过 Store barrier 并检查 PG 视图 | 框架同步执行 |
| 建连 | `on_scale()` 只记录目标，后续取 buffer 时才连接新 rank，可能在重捕获期间就发生 | 按需 |

**缩容：退役尾部 rank**

1. 调度器逐轮推进状态机。离开方先排空请求，幸存者此时仍能服务。全员通过 `mlp_sync` 确认准备就绪后停止发批。
2. 经过 NIXL 退役 barrier 和设备同步，幸存者断开退役 peer，各方更新活跃位。离开方向相关 PG 调 `deactivate_ranks`，清理后退出或停驻等待外部终止。
3. 幸存者等 PG 确认离开，各自按相同规则修复位置表、补载缺失权重、调整 DP 宽度并提交。就绪同步后可选做 EPLB 重排。

几点说明：

- **框架不决定何时扩缩，也不拉进程。** 和容错一样，进程由运维或编排器启动，见 3.0。
- **能继续接收请求不等于没有停顿。** 扩容收尾要同步等待，缩容的 `retiring` / `reconfiguring` 阶段显式阻止发批。扩容测试比较特定配置下的 token 和 logprob，也允许等待加入方时请求超时。
- **退役后重新启用和故障接回是两件事。** 前者由计划扩容请求驱动，后者不能靠 resize 绕过。两者涉及的进程组不同（见 9.4）。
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
| Fault Tolerance | 加世代号；评估能否减少对全员 `recover()` 的依赖 | 5.2(2)(3) |
| Fault Tolerance | 超时和静默期成体系，启动和预热期不判故障 | 5.2(4) |
| Fault Tolerance | 补跨节点路径 | 5.2(5) |
| Fault Tolerance | 先验证 vLLM 固定规模的恢复契约、故障复核和静默条件 | 5.2(6) |
| Fault Tolerance | 设备端识别新故障；主机错误标志是可选优化 | 5.2(7) |
| Fault Tolerance | 幸存者一致不在库里做，但要写明由谁做 | 5.2(8) |
| Elastic EP | 对齐 Mooncake / NIXL 共用的接口，走 NIXL 的形态，自己不做进程组层，可搭配 Mooncake PG | 5.3(1)(2) |
| Elastic EP | 按最大规模预留对称内存，kernel 按最大宽度构建 | 5.3(3)(4) |
| Elastic EP | expert 布局修复留给框架 | 5.3(5) |
| Elastic EP | vLLM 先验证新旧实例共存；SGLang 先解决 ROCm、成员管理和故障后的集合通信 | 5.3(6) |
| RAS | 由 RAS 提供第二信号（跨节点时只是证据，不是结论），并给出进程内查询接口 | 5.4(1)(2) |
| RAS | 短期内 #1134 把判定留给框架，先约定 mask 语义和 RAS 事件名 | 5.4(3) |
| RAS | EP kernel 的超时作为 RAS 的事件源，定时器与 kernel 超时一起定 | 5.4(4)(5) |

### 5.2 Fault Tolerance

**(1) mask 只作嫌疑，剔除要有第二信号。**
[MORI #1134](https://github.com/ROCm/mori/pull/1134) 的评审记录了迟到 rank 继续执行时的错误结果。SGLang 在 NIXL 路径补了心跳；Mooncake PG 的探活针对集合通信，不自动复核 EP 超时。可选的落点：

- 留给框架或外部编排器做。要区分故障报告和移除决定，例如 vLLM 由引擎报告、编排器决定是否移除（见 5.2(6)）。
- 在库内做，像 Mooncake PG 那样。MORI 没有进程组层，对应的位置是 RAS，见 5.4。

**(2) 加世代号。** `recover()` 递增，握手时携带，世代不一致的数据被拒收而不是当成有效 token。这能把“迟到 rank 产生错误行”变成“迟到 rank 被明确拒绝”。SGLang 的 barrier cycle id 和表决 epoch 是同一思路。世代号只有各 rank 一致才有用，所以它要么由调用方在成员变更时统一下发（Mooncake PG 的带 epoch 视图是这个做法），要么按 peer 维护并在握手时交换；只靠各 rank 本地各自递增是不够的。

**(3) 评估能否减少对全员 `recover()` 的依赖。** Mooncake 和 NIXL 轮换清理接收信号，这不能证明任何故障后都可以省去显式恢复（见 9.1）。现有 MORI 契约要求所有存活 rank 在静默状态下调用 `recover()`。若改成按 rank 清零，还要隔离迟到写入，通过统一下发或握手交换对齐世代号。

**(4) 超时和静默期要成体系。** 现有量级：

![各家的超时和判定时间](ep_timers.svg)

图中数值的出处和其余几项见下表：

| 来源 | 值 |
|---|---|
| Mooncake EP elastic 模式 | 默认 30 s |
| NIXL EP | 默认 30 s；NIXL 的 CI 用 10 s |
| NCCL EP | 默认约 100 s，可用 `ncclEpGroupSetTimeout` 在运行时改 |
| SGLang 给 Mooncake legacy 的 `timeout_us` | 10 s，首次执行不设 |
| Mooncake PG 集合通信超时 | 默认 10 s，之后探活 |
| Mooncake PG 协调者心跳超时 | 30 s |
| SGLang 对 NIXL 的心跳判停 | 10 s |
| SGLang 对 NIXL 的成员变化静默期 | 30 s |
| vLLM [#72156](https://github.com/vllm-project/vllm/issues/72156) 提到的 ROCm 故障发现要求 | 75 s 内，不是当前主线测试的统一超时 |
| vLLM `7918d71537` 的 NIXL FT 端到端测试 | 发现期限 25 s（GPU 5 + CPU 5 + 余量 15），`scale_down` 另给 20 s（`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py:26-42`） |

SGLang 的 legacy 首次调用、NIXL 宽度稳定期和 vLLM 进入稳态前推迟启用的 CPU 组超时，保护的是不同阶段。建议 MORI 明确区分建连、预热和稳态，避免首次 JIT 的正常延迟触发误判。

**(5) 补跨节点路径。** #1134 只覆盖节点内。多节点部署里，整节点失效（掉电、内核崩溃、网络断开）表现为跨节点的 peer 同时不可达，节点内的超时覆盖不到；Mooncake 和 NIXL 都覆盖了跨节点。节点内和跨节点故障哪个更常见，本文没有数据。跨节点还要处理 RDMA 状态：

- vLLM 的 NIXL 重试会清零整个本地 RDMA buffer。MORI 的 `recover()` 清的是握手状态，没有清 token buffer。
- NIXL 和 Mooncake 断开时都重置或失效该 peer 的 QP。
- NIXL 发送侧没有超时，且关闭了 UCX 错误处理。
- MORI-IO 侧 #732/#716 已有 `PeerFailureTracker` 和 QP 拆除（#1037），EP 的 QP 能否复用需要确认。

**(6) 先验证 vLLM 固定规模下的容错。** vLLM [#72156](https://github.com/vllm-project/vllm/issues/72156) 要求设备侧等待有界、超时后屏蔽 rank、实现四个 manager 方法。草稿 [#72104](https://github.com/vllm-project/vllm/pull/72104) 尝试接入 MORI，不是本次核对的 main 已有能力。四个方法的返回类型、基线、逐 handle 清理和全员静默要求见 9.4。

迟到的 rank 也可能触发引擎暂停。引擎内的 mask 并集只是诊断信息，不会自动变成摘除名单。建议先验证两件事：编排器依据什么选择 `retry` 或 `scale_down`，以及怎样阻止被排除的迟到 rank 继续写入旧 buffer。

**(7) 优先在设备端识别新故障。** vLLM 的 NIXL 和 Mooncake manager 在设备上比较 mask 与恢复基线，正常路径只异步拷回一个 bool 标量，异常时再读完整 mask。MORI 可沿用这条路径。NCCL EP 的 pinned 主机错误标志（`include/nccl_ep.h:1261-1273`）是可选优化，不是 vLLM 的接入前提。

**(8) 幸存者一致不在库里做，但要写明由谁做。** 前面把“确认对端死了”和“让幸存者达成一致”分成两件事。(1) 和 5.4 只安排了前者。后者 MORI 没有对应的层，按 5.3(2) 也不建议自己做，目前的落点是：

- vLLM：编排器指定要移除的 DP rank；参与者按同一 `request_id` 汇合，最后投票确认恢复是否成功。
- SGLang：普通故障重排使用本地活跃名单和 WORLD 负载统计；扩缩容相关的 TCPStore 表决不等于故障名单投票。
- 搭配 Mooncake PG：协调者统一 PG 成员视图，框架仍需对齐 EP mask；ROCm 移植见 [Mooncake #5202](https://github.com/kvcache-ai/Mooncake/issues/5202)。

[MORI #1134](https://github.com/ROCm/mori/pull/1134) 已要求调用方传播故障结论，所有存活 rank 完成恢复之前不能把故障步及后续结果当成有效输出。

### 5.3 Elastic EP

**(1) 若要复用 EP 数据面，参考 Mooncake / NIXL 的弹性接口。** 下面是 vLLM 复用路径用到的能力，SGLang 的实际调用顺序见 3.4。

- `update_memory_buffers(num_ranks, ...)`：按最大 rank 数预留，之后容量固定；
- `connect_ranks(ranks, activate=False)`：连上但保持屏蔽；
- `update_mask_buffer(rank, False)`：提交时解除屏蔽；
- `disconnect_ranks(ranks)`：断开并隐式屏蔽；
- dispatch 可以按容量宽度运行，缺席的 rank 由 mask 遮住。

[MORI #1134](https://github.com/ROCm/mori/pull/1134) 已有故障 mask 读写。除了连接和容量接口，vLLM 复用路径还要让新旧 manager 共享持久 buffer，切换 Store，并保证旧 manager 退役时不释放 graph 仍引用的资源。

**(2) 走 NIXL 的形态，MORI 自己不做进程组层。** Mooncake 的重新加入和成员协调依赖它自己的进程组后端，MORI 没有对应的层，补一个的工作量和耦合都很大。NIXL 的形态（只做 dispatch / combine，成员协调留给调用方）与 MORI 现状更接近。代价是判定要靠框架或 RAS，见 5.2(1) 和 5.4。

SGLang 的一种组合是 Mooncake PG 加 NIXL EP。要让 MORI EP 站在 NIXL EP 的位置上，除 [Mooncake #5202](https://github.com/kvcache-ai/Mooncake/issues/5202) 讨论的 PG 移植，还要适配 SGLang 的 HIP 设备选择、后端校验和 dispatcher。

NCCL EP 走的是另一条路，目前不值得跟：它建在不可变的 communicator 上，所以扩容绕不开 grow 和重建 EP group（见 3.1）。MORI EP 没有这个约束。

**(3) 最连续的实现方案**：按最大 `worldSize` 预留对称内存，对未加入的 rank 预置 mask，加入时清 mask。需要验证进程重启后对称内存的重新映射（shmem 堆、跨设备 barrier 对象）。NIXL 在重连时清零该 rank 的 barrier 计数，Mooncake 在提交时清零，MORI 的握手计数也需要一个按 rank 清零的入口，而不是 #1134 那种全员 `recover()`。

**(4) kernel 按最大宽度构建。** DeepEP V2 把 rank 数做成 JIT 模板常量，是它不支持弹性的直接原因。MORI v2 flydsl 同样在构建 op 时特化。要在成员变化时不重编译、复用 CUDA graph，kernel 需要按最大宽度构建并靠 mask 跳过未加入的 rank。

**(5) expert 布局修复留给框架。** 两个框架都靠 EPLB 冗余 expert 自己处理，Mooncake 和 NIXL 也都不介入（做法见 1.3 末尾）。MORI 不需要为此改接口：它收到的 `indices` 已经是槽位号，`destPe = destExpert / numExpertPerRank` 照常成立，只要 `numExpertPerRank` 按含冗余的槽位数配置。

**(6) 谁提供故障后的通信和成员管理？** 按当前框架的实现分三种情况：

| 目标 | 不依赖 Mooncake PG 能不能做 |
|---|---|
| vLLM 上的容错和扩缩容 | 框架不依赖 Mooncake PG。容错需对齐恢复契约；弹性需支持无状态组和备用 manager，详见 9.4 |
| SGLang 上进程退出后继续服务 | 不能从默认 PG 能启动推出故障后还能服务。须解决 WORLD 负载汇总和权重传输 |
| SGLang 上接回故障 rank、扩缩容 | 现有路径绑定 Mooncake PG 的成员接口；不用它就要提供等效后端或改框架 |

MORI 已关闭的 PR #175 那种按调用传入 `active_ranks` 的形态只在想复用 SGLang 的 Mooncake EP 路径时才有意义。

### 5.4 RAS

**(1) RAS 可以承担 Mooncake PG 在判定上的角色。** 5.2(1) 需要一个独立于数据面的存活判断。Mooncake 用 PG 的探活和协调者心跳做，NIXL 没有而由 SGLang 补。RFC #811 已有的带外心跳、同节点 pidfd 退出确认和 P4-E 的等待依赖链，在设计上比这两者能区分更多情况：进程退出、心跳超时和 GPU 进度停滞。这是设计和已运行的实现相比，RFC 的这部分还没有实现，准不准要等实测。

有一处限制要说清楚：RFC 的判死很保守（见 4.4），同节点能靠 pidfd 确认进程退出，跨节点只报“疑似退出”，而且超时不改成员状态。所以跨节点时 RAS 给的是证据，不是结论。把“疑似”变成“剔除”的决定仍然要有人做：框架、外部编排器，或 P8 的恢复钩子。建议在 RFC 里明确这一步由谁做、按什么规则做（例如“心跳停止加 kernel 超时加进度停滞，三者同时成立即可剔除”），否则 RAS 接上之后跨节点故障仍然没有人下结论。

**(2) 观测和动作保持分离，但要给出进程内查询接口。** Mooncake PG 把判定和摘除合在协调者里，简单但带来单点。NCCL 把两者彻底分开，结果是 RAS 的判定应用拿不到。MORI RFC 把数据面、测量、健康判断、恢复四件事分开，这一点更接近 NCCL，但它设计了给框架用的进程内事件轮询 API（见 4.4），这一点比 NCCL 好。还缺的是按 rank 的查询：让框架或 EP op 能问“rank X 现在是什么状态”，而这要等 P4-E。

**(3) 时间上对不上。** P4-E 在第一个里程碑之后，P8 更晚，而 #1134 现在就在评审。短期内 #1134 只能像 NIXL 那样把判定留给框架；可以先约定好 mask 的语义和 RAS 事件名（`PROGRESS.PEER_WAIT_TIMEOUT`），让两边之后能接上。

**(4) EP kernel 的超时应当成为 RAS 的事件源。** #1134 的 kernel 置 mask 时，本身就是一条高价值的证据。Mooncake 的 worker 在超时后会主动向协调者上报链路事件。P4-E 的 `PROGRESS.PEER_WAIT_TIMEOUT` 目前设计为由进度计数推断，直接读 `peerFaultMask` 会更直接。

**(5) 分开计算检测和恢复预算。** MORI RAS 的 20 秒是链路不可达阈值，60 秒是重连被拒后放弃的阈值，不是跨节点死亡证明。vLLM 的故障发现测试期限也不是恢复总期限，不能直接相减来估算重排时间。建议分别测量从超时到获得独立证据、协调静默、补载权重和恢复服务的耗时（见 5.2(4)）。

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
- 故障恢复和计划扩缩容可以复用 mask、连接和布局修复机制，但协议不同。例如 vLLM 故障摘除保留物理槽位，计划缩容则换组。
- 计划内的离开应当主动宣告，不要等超时（SGLang #33111 的 `deactivate_ranks`）。
- 成员变化后保住 CUDA graph 是降低停顿的优化目标，Mooncake 和 NIXL 都为它做了专门的改动；框架也有重捕获路径。
- 三家 EP 库（Mooncake EP、NIXL EP、NCCL EP）的容错都是 kernel 超时加本地 mask，都不在库里做幸存者一致（NCCL EP 这一条按头文件和文档，kernel 没读）。

**分歧**

- 谁来协调。Mooncake PG 的协调者固定在 rank 0，是单点；框架侧自己做协调的方案同样落在 rank 0 上，这一点被承认但没解决。
- 用什么判定故障。应用层的 TCPStore 心跳在 vLLM 的评审里被否定（层次错位、引入单点），SGLang 给 NIXL 补的第二信号却正是它。

**空白**

- DeepEP V2 风格的 EP 路径上，非计划的 rank 失败没有任何一家合入了处理：Mooncake 是两个 12 月才开的 PR，NIXL v2 写明不支持，DeepEP 是两天前的请求。已合入的容错都在低延迟这一支（Mooncake EP `Buffer`、NIXL EP v1、NCCL EP 的 LL 模式）。
- 故障路径的覆盖因框架而异。SGLang 有因不稳定而跳过或禁用的进程退出、接回用例；vLLM 有基于 NIXL EP 的故障恢复端到端测试，不能据此推断 MORI 也能恢复（见 9.4）。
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
- 1.3 的 expert 修复核对了映射和重载函数。SGLang 的故障重排和计划缩容是不同路径，冗余不足的显式拒绝只在计划缩容确认；备份服务的内部实现没读。
- SGLang `4e7e837706`：核对了故障轮询、WORLD 负载汇总、接回、扩缩容状态机和调度停批。没有实测固定 PG 丢进程后的行为、各 rank 的 mask 是否收敛、检测窗口内的结果完整性或 NIXL 同宽换进程。
- vLLM `7918d71537`：核对了引擎与 worker 的恢复、备用组和 manager 切换、Ray 和外部负载均衡的调用路径。没有核对具体集群编排器的摘除策略，也未用 MORI 做冷启动或扩缩容实验。两边的测试覆盖见 9.4。
- 第 4 节：NCCL RAS 读了保活、判死、查询收集和比对的代码，环在 peer 增减时的重建没有逐行读，诊断的 12 项是按 `diagnostics_checks.h` 的函数名数的，各项的具体判据没读；Mooncake PG 的全部代码后来读完了（见 9.2），没有运行；“NCCL EP 没有接 RAS”是在 `nccl_ep/` 里按关键词搜索得出的。
- vLLM #63134 通过的 MI355X 用例用的是哪个 all2all 后端，没有核对；只确认了不是 NIXL EP。
- MORI RFC #811 的正文已读完；评论里的分期计划只读了 P4-E 和 P7/P8，其余各阶段的完整规格未读。
- [MORI #1134](https://github.com/ROCm/mori/pull/1134) 的 v2 只核对了接口契约和 backend 限制，没有逐行核对 FlyDSL kernel 或运行测试。
- Mooncake：
  - 传输引擎内部未读：`mc_rdma_put` 等对已死 peer 的 QP 的行为、`probePeerAliveByID` 的实现。
  - 仓库里没有在 CUDA 上测试 `Buffer.create_elastic` / `connect_ranks` / `update_mask_buffer` 的用例，只有 XPU 测试引用它们。
  - 持续屏蔽下的残留隔离见 9.1；迟到写入和重新接纳之间的完整顺序没有验证。
  - 源自 DeepEP 低延迟 kernel 是从结构和文档推断的，文件没有相应的版权头。
- NIXL：
  - NIXL core 和 UCX 内部的端点 / QP 创建与拆除未跟踪；`invalidateRemoteMD` 是否立即销毁 QP 未核实。
  - 发送侧向已死 RDMA peer 持续 `nixlPut` 时的行为未核实；发送侧没有超时，返回值异常会触发设备断言并 trap（`nixl_ep_ll.cu:202, 270`）。
  - `disconnect_ranks` 的文档说只能断开末尾的 rank（`buffer.py:493`），代码实际允许任意顺序（`nixl_ep.cpp:543`），以哪个为准不确定。
- 2.3 和 3.3 是调用方的检查清单，不是两个框架都满足的保证。SGLang 扩容博客（2026-10-21）的吞吐数字经摘要工具获取，未复现。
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

**结论**：在 Mooncake EP legacy 加 SGLang 的 peer 接收等待超时路径中，幸存者不需要额外清零整个 EP buffer：常规调用清理信号，mask 阻止读取故障来源的残留。前提是 kernel 正常完成、调用顺序和 buffer 布局保持一致，而且故障来源继续被屏蔽。**buffer 可复用不等于这一步的结果有效**；框架能否重排 expert、重跑 forward 和重新接纳 rank，要分别判断。

本节只讨论 SGLang 不配置扩容上限时的 Mooncake EP legacy 路径，不涵盖 kernel trap、GPU 故障或任意位置中断，也不涵盖 elastic Buffer 的重新加入流程。

#### 思路

![超时后如何避免读取故障来源的残留](ep_clean_idea.svg)

出错后会留下三样东西，每样各有一道防线：

| 残留 | 防线 | 谁做 |
|---|---|---|
| 信号：对端“发了多少、发完没有”的标记 | 两个 buffer 轮流用，用其中一个时清另一个的接收信号。清零后仍可能有迟到写入，故障来源还要靠 mask 排除 | EP kernel |
| 数据：对端发来的 token | 不额外清零。dispatch 对被屏蔽来源记 0 个 token；combine 归约跳过该来源的 expert | EP kernel |
| 算错的结果：这一步缺了故障 rank 的那部分 | 幸存者发现框架 mask 变化后触发 EPLB，再执行一次当前 forward | SGLang |

这套做法成立的前提：

- **等待超时后仍完成调用。** peer 接收等待超时会置 mask，然后继续执行；幸存者仍按相同顺序完成 dispatch / combine。两个 buffer 的选择由各进程本地的调用顺序决定，不会自动校准。本节的图按顺序成对调用示意。
- **布局稳定，来源保持屏蔽。** dispatch 的接收位置按来源 rank 分区，combine 按 expert 分区；expert 所属 rank 决定是否参与归约。在布局不变且来源一直被屏蔽时，迟到写入落在被跳过的区域。
- **解除屏蔽要另做恢复。** 清零不是阻止旧写的屏障，不能保证“旧信号最多活一次调用”。重新接纳前还要处理旧连接和在途写，并保证下一次读取使用的是新一轮的信号；双 buffer 加 mask 本身不能证明这些条件。

#### 一次故障从头到尾

![一次故障从头到尾](ep_clean_timeline.svg)

- ①②③ 发生在同一次 forward 里，都是 EP kernel 做的。
- ④ 是 SGLang 在 forward 收尾时的处理。图示假设已开启 EPLB、幸存槽位足够、相关集合通信仍可完成。代码只重跑一次 `_forward_raw`，不会循环检查到成功，也不会补算此前已交付的结果（见 9.4）。
- ⑤ 以使用 Mooncake PG 且未做过扩缩容为例。外部重启 rank 3，新进程的 buffer 初始化为零，幸存者沿用原来的 buffer。SGLang 向各相关 PG 提议接纳，更新成员 mask 并调用 `update_ep_member()` 刷新连接，随后同步 expert 位置表、复位框架的 mask 快照和 TCPStore barrier 状态。RDMA 路径会销毁并重建 QP；这不能单独证明幸存者 buffer 中已经到达的旧信号不会被误读。
- SGLang 给这条 EP 路径的等待超时是 10 秒，每个 dispatcher 第一次 dispatch / combine 传 `-1`。故障处理还可能包含 PG 等待、expert 权重重载和 forward 重跑，因此 10 秒不是恢复总耗时，也不是上界。

#### 对应的代码

Mooncake 的路径相对 `mooncake-ep/`，SGLang 的路径相对 `python/sglang/srt/`。

| 做的事 | 代码 |
|---|---|
| 两个 buffer 轮流用，把另一个的信号区交给 kernel 清 | `src/mooncake_ep_buffer.cpp:778-780, 851, 961-963, 999` |
| kernel 清另一个 buffer 的信号 | `include/mooncake_ep_dispatch.cuh:340-344`；`include/mooncake_ep_combine.cuh:133-137` |
| 等待超时后写 mask，按 0 个 token 处理 | `mooncake_ep_dispatch.cuh:494-513`；`mooncake_ep_combine.cuh:289-297` |
| 发送和归约跳过已屏蔽的 rank | `mooncake_ep_dispatch.cuh:251, 425`；`mooncake_ep_combine.cuh:174, 250, 399-402` |
| SGLang 传入 mask 和 10 秒超时 | `layers/moe/token_dispatcher/mooncake.py:282-283, 373-384, 429-447` |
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
| vLLM（NIXL，DP > 1） | 故障后暂停并等待外部指令；`retry` 清整个本地 RDMA buffer、复位 mask，再按已提交的死亡名单重新屏蔽 | 本轮新报的 mask 不会自动加入名单；`scale_down` 指定新增移除的 DP rank 后也复用这段清理 |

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

- 全部来自读代码和测试，没有编译或运行故障注入。Mooncake 是 `08c4b64`，SGLang 是 `4e7e837706`，MORI 是 `791ecd85e`，本节 vLLM 行号对应 `eea6499`（新版流程见 9.4）；NIXL、NCCL EP 的版本同附录 A。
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

PyTorch 默认的 NCCL 后端在建组时就固定了成员，不能在原组上完成上述变更。框架也可选择换组，见 [1.5](#15-哪些场景需要-mooncake-pg)。PG 负责统一组成员视图，不补齐缺失的数据，也不管 EP 库的状态，这两块仍由框架负责。

以下按 Mooncake `08c4b64` 的代码整理，没有运行验证。实现位置、状态定义和完整 API 见[附录 B.4](#b4-mooncake-pg-实现与接口细节对应-92)。

#### 它在框架里的位置

以 SGLang 为例，EPLB 汇总负载统计用 WORLD `all_reduce`，传 expert 权重用分布式点对点通信；缺席的 peer 会影响这些操作。扩容时分发 expert 位置表则优先用 TCPStore，扩缩容收尾的 `scale_ready` barrier 也走 TCPStore。**部分同步绕开 PG，不代表故障后所有同步都绕开了 PG**（见 9.4）。

![Mooncake PG 的位置、成员视图和固定槽位](ep_pg_role.svg)

PG 内部有四个角色：

- **协调者**：跑在 global rank 0 的进程里，只有它能改成员。每次变更产生一份带版本号（epoch）的成员视图，下发给所有进程。
- **Agent**：每个进程一个。每秒向协调者发心跳，上报本地看到的链路通断，接收并应用成员视图。
- **通信器**：集合通信的入口，每个组一个，持有成员名单，把任务交给 worker。
- **worker**：执行集合通信。默认每个设备有一个共享的主机线程（下文称 host worker），本节以这条路径为准。

成员用固定槽位表示。建组时按 `max_group_size` 定容量，最多 64 个槽位；谁在参与由 `active_ranks` 记录，1 表示参与，0 表示空槽。rank 离开后槽位留空，其他 rank 不重新编号，所以之后可以回到原位。

**PG 的成员视图和 EP 的 mask 是两份状态，要靠框架衔接。** 在 SGLang `4e7e837706` 中，两者是分别分配的张量。EP kernel 超时后只改本地 mask，不会通知 PG；PG 摘除成员后，也要由框架去安排 EP 连接、mask 和 expert 布局。

#### 正常时：dispatch / combine 和 PG 各角色各做什么

![正常运行时 EP 的 dispatch / combine 与 PG 各角色的分工](ep_pg_normal.svg)

**原生 EP kernel 的 token 收发不经过 PG。** PG 负责另行调用的集合通信：通信器检查本 rank 能否发起操作，再把任务交给 host worker 执行。legacy 建连时仍会借 PG 交换地址和密钥；Python fallback 也会调用 PG，不在图示的原生路径内。

EP kernel 用 `active_ranks` 跳过值为 0 的 rank。legacy 只有在调用方传 `None` 且使用 Mooncake PG 时才尝试从 PG 取名单；SGLang 传入的是框架自己的张量。elastic Buffer 则维护自己的设备张量，SGLang 在 combine 完成后读回 mask。下面两张图讲的是 **PG 成员视图**怎么变，不是 EP 超时向 PG 上报的流程。

#### 故障摘除：8 个 rank，rank 3 的进程退出

下图上半部分是每个进程里的 PG 角色，下半部分以一个幸存进程为例，画出它的 worker、通信器、Agent 和 rank 0 上的协调者各自做了什么。

![8 个 rank 的组摘除 rank 3：各进程的 PG 角色与交互时序](ep_pg_remove.svg)

一句话：**worker 发现，Agent 上报，协调者裁决，Agent 和通信器落地。** 裁决算法的逐步说明见 [4.2](#42-mooncake-pg协调者看链路矩阵直接摘人)。有四点容易误解：

- **10 秒和 30 秒管的是两件事。** 10 秒是 worker 等一个 peer 多久之后去探活；30 秒是协调者从第一条链路失败起，等多久再下结论，为的是让靠超时才发现问题的 rank 也来得及报告。
- **集合通信探活返回 Alive，worker 就继续等。** 只要探活一直成功且没有其它失败证据，这条等待就没有总上限。点对点 `send` / `recv` 超时不先探活，而是置失败提示、重置链路状态并上报；默认还会等待 `syncAfterFailure()`。`Work.wait()` 返回 `True` 也可能只是操作完成，不能替代 `get_local_success()`（`src/p2p_proxy.cpp:327-368`、`torch/src/work_handles.cpp:348-370`）。
- **协调者裁决的是成员，不是死因。** 它选的是“两两互通的健康集合”。只有一条链路坏掉时，被摘除的可能是两端中编号较大的那个，不能据此认定它是故障源。
- **成员一致不等于数据完整。** 视图更新后，失败那次操作的结果不会补齐：`all_reduce` 少一份贡献，`all_gather` 等操作的缺席位置可能保留旧值。调用方仍要判断结果是否可用、是否重试，框架后续的处理见 2.4。

默认模式下，检测到失败的集合任务要等图中第 8 步之后才完成。等待发生在共用的 host worker 上，同设备上其他组的任务也可能停顿。另有两种模式，分别由调用方延后同步、由框架自己决定摘除谁；SGLang 没有使用，见附录 B.4。

#### 接回和扩缩容：新进程顶替 rank 3

接着上面的例子。故障 rank 重新加入和扩容复用**单个 PG 的激活协议**；SGLang 需要操作哪些组、如何重连 EP 则不同，见 9.4。

![rank 3 重新加入：加入方、协调者和现有成员各角色的交互时序](ep_pg_rejoin.svg)

一句话：**加入方声明准备好，现有成员提议，协调者检查后提交。** 图中加入方调用 `join_group`，现有成员用 `get_peer_state` 看本地缓存，再用 `recover_ranks` 提议。几点说明：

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

**API 契约和 SGLang 的实际处理有差距。** `recover_ranks` / `deactivate_ranks` 的提议被 `Rejected` 时，Mooncake 可以只记警告并正常返回响应；`AppliedWithDroppedRanks` 也不等于全员成功（`src/mooncake_communicator.cpp:1683-1719`、`torch/src/mooncake_backend.cpp:810-828`）。SGLang 调用这两个接口时没有检查 `status` 和 `dropped_ranks`。扩缩容收尾另用 `get_active_ranks` 检查自己在 WORLD 是否活跃并表决，但未收敛只记警告，不能替代逐组检查提议结果（`elastic_ep/elastic_ep.py:1023-1055, 1243-1303, 1509-1524`）。

SGLang 也没有直接使用每次操作的失败提示和 `sync_after_failure`。返回状态、调参接口和代码位置见附录 B.4。

#### 限制

- **rank 0 是控制面单点。** 它退出后没有接替者；其余进程保留最后一份视图，但成员变更无法完成，不能据此保证服务继续可用。
- **容量固定。** 建组后不能增大容量；旧的 CUDA graph 也不会自动覆盖捕获时上界之外的新 rank。
- **加入失败没有自动回滚。** `join_group` 失败后，加入方可能停在“不接收新操作”的状态；接纳后的部分失败也需要调用方处理。
- **平台与测试范围有限。** PG 构建支持 CUDA、MUSA、MACA，没有 HIP / ROCm 分支；CI 以 CPU + TCP 为主，GPU 卡住、网络分区和协调者故障等场景未覆盖。
- **操作返回不等于同步成功。** Release 构建可能移除自动同步路径中的 `PG_ASSERT` 检查，调用方不能把“操作返回”当成“新视图已同步成功”。

### 9.3 MORI 不依赖外部库做扩缩容，需要做什么

**问题**：如果 MORI 不依赖 Mooncake PG、NIXL 这类外部库，自己支持运行时扩缩容（加入新 rank、计划内离开、故障 rank 换进程接回），需要做哪些东西。

**结论**：如果要原位增减 rank，还要自己管理成员、让集合通信跟着变化，需要下面四层能力。接入具体框架时，先看哪些能力已由框架或进程组承担。

1. **启动、对称内存和连接能按 rank 增减。** 这是最大的缺口：MORI 现在在初始化时把 rank 数固定，所有映射和连接靠一次全员交换建好。
2. **EP kernel 按最大宽度构建，靠 mask 跳过未加入的 rank**，并提供连接、断开、改 mask 的接口。
3. **成员控制面**：让所有 rank 对“现在有谁”一致，并能接纳和停用成员。MORI RAS 可以作基础，但现在只有心跳，没有成员视图。
4. **成员可变的集合通信**：MORI 有集合通信，但参与者固定，也不是 `torch.distributed` 后端。

**vLLM 可以换组，SGLang 走原位改成员。** vLLM 负责建备用组、切换和退役旧组。MORI 可做 ①② 来复用数据面，也可按新规模预建独立实例，但要允许新旧实例共存。SGLang 的接回和扩缩容绑定 Mooncake PG；即使只做故障降级，EPLB 仍依赖 WORLD 集合通信。若不用 Mooncake PG，就要提供等效能力或改框架，见 9.4。

以下 MORI 的现状按 `d4b97b80f`（分支 `dev/ep_telemety`，不含 #1134）的代码整理，mask 部分按 #1134；没有运行验证。“要补什么”是本文的建议，不是 MORI 的既有计划。

![MORI 自己做扩缩容时四层各自的现状和缺口](ep_mori_elastic.svg)

#### 为什么是这四层

以 SGLang 配置 Mooncake PG 和弹性 EP 数据面为例：

| 要做的事 | SGLang 现在由谁做 | 对应 MORI 的哪一层 |
|---|---|---|
| 新进程和现有成员交换地址、密钥，建立连接 | EP 库经 TCPStore 按 peer 交换（见附录 B.2） | ① |
| 按当前宽度或预留容量 dispatch / combine，跳过缺席的 rank | Mooncake EP 或 NIXL EP 的 mask | ② |
| 统一 PG 成员名单；接纳、停用 | Mooncake PG 的协调者和 Agent；不自动统一 EP mask | ③ |
| 成员变化后仍能汇总负载、传 expert 权重 | WORLD 集合通信和分布式 P2P；扩容分发位置表和就绪同步另用 TCPStore | ④ |

“不依赖外部库”要区分范围。MORI EP 可以不依赖别家的 EP 库，汇合点用自己的 TCP 启动方式或框架的 TCPStore。若还要求整个部署不装 NIXL，要另看 EPLB 的权重传输：启用 Elastic EP 时，vLLM 默认的异步 EPLB 在内置平台上要求 NIXL（ROCm 查 `nixl_rocm`），可改用同步 EPLB 和兼容的 `pynccl` 通信器。这样仍使用框架的进程组和通信库，不是整套系统只靠 MORI（`vllm/config/parallel.py:1301-1325`、`vllm/distributed/eplb/eplb_communicator.py:988-1001`）。

#### 逐层：现状和要补的

**① 启动、对称内存和连接**

- **现状**：
    - 启动接口依赖全员参与的 `Allgather` / `AllToAll` / `Barrier`，rank 和 world size 设一次就不变（`include/mori/application/bootstrap/base_bootstrap.hpp`）。实现有 MPI、TCP socket 和本地 Unix socket 三种。
    - 每个对称内存对象的 peer 指针、IPC handle、rkey 数组都按 world size 分配，通过全员 `Allgather` 填好（`src/application/memory/symmetric_memory.cpp:110-354`）。
    - 跨节点的 QP 按 world size 一次建全，用 `AllToAll` 交换（`src/application/context/context.cpp:124-192`）。之后可以补建 QP，但覆盖所有 peer，而且仍是全员操作（`context.cpp:579-622`）。
    - 这条 SHMEM 路径没有按 peer 增删成员的接口。`ShmemFinalize()` 可以把状态重置为 `New`，但同一进程（多线程构建下为同一 GPU）共享一个状态槽，重复 `ShmemInit()` 会跳过，不能据此创建两个独立的组（`src/shmem/init.cpp:66-82, 742-749, 931-955`）。
- **要补**：
    - 按最大规模初始化，允许槽位为空。仅把 world size 设为最大规模会让全员交换等不到缺席的 rank（代码推断）。
    - 单个 peer 的路径：发布和读取一个 peer 的元数据，只映射它的内存，只连它的 QP；离开时反过来。
    - 进程重启后的重新映射：旧进程的 IPC handle 和 QP 失效，要能只替换这一个 peer。
- **可以借鉴的**：MORI-IO 的点对点引擎已经能在运行时增删 peer（`RegisterRemoteEngine` / `DeregisterRemoteEngine`，`include/mori/io/engine.hpp:90-91`），RDMA 后端里也有 epoch 和世代计数。EP 和对称内存这条路径没有用到它。

**② EP kernel 和接口**

- **现状**：
    - v1 的 world size 在配置里，buffer 按它分配（`include/mori/ops/dispatch_combine/dispatch_combine.hpp:136`）。
    - v2 把 world size 编进了 kernel（`#define MORI_EP_WORLD_SIZE`，`src/ops/dispatch_combine_v2/ep_spec.cpp:308`），改变宽度就要使用另一份特化的 kernel。
    - [#1134](https://github.com/ROCm/mori/pull/1134) 给节点内的部分 kernel 增加了每个 op 自己的故障 mask，可查询、修改和清除；它不是成员视图。
- **要补**：
    - kernel 按最大宽度构建，mask 的语义扩成“未加入或已离开的也屏蔽”，并补跨节点路径。
    - 对齐 5.3(1) 那组接口：`update_memory_buffers`、`connect_ranks(activate=False)`、`update_mask_buffer`、`disconnect_ranks`。
    - 按 rank 清零握手计数的入口，以及区分新旧进程的世代号（5.2(2)）。若要在旧组仍服务时准备新连接，不能在准备阶段要求全员静默；提交时仍要隔开新旧布局的 forward。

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
- **归属可选**：这一层可以留给框架。例如 vLLM 的计划扩缩容由框架和外部发起方协调，MORI 负责把指定的成员变化安全地落实到数据面。

**④ 成员可变的集合通信**

- **现状**：
    - `mori.ccl` 有 all-to-all、all-gather、broadcast、all-reduce（`python/mori/ccl/collective.py`），`mori.cco` 是 NCCL 风格的 communicator，有 barrier。
    - 参与者在构造时固定，没有 split、grow、shrink。
    - 只是 MORI 自己的接口，不是 `torch.distributed` 后端。
- **要补**（只在需要时）：
    - 按成员视图跳过缺席的 rank。
    - 包成 `torch.distributed` 后端，并提供 SGLang 用到的成员接口：`join_group`、`recover_ranks`、`deactivate_ranks`、`get_active_ranks`、`get_peer_state`（见 9.2 的 API 表）。
- **什么时候不用 MORI 自己做**：框架能换组、已有能处理成员变化的 PG，或已改写相关集合通信。SGLang 的 TCPStore 心跳和表决不能替代故障重排里的 WORLD `all_reduce`。

#### 一次扩容落在哪几层

下面是建议的**预连接、再激活**方案，不是两个框架共用的调用顺序：

| 步骤 | 做什么 | 层 |
|---|---|---|
| 1 | 新进程启动，发布自己的地址和密钥，读到现有成员的 | ① |
| 2 | 现有成员逐个连接新 rank，保持屏蔽 | ①② |
| 3 | 确认就绪，不再按旧布局发起 forward，排空在途操作，提交新的成员视图 | ③，或由框架协调 |
| 4 | 隔离旧连接和旧写入，复位握手计数，安装新布局后统一解除屏蔽 | ①②，布局由框架负责 |
| 5 | 同步就绪后恢复 forward；负载统计等集合通信也要适配新成员 | ④，或由框架换组 |

缩容要先确认剩余槽位放得下全部逻辑 expert，排空在途操作，再按后端协议迁移或补载权重、屏蔽和断开。vLLM 在旧组上先迁移，SGLang 的 NIXL 路径则在退役后修复位置表，不能简单倒放扩容的步骤。

#### 按目标取舍

| 目标 | 需要的层 | 说明 |
|---|---|---|
| vLLM 复用 kernel / graph（快路径） | ①② | 还要适配无状态组，跨 manager 保持 buffer、地址和容量布局有效 |
| vLLM 不复用 kernel（慢路径） | 可不做增量连接 | 预建独立实例，切换后再清理旧实例。若只能先销毁再初始化，须改 vLLM 时序 |
| SGLang 故障后降级运行 | ② 的故障处理，另需解决成员一致和④ | 要确保 EPLB 等通信能跨过失效进程；默认固定组加 mask 不足以保证继续服务 |
| SGLang 原位接回和扩缩容 | ①②，另需③④ | 复用或替代 Mooncake PG 的成员与通信能力，或改 SGLang。还需适配 ROCm、后端准入和 dispatcher |

建议先验证 vLLM 无状态组下的冷启动和新旧实例共存，再决定做预建切换还是投入 ①②。若目标包括 SGLang 的进程退出容错，应同时确定谁负责成员一致、故障后的集合通信和 P2P。

#### 没有核对的地方

- MORI 现状来自读代码，其中启动、对称内存、集合通信和 RAS 的部分是先做了一遍全仓检索，再抽查了关键位置（world size 编进 kernel、按 world size 分配的 peer 数组、RAS 协议只实现四种消息、MORI-IO 的增删 peer 接口、没有 `torch.distributed` 后端）。没有逐行通读。
- 读的是 `dev/ep_telemety` 分支，不是 main；故障接口另按 `791ecd85e` 核对。两者都不能直接当成部署镜像里的 MORI 版本。
- “要补什么”和“一次扩容落在哪几层”是按别家做法推出来的建议，没有原型验证。特别是对称内存按 peer 重新映射在 HIP 上是否可行，5.3(3) 已经列为需要验证。
- 两个框架的调用路径和测试覆盖见 9.4。没有实际验证 MORI 新旧实例能否共存、峰值显存或切换耗时。

### 9.4 SGLang 和 vLLM 在框架侧怎么实现容错和扩缩容，MORI 接进去要提供什么

**问题**：两个框架各自怎么实现容错（Fault Tolerance）和扩缩容（Elastic EP），哪些事在框架里做、哪些要求 EP 库提供，据此评估 MORI 要做什么。

**结论**：

1. **故障检测和决定摘谁是两件事。** vLLM 在引擎内检测和上报，外部编排器选择恢复方式和要移除的 DP rank，幸存引擎对恢复结果投票。SGLang 根据本地 `active_ranks` 变化触发 EPLB，未见先对各 rank 的 EP mask 做统一裁决。
2. **故障摘除不等于计划缩容。** vLLM 的故障 `scale_down` 保留原物理槽位，计划扩缩容则预建备用组再切换。SGLang 通过 Mooncake PG 原位改成员；准备时可继续服务，切换时仍可能停批。
3. **两边都接了 MORI 的普通收发，未接通容错或弹性。** vLLM 要适配多 handle 的恢复语义和新旧 manager 的生命周期。SGLang 即使只做进程退出后的降级，也要解决 ROCm 设备选择和 WORLD 集合通信，不能只加 mask 查询。

以下按 [vLLM `7918d71537`](https://github.com/vllm-project/vllm/tree/7918d71537db240db5d006b74778d4b58eaf9725) 和 [SGLang `4e7e837706`](https://github.com/sgl-project/sglang/tree/4e7e83770612c3f595ad3a7da3aca26837c5a2c4) 静态核对。源码路径分别相对 `vllm/` 和 `python/sglang/srt/`；测试路径相对仓库根目录。下文把代码行为、接入建议和测试覆盖分开。

![vLLM 与 SGLang 在容错和扩缩容上的职责划分](ep_fw_roles.svg)

#### 容错：两个框架各怎么做

| 环节 | vLLM | SGLang |
|---|---|---|
| 发现 | MoE、DP > 1 且 manager 支持 FT 时，生成路径的 `AsyncOutput` 检查 `query_fault()`；Gloo 超时、executor 失败、异步 EPLB 异常也能触发故障处理 | 非扩缩容期间，forward 收尾比较框架 `active_ranks` 和上次快照；不是每步都读通信库的 mask |
| 如何使用 mask | 单个 engine 对可查询的 worker mask 按位取并集，作为诊断信息；未见对 EP 超时做独立心跳复核 | NIXL 用 TCPStore 心跳过滤本地标记；Mooncake 直接使用 EP 的结果，PG 独立裁决集合通信成员 |
| 谁决定下一步 | 外部编排器向各 engine 下发 `pause`、`retry` 或 `scale_down`；不是对 mask 取并集就自动摘人 | 框架触发 EPLB；进程重启仍由外部负责 |
| 请求怎么办 | 默认中止未完成请求；`recompute` 可让幸存 engine 重算 KV 继续生成，不能恢复死掉的 engine 上的请求 | 符合条件时重排并重跑当前 forward 一次；检测窗口内已返回的结果没有回滚保证 |
| 接回故障 rank | FT 没有把已移除的 engine 原位接回的指令 | 普通故障接回要求 Mooncake PG、未提交过扩缩容，且数据面支持恢复；见下文 |
| 等待期限 | `on_fault()` 后默认等 **恢复完成** 120 秒，未恢复则重抛原异常；不是从故障发生起计时 | 幸存者轮询新进程没有统一截止时间；子组等待有 60 秒预算，PG `join_group` 等激活最多 300 秒 |
| 启用条件 | 开启 FT，使用外部负载均衡和单 API 进程；worker 白名单为 `deepep_low_latency`、`nixl_ep`、`mooncake_ep` | `--elastic-ep-backend` 和 `--moe-a2a-backend` 分别选择成员机制和数据面；故障重排还需启用 EPLB |

**vLLM：以原 DP rank 3 故障为例。** 假设 TP=2、PCP=1，DP 3 对应 EP 槽位 6、7。某个 worker 报告 EP 6 超时，并不意味着框架已经决定移除 DP 3。

1. 引擎处理异常，淘汰可能被污染的 KV 块并处理未完成请求。可恢复引擎进入 `UNHEALTHY`，executor 已失败的引擎可进入 `DEAD`。空闲的健康引擎可能尚未察觉，编排器可先发 `pause`。主动暂停不查 mask，查询失败时也可能没有 mask。
2. `POST /v1/fault_tolerance/apply` 返回 202 只表示受理。`retry` / `scale_down` 只接受处于 `UNHEALTHY` 的引擎；同轮要向所有参与引擎发送相同的 `request_id`，用 TCPStore 汇合，检查是否到齐的预算是 10 秒。完成状态查 `GET /v1/fault_tolerance/status`。
3. 若只是迟到、所有现役 worker 都还活着，可 `retry`。引擎重建 DP 的 Gloo 组；worker 同步本地设备，清理请求和 EPLB 状态，DP > 1 时清 EP buffer、复位 mask、重建 DP CPU 组，再屏蔽**此前已提交**的死亡名单。按配置还会重建 TP、EP、EPLB 的 CPU 组。仅本轮被怀疑的 EP 6 不会被永久屏蔽。
4. 若确认 DP 3 已退出，编排器向幸存者发 `scale_down`，指定 `removed_dp_ranks=[3]`。框架把 6、7 都列入本轮屏蔽范围，复用上述清理，保留原 EP 编号，停用动态重平衡，按需从磁盘重载发生重分配的 MoE 层。需要 EPLB 且幸存槽位足够。只有 `nixl_ep` 额外调用 `disconnect_failed_ranks` 断开新增故障 peer。
5. 幸存引擎在新 DP 组上 `all_reduce(MIN)` 表决的是**本轮恢复是否成功**，不是哪个 rank 死了。`scale_down` 成功才提交死亡名单；恢复表决失败时该路径置 `DEAD`，`retry` 失败则可保持 `UNHEALTHY` 再试。

依据：[引擎诊断与 mask 汇总](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/v1/fault_tolerance/engine_core_sentinel.py#L152-L328)、[恢复轮次与表决](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/v1/fault_tolerance/engine_core_sentinel.py#L348-L557)、[worker 清理与重排](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/v1/worker/sentinel/gpu_worker_sentinel.py#L150-L274)。另见 `v1/worker/gpu/model_runner.py:287-291, 2485-2492`、`v1/worker/gpu/async_utils.py:147-149, 192-194, 252-258`、`v1/worker/gpu/dp_utils.py:80-96`、`config/fault_tolerance.py:16-30`。

**SGLang：从通信库的 mask 到重跑，中间有两个条件。**

- **框架的活跃名单必须变化。** `ElasticEPStateManager` 给 NIXL 和 Mooncake 都注册 `_on_scale`，只给 NIXL 注册 `_poll_faults`。Mooncake legacy 的原生 kernel 直接写框架张量，elastic 则在 `combine_b` 完成接收后复制 `1 - mask`。这两条路径触发重排前都未见等待 Mooncake PG 确认 EP 标记。扩缩容请求尚未完成时跳过故障比较；本 rank 已不活跃也不参与重排。
- **幸存者要能完成 EPLB。** `rebalance()` 先 `dump_record()`，用 WORLD `all_reduce` 汇总负载，再算位置表、过滤发往失效 peer 的 P2P、补载缺失权重。首次扩缩容前各 rank 用 `init_by_eplb` 算布局；`has_scaled=True` 时才走 rank 0 经 Store 分发位置表和按块同步的分支。这里的表决是安装进度同步，不是故障 mask 共识。没有可用的集合通信时，进程退出可能让固定的 NCCL/RCCL 组阻塞或报错。

**NIXL 的反例：EP=2，另一 rank 超时。** 框架等连接和运行宽度稳定 30 秒后先清一次建连标记，再在 forward 后以至少 1 秒间隔轮询。只有被标记的 rank 少于一半、且可疑 peer 的心跳计数至少 10 秒不变，才清框架活跃位。标记 1/2 正好触发 `marked * 2 >= n`，这条路径不会摘除任何人。即使标记少于半数，等待心跳期间 EP 可能已丢弃 token，框架却还没触发重跑。因此不能承诺请求透明。

依据：[NIXL 轮询](https://github.com/sgl-project/sglang/blob/4e7e83770612c3f595ad3a7da3aca26837c5a2c4/python/sglang/srt/layers/moe/token_dispatcher/nixl.py#L103-L199)、[故障重排入口](https://github.com/sgl-project/sglang/blob/4e7e83770612c3f595ad3a7da3aca26837c5a2c4/python/sglang/srt/elastic_ep/elastic_ep.py#L1411-L1437)、[EPLB 分支](https://github.com/sgl-project/sglang/blob/4e7e83770612c3f595ad3a7da3aca26837c5a2c4/python/sglang/srt/eplb/eplb_manager.py#L112-L190)。另见 `layers/moe/token_dispatcher/mooncake.py:401-409, 429-447`、`eplb/expert_distribution.py:796, 1035-1039`、`eplb/expert_location.py:50-58`、`eplb/expert_location_updater.py:546-601`、`model_executor/model_runner.py:948-963, 2936-2944`。

#### 扩缩容：两个框架各怎么做

| 环节 | vLLM | SGLang |
|---|---|---|
| 目标和进程 | 按目标 DP 规模调整 EP；经 Ray 或外部编排器拉新进程 | 目标是物理 EP 宽度；外部拉新进程 |
| 进程组 | 通过 TCPStore 协调新建无状态 WORLD、DP、EP、EPLB 组，提交时替换 | 复用 Mooncake PG 的预留槽位，按组激活或停用 |
| 扩容准备 | 旧组继续服务，建备用组和 manager，传非 expert 权重，协调 KV 容量和新 worker 预热，写就绪标记 | 追加的新 rank 登记并 `join_group`；现有 rank 在 forward 收尾表决是否都看到登记，再提议接纳 |
| 扩容提交 | 暂停调度，先切换引擎 DP 组并同步状态，再由 worker 广播 expert 映射、换组、更新数据面并启动重排 | 更新框架 mask 和位置表，通知 dispatcher 新宽度，按需重捕获 graph，提交后过 Store barrier 并探测 PG 视图 |
| 计划缩容 | 在旧组上先迁移 expert，保留的 worker 再换组，之后引擎切 DP 组；离开方退出，外部模式的 API 进程待外部关闭 | 排空尾部 rank，全员停批；幸存者断开 NIXL 连接，翻转 mask，离开方 `deactivate_ranks`，幸存者确认离开并修复位置表 |
| graph 复用 | 现有 worker 只对 `nixl_ep`、`mooncake_ep` 复用；非复用分支重新预热，启用 graph 时才重捕获 | `--elastic-ep-reuse-cuda-graph` 仅限 NIXL **缩容**，不兼容 LP 和推测解码；启用完整 decode graph 的扩容仍重捕获 |

**vLLM 的两条路径都先建备用组。** “快、慢”指是否复用 fused MoE kernel，不是创建 manager 的先后顺序。

- **复用**：现有 worker 的新旧 manager 共用持久 buffer。备用 manager `stage_ep_size()` 将新 peer 连上但保持屏蔽，换组后 `commit_ep_size()` 才解除屏蔽或断开退役 peer。新 worker 自己初始化，屏蔽远端单独预热，提交时接收映射。保留方的调度暂停模式为 `keep`。
- **不复用**：旧组还在运行时，备用 manager 已创建；支持预建的模块还会通过 `get_handle()` 创建新算子。提交时保留方用 `wait` 等在跑的请求完成，释放旧 graph、换组、安装预建算子并预热。**若库只能先销毁旧实例再初始化，就必须改框架时序。** ROCm 延后的是通信预热，不是 manager 构造。
- 两条路径中，保留方最后都**异步**清理退役的 worker 组；下次准备或关闭时才等清理完成。移除方使用 `abort` 并等待清理。不要把 worker 组的清理顺序套到引擎自己的 DP 组上。

可用组合也有限制：要求启用 EP 和 EPLB，排除 PP > 1 和混合负载均衡。没有统一的弹性后端白名单，不等于任意后端可用。例如 `moonep`（不是 `mooncake_ep`）拒绝 EPLB；非复用分支的完整预建也不支持 monolithic kernel 和部分需要额外构造参数的专家实现。异步 EPLB 的 NIXL 依赖见 9.3。

依据：[准备备用组和算子](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/distributed/elastic_ep/elastic_execute.py#L297-L320)、[换组、预热与清理](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/distributed/elastic_ep/elastic_execute.py#L511-L661)、`distributed/elastic_ep/elastic_state.py:166-264, 375-399`、`v1/engine/core_client.py:1740-1749, 2255-2262`、`config/parallel.py:777-798, 1301-1325`、`config/vllm.py:2457-2463`、`model_executor/layers/fused_moe/eep_reconfigure.py:47-110`。

**SGLang 的三种加入操作不能互换。** 下表列的是幸存者要重新接纳对方的组；加入方须对应调用 `join_group`。

| 操作 | 接纳范围 | 触发与限制 |
|---|---|---|
| 追加新 rank | 只扩展 WORLD | 旧成员对登记表决；新进程自己的模型并行组仍在本次启动的进程范围内 |
| 缩容后重新启用启动时的尾部槽位 | WORLD 和其 device / CPU 子组 | 由扩容请求驱动，按恢复进程声明的宽度和 PG peer 状态接纳，跳过追加扩容的登记表决 |
| 当前宽度内的故障 rank 原位接回 | 上述各组及涉及该 rank 的其它存活并行组 | 需要 `elastic_ep_backend=mooncake` 且 `has_scaled=False`。任一次扩容或缩容提交后都跳过此路径；Mooncake elastic Buffer 明确拒绝 `recover` |

当前宽度内有失活 rank 时，调度器拒绝新的 resize，不能把故障接回改成一次扩容。`_refresh_ep_members()` 只刷新 Mooncake legacy 连接；未见对 NIXL 同宽换进程执行相应的断开重连，不能从 PG 接纳推断 NIXL 数据面已恢复。

扩容的 `on_scale()` 记录目标宽度，实际连接发生在后续取 buffer 时，可能是在 graph 重捕获期间，也可能在之后，不能固定写成先连好再过 barrier。缩容的 `retiring` / `reconfiguring` 阶段禁止发批，且要求 `attn_tp_size == 1`、幸存槽位足够。开启运行时扩容（`max_ep_size > tp_size`）时，启动校验明确要求 Mooncake PG 和 `nixl` 或 `mooncake` 数据面；后者的 elastic Buffer 不支持缩容。

依据：[三种接纳路径](https://github.com/sgl-project/sglang/blob/4e7e83770612c3f595ad3a7da3aca26837c5a2c4/python/sglang/srt/elastic_ep/elastic_ep.py#L1230-L1388)、[故障接回与扩容分支](https://github.com/sgl-project/sglang/blob/4e7e83770612c3f595ad3a7da3aca26837c5a2c4/python/sglang/srt/model_executor/model_runner.py#L2825-L2934)、`arg_groups/parallel_hook.py:741-753, 775-796, 911-983`、`managers/scheduler.py:5075-5078, 6824-6827, 7649-7783`、`elastic_ep/scale_down_finalizer.py:76-146`、`layers/moe/token_dispatcher/mooncake.py:106-154` 和 `nixl.py:219-246, 298-327`。

#### 框架对 EP 库的接口约定

**vLLM** 的 [All2AllManagerBase](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/distributed/device_communicators/base_device_communicator.py#L35-L194) 同时容纳两种收发方式。不能把基类声明当成所有后端都实现了这些方法。

| 用途 | 方法 | 基类默认 | 谁实现了 |
|---|---|---|---|
| 收发 | manager 直接执行 `dispatch`、`combine` | 抛未实现 | 如 `allgather_reducescatter`；MORI 不走这对方法 |
| 收发 | manager 用 `get_handle()` 创建或复用算子，MoE 的 prepare / finalize 通过 handle 收发 | 抛未实现 | MORI v1/v2、DeepEP LL、NIXL、Mooncake 等 |
| 容错 | `support_fault_tolerance` | `False` | DeepEP LL 随 FT 开关，NIXL、Mooncake 为 `True` |
| 容错 | `query_active_mask()`：设备端 `int32` 向量，1 表示屏蔽，0 表示活跃 | 抛未实现 | DeepEP LL、NIXL、Mooncake |
| 容错 | `query_fault()`：与上次恢复基线比较，返回设备端标量 bool 张量 | 抛未实现 | 同上 |
| 容错 | `clean_buffers()`：清本地残留，复位 mask 和基线 | 抛未实现 | 同上 |
| 容错 | `update_mask(rank, masked)`：按累计死亡名单改 mask，同步更新基线 | 抛未实现 | 同上 |
| 容错 | `disconnect_failed_ranks(ranks)` | 不在基类里 | 只有 NIXL |
| 扩缩容 | `stage_ep_size()`：准备阶段连接新 rank，保持屏蔽 | 空操作 | NIXL、Mooncake |
| 扩缩容 | `commit_ep_size()`：提交时解除屏蔽，或断开离开的 rank | 空操作 | NIXL、Mooncake |
| 扩缩容 | `mask_remote_ranks()`：新 rank 屏蔽所有远端后单独预热 | 空操作 | NIXL、Mooncake |
| 扩缩容 | `destroy()` | 空操作 | NIXL、Mooncake 只解绑 store，buffer 跨 manager 保留 |

**SGLang** 有统一的收发基类 `BaseDispatcher`，但没有对应上述四个 FT 方法的统一契约。下表列的是 dispatcher 实际使用的接口，不是库的全部能力。

| 用途 | Mooncake legacy | Mooncake elastic | NIXL |
|---|---|---|---|
| 建 buffer | `Buffer(group, bytes)` | `create_elastic` + `update_memory_buffers` | `Buffer(rank, store)` + `update_memory_buffers` |
| 收发时传 mask / 超时吗 | 传框架 `active_ranks` 和 `timeout_us`（首次执行传 -1） | 不逐次传 | 不逐次传 |
| 读 mask | 看传入的张量，1 为活跃 | combine 后 `query_mask_buffer`，取反写入框架张量 | 主机限频 `query_mask_buffer`，再过滤嫌疑 |
| 写 mask | 改张量 | — | `update_mask_buffer` |
| 成员变化 | `update_ep_member()` | `connect_ranks` | `connect_ranks`、`disconnect_ranks` |
| 换汇合点 | — | `set_tcp_store_group` | `set_tcp_store_group` |

共同需求是能识别缺席的 peer 并跳过它。预连接、延迟激活和按容量宽度运行是复用数据面的一种实现，不是所有后端都必须实现的收发契约。

#### MORI 在两个框架里的现状

| | vLLM | SGLang |
|---|---|---|
| 收发接入 | 有：`MoriAll2AllManager`（v1）和 `MoriEPv2All2AllManager`（v2），后端名 `mori` | 有：`token_dispatcher/moriep.py`，后端名 `mori` |
| 容错 | `support_fault_tolerance` 为 `False`，不在 `FT_BACKEND_SET` | 没有把 MORI 的 peer 故障写入 `ElasticEPState`；`expert_mask_gpu` 是 expert 过滤，不是失效 rank 名单 |
| 扩缩容 | 未覆盖三个弹性钩子，也不在 kernel 复用名单 | 没有 `_on_scale` 适配；运行时扩容白名单排除 `mori` |
| 初始化 | v1 注册固定组名 `mori` 并初始化 SHMEM，继承空 `destroy()`；v2 每实例持有 CCO 窗口，先关闭 op 再销毁通信器 | v1 初始化 SHMEM，v2 按配置缓存 op 和 CCO 窗口，均按当时的 EP 规模构建 |

**vLLM：先看启动，再看能否换组。**

- **两代都有无状态组适配问题。** 启用弹性时，初始 EP 组和备用 EP 组都是 `StatelessGroupCoordinator`。它传给 `CudaCommunicator` 的 `tcp_store_group` 没有继续传给 MORI manager，两代的基类都会按普通 PG 做 `in_the_same_node_as()`，涉及全局 rank 注册表。v1 还用 `get_global_rank()` 引导 SHMEM，v2 通过 CPU 组广播 CCO UID。首次启动就有兼容性风险，应先核对拓扑探测和 UID 交换，不能假定一定走到第二次初始化。
- **v1：有 finalize 不等于能并存。** 同一 GPU 的 SHMEM 状态和固定组名不能直接给备用组复用。即便改成串行重建，也要处理旧 graph、handle、组名和 HIP 模块缓存：`shmem_finalize()` 清的是 SHMEM 模块加载标记，EP 的 `_jit_loader` 命中缓存会直接返回，需验证模块内的 `globalGpuStates` 是否刷新。另有规模约束：vLLM 传 `gpu_per_node=min(8, num_ep_ranks)`，MORI 断言该值是 2 的幂且整除 `worldSize`，例如 EP=3 不满足。
- **v2：实例独立，但拓扑有限。** 构造时检查 `lsa_size == world_size`，即整个 EP 组要能共享同一个 CCO LSA 地址空间。不能因为有 `destroy()` 就推断支持普通跨节点 RDMA 扩容。现有扩容代码复制已解析的配置，未见按目标拓扑自动回退到 v1。

依据：vLLM [manager 选择](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/distributed/device_communicators/cuda_communicator.py#L224-L290)、[MORI v1/v2 初始化和销毁](https://github.com/vllm-project/vllm/blob/7918d71537db240db5d006b74778d4b58eaf9725/vllm/distributed/device_communicators/all2all.py#L983-L1234)、`distributed/parallel_state.py:2470-2480, 2737-2757`、`distributed/device_communicators/base_device_communicator.py:50-68`、`v1/engine/utils.py:1000-1013`。MORI `d4b97b80f`：`python/mori/shmem/api.py:109-124, 163-178`、`python/mori/ops/_jit_loader.py:60-90`、`src/ops/dispatch_combine/dispatch_combine.cpp:114-117`。

**SGLang：不扩容也有设备限制。** `ElasticEPStateManager._select_device()` 只接受 `is_cuda()` 或 `is_cpu()`；这里的 `is_cuda()` 要求 `torch.version.cuda` 非空，并不包含普通 ROCm 构建。即使没有触发扩容白名单，仍要先补 HIP 设备选择和故障状态接入（`elastic_ep/elastic_ep.py:200-224, 257-283`、`utils/device.py:137-155`、`layers/moe/token_dispatcher/moriep.py:337-376, 603-686, 1706-1722`）。

#### MORI 要做的事

以下是接入建议，不是已实现的功能或工作量估算。

| 目标 | MORI 库 | 框架侧 |
|---|---|---|
| vLLM 容错 | 有界等待、每个 op 的设备 mask、静默恢复和可验证的残留隔离 | 按具体 kernel 开放 FT，传递超时；实现四个方法，聚合各 handle，协调静默、清理和基线更新 |
| vLLM 非复用 | 支持两套独立实例共存，或给出安全的串行重建协议 | 适配无状态组；验证预建算子、切换和退役，串行方案须另改时序 |
| vLLM 复用 | 按容量预留、分阶段连接和激活、断开 peer，保证 graph 引用地址稳定 | 跨 manager 管理资源和 Store，按最大容量配置 prepare / finalize，支持新 worker 隔离预热，再开放复用 |
| SGLang 故障降级 | 暴露故障状态并支持故障后的安全复用 | 适配 ROCm，衔接 `active_ranks`、故障复核、EPLB、幸存者通信和重跑 |
| SGLang 接回和扩缩容 | 换进程时重建连接并隔离旧写入；计划扩缩容提供预留和增删 peer | 补数据面准入与生命周期钩子；适配可用的 Mooncake PG 或改造框架的成员与通信机制 |

建议先验证 **vLLM 固定规模下的容错**。它已有暂停、重试和恢复表决，能先把下面三个问题与计划扩缩容分开验证：

1. **哪些 kernel 真有超时？** [MORI #1134](https://github.com/ROCm/mori/pull/1134) 的 v1 限 `IntraNode` / `IntraNodeLL`，v2 限节点内 FlyDSL，HIP backend 拒绝非零 `peer_wait_timeout_ms`。不能只按后端名放行。vLLM 的 `FT_BACKEND_SET` 与 `ALL2ALL_TIMEOUT_BACKENDS` 是不同名单，后者仅在要支持 `--all2all-timeout-seconds` 时才需接入。
2. **如何只报告新故障？** MORI 的 mask 属于 op，manager 可能缓存多个 handle。需要在设备上合并各有效 handle 的 mask，与恢复基线比较。`any_peer_masked()` 会同步并返回 Python bool，且历史屏蔽位也会使它为真，不能直接当 `query_fault()`。单独的主机错误标志只是可选优化。
3. **谁保证全员静默？** `retry` 有本地设备同步和清理后的恢复表决，未见清理前独立的全员 GPU 静默屏障。MORI `recover()` 要求所有存活 rank 无在途收发，且只重置握手、保留 mask。适配时要先保证静默和旧写入隔离，逐 handle 恢复、清理残留并复位 mask，再重放已确认的屏蔽位，所有参与者完成后才能继续。

源码：vLLM `v1/worker/sentinel/gpu_worker_sentinel.py:54, 95-113, 150-204`、`config/parallel.py:73-78`、`config/vllm.py:2426-2435`、`model_executor/layers/fused_moe/all2all_utils.py:351-447, 503-565`。MORI `791ecd85e`：`src/ops/dispatch_combine/dispatch_combine.cpp:551-579`、`python/mori/ops/dispatch_combine.py:1788-1859`、`python/mori/ops/dispatch_combine_v2/hip_backend.py:1397-1401`。

#### 测试覆盖与未验证事项

- **SGLang**：`test/registered/ep/test_nixl_ep.py:94-142` 的默认 PG 组合只测正常推理，杀进程用例配 Mooncake PG 且 CI 跳过。`test_elastic_recover.py:52-56, 98-122` 用 Mooncake legacy，因不稳定禁用 CI。`test_mooncake_ep_elastic_scale.py:381-420` 比较扩容前后生成结果，但允许等待加入方期间请求超时。
- **vLLM**：`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py` 用 NIXL EP 测主动暂停、故障重试和移除死亡 DP rank；`tests/distributed/test_elastic_ep.py:222-258` 的计划扩缩容矩阵为 AG/RS、NIXL、Mooncake。外部负载均衡扩容测试用 AG/RS 和同步 `pynccl`（`tests/v1/distributed/test_external_lb_dp.py:351-374`）。
- **MORI**：固定规模收发测试和模拟 CCO 的 manager 单测不能证明弹性可用（`tests/kernels/moe/test_mori_moe.py:234-259`、`test_mori_epv2_prepare_finalize.py:194-299`）。未见 MORI 在上述框架的 FT / Elastic EP 端到端覆盖。应优先测单个 handle 超时、历史 mask 不重复报警、无状态组冷启动、新旧实例并存及连续扩缩。
- 本节没有运行多卡测试；外部编排器如何综合各 engine 和集群的证据、如何隔离迟到进程，不能从 vLLM 接口推断。3.3 的 NVIDIA 性能数据也不能用于估算 MORI 的停顿。

---

## 附录 A. 范围与版本

| 项目 | 版本 | 路径 |
|---|---|---|
| NCCL（只用于第 4 节的 RAS 和 3.1 的 `ncclCommGrow`） | v2.32.7 | `/apps/qizzhang/nccl/` |
| NCCL EP | nccl-extensions main `4a78a91`（2026-12-08） | `/tmp/qizzhang_survey/nccl-extensions` |
| Mooncake | main `08c4b64`（2026-12-08） | `/tmp/qizzhang_survey/Mooncake` |
| NIXL | main `e91ddbc`（2026-12-08） | `/tmp/qizzhang_survey/nixl` |
| vLLM（初版、9.1 的行号） | main `eea6499`（2026-12-08） | `/tmp/qizzhang_survey/vllm` |
| SGLang（初版） | main `1e14b05`（2026-12-08） | `/tmp/qizzhang_survey/sglang` |
| vLLM、SGLang（1.3 的首次核对） | vLLM main `a7969e7`、SGLang main `c00c79d`（2026-12-10） | 重新克隆 |
| SGLang（第 9 节及相关正文、图示复核） | main `4e7e837706`（2026-12-14） | `/apps/qizzhang/sglang` |
| vLLM（9.3、9.4 及相关正文、图示复核） | main `7918d71537`（2026-12-16） | `/apps/qizzhang/vllm` |
| MORI（9.3、9.4 的基线） | `dev/ep_telemety`，`d4b97b80f`，不含故障分支 | `/apps/qizzhang/mori/` |
| MORI（故障接口） | `origin/ep-intranode-fault-tolerance`（[PR #1134](https://github.com/ROCm/mori/pull/1134)，`791ecd85e`） | `/apps/qizzhang/mori/` |

“路径”是调研时的本地位置，复查以提交号为准。vLLM 的 `docker/Dockerfile.rocm_base` 默认指定 MORI `v1.2.4`，`Dockerfile.rocm_base_gfx1250` 指定 `2958fce6`；不能把开发分支或未合入的故障接口当作镜像已有功能。所有结论来自静态阅读代码、文档和测试，没有编译或运行通信库。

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
| 其它 | `barrier()`、`set_tcp_store_group` | `barrier()`、`set_tcp_store_group` |

Mooncake EP 的同一个 `Buffer` 还有 legacy 用法。SGLang 设置的 `max_ep_size` 大于 `elastic_ep_initial_size`（未设时用 `tp_size`）才走 elastic，否则用 legacy。legacy 的 `Buffer(group, num_ep_buffer_bytes)` 依附于进程组，但原生 `dispatch` / `combine` 收到的是 **SGLang 自己分配的** `active_ranks` 和 `timeout_us`，不是 PG 的成员镜像。接回时调 `update_ep_member()` 刷新连接。见 `runtime_context.py:187-196`、`layers/moe/token_dispatcher/mooncake.py:373-384, 429-447`。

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

**故障 rank 重新加入：库提供的机制**（框架是否接通见 9.4）

| | Mooncake | NIXL |
|---|---|---|
| 机制 | `mooncake-pg`：固定的 rank 槽位加 `active_ranks`，rank 0 上有协调者 | 幸存者 `disconnect_ranks([r])` 之后 `connect_ranks([r])`，新进程复用 rank 号 |
| 加入方 | `join_group`：静默，排空任务，重新发布端点，等待被激活，最长 300 秒（`mooncake-pg/src/mooncake_communicator.cpp:1721-1762`） | 新建 Buffer 后 `connect_ranks` |
| 幸存方 | `get_peer_state` 查看是否可激活；`recover_ranks` 向协调者提议激活 | `connect_ranks` 会清零该 rank 的 barrier 计数并解除屏蔽（`nixl_ep.cpp:500-501`） |
| 集合通信 | PG 的集合通信跳过非活跃 rank（`mooncake_worker_thread.cpp:606, 644`） | 没有集合通信层 |
| 状态再同步 | PG 负责组视图，框架另行处理 EP 连接、mask 和布局 | 调用方要协调重连与激活；信号轮换不能单独证明旧写入已隔离 |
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
| 容量 / 当前规模 | 容量建组后固定，最多 64；Normal 模式下 `get_world_size()` 是最大的在岗组内 rank 加一，非 Normal 时返回初始规模。参与者数量要数 `active_ranks`（`mooncake_communicator.cpp:831-836, 1844-1847`） |
| 进程状态 | `Offline`：无可用会话；`Synced`：已注册但未进入健康集合；`Healthy`：在健康集合中 |
| 组成员状态 | `Inactive` → `AwaitingActivation` → `Active`；停用后回到 `Inactive`。Healthy 不等于已经加入某个组 |
| 本地模式 | 扩展建组后 `Isolated`（只有自己）；join 时 `Quiescing`（停止接收新操作）；激活后 `Normal` |
| 三个 epoch | 组视图 epoch 标识成员版本；rank epoch 区分同 rank 号的不同进程，丢弃旧进程证据；端点 epoch 区分同进程重新发布的端点 |
| 协调者地址 | global rank 0 创建，写入 Store 的 `coordinator_addr`；状态仅在内存，Agent 没有切换协调者的机制 |

**故障流程的细节**

Agent 保存每个 peer 最新的链路观察及 rank epoch，有变化时上报快照，之后每秒随心跳重发直到确认。worker 在操作结束时报告尝试过的 peer 的成功或失败；PG 不直接消费 EP kernel 的 mask。

链路从通变不通时开启固定的汇总窗口，默认 30 秒，窗口内新证据不会延长它。只有变通的变化且没有窗口时可立即处理。心跳 30 秒未到，或视图下发 20 秒未确认，会置 Offline，不走汇总窗口。

协调者全局计算健康集合（`coordinator.cpp:1115-1192`）：先从当前 Healthy 且本地数据面就绪的 rank 中，反复移除互通邻居最少的成员，并列时移除编号大的；孤立的单成员集合会清空；再按编号尝试补入本地就绪、能与集合全部成员互通的非 Offline rank。只有一条链路失败时，规则可能摘除两端中编号较大的那个，不能据此认定它是物理故障源。自动摘除只作用于已 Ready 且开启 `auto_deactivate` 的组。

Agent 按 epoch 应用视图，通信器维护主机侧成员数组及调用方提供的镜像张量。SGLang `4e7e837706` 的 PG 镜像分配在 `python/sglang/srt/distributed/parallel_state.py:459-472, 2735-2742`，框架的活跃张量另在 `elastic_ep/elastic_ep.py:266-283` 分配。Mooncake legacy 直接传入后者，elastic 则在 combine 后将库的 mask 取反写入后者（`layers/moe/token_dispatcher/mooncake.py:401-409, 444-447`）；它们都不是 PG 镜像。

| 操作 | 缺席 rank 的影响 |
|---|---|
| `all_reduce` | 只归约参与者，不为缺失贡献做缩放或补偿 |
| `all_gather` / `all_to_all` / `gather` / `scatter` | 缺席位置不写，可能是未初始化或旧数据（代码推断） |
| `broadcast` | 未见根 rank 必须在岗的检查（代码推断） |
| `send` / `recv` | 不按 `active_ranks` 跳过目标；失败或超时置提示、上报并按配置同步，完成后查本地成功状态 |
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
