# EP 的 Fault Tolerance、Elastic EP、RAS：调研摘要

日期：2026-12-08　｜　完整版（代码出处、PR 跟踪、未验证事项）：[ep_fault_tolerance_elastic_ep_survey.md](ep_fault_tolerance_elastic_ep_survey.md)

对比对象：NCCL、Mooncake、NIXL 三个通信库，vLLM、SGLang 两个框架，以及 MORI 的现状。结论来自读代码和文档，没有编译或运行。

## 1. 结论

1. **Fault Tolerance**：通信库只负责三件事：等待有界、超时后写本地 mask、之后跳过故障 rank。确认"它真的死了"和重做出错的这一步，要靠框架。
2. **Elastic EP**：Mooncake 和 NIXL 用同一组接口做到扩缩容不重建数据面：按最大规模预留、连接/断开、mask。NCCL 每次成员变化都新建 communicator。
3. **RAS**：NCCL 只观测，不触发恢复；Mooncake 的进程组层（PG）把观测和摘除成员合在一起；NIXL EP 没有存活探测。
4. **ROCm 现状**：Elastic EP 的扩缩容已进 vLLM 的 CI；EP 容错还没有任何 ROCm 后端通过端到端测试，在途的是 vLLM #72156 / #72104 加 MORI #1134。

## 2. 三个主题分别回答什么

| 主题 | 回答的问题 | 触发方式 |
|---|---|---|
| Fault Tolerance | 一个 rank 意外挂了或卡住，其余 rank 怎么不被拖死 | 意外，被动 |
| Elastic EP | EP 组的成员怎么在运行时增减 | 计划内，主动 |
| RAS | 现在哪里不健康，根因是什么 | 持续观测 |

三者共用机制：屏蔽一个死掉的 rank 等于一次被动缩容，故障 rank 重新加入走的就是扩容路径。

## 3. Fault Tolerance：通信库和框架怎么分工

![EP 通信的 Fault Tolerance 流程](ep_ft_flow.svg)

- **①–③ 是通信库的事，④–⑧ 是框架的事。**
- **第二信号不能省**：kernel 超时只说明"我没等到"，不说明"它死了"。只是卡了几秒的 rank 醒来会继续跑，两边都会算错。
- **重做不能省**：超时那次调用照常返回，结果只含幸存 expert，没有错误码，只有框架查了 mask 才知道。

同一个 kernel 超时机制，在 rank 真死和只是卡住两种情况下的结果：

![kernel 超时加本地 mask](ep_ft_mask.svg)

从“我没等到”到真正剔除，各家走的路：

![谁来确认 rank 真的死了](ep_ft_judge.svg)

## 4. Elastic EP：运行时怎么加入一个 rank

![Elastic EP 流程](ep_elastic_flow.svg)

- **按最大规模预留**：buffer 和 kernel 循环上界启动时就按最大 rank 数定好，空槽位预先屏蔽。
- **先连接后激活**：新 rank 先以屏蔽状态连进来，所有 rank 连好后再一起解除屏蔽。

NCCL 走的是另一种模型：

![成员变化的两种模型](ep_elastic_models.svg)

## 5. RAS：从证据到诊断

![RAS 流程](ep_ras_flow.svg)

- **判断要组合多种证据**：心跳停了可能只是带外网络断了，进度停了可能只是在等别的 rank。
- **各家差别在最后一步**：RAS 的判定要不要、能不能交给容错使用。

![存活探测的三种结构](ep_ras_arch.svg)

## 6. 能力对比

![各库的分层](ep_layers.svg)

✓ 有　△ 部分有或在途　✗ 没有

| 能力 | NCCL | Mooncake | NIXL EP | MORI |
|---|:-:|:-:|:-:|:-:|
| kernel 等待有界 | △ 靠主机置 abort 标志 | ✓ | ✓ 仅接收侧 | △ #1134，仅节点内 |
| 超时后屏蔽该 rank 并继续 | ✗ 集合通信失败 | ✓ | ✓ | △ #1134 |
| 第二信号确认对端已死 | ✗ 交给应用 | ✓ PG 探活 | ✗ | ✗ |
| 幸存者之间达成一致 | ✗ 交给应用 | ✓ PG 协调者 | ✗ 交给调用方 | ✗ 交给调用方 |
| 扩缩容不重建数据面 | ✗ | ✓ | ✓ | ✗ |
| 故障 rank 重新加入 | △ 走 grow，要重建 | ✓ | ✓ | ✗ |
| 成员变化后保留 CUDA graph | 不适用 | △ vLLM 可以，SGLang 不接受 | ✓ | ✗ |
| 心跳 / 存活探测 | ✓ 不驱动动作 | ✓ 驱动摘除 | ✗ | △ RFC #811 |
| 支持 ROCm | ✗ | ✗ | ✗ | ✓ |

- Mooncake 的 ✓ 多数来自它的进程组层 PG；vLLM 接 Mooncake 时不经过 PG，所以用不到探活和协调者。
- Mooncake PG 的协调者固定在 rank 0，是单点。

## 7. 检测的覆盖范围：谁在判断，判断的单位是什么

| 机制 | 出自 | 运行位置 | 判定单位 | 局限 |
|---|---|---|---|---|
| kernel 接收超时 → mask | Mooncake EP、NIXL EP、MORI #1134 | GPU kernel | EP rank | 单边判定，分不清慢和死；#1134 仅节点内 |
| 集合通信超时后探活 | Mooncake PG | 主机 | rank 进程 | 依赖 rank 0 上的协调者 |
| 协调者心跳（30 s） | Mooncake PG | 主机 | rank 进程 | 不区分进程退出、链路故障、GPU 卡死 |
| TCP store 心跳（10 s） | SGLang 的 NIXL 路径 | 主机 | rank 进程 | 只用作 mask 的第二信号 |
| 各 worker 的 mask 取并集 | vLLM | 主机 | EP rank | 没有独立心跳，任一 worker 怀疑即排除 |
| IB 重试耗尽（约 30 s） | NCCL | 网卡 + 主机 | 连接（QP） | 报错落在整个 communicator 上 |
| RAS 保活环（60 s 判死） | NCCL RAS | 主机 | 进程 | 应用拿不到判定结果 |
| 进度计数器 | NCCL RAS 2.32 | GPU 写、主机读 | 单 GPU 的每个通道 | 默认关，只打日志 |
| GPU 故障分类 | vLLM #71460，未合入 | 主机 | GPU 设备 | 靠 CUDA/HIP 错误码和 ECC |
| 带外心跳 + pidfd + 等待依赖链 | MORI RFC #811 | 主机 + GPU 进度 | 进程、GPU 进度 | 进行中，未实现 |

- **几乎所有机制的单位都是 rank 或进程**。整机故障只表现为多个 rank 同时超时。
- **到 GPU 设备粒度的只有两项**（NCCL 进度计数器、vLLM #71460），都没有接进容错。
- **kernel 超时是唯一在 GPU 上运行的检测**，但它判的是"对端 rank 没来数据"，不是"对端 GPU 坏了"。

这里默认一个 EP rank 对应一个进程、一张 GPU。

各家的超时和判定时间放在一条轴上：

![各家的超时和判定时间](ep_timers.svg)

## 8. 对 MORI 的建议

| 顺序 | 做什么 | 为什么 |
|---|---|---|
| 近期，随 #1134 | mask 的语义定为"嫌疑"，剔除由框架用第二信号确认；首次 dispatch 完成前不计时 | #1134 评审实测到的错误结果，根因是把"等超时"当成"它死了"；首次 JIT 编译可能超过 30 s 造成误判 |
| 近期 | 配合 vLLM #72104：实现四个 manager 方法，进入容错白名单 | 接入 vLLM 路径最短，已有人认领；测试期望 75 s 内发现故障 |
| 其次 | 加世代号；把全员 `recover()` 换成按 rank 清零 | 迟到的 rank 应被明确拒收；全员恢复本身就要求调用方先解决一致性 |
| 其次 | 补跨节点路径：清 RDMA token buffer，重置故障 peer 的 QP | #1134 只覆盖节点内，而整节点失效更常见 |
| 后续 | Elastic EP 对齐 NIXL 那组接口：按最大规模预留、`connect_ranks` / `disconnect_ranks`、mask 提交；kernel 按最大宽度构建 | 两个库和两个框架已收敛到这组接口；按最大宽度构建才能不重编译、保住 CUDA graph |
| 后续 | RAS 提供进程内查询接口，把 kernel 超时作为事件源，定时器和 kernel 超时一起定 | 避免 NCCL 那样判定结果应用拿不到；kernel 超时若短于 RAS 判定时间，置 mask 时 RAS 还没结论 |

- **不建议做**：仿照 Mooncake 补一个进程组层（工作量和耦合都大）；在库里做 expert 布局修复（两个框架都靠 EPLB 自己处理）。
- **框架优先级**：先 vLLM。SGLang 的故障恢复绑在 Mooncake PG 上，接入工作量明显更大。

顺序是调研者的建议，不是已定的排期。

## 9. 和 ROCm 相关的在途条目

| 条目 | 说明 |
|---|---|
| vLLM [#72156](https://github.com/vllm-project/vllm/issues/72156)、[#72104](https://github.com/vllm-project/vllm/pull/72104) | ROCm 上 EP 容错的需求和实现，依赖 MORI [#1134](https://github.com/ROCm/mori/pull/1134) |
| vLLM [#63134](https://github.com/vllm-project/vllm/pull/63134) | Elastic EP 扩缩容已在 MI355X 的 CI 里 |
| vLLM [#71460](https://github.com/vllm-project/vllm/pull/71460) | GPU 故障分类，含 ROCm 实现，未合入 |
| Mooncake [#5202](https://github.com/kvcache-ai/Mooncake/issues/5202) | `mooncake-pg` 移植到 HIP，不含 `mooncake-ep` |
| MORI RFC [#811](https://github.com/ROCm/mori/issues/811) | MORI RAS，进行中 |
