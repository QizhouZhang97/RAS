# MORI PG + Elastic EP 方案

目标：MORI 自己做成员可变的进程组（PG），并让 EP 能在运行中加入和离开 rank。PG 上的 `all_reduce` 不追求性能，不依赖 RCCL。

代码版本：MORI `d4b97b80f`（`dev/ep_telemety`）。方案来自读代码，没有运行验证。参照 [Mooncake PG 阅读笔记](mooncake_pg_reading.md) 和 [EP 调研](ep_fault_tolerance_elastic_ep_survey.md)。

图由 `mori_plan_figs.py` 生成，在 `figures/moriplan/`。颜色在所有图里含义相同：绿色是已有、直接用（RAS、MORI-IO），橙色是要改造（CCO、EP），紫色是新写（mori-pg）。

## 1. 分层

![分层](figures/moriplan/mp_layers.svg)

## 2. PG 的集合通信走 MORI-IO

这些操作不在 token 热路径上，用最简单的做法：每个 rank 一块按座位分格的收件区。

![收件区](figures/moriplan/mp_inbox.svg)

## 3. CCO 要补什么

![CCO](figures/moriplan/mp_cco.svg)

## 4. 加入

![加入](figures/moriplan/mp_join.svg)

计划缩容是反过来的三步：`deactivate_ranks` 提交视图，掩码翻位，等在跑的 kernel 结束后 `detach_peer`。

## 5. 故障摘除

![故障摘除](figures/moriplan/mp_fault.svg)

## 6. 顺序

![顺序](figures/moriplan/mp_roadmap.svg)

## 7. 待核实

| 问题 | 影响哪一步 |
|---|---|
| 同节点的 XGMI / LSA 映射没法围栏 | 3 |
| MORI-IO 的被动接收方看不到故障，存活判断要以 RAS 心跳为主 | 3 |
| MORI-IO 在同主机 CPU 内存之间走哪个后端 | 1a |
| dma-buf FD 路径怎么按 peer 传 fd；HIP 上对称内存能否按 peer 重新映射 | 1b |
| RAS RFC #811 的 P3 也打算做成员状态机，和 mori-pg 的边界要先对齐 | 1a |
| Coordinator 在 rank 0 是单点 | 第一版接受 |
