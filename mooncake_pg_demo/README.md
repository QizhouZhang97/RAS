# Mooncake PG 在 AMD GPU 上的演示

`mooncake_pg_demo.py` 用一个脚本演示 Mooncake PG 的基本功能：每个 rank 一个进程、一块 GPU，
依次跑建组、集合通信和点对点、故障摘除、原位接回、扩容、计划缩容。

| 步骤 | 做什么 | 用到的接口 |
|---|---|---|
| 1 | 4 个 rank 建一个容量为 5 的组 | `init_process_group(backend="mooncake", pg_options=MooncakeBackendOptions(5))` |
| 2 | 集合通信和点对点 | `all_reduce`、`all_gather`、`broadcast`、`isend` / `irecv` |
| 3 | rank 3 的进程直接退出，幸存者把它摘掉 | `get_local_success`、`get_failed_ranks_hint`、`get_active_ranks` |
| 4 | 新进程顶替 rank 3 | 加入方 `join_group`；现有成员 `get_peer_state`、`recover_ranks` |
| 5 | 新的 rank 4 加入预留的空槽 | 同上 |
| 6 | rank 4 主动离开 | `deactivate_ranks` |

每一步之后都做一次 `all_reduce` 求和（每个 rank 贡献 `rank + 1`），从结果能看出当时有谁参与。

## 运行

需要 ROCm 版 PyTorch、5 块 GPU 和 RDMA 网卡。Mooncake 上游 main 的 PG 还不支持 HIP
（[Mooncake #5202](https://github.com/kvcache-ai/Mooncake/issues/5202)），要用带 HIP PG 的分支，
例如 `https://github.com/AMD-yanfeiwang/Mooncake` 的 `pg-hip-rdma`。

```bash
# 容器内：编译并安装（约 20 分钟）
bash build_rocm.sh /path/to/Mooncake

# 跑演示（约 1 分钟，其中第 3 步等故障判定约 30-40 秒）
python3 mooncake_pg_demo.py
python3 mooncake_pg_demo.py --gpu-offset 3      # 用第 3-7 块 GPU
python3 mooncake_pg_demo.py --device cpu        # 不用 GPU，后端 mooncake-cpu
```

ROCm 上 PG 的数据全部走 RDMA，需要 `MC_HIP_HOST_TRANSPORT=1`，脚本会自动设置。

## 已验证的环境

2026-12-17 在 8×MI355X（gfx950）+ ionic RoCE 网卡的单节点上跑通，6 步全部通过：
PyTorch 2.13.0+rocm10.0.0，Mooncake `pg-hip-rdma` 分支 `11756277`。
输出见 `sample_output.txt`（去掉了 Mooncake 自己的日志）。只验证了单节点 GPU 路径，
`--device cpu` 和多节点没有跑。
