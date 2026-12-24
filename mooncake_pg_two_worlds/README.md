# 一个进程同时属于两个 Mooncake PG world

验证一件事：**一个进程能不能不重启，从 world P 换到 world D，再换回来。**
用的是 mooncake-pg 的 C API（`mooncake_pg.h`），不经过 PyTorch。

## 场景

| 进程 | 身份 |
| --- | --- |
| A | world P 的 global rank 0，进程里跑 Coordinator_P |
| B | world D 的 global rank 0，进程里跑 Coordinator_D |
| X | 开始在 world P 做 rank 1，中途接入 world D，再退出 world P，最后反向换回来 |

两个 world 各有自己的 Coordinator，互相不知道对方存在。每个组 2 个座位。
每一步之后做 all_reduce 求和，A 贡献 1，B 贡献 100，X 贡献 10，从和能看出当时谁在组里。

## 步骤和结果

2026-12-18 在主机上实跑（8×MI355X 机器，CPU communicator，`pg-hip-rdma` 分支 `11756277` 的预编译库），六步全部通过，耗时约 12 秒。完整输出见 [sample_output.txt](sample_output.txt)。

| 步骤 | X 做了什么 | group_P 的和 | group_D 的和 |
| --- | --- | --- | --- |
| 1 | 只在 world P | 11 | 100 |
| 2 | 再建一个 Context 连 Coordinator_D，以扩展方式建 group_D 的 Communicator（隔离状态） | 11 | B 看到 100，X 自己看到 10 |
| 3 | 调 join，同时 B 调 activate | 11 | 110 |
| 4 | A 把 X 停用，X 销毁 group_P 的 Communicator 和 Context_P | 1 | 110 |
| 5 | 重新建 Context_P，扩展、join，A 调 activate | 11 | 110 |
| 6 | B 把 X 停用，X 销毁 group_D 的 Communicator 和 Context_D | 11 | 100 |

## 看明白了什么

1. **核心库允许一个进程有多个 Context。** 两个 Context 各连一个 Coordinator，各自的组互不干扰（第 2、3 步两个组同时在算）。进程级单例只存在于 PyTorch 那层（`torch/src/pg_py.cpp` 的 `g_ctx` 和两个 `once_flag`）。
2. **先接入新 world 再退出旧 world 是可行的。** 第 3 步 X 同时是两个组的 active 成员。
3. **Context 可以销毁后重建。** 第 5 步 X 用同一个 global rank 重新注册到 Coordinator_P，被接受。
4. **加入必须两边配合。** 新成员调 join 会阻塞，直到组里已有成员调 activate。隔离状态下新成员的 all_reduce 只算到自己（第 2 步的 10）。
5. **座位不会因为停用而消失。** 停用后 `active` 是 `[1,0]`，再激活回到 `[1,1]`。

## 没有验证的

- 用的是 CPU communicator，没有走 GPU 数据面。
- 每个 Context 各自建了一个 Transfer Engine，没有测两个 Context 共用一个。
- global rank 是手工指定的（X 在两个 world 里都用 1）。真实场景里谁来分配、空座位怎么回收，这里没涉及。
- Coordinator 跑在 A、B 进程里。它们如果要换 world，Coordinator 得先搬出去，这里没测。
- 没有测故障路径（X 不停用就直接退出）。
- 三个进程在同一台机器上，地址是 127.0.0.1。

## 怎么跑

```bash
bash run.sh                       # 默认用 /apps/qizzhang/Mooncake-hip 和它的 build/
bash run.sh <Mooncake 源码目录> <build 目录>
```

需要一份编好的 `libmooncake_pg.so`（编译方法见 [../scripts/demos/mooncake_pg_demo/build_rocm.sh](../scripts/demos/mooncake_pg_demo/build_rocm.sh)）。
脚本会在系统缺 glog / gflags 时把 deb 下载解压到 `deps/`，不需要 root。
HIP 版的库要求 `MC_HIP_HOST_TRANSPORT=1`，脚本已经设好。
Mooncake 自己的日志写在 `logs/A.log`、`logs/B.log`、`logs/X.log`。
