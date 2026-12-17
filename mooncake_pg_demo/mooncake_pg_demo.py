#!/usr/bin/env python3
"""Mooncake PG 基本功能演示：集合通信、故障摘除、原位接回、扩容、计划缩容。

一个脚本拉起所有 rank 进程（每个 rank 一块 GPU），按下面的顺序跑：

  1. 建组      4 个 rank 建一个容量为 5 的组
  2. 通信      all_reduce / all_gather / broadcast / 点对点 send、recv
  3. 故障摘除  rank 3 的进程直接退出，幸存者的集合通信把它摘掉
  4. 原位接回  新进程顶替 rank 3：join_group + recover_ranks
  5. 扩容      新的 rank 4 加入预留的空槽
  6. 计划缩容  rank 4 用 deactivate_ranks 主动离开

用法：
  python mooncake_pg_demo.py                 # GPU，后端 "mooncake"
  python mooncake_pg_demo.py --device cpu    # CPU，后端 "mooncake-cpu"
  python mooncake_pg_demo.py --gpu-offset 3  # rank r 用第 r+3 块 GPU

AMD ROCm 上需要带 -DUSE_HIP=ON -DWITH_PG=ON 编出来的 Mooncake，并且 PG 的数据
全部走 RDMA（MC_HIP_HOST_TRANSPORT=1，本脚本会自动设置）。
"""

import argparse
import os
import socket
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

CAPACITY = 5  # 组的容量（max_group_size），建组后不能再变
INITIAL = 4  # 一开始参与的 rank 数
BROKEN = 3  # 第 3 步里退出、第 4 步里被顶替的 rank
EXTRA = 4  # 第 5 步里加入、第 6 步里离开的 rank
STEP_TIMEOUT_S = 180.0


def say(rank, text):
    print(f"[rank {rank}] {text}", flush=True)


def banner(rank, text):
    # 每一步只由 rank 0 打一次标题
    if rank == 0:
        print(f"\n===== {text} =====", flush=True)


def wait_event(event, what):
    if not event.wait(timeout=STEP_TIMEOUT_S):
        raise TimeoutError(f"等待 {what} 超时")


def wait_until(predicate, what, poll_s=0.5):
    deadline = time.monotonic() + STEP_TIMEOUT_S
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(f"等待 {what} 超时")
        time.sleep(poll_s)


class Rank:
    """一个 rank 进程里的状态和每一步的动作。"""

    def __init__(self, rank, args, events):
        self.rank = rank
        self.args = args
        self.ev = events
        self.gpu = args.device == "gpu"
        self.device = torch.device("cpu")
        self.pg = None  # mooncake.pg 模块
        self.backend = None  # WORLD 进程组，传给 mooncake.pg 的接口

    # ---- 建组 ----

    def init_group(self, world_size, is_extension):
        from mooncake import pg

        self.pg = pg
        if self.gpu:
            index = self.rank + self.args.gpu_offset
            torch.cuda.set_device(index)
            self.device = torch.device("cuda", index)
        if self.args.nic:
            pg.set_device_filter(self.args.nic.split(","))
        dist.init_process_group(
            backend="mooncake" if self.gpu else "mooncake-cpu",
            rank=self.rank,
            world_size=world_size,
            # 第 1 个参数是容量；第 2 个参数 is_extension=True 表示“我是后来加入的”
            pg_options=pg.MooncakeBackendOptions(CAPACITY, is_extension),
        )
        self.backend = dist.group.WORLD

    def sync(self):
        if self.gpu:
            torch.cuda.synchronize(self.device)

    def active_ranks(self):
        return self.pg.get_active_ranks(self.backend).cpu().tolist()

    def members(self):
        return [r for r, on in enumerate(self.active_ranks()) if on]

    def show_view(self):
        if self.rank == 0:
            say(
                0,
                f"active_ranks={self.active_ranks()}  "
                f"world_size={dist.get_world_size()}  "
                f"epoch={self.pg.get_current_epoch(self.backend)}",
            )

    def sum_ranks(self, expected):
        """每个 rank 贡献 rank+1，all_reduce 求和，用来看出当前有谁参与。"""
        value = torch.tensor([self.rank + 1], dtype=torch.int32, device=self.device)
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        self.sync()
        got = int(value.cpu().item())
        mark = "正确" if got == expected else f"不对，应为 {expected}"
        say(self.rank, f"all_reduce(SUM) = {got}（{mark}）")
        if got != expected:
            raise AssertionError(f"rank {self.rank}: all_reduce {got} != {expected}")

    # ---- 第 2 步：集合通信和点对点 ----

    def basic_ops(self):
        banner(self.rank, "2. 集合通信和点对点")
        n = dist.get_world_size()
        self.sum_ranks(expected=sum(r + 1 for r in range(n)))

        mine = torch.tensor([self.rank * 10], dtype=torch.int32, device=self.device)
        gathered = [torch.zeros_like(mine) for _ in range(n)]
        dist.all_gather(gathered, mine)
        self.sync()
        say(self.rank, f"all_gather = {[int(t.cpu().item()) for t in gathered]}")

        payload = torch.full((4,), 42 if self.rank == 0 else -1, device=self.device)
        dist.broadcast(payload, src=0)
        self.sync()
        say(self.rank, f"broadcast(src=0) = {payload.cpu().tolist()}")

        # 点对点：环形，每个 rank 发给下一个，从上一个收
        outgoing = torch.tensor([100 + self.rank], dtype=torch.int32, device=self.device)
        incoming = torch.zeros_like(outgoing)
        recv = dist.irecv(incoming, src=(self.rank - 1) % n)
        send = dist.isend(outgoing, dst=(self.rank + 1) % n)
        send.wait()
        recv.wait()
        self.sync()
        say(
            self.rank,
            f"send → rank {(self.rank + 1) % n}，"
            f"recv ← rank {(self.rank - 1) % n} = {int(incoming.cpu().item())}",
        )

    def failed_ranks(self, work):
        hint = torch.as_tensor(self.pg.get_failed_ranks_hint(work)).cpu().tolist()
        return [r for r, bad in enumerate(hint) if bad]

    # ---- 第 3 步：故障摘除 ----

    def survive_failure(self):
        wait_event(self.ev["broken_exited"], f"rank {BROKEN} 退出")
        banner(self.rank, f"3. 故障摘除：rank {BROKEN} 的进程已退出")

        # 这一次 all_reduce 会等不到 rank 3。默认模式下 PG 自己探活、上报、
        # 等协调者裁决，摘除之后这次操作才返回。
        value = torch.tensor([self.rank + 1], dtype=torch.int32, device=self.device)
        start = time.monotonic()
        work = dist.all_reduce(value, op=dist.ReduceOp.SUM, async_op=True)
        work.wait()
        self.sync()
        say(
            self.rank,
            f"失败的那次 all_reduce 用了 {time.monotonic() - start:.1f} 秒返回："
            f"get_local_success={self.pg.get_local_success(work)}，"
            f"get_failed_ranks_hint 指向 rank {self.failed_ranks(work)}，"
            f"结果={int(value.cpu().item())}（不可用，要丢弃）",
        )
        self.show_view()

        # 之后的集合通信自动跳过 rank 3
        self.sum_ranks(expected=sum(r + 1 for r in range(INITIAL) if r != BROKEN))

    # ---- 第 4、5 步：现有成员接纳一个 rank ----

    def admit(self, target, title, start_event):
        banner(self.rank, title)
        if self.rank == 0:
            self.ev[start_event].set()  # 让新进程开始
        # 新进程 join_group 之后，本地缓存里它的状态会变成“可以激活”
        wait_until(
            lambda: self.pg.get_peer_state(self.backend, [target])[0],
            f"rank {target} 准备好",
        )
        response = self.pg.recover_ranks(self.backend, [target])
        say(
            self.rank,
            f"recover_ranks([{target}]) → status={response.status}，"
            f"dropped_ranks={list(response.dropped_ranks)}",
        )
        if response.status != self.pg.ProposalStatus.Applied:
            raise RuntimeError(f"recover_ranks 没有生效：{response.reject_reason}")
        self.show_view()
        self.sum_ranks(expected=sum(r + 1 for r in self.members()))

    def join(self, start_event):
        """新进程：等信号，建组（扩展模式），join_group 等待被激活。"""
        wait_event(self.ev[start_event], "开始加入的信号")
        # 加入方按容量声明 world_size
        self.init_group(world_size=CAPACITY, is_extension=True)
        say(self.rank, "新进程已建组（is_extension=True），调用 join_group 等待被激活")
        start = time.monotonic()
        self.pg.join_group(self.backend)
        say(self.rank, f"join_group 返回，用了 {time.monotonic() - start:.1f} 秒")
        self.sum_ranks(expected=sum(r + 1 for r in self.members()))

    # ---- 第 6 步：计划缩容 ----

    def leave(self):
        # 等所有成员做完上一步的 all_reduce 再离开，否则它们会少一个参与者
        self.ev["extend_done"].wait(timeout=STEP_TIMEOUT_S)
        response = self.pg.deactivate_ranks(self.backend, [self.rank])
        say(self.rank, f"deactivate_ranks([{self.rank}]) → status={response.status}")
        dist.destroy_process_group()
        self.ev["extra_left"].set()

    def after_leave(self):
        self.ev["extend_done"].wait(timeout=STEP_TIMEOUT_S)
        wait_event(self.ev["extra_left"], f"rank {EXTRA} 离开")
        banner(self.rank, f"6. 计划缩容：rank {EXTRA} 已主动离开")
        self.show_view()
        self.sum_ranks(expected=sum(r + 1 for r in self.members()))


def run_original(rank, args, events):
    """一开始就在组里的 rank 0-3。"""
    me = Rank(rank, args, events)
    banner(rank, f"1. 建组：{INITIAL} 个 rank，容量 {CAPACITY}")
    me.init_group(world_size=INITIAL, is_extension=False)
    me.show_view()
    me.basic_ops()

    if rank == BROKEN:
        say(rank, "模拟故障：进程直接退出，不做任何清理")
        events["broken_exited"].set()
        os._exit(0)

    me.survive_failure()
    me.admit(BROKEN, f"4. 原位接回：新进程顶替 rank {BROKEN}", "start_rejoin")
    me.admit(EXTRA, f"5. 扩容：rank {EXTRA} 加入空槽", "start_extend")
    me.after_leave()
    dist.destroy_process_group()


def run_replacement(args, events):
    """顶替 rank 3 的新进程；接回之后和其他成员一样继续。"""
    me = Rank(BROKEN, args, events)
    me.join("start_rejoin")
    me.admit(EXTRA, f"5. 扩容：rank {EXTRA} 加入空槽", "start_extend")
    me.after_leave()
    dist.destroy_process_group()


def run_extra(args, events):
    """扩容加入、随后主动离开的 rank 4。"""
    me = Rank(EXTRA, args, events)
    me.join("start_extend")
    me.leave()


def entry(role, rank, args, events):
    try:
        if role == "original":
            run_original(rank, args, events)
        elif role == "replacement":
            run_replacement(args, events)
        else:
            run_extra(args, events)
    except BaseException as exc:  # noqa: BLE001 - 子进程里要把错误打出来再退出
        say(rank, f"失败：{type(exc).__name__}: {exc}")
        raise


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--gpu-offset", type=int, default=0, help="rank r 用第 r+offset 块 GPU")
    parser.add_argument("--nic", default="", help="逗号分隔的 RDMA 设备名，不填用默认选择")
    args = parser.parse_args()

    if args.device == "gpu":
        need = args.gpu_offset + CAPACITY
        if not torch.cuda.is_available() or torch.cuda.device_count() < need:
            sys.exit(f"需要 {need} 块可见的 GPU，实际 {torch.cuda.device_count()}")
        say("-", f"GPU: {torch.cuda.get_device_name(args.gpu_offset)}")
    if getattr(torch.version, "hip", None):
        # ROCm 上 PG 的数据全部走 RDMA，不装同机 hip 传输
        os.environ.setdefault("MC_HIP_HOST_TRANSPORT", "1")
        say("-", f"ROCm PyTorch {torch.__version__}，HIP {torch.version.hip}")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", free_port())

    ctx = mp.get_context("spawn")
    names = ["broken_exited", "start_rejoin", "start_extend", "extra_left"]
    events = {name: ctx.Event() for name in names}
    events["extend_done"] = ctx.Barrier(CAPACITY)  # 第 5 步结束时 5 个 rank 汇合
    jobs = [("original", rank) for rank in range(INITIAL)]
    jobs += [("replacement", BROKEN), ("extra", EXTRA)]
    procs = []
    for role, rank in jobs:
        proc = ctx.Process(target=entry, args=(role, rank, args, events), name=f"{role}-{rank}")
        proc.start()
        procs.append(proc)

    deadline = time.monotonic() + 4 * STEP_TIMEOUT_S
    failed = []
    for proc in procs:
        proc.join(max(0.0, deadline - time.monotonic()))
        if proc.is_alive():
            proc.kill()
            proc.join()
            failed.append(f"{proc.name}（超时）")
        elif proc.exitcode != 0:
            failed.append(f"{proc.name}（退出码 {proc.exitcode}）")
    if failed:
        sys.exit("\n演示失败：" + "，".join(failed))
    print("\n演示完成：6 步全部通过。", flush=True)


if __name__ == "__main__":
    main()
