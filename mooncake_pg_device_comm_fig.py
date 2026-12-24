#!/usr/bin/env python3
"""device_comm layering of Mooncake PG (figures/pgreading/pgd_device_comm.svg)."""
from mooncake_pg_reading_figs import (Fig, INK, MUTED, LINE, BLUE, GREEN, ORANGE, RED, PURPLE, SOFT)


def fig_device_comm():
    f = Fig("pgd_device_comm", 1300, 800, "device_comm：kernel 怎么把数据送到对端",
            "左边是一次传输从上到下经过的三层；右边是端点变了以后，路由表怎么换。")

    # ---- left: the three layers -----------------------------------------
    f.text(40, 128, "device_collective/", size=15, fill=MUTED)
    f.box(40, 138, 800, 62, "all_reduce 的 kernel（Ring、Tree、oneshot、twoshot）",
          ["只说“发给 rank r”，不关心走哪条路"], color=GREEN, fill=SOFT[GREEN],
          head_size=17, line_size=14)

    f.arrow([(440, 200), (440, 246)], MUTED)
    f.text(452, 229, "put / signal / waitSignal，每个都带超时", size=14, fill=MUTED)

    f.text(40, 240, "device_transfer/", size=15, fill=MUTED)
    f.rect(40, 250, 800, 118, stroke=BLUE, fill=SOFT[BLUE])
    f.text(56, 278, "TransferLane（每块 GPU 32 条）", size=17, fill=BLUE, bold=True)
    for i, (name, what) in enumerate([
            ("put", "把本地一段数据写进对端的区域，可以顺带改一个信号"),
            ("signal", "只改对端区域里的一个 64 位计数（加一个数，或设成某个值）"),
            ("waitSignal", "等本地的一个计数涨到某个值；超时就返回 TimedOut")]):
        y = 304 + i * 24
        f.text(56, y, name, size=14, fill=BLUE, bold=True)
        f.text(150, y, what, size=14)

    f.arrow([(440, 368), (440, 410)], MUTED)
    f.text(452, 394, "按对端的 global rank 查表", size=14, fill=MUTED)

    # route table: one cell per rank
    f.text(40, 430, "路由表", size=15, fill=MUTED)
    cells = [("rank 1", "P2p", GREEN), ("rank 2", "Rdma", PURPLE),
             ("rank 3", "HostProxy", ORANGE), ("rank 4", "Unreachable", RED)]
    cw = 200
    for i, (rank, kind, color) in enumerate(cells):
        x = 40 + i * cw
        f.rect(x, 440, cw, 46, stroke=color, fill=SOFT[color], rx=6)
        f.text(x + 12, 469, rank, size=14, fill=MUTED)
        f.text(x + cw - 12, 469, kind, size=15, fill=color, anchor="end", bold=True)
        f.arrow([(x + cw / 2, 486), (x + cw / 2, 526)], color)

    routes = [
        ("P2pRoute", "默认开", GREEN,
         ["把对端的显存映射进来", "kernel 直接往里写", "信号：一次 store"]),
        ("RdmaRoute", "默认关", PURPLE,
         ["每个对端最多 8 个 QP", "kernel 自己写 WQE", "信号：RDMA 原子加"]),
        ("HostProxyRoute", "默认开", ORANGE,
         ["kernel 把命令写进槽位", "主机线程 50 µs 轮询一次", "经 Transfer Engine 代发"]),
        ("没有路由", "", RED,
         ["什么都不发", "wait() 返回", "RouteUnavailable"]),
    ]
    for i, (name, default, color, lines) in enumerate(routes):
        x = 40 + i * cw
        f.rect(x + 6, 530, cw - 12, 140, stroke=color, fill="#ffffff")
        f.text(x + 18, 558, name, size=15, fill=color, bold=True)
        if default:
            f.text(x + cw - 16, 558, default, size=12, fill=MUTED, anchor="end")
        for j, ln in enumerate(lines):
            f.text(x + 20, 590 + j * 26, ln, size=14)

    f.text(40, 700, "三条路都通时选最靠左的：P2P > RDMA > 主机代理。", size=15, fill=INK)
    f.text(40, 726, "表按 world 的最大 rank 数建，对端不在也留着这一格。", size=15, fill=INK)

    # ---- right: switching routes -------------------------------------------
    f.rect(880, 110, 380, 620, stroke=LINE, fill=SOFT[MUTED], dash=True)
    f.text(900, 142, "端点变了：installEndpoints()", size=17, fill=INK, bold=True)
    steps = [
        ("①", "Coordinator 推一份新快照", ["版本号只增不减"], MUTED),
        ("②", "各条路由先备好新资源", ["旧路由这时照常能用"], BLUE),
        ("③", "暂停", ["主机写暂停信箱，kernel 在", "安全点回执；最多等 30 s"], RED),
        ("④", "换路由表，拷到设备上", ["RDMA 在这一步建连、重置 QP"], BLUE),
        ("⑤", "恢复", ["换下来的那一版先留着，", "下一次安装时才回收"], GREEN),
    ]
    y = 166
    for i, (num, head, lines, color) in enumerate(steps):
        h = 54 + 22 * len(lines)
        f.rect(900, y, 340, h, stroke=color, fill="#ffffff")
        f.text(916, y + 30, num, size=18, fill=color, bold=True)
        f.text(946, y + 30, head, size=16, fill=color, bold=True)
        for j, ln in enumerate(lines):
            f.text(946, y + 56 + j * 22, ln, size=14)
        if i < len(steps) - 1:
            f.arrow([(1070, y + h), (1070, y + h + 20)], MUTED)
        y += h + 22

    f.text(40, 772, "入口：transfer_lane.cuh、transfer_types.cuh、transfer_service.cpp、routes/*/*.cuh",
           size=14, fill=MUTED)
    f.save()


if __name__ == "__main__":
    fig_device_comm()
    print("wrote pgd_device_comm.svg")
