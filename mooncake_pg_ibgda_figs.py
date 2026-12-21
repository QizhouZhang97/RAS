"""Generate the figures of the IBGDA data path (pgi_*.svg) of mooncake_pg_reading.md.

Usage: python3 mooncake_pg_ibgda_figs.py   (no dependencies)

The IBGDA path is the "new" GPU collective backend with the device-initiated RDMA route:
one kernel on the user's stream builds WQEs, rings the doorbell, waits for signals and reduces.
Running case: ranks 0-3 in a group of capacity 5, every rank contributes rank + 1, result 10.
Line numbers refer to Mooncake upstream main 3c1cfbf6, paths relative to mooncake-pg/.
"""

from mooncake_pg_components_figs import W, para
from mooncake_pg_reading_figs import (BLUE, GREEN, INK, LINE, MUTED, ORANGE, OUT, PURPLE, RED, SOFT, Fig)

X0 = 40
FW = W - 80
GREY = "#f3f4f6"


def finish(f, y):
    f.h = int(y) + 24
    f.save()


def lanes_header(f, lanes, top, bottom):
    for name, sub, c, lx, lw in lanes:
        f.rect(lx, top, lw, 52, stroke=c, fill=SOFT[c] if c != MUTED else GREY, rx=10)
        f.text(lx + lw / 2, top + 23, name, size=16, fill=c, anchor="middle", bold=True)
        f.text(lx + lw / 2, top + 43, sub, size=12, fill=MUTED, anchor="middle")
        f.line([(lx + lw / 2, top + 52), (lx + lw / 2, bottom)], LINE, dash=True)
    return {i: (lx, lw, c) for i, (_n, _s, c, lx, lw) in enumerate(lanes)}


def make_step(f, L):
    def step(lane, y, hd, lines, h=62, c=None, fill="#ffffff", dash=False):
        lx, lw, lc = L[lane]
        f.box(lx, y, lw, h, hd, lines, color=c or lc, fill=fill, head_size=14, line_size=12, dash=dash)
        return y + h / 2
    return step


def make_link(f, L):
    def link(a, b, y, label=None, c=MUTED, dash=False):
        ax, aw, _ = L[a]
        bx, bw_, _ = L[b]
        p1, p2 = ((ax + aw, y), (bx, y)) if bx > ax else ((ax, y), (bx + bw_, y))
        f.arrow([p1, p2], c, dash=dash)
        if label:
            f.text((p1[0] + p2[0]) / 2, y - 7, label, size=12, fill=c, anchor="middle", bold=True)
    return link


# ---------------------------------------------------------------- one task

def fig_task():
    f = Fig("pgi_task", W, 100, "一个 GPU 上的 all_reduce：提交到哪，谁传，谁算",
            "IBGDA 路径。整个 all_reduce 是排在用户流上的一个 kernel：它自己发 RDMA、等信号、做归约，主机线程不参与。")
    lanes = [("应用线程", "调用 all_reduce 的线程", BLUE, 40, 270),
             ("GPU：all_reduce kernel", "排在用户自己的流上", GREEN, 380, 330),
             ("本机网卡", "mlx5，队列在显存里", ORANGE, 780, 190),
             ("邻居 rank", "Ring 上的前驱和后继", MUTED, 1040, 400)]
    top = 110
    L = lanes_header(f, lanes, top, 1016)
    step, link = make_step(f, L), make_link(f, L)

    y = 190
    f.text(40, y, "提交（在调用方线程上，很快返回）", size=15, bold=True)
    y += 14
    step(0, y, "① all_reduce(GPU 张量)", ["Communicator 检查模式和名单", "→ enqueueAllReduce()"])
    step(0, y + 74, "② 选算法", ["按字节数查 Coordinator 给的表", "IBGDA 上是 Ring；它的计划要已就绪"])
    step(0, y + 148, "③ 排次序", ["本设备所有组的 all_reduce 排成一队", "前一个 kernel 没完，后一个不开始"])
    ym = step(0, y + 222, "④ 往用户的流上排 1 个 kernel", ["只排队，不等它执行，然后返回"])
    kx, kw, _ = L[1]
    f.rect(kx + 20, y + 226, kw - 40, 54, stroke=GREEN, fill=SOFT[GREEN], rx=6)
    f.text(kx + kw / 2, y + 248, "ringAllReduceKernel", size=14, fill=GREEN, anchor="middle", bold=True)
    f.text(kx + kw / 2, y + 268, "32 个线程块 × 512 线程，每块一个通道", size=12, anchor="middle")
    f.arrow([(L[0][0] + L[0][1], ym), (kx + 20, ym)], BLUE)
    y += 300
    f.line([(40, y), (W - 40, y)], LINE)
    f.text(40, y + 26, "执行（全在这个 kernel 里）", size=15, bold=True)
    y += 40

    step(1, y, "a  取新计划", ["主机放在信箱里：成员、邻居、地址", "没有新的就沿用上一次的"])
    y += 76
    ya = step(1, y, "b  和邻居对视图号", ["把我的 epoch 写给前驱、后继", "再等它们写来的 epoch 和我相等"])
    step(2, y, "RDMA WRITE", ["8 字节，直接放在 WQE 里"], c=ORANGE)
    step(3, y, "邻居的视图号信号", ["它们也在往我这边写"], c=MUTED)
    link(1, 2, ya, "WQE", GREEN)
    link(2, 3, ya, None, ORANGE)
    y += 76
    yc = step(1, y, "c  发一片", ["算好的数据写进本机暂存区", "写 WQE，敲 doorbell，不等完成"])
    step(2, y, "RDMA WRITE + 加 1", ["数据，再给“到了”信号加 1"], c=ORANGE)
    step(3, y, "后继的工作区", ["我这个通道的一个槽"], c=MUTED)
    link(1, 2, yc, "WQE", GREEN)
    link(2, 3, yc, None, ORANGE)
    y += 76
    yd = step(1, y, "d  收一片", ["等前驱的“到了”信号", "从自己的工作区读出来，和自己的数据归约"])
    step(3, y, "前驱", ["数据和信号由它的网卡写进我的显存"], c=MUTED)
    link(3, 1, yd, "写进我的工作区", MUTED)
    y += 76
    ye = step(1, y, "e  告诉前驱：读完了", ["给前驱的“读完了”信号加 1", "它才能再写这个槽"])
    step(2, y, "加 1", ["RDMA 原子加"], c=ORANGE)
    step(3, y, "前驱的“读完了”信号", [], c=MUTED)
    link(1, 2, ye, "WQE", GREEN)
    link(2, 3, ye, None, ORANGE)
    y += 76
    step(1, y, "c、d、e 重复", ["4 个 rank 的 Ring：每片发 6 次、收 6 次"], h=50, dash=True)
    y += 64
    yf = step(1, y, "f  等后继读完最后一片", ["然后 kernel 结束"])
    step(0, y, "⑤ 用户的流继续", ["后面的计算和 work.wait() 往下走"])
    link(1, 0, yf, "结束", GREEN)
    y += 86
    y = para(f, X0, y, "谁在算：归约、拷贝、发 RDMA、等信号，全在 GPU kernel 里。主机上没有线程替它传数据；"
             "Coordinator 和 Agent 只在成员变化和出故障时才参与。", FW, size=15, gap=24)
    y = para(f, X0, y + 2, "代码：allReduceGpu（src/mooncake_communicator.cpp:1040–1087）；enqueueAllReduce"
             "（src/device_comm/device_collective/device_collective.cpp:280–361）；kernel"
             "（…/algorithms/ring/ring_all_reduce.cu:252–269）；发 RDMA（include/device_comm/device_transfer/"
             "routes/rdma_route/rdma_route.cuh:120–183）。上游 3c1cfbf6。", FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- memory

def fig_memory():
    f = Fig("pgi_memory", W, 100, "IBGDA 路径用到的内存：哪些能被对端写，里面放什么",
            "每个进程、每块 GPU 一份，这块 GPU 上所有的组共用。大小是默认值。")

    def block(x, y, w, h, title, sub, c, fill=None):
        f.rect(x, y, w, h, stroke=c, fill=fill or SOFT[c], rx=8)
        f.text(x + w / 2, y + h / 2 - 2, title, size=14, fill=c, anchor="middle", bold=True)
        f.text(x + w / 2, y + h / 2 + 17, sub, size=12, anchor="middle")

    y = 130
    f.text(X0, y, "① 对端可写的显存（注册给网卡，地址和 rkey 发给所有 rank）", size=16, bold=True)
    f.text(X0 + 560, y, "共 96 MiB", size=14, fill=MUTED)
    y += 14
    block(X0, y, 520, 64, "工作区 32 MiB", "对端把数据写到这里", GREEN)
    block(X0 + 528, y, 190, 64, "视图号信号", "每组：每个座位 8 字节", BLUE)
    block(X0 + 726, y, 250, 64, "传输信号", "每组：到了 / 读完了 / 缓冲就绪", PURPLE)
    f.rect(X0 + 984, y, FW - 984, 64, stroke=LINE, fill=GREY, rx=8, dash=True)
    f.text(X0 + 984 + (FW - 984) / 2, y + 37, "预留给更多的组（共 64 MiB）", size=13, fill=MUTED, anchor="middle")
    y += 104

    f.text(X0, y, "② 只在本机用的显存", size=16, bold=True)
    y += 14
    block(X0, y, 520, 64, "暂存区 32 MiB", "发之前把数据写在这里；注册给网卡，但地址不外发", ORANGE)
    block(X0 + 528, y, 448, 64, "网卡的队列", "每个对端最多 8 个 QP：发送队列、完成队列", ORANGE, fill="#ffffff")
    block(X0 + 984, y, FW - 984, 64, "计划、进度、路由表", "普通显存，不注册", MUTED, fill=GREY)
    y += 104

    f.text(X0, y, "③ 主机内存，映射给 GPU 读写", size=16, bold=True)
    y += 14
    block(X0, y, 520, 64, "控制信箱（每组 1 个）", "主机 → kernel：新计划；kernel → 主机：故障报告", BLUE, fill="#ffffff")
    block(X0 + 528, y, 448, 64, "暂停信箱（每设备 1 个）", "主机换路由时让 kernel 停一下", BLUE, fill="#ffffff")
    block(X0 + 984, y, FW - 984, 64, "doorbell 页", "网卡的寄存器，kernel 往这里写就是“发”", ORANGE, fill="#ffffff")
    y += 110

    f.line([(X0, y - 22), (W - 40, y - 22)], LINE)
    f.text(X0, y + 6, "④ 工作区怎么分（Ring，32 个通道都用上时：32 MiB ÷ 32 = 每通道 1 MiB）", size=16, bold=True)
    y += 22
    cw = FW / 8
    for k in range(8):
        hot = k == 1
        f.rect(X0 + k * cw, y, cw - 4, 44, stroke=GREEN if hot else LINE, fill=SOFT[GREEN] if hot else GREY, rx=5)
        f.text(X0 + k * cw + (cw - 4) / 2, y + 27, "通道 %d" % k if k < 7 else "… 通道 31", size=13,
               fill=GREEN if hot else MUTED, anchor="middle", bold=hot)
    y += 86
    zx = X0 + cw
    f.line([(X0 + cw, y - 42), (zx, y)], GREEN, dash=True)
    f.line([(X0 + 2 * cw - 4, y - 42), (zx + 560, y)], GREEN, dash=True)
    for k in range(2):
        f.rect(zx + k * 282, y, 278, 54, stroke=GREEN, fill=SOFT[GREEN], rx=6)
        f.text(zx + k * 282 + 139, y + 23, "槽 %d" % k, size=14, fill=GREEN, anchor="middle", bold=True)
        f.text(zx + k * 282 + 139, y + 42, "512 KiB，放一片数据", size=12, anchor="middle")
    f.text(zx + 580, y + 22, "一个通道两个槽，轮流用：对端在读槽 0 时，新的一片写槽 1。", size=14)
    f.text(zx + 580, y + 44, "我的通道 1 用来收前驱的数据；后继的通道 1 是我写的目标。", size=14)
    y += 92

    f.text(X0, y, "⑤ 传输信号：每个（通道，对端）5 个 8 字节计数", size=16, bold=True)
    y += 14
    sig = [("缓冲就绪 × 1", "我准备好收了", "每次 all_reduce 开始时，给前驱加 1", MUTED, 1),
           ("到了 × 2（每个槽 1 个）", "你的数据写完了", "对端每往这个槽写一片，加 1", GREEN, 2),
           ("读完了 × 2（每个槽 1 个）", "这个槽我读完了，可以再写", "我每读完一片，给对端加 1", PURPLE, 2)]
    unit = FW / 5
    x = X0
    for nm, a_, b_, c, n in sig:
        w = unit * n - 6
        f.rect(x, y, w, 70, stroke=c, fill=SOFT[c] if c != MUTED else GREY, rx=6)
        f.text(x + w / 2, y + 24, nm, size=14, fill=c, anchor="middle", bold=True)
        f.text(x + w / 2, y + 44, a_, size=12, anchor="middle")
        f.text(x + w / 2, y + 61, b_, size=12, fill=MUTED, anchor="middle")
        x += unit * n
    y += 98
    y = para(f, X0, y, "这些计数都放在①里，由对端的网卡直接改：对端写完数据，顺手给我的“到了”加 1；我读完，给它的“读完了”加 1。"
             "kernel 不收任何消息，只是盯着自己显存里的这些数。", FW, size=15, gap=24)
    y = para(f, X0, y + 2, "代码：大小（src/mooncake_communicator.cpp:45–55）；区域和路由表（src/device_comm/device_transfer/"
             "transfer_service.cpp:89–176）；信号布局（include/device_comm/device_collective/protocols/simple/"
             "simple_types.cuh:47–151）；槽数 kSimplePipelineDepth = 2、通道数 32（include/common_types.h:27–28）；"
             "片上限 512 KiB（…/algorithms/ring/ring_types.cuh:16）；QP 数（…/rdma_route/rdma_route.cpp:15–21）。",
             FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- ring

def fig_ring():
    f = Fig("pgi_ring", W, 100, "Ring：数据怎么绕一圈算出 10",
            "rank 0–3 各出 1、2、3、4。张量切成 4 份，这里跟着第 0 份走；另外 3 份同时在转，只是起点不同。")
    y = 128
    f.text(X0, y, "① 第 0 份走的路：先绕一圈加起来，再绕一圈发下去", size=16, bold=True)
    y += 20
    hops = [("rank 0", "发出自己的", "1", BLUE), ("rank 1", "收，加上 2，转发", "3", BLUE),
            ("rank 2", "收，加上 3，转发", "6", BLUE), ("rank 3", "收，加上 4", "10", GREEN),
            ("rank 0", "收，存下，转发", "10", GREEN), ("rank 1", "收，存下，转发", "10", GREEN),
            ("rank 2", "收，存下", "10", GREEN)]
    bw, gap = 172, 26
    for k, (r, act, v, c) in enumerate(hops):
        x = X0 + k * (bw + gap)
        f.rect(x, y, bw, 96, stroke=c, fill=SOFT[c], rx=8)
        f.text(x + bw / 2, y + 24, r, size=15, fill=c, anchor="middle", bold=True)
        f.text(x + bw / 2, y + 58, v, size=26, fill=c, anchor="middle", bold=True)
        f.text(x + bw / 2, y + 82, act, size=12, anchor="middle")
        if k:
            f.arrow([(x - gap, y + 48), (x, y + 48)], MUTED)
    f.text(X0 + 3 * (bw + gap) + bw / 2, y + 116, "算完了，自己也存一份", size=13, fill=GREEN, anchor="middle", bold=True)
    f.line([(X0, y + 132), (X0 + 4 * bw + 3 * gap, y + 132)], BLUE, sw=3)
    f.text(X0, y + 152, "归约：3 次传输", size=13, fill=BLUE, bold=True)
    f.line([(X0 + 4 * (bw + gap), y + 132), (X0 + 7 * bw + 6 * gap, y + 132)], GREEN, sw=3)
    f.text(X0 + 4 * (bw + gap), y + 152, "分发结果：3 次传输", size=13, fill=GREEN, bold=True)
    y += 190

    f.text(X0, y, "② 4 份同时转：每一步，每个 rank 都在处理不同的一份", size=16, bold=True)
    y += 16
    rows = [("第 1 步", "发自己的", [0, 1, 2, 3], BLUE), ("第 2 步", "收 + 加 + 发", [3, 0, 1, 2], BLUE),
            ("第 3 步", "收 + 加 + 发", [2, 3, 0, 1], BLUE), ("第 4 步", "收 + 加，算完，存 + 发", [1, 2, 3, 0], GREEN),
            ("第 5 步", "收 + 存 + 发", [0, 1, 2, 3], GREEN), ("第 6 步", "收 + 存 + 发", [3, 0, 1, 2], GREEN),
            ("第 7 步", "收 + 存", [2, 3, 0, 1], GREEN)]
    c0, c1, cw = X0, X0 + 110, 150
    for k in range(4):
        f.text(c1 + 250 + k * cw + cw / 2, y + 18, "rank %d" % k, size=14, fill=MUTED, anchor="middle", bold=True)
    y += 28
    for name, act, sh, c in rows:
        f.text(c0, y + 21, name, size=14, bold=True)
        f.text(c1, y + 21, act, size=13, fill=c)
        for k, s in enumerate(sh):
            hot = s == 0
            f.rect(c1 + 250 + k * cw + 4, y, cw - 8, 30, stroke=c if hot else LINE, fill=SOFT[c] if hot else "#ffffff",
                   rx=5, sw=2.4 if hot else 1.4)
            f.text(c1 + 250 + k * cw + cw / 2, y + 21, "第 %d 份" % s, size=13, fill=c if hot else INK, anchor="middle",
                   bold=hot)
        y += 36
    tx = c1 + 250 + 4 * cw + 40
    f.text(tx, y - 36 * 7 + 22, "涂色的格子就是①里第 0 份走的路。", size=14)
    f.text(tx, y - 36 * 7 + 48, "每个 rank 只和两个邻居说话：", size=14)
    f.text(tx, y - 36 * 7 + 72, "从前驱收，往后继发。", size=14)
    f.text(tx, y - 36 * 7 + 106, "P 个 rank：每份传 2(P−1) 次。", size=14)
    f.text(tx, y - 36 * 7 + 130, "一份太大就再切成片（≤ 512 KiB），", size=14)
    f.text(tx, y - 36 * 7 + 154, "一片一片地重复这 7 步。", size=14)
    y += 26

    f.line([(X0, y - 14), (W - 40, y - 14)], LINE)
    f.text(X0, y + 12, "③ 一次传输怎么对上：发的人等槽空，收的人等“到了”", size=16, bold=True)
    y += 46
    lw = 400
    snd = [("等这个槽空出来", "对端对这个槽的“读完了”够数"), ("把算好的一片写进暂存区", "归约的结果直接写在这里，不多拷一次"),
           ("写 WQE，敲 doorbell", "RDMA WRITE 数据 + “到了”加 1，不等完成")]
    rcv = [("等“到了”够数", "盯着自己显存里的计数，最多等 10 s"), ("从工作区的槽里读，做归约或拷贝", ""),
           ("给发的人的“读完了”加 1", "这个槽可以再写了")]
    f.text(X0 + lw / 2, y, "发的一方（rank 1）", size=15, fill=BLUE, anchor="middle", bold=True)
    f.text(W - 40 - lw / 2, y, "收的一方（rank 2）", size=15, fill=GREEN, anchor="middle", bold=True)
    y += 12
    for k in range(3):
        yy = y + k * 66
        f.box(X0, yy, lw, 56, snd[k][0], [snd[k][1]], color=BLUE, head_size=14, line_size=12)
        f.box(W - 40 - lw, yy, lw, 56, rcv[k][0], [rcv[k][1]] if rcv[k][1] else [], color=GREEN, head_size=14,
              line_size=12)
    mx0, mx1 = X0 + lw, W - 40 - lw
    f.arrow([(mx0, y + 2 * 66 + 28), (mx1, y + 28)], ORANGE)
    f.text((mx0 + mx1) / 2 - 40, y + 52, "网卡：数据进槽，“到了”加 1", size=13, fill=ORANGE, anchor="middle", bold=True)
    f.arrow([(mx1, y + 2 * 66 + 40), (mx0, y + 2 * 66 + 40)], PURPLE, dash=True)
    f.text((mx0 + mx1) / 2, y + 2 * 66 + 62, "网卡：“读完了”加 1（下一次用这个槽时才等它）", size=13, fill=PURPLE,
           anchor="middle", bold=True)
    y += 3 * 66 + 34
    y = para(f, X0, y, "两个槽轮流用：第 n 片用槽 n % 2，收的人等这个槽的“到了”数到 n / 2 + 1。所以发的人最多领先收的人两片；"
             "收的人没读完，发的人就停在第一步。", FW, size=15, gap=24)
    y = para(f, X0, y + 2, "代码：Ring 的 7 步（src/device_comm/device_collective/algorithms/ring/ring_all_reduce.cu:132–179）；"
             "收发原语（include/device_comm/device_collective/protocols/simple/simple_primitives.cuh:103–207、355–379）；"
             "等信号（include/device_comm/device_transfer/transfer_lane.cuh:182–215）。", FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- view change

def fig_view():
    f = Fig("pgi_view", W, 100, "成员变化怎么进到 kernel 里",
            "rank 3 接回来。两样东西要换：到 rank 3 的 RDMA 连接（整个进程一份），和这个组的 Ring 计划（每组一份）。epoch 的数字是举例。")
    y = 128

    def chain(y, title, c, steps, note):
        f.text(X0, y, title, size=16, bold=True)
        y += 16
        n = len(steps)
        gap = 24
        bw = (FW - (n - 1) * gap) / n
        for k, (hd, lines, who) in enumerate(steps):
            x = X0 + k * (bw + gap)
            f.text(x + bw / 2, y + 14, who, size=12, fill=MUTED, anchor="middle")
            f.box(x, y + 22, bw, 84, hd, lines, color=c, head_size=14, line_size=12)
            if k:
                f.arrow([(x - gap, y + 64), (x, y + 64)], MUTED)
        y += 126
        return para(f, X0, y, note, FW, size=14, gap=22)

    y = chain(y, "① 连接：rank 3 的新进程带来新的地址和 QP 号", ORANGE, [
        ("上报端点", ["显存地址、rkey", "每个 QP 的编号"], "rank 3 的 Agent"),
        ("出一份快照", ["所有在线 rank 的端点", "带版本号，推给大家"], "Coordinator"),
        ("让 kernel 停一下", ["正在跑的等它跑完", "新来的停在入口"], "每个 rank 的 Agent"),
        ("连 QP，换路由表", ["到 rank 3 的 QP 先重置", "再按新编号连上"], "同上"),
        ("放行，回执", ["20 s 内没回执", "按掉线处理"], "同上"),
    ], "所有参与者都回执（或被判掉线）后，Coordinator 才把 rank 3 的设备链路算作通的；链路不通的 rank 不会被判为健康。")
    y += 20
    y = chain(y, "② 计划：这个组的 Ring 里多了一个人", GREEN, [
        ("新视图到了", ["epoch 9：rank 0–3 活跃"], "Coordinator → Agent"),
        ("算出新计划", ["我的前驱、后继是谁", "它们的工作区和信号在哪"], "Communicator（主机）"),
        ("放进控制信箱", ["计划 + 信号清零 + 进度清零", "打包成一次更新"], "同上"),
        ("取出来，换上", ["下一个 all_reduce 的 kernel", "一开始就做"], "kernel"),
        ("和邻居对视图号", ["互相写 epoch = 9", "对上了才开始传数据"], "kernel ↔ 邻居的 kernel"),
    ], "主机不直接改 kernel 用的数据，只往信箱里放；kernel 在两次 all_reduce 之间自己换，所以不会换到一半。"
       "连续来几个视图，信箱里只留最新的。")
    y += 24

    f.line([(X0, y - 16), (W - 40, y - 16)], LINE)
    f.text(X0, y + 10, "③ 为什么要对视图号：两边换计划的时刻不一样", size=16, bold=True)
    y += 30
    cw2 = (FW - 40) / 2
    f.rect(X0, y, cw2, 150, stroke=GREEN, fill="#ffffff", rx=10)
    f.text(X0 + 16, y + 28, "两边都换好了", size=15, fill=GREEN, bold=True)
    f.box(X0 + 16, y + 46, 200, 84, "rank 2", ["计划 epoch 9", "信号、进度都是 0"], color=GREEN, head_size=14, line_size=12)
    f.box(X0 + cw2 - 216, y + 46, 200, 84, "rank 3", ["计划 epoch 9", "信号、进度都是 0"], color=GREEN, head_size=14,
          line_size=12)
    f.arrow([(X0 + 216, y + 76), (X0 + cw2 - 216, y + 76)], GREEN)
    f.arrow([(X0 + cw2 - 216, y + 104), (X0 + 216, y + 104)], GREEN)
    f.text(X0 + cw2 / 2, y + 68, "9", size=15, fill=GREEN, anchor="middle", bold=True)
    f.text(X0 + cw2 / 2, y + 124, "9", size=15, fill=GREEN, anchor="middle", bold=True)
    f.text(X0 + cw2 / 2, y + 96, "相等，开始传", size=13, fill=GREEN, anchor="middle", bold=True)
    x2 = X0 + cw2 + 40
    f.rect(x2, y, cw2, 150, stroke=RED, fill="#ffffff", rx=10)
    f.text(x2 + 16, y + 28, "rank 3 还没换", size=15, fill=RED, bold=True)
    f.box(x2 + 16, y + 46, 200, 84, "rank 2", ["计划 epoch 9", "等 rank 3 写来 9"], color=GREEN, head_size=14, line_size=12)
    f.box(x2 + cw2 - 216, y + 46, 200, 84, "rank 3", ["计划还是 epoch 8", "或者还没开始"], color=RED, head_size=14,
          line_size=12)
    f.arrow([(x2 + 216, y + 76), (x2 + cw2 - 216, y + 76)], GREEN)
    f.arrow([(x2 + cw2 - 216, y + 104), (x2 + 216, y + 104)], RED, dash=True)
    f.text(x2 + cw2 / 2, y + 68, "9", size=15, fill=GREEN, anchor="middle", bold=True)
    f.text(x2 + cw2 / 2, y + 124, "8，或一直没来", size=13, fill=RED, anchor="middle", bold=True)
    y += 176
    y = para(f, X0, y, "右边的情况：rank 2 等到的不是 9，或者等了 10 s 没等到，这一次 all_reduce 就按“rank 3 出故障”处理，"
             "不会拿旧的计数去传数据。信号和进度在换计划时一起清零，所以对上视图号之后，两边都从 0 开始数。",
             FW, size=15, gap=24)
    y = para(f, X0, y + 2, "代码：路由安装（src/device_comm/device_transfer/transfer_service.cpp:679–723、"
             "…/rdma_route/rdma_route.cpp:170–269）；快照（src/control_plane/coordinator.cpp:1021–1097）；"
             "applyGroupView 和打包发布（src/device_comm/device_collective/device_collective.cpp:232–262、469–528）；"
             "清零（…/protocols/simple/simple_resources.cpp:143–152）；对视图号"
             "（include/device_comm/device_collective/device_collective_kernel.cuh:38–84）。", FW, size=13, fill=MUTED,
             gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- failure

def fig_failure():
    f = Fig("pgi_failure", W, 100, "all_reduce 跑到一半，rank 3 挂了",
            "kernel 不能自己改成员。它停在 GPU 上，把故障报给主机，等主机拿到新视图、换好计划，再退出。epoch 的数字是举例。")
    lanes = [("GPU：all_reduce kernel", "rank 2，后继是 rank 3", GREEN, 40, 380),
             ("主机：恢复线程", "每进程 1 个，1 ms 看一次信箱", BLUE, 520, 380),
             ("Agent 和 Coordinator", "控制面", PURPLE, 1000, 440)]
    top = 110
    L = lanes_header(f, lanes, top, 712)
    step, link = make_step(f, L), make_link(f, L)
    y = 186
    step(0, y, "① 等不到", ["等 rank 3 的信号超过 10 s（默认）", "发出去的 RDMA 不逐个等完成，靠信号发现"], c=RED)
    y += 76
    step(0, y, "② 所有线程块停手", ["记下出错的是 rank 3", "32 个线程块都不再碰计划和缓冲"])
    y += 76
    y3 = step(0, y, "③ 最后一个线程块收尾", ["把发了一半的 RDMA 排空（最多 5 s）", "故障报告写进控制信箱"])
    y4 = step(1, y, "④ 收到报告", ["失败提示数组里 rank 3 置 1"])
    link(0, 1, y3, "报告", GREEN)
    y += 76
    f.rect(L[0][0] + 40, y, L[0][1] - 80, 214, stroke=GREEN, fill="#ffffff", rx=10, dash=True)
    f.text(L[0][0] + L[0][1] / 2, y + 100, "kernel 停在 GPU 上等", size=14, fill=GREEN, anchor="middle", bold=True)
    f.text(L[0][0] + L[0][1] / 2, y + 122, "用户的流和后面的 all_reduce 都排着", size=12, fill=MUTED, anchor="middle")
    y5 = step(1, y, "⑤ 上报链路故障", ["只是证据：rank 2 → rank 3 不通"])
    step(2, y, "记下证据", ["开对账窗口，等其他 rank 的报告"])
    link(1, 2, y5, "上报", BLUE)
    y += 76
    y6 = step(1, y, "⑥ syncAfterFailure()", ["等 Coordinator 的裁决", "这一步可以关掉，那样计划不变"])
    step(2, y, "裁决：摘掉 rank 3", ["新视图 epoch 7：rank 0–2 活跃"])
    link(2, 1, y6, "新视图", PURPLE)
    y += 76
    step(1, y, "⑦ 按新视图算新计划", ["rank 2 的后继改成 rank 0", "信号、进度清零"])
    y += 76
    y8 = step(1, y, "⑧ 新计划钉进信箱，回复", ["钉住：只给这个停着的 kernel 用"])
    y9 = step(0, y, "⑨ 换上新计划，退出", ["这一次的输出可能已被写了一部分", "不重试，也不回滚"])
    link(1, 0, y8, "回复", BLUE)
    y += 92

    cw3 = (FW - 48) / 3
    notes = [("调用方怎么知道", ["all_reduce 不报错。", "要看失败提示数组，或查 epoch 变了没有。", "输入要自己留着，重算一次。"], INK),
             ("下一次 all_reduce", ["用新计划，在 rank 0–2 之间转。", "先和新邻居对视图号 7。"], GREEN),
             ("恢复线程自己出错", ["kernel 等不到回复，永远停在 GPU 上。", "源码日志原话：", "the last channel CTA remains waiting"], RED)]
    for k, (hd, lines, c) in enumerate(notes):
        x = X0 + k * (cw3 + 24)
        f.rect(x, y, cw3, 112, stroke=c if c != INK else LINE, fill="#ffffff", rx=10)
        f.text(x + 16, y + 28, hd, size=15, fill=c, bold=True)
        for i, ln in enumerate(lines):
            f.text(x + 16, y + 54 + i * 22, ln, size=13)
    y += 140
    y = para(f, X0, y, "代码：kernel 里的收尾和等待（include/device_comm/device_collective/device_collective_kernel.cuh:"
             "144–213）；恢复线程（src/device_comm/device_collective/device_collective_recovery.cpp:23–61）；"
             "回调：上报 + syncAfterFailure（src/mooncake_communicator.cpp:735–764）；钉住的更新"
             "（src/device_comm/device_collective/device_collective.cpp:534–568）；排空 QP"
             "（include/device_comm/device_transfer/routes/rdma_route/rdma_route.cuh:193–223）。", FW, size=13,
             fill=MUTED, gap=20)
    finish(f, y - 14)


FIGS = [fig_task, fig_memory, fig_ring, fig_view, fig_failure]

if __name__ == "__main__":
    for old in OUT.glob("pgi_*.svg"):
        old.unlink()
    for fn in FIGS:
        fn()
    print("\n".join(sorted(p.name for p in OUT.glob("pgi_*.svg"))))
