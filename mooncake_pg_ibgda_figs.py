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
             ("本机网卡", "mlx5，GPU 直接写它的队列", ORANGE, 780, 190),
             ("邻居 rank", "Ring 上的前驱和后继", MUTED, 1040, 400)]
    top = 110
    L = lanes_header(f, lanes, top, 1092)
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
    f.text(kx + kw / 2, y + 268, "32 个线程块，前 N 个各管一个通道", size=12, anchor="middle")
    f.arrow([(L[0][0] + L[0][1], ym), (kx + 20, ym)], BLUE)
    y += 300
    f.line([(40, y), (W - 40, y)], LINE)
    f.text(40, y + 26, "执行（全在这个 kernel 里）", size=15, bold=True)
    y += 40

    step(1, y, "a  取新计划", ["主机放在信箱里：成员、邻居、地址", "没有新的就沿用上一次的"])
    y += 76
    ya = step(1, y, "b  和邻居对视图号", ["最先到的线程块把 epoch 写给前驱、后继", "等写完成，再等它们写来的 epoch"])
    step(2, y, "RDMA WRITE", ["8 字节，直接放在 WQE 里"], c=ORANGE)
    step(3, y, "邻居的视图号信号", ["它们也在往我这边写"], c=MUTED)
    link(1, 2, ya, "WQE", GREEN)
    link(2, 3, ya, None, ORANGE)
    y += 76
    yh = step(1, y, "c  握手：我准备好收了", ["给前驱的“缓冲就绪”信号加 1", "再等后继给我的加 1（最多 10 s）"])
    step(2, y, "加 1", ["RDMA 原子加"], c=ORANGE)
    step(3, y, "前驱的“缓冲就绪”信号", ["每次 all_reduce 开头做一次"], c=MUTED)
    link(1, 2, yh, "WQE", GREEN)
    link(2, 3, yh, None, ORANGE)
    y += 76
    yc = step(1, y, "d  发一片", ["算好的数据写进本机暂存区", "写 WQE，敲 doorbell，不逐个等完成"])
    step(2, y, "RDMA WRITE + 加 1", ["数据，再给“到了”信号加 1"], c=ORANGE)
    step(3, y, "后继的工作区", ["我这个通道的一个槽"], c=MUTED)
    link(1, 2, yc, "WQE", GREEN)
    link(2, 3, yc, None, ORANGE)
    y += 76
    yd = step(1, y, "e  收一片", ["等前驱的“到了”信号", "从自己的工作区读出来，和自己的数据归约"])
    step(3, y, "前驱", ["数据和信号由它的网卡写进我的显存"], c=MUTED)
    link(3, 1, yd, "写进我的工作区", MUTED)
    y += 76
    ye = step(1, y, "f  告诉前驱：读完了", ["给前驱的“读完了”信号加 1", "它才能再写这个槽"])
    step(2, y, "加 1", ["RDMA 原子加"], c=ORANGE)
    step(3, y, "前驱的“读完了”信号", [], c=MUTED)
    link(1, 2, ye, "WQE", GREEN)
    link(2, 3, ye, None, ORANGE)
    y += 76
    step(1, y, "d、e、f 重复", ["4 个 rank 的 Ring：每片发 6 次、收 6 次"], h=50, dash=True)
    y += 64
    yf = step(1, y, "g  等后继读完最后一片", ["然后 kernel 结束"])
    step(0, y, "⑤ 用户的流继续", ["后面的计算和 work.wait() 往下走"])
    link(1, 0, yf, "结束", GREEN)
    y += 86
    y = para(f, X0, y, "谁在算：归约、拷贝、发 RDMA、等信号，全在 GPU kernel 里。主机上没有线程替它传数据；"
             "Coordinator 和 Agent 只在成员变化和出故障时才参与。通道数 N 按数据量定：从 32 往下减半，直到每个通道至少 8 KiB。"
             "“队列在显存里”要 CUDA DMA-BUF 可用，否则退到主机内存映射给 GPU。", FW, size=15, gap=24)
    y = para(f, X0, y + 2, "代码：allReduceGpu（src/mooncake_communicator.cpp:1040–1090）；enqueueAllReduce"
             "（src/device_comm/device_collective/device_collective.cpp:280–364）；kernel"
             "（…/algorithms/ring/ring_all_reduce.cu:251–272）；发 RDMA（include/device_comm/device_transfer/"
             "routes/rdma_route/rdma_route.cuh:120–183）。上游 3c1cfbf6。", FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- memory

def fig_memory():
    f = Fig("pgi_memory", W, 100, "IBGDA 路径的内存：在哪个对象里，收和发怎么分",
            "绿色 = Context 的成员，每个 Context 一份，所有组共用。紫色 = 某个组的 Communicator 的成员，每组一份。大小是默认值。")
    bx, bw = 250, W - 40 - 250

    def piece(x, w, name, c, dash=False, fill=None):
        f.rect(x, y, w - 4, 46, stroke=c, fill=fill or (SOFT[c] if c != MUTED else GREY), rx=6, dash=dash)
        f.text(x + (w - 4) / 2, y + 28, name, size=13, fill=c, anchor="middle", bold=c != MUTED)

    def owner(x, w, l1, l2, c):
        f.line([(x + 6, y + 54), (x + w - 10, y + 54)], c, sw=2.4)
        f.text(x + (w - 4) / 2, y + 72, l1, size=12, fill=c, anchor="middle", bold=True)
        f.text(x + (w - 4) / 2, y + 89, l2, size=12, fill=MUTED, anchor="middle")

    y = 128
    f.text(X0, y, "① 两大块显存：都是 DeviceTransferService 分配的，各个对象从里面切一段", size=16, bold=True)
    y += 20
    f.text(X0, y + 20, "对端可写，96 MiB", size=14, bold=True)
    f.text(X0, y + 40, "注册给网卡；地址和 rkey", size=12, fill=MUTED)
    f.text(X0, y + 57, "发给所有 rank", size=12, fill=MUTED)
    w1 = bw * 32 / 96
    piece(bx, w1, "工作区 32 MiB", GREEN)
    owner(bx, w1, "DeviceCollectiveWorkspace", "Context 的成员，所有组共用", GREEN)
    gx = bx + w1
    piece(gx, 150, "视图号信号", PURPLE)
    piece(gx + 150, 150, "传输信号", PURPLE)
    owner(gx, 300, "组 A 的 Communicator", "DeviceCollectiveRuntime、SimpleResources", PURPLE)
    piece(gx + 300, 150, "视图号信号", PURPLE, fill="#ffffff")
    piece(gx + 450, 150, "传输信号", PURPLE, fill="#ffffff")
    owner(gx + 300, 300, "组 B 的 Communicator", "每多一个组，再切这样两段", PURPLE)
    piece(gx + 600, bx + bw - gx - 600 + 4, "还没用", MUTED, dash=True)
    y += 112
    f.text(X0, y + 20, "只在本机用，32 MiB", size=14, bold=True)
    f.text(X0, y + 40, "注册给网卡，地址不外发；", size=12, fill=MUTED)
    f.text(X0, y + 57, "用到才分配", size=12, fill=MUTED)
    piece(bx, w1, "暂存区 32 MiB", GREEN)
    owner(bx, w1, "DeviceCollectiveWorkspace", "Context 的成员，所有组共用", GREEN)
    y += 118

    f.text(X0, y, "② 其余的小块内存", size=16, bold=True)
    y += 14
    cards = [("DeviceTransferService", "Context 的成员", GREEN, ["路由表：每个 rank 一项（地址、rkey、QP）", "暂停信箱（主机内存，映射给 GPU）"]),
             ("RdmaRoute", "DeviceTransferService 的成员", GREEN, ["QP：每个对端最多 8 个", "发送队列、完成队列、doorbell"]),
             ("DeviceCollectiveRuntime", "Communicator 的成员，每组 1 个", PURPLE, ["控制信箱（主机内存，映射给 GPU）", "本次调用的状态：谁出错了"]),
             ("SimpleResources、Ring 算法", "DeviceCollectiveRuntime 的成员", PURPLE, ["进度：对每个对端发到、收到第几条", "计划：前驱、后继、epoch"])]
    cw = (FW - 3 * 16) / 4
    for k, (nm, own, c, lines) in enumerate(cards):
        x = X0 + k * (cw + 16)
        f.rect(x, y, cw, 104, stroke=c, fill="#ffffff", rx=8)
        f.text(x + 14, y + 26, nm, size=14, fill=c, bold=True)
        f.text(x + 14, y + 46, own, size=12, fill=MUTED)
        for i, ln in enumerate(lines):
            f.text(x + 14, y + 70 + i * 20, ln, size=12)
    y += 140

    f.line([(X0, y - 18), (W - 40, y - 18)], LINE)
    f.text(X0, y + 8, "③ 收和发怎么分：工作区只用来收，暂存区只用来发，两块的切法完全一样", size=16, bold=True)
    y += 30
    colw, colg = 420, 70
    names = ["rank 0（我的前驱）", "rank 1（我）", "rank 2（我的后继）"]
    cellw = colw / 5
    ys, yr = y + 30, y + 150

    def bar(x, yy, kind, c):
        f.text(x + colw, yy - 8, kind, size=13, fill=c, anchor="end", bold=True)
        for k, t in enumerate(("通道 0", "通道 1", "通道 2", "…", "通道 31")):
            if k == 1:
                for sl in range(2):
                    f.rect(x + cellw + sl * (cellw / 2), yy, cellw / 2 - 3, 40, stroke=c, fill=SOFT[c], rx=4)
                    f.text(x + cellw + sl * (cellw / 2) + (cellw / 2 - 3) / 2, yy + 25, "槽 %d" % sl, size=12, fill=c,
                           anchor="middle", bold=True)
            else:
                f.rect(x + k * cellw, yy, cellw - 3, 40, stroke=LINE, fill=GREY, rx=4)
                f.text(x + k * cellw + (cellw - 3) / 2, yy + 25, t, size=12, fill=MUTED, anchor="middle")

    xs = [X0 + k * (colw + colg) for k in range(3)]
    for k, x in enumerate(xs):
        f.text(x, y + 2, names[k], size=15, bold=True)
        bar(x, ys, "暂存区（发）", ORANGE)
        bar(x, yr, "工作区（收）", GREEN)
    for k in range(2):
        x1 = xs[k] + cellw + cellw / 4 + 8
        x2 = xs[k + 1] + cellw + cellw / 4 - 8
        lv = ys + 54 + k * 16
        f.arrow([(x1, ys + 40), (x1, lv), (x2, lv), (x2, yr)], ORANGE)
        f.text(x1 + 14, lv - 6 if k == 0 else lv + 16, "rank %d 的网卡：RDMA WRITE，写到后继的同一个位置" % k, size=12,
               fill=ORANGE, bold=True)
    xl = xs[2] + cellw + cellw / 4 + 8
    f.arrow([(xl, ys + 40), (xl, ys + 54), (xs[2] + colw, ys + 54)], ORANGE)
    f.text(xs[2] + colw - 4, ys + 74, "写到 rank 3 的工作区", size=12, fill=ORANGE, anchor="end")
    x0_ = xs[0] + cellw + cellw / 4 - 8
    f.arrow([(xs[0] - 2, yr - 26), (x0_, yr - 26), (x0_, yr)], ORANGE)
    f.text(xs[0] + 2, yr - 32, "rank 3 写来", size=12, fill=ORANGE)
    y = yr + 66
    for t in ("发：把算好的一片写进自己暂存区的「通道 c · 槽 s」，网卡把它送到后继工作区的同一个位置。",
              "收：前驱的数据落在我工作区的「通道 c · 槽 s」，我从这里读出来归约。读和写是两块不同的显存，互不干扰。",
              "环上每个 rank 只有一个前驱，所以工作区的每个位置只有一个人会写，不需要再按 rank 分格子。",
              "通道：一个线程块管一个通道，各自负责张量的一段。通道数按数据量定，最多 32；每个通道分到 32 MiB ÷ 通道数，再对半分成两个槽，每槽最多 512 KiB。"):
        y = para(f, X0, y, t, FW, size=14, gap=22) + 2
    y += 22

    f.text(X0, y, "④ 传输信号：在我的显存里，由邻居的网卡来加。每个（通道，对端）一组，每个 8 字节", size=16, bold=True)
    y += 14
    sig = [("到了 × 2（每个槽 1 个）", "前驱的网卡加 1", "它往这个槽写完了一片", GREEN),
           ("读完了 × 2（每个槽 1 个）", "后继的网卡加 1", "我发给它的那一片，它读完了，这个槽可以再写", PURPLE),
           ("缓冲就绪 × 1", "后继的网卡加 1", "每次 all_reduce 开始时：它准备好收了", MUTED)]
    sw_ = (FW - 2 * 16) / 3
    for k, (nm, who, why, c) in enumerate(sig):
        x = X0 + k * (sw_ + 16)
        f.rect(x, y, sw_, 78, stroke=c, fill=SOFT[c] if c != MUTED else GREY, rx=6)
        f.text(x + sw_ / 2, y + 24, nm, size=14, fill=c, anchor="middle", bold=True)
        f.text(x + sw_ / 2, y + 46, who, size=13, anchor="middle", bold=True)
        f.text(x + sw_ / 2, y + 65, why, size=12, fill=MUTED, anchor="middle")
    y += 106
    y = para(f, X0, y, "代码：两大块显存和大小（src/mooncake_communicator.cpp:45–55、252–280）；从里面切（src/device_comm/"
             "device_collective/device_collective_workspace.cpp:22–54、device_collective.cpp:102–106、"
             "…/protocols/simple/simple_resources.cpp:28–40）；通道和槽的偏移（include/device_comm/device_collective/"
             "protocols/simple/simple_primitives.cuh:17–30、343–353、simple_types.cuh:15–29）；信号布局（simple_types.cuh:47–151）；"
             "通道数（…/algorithms/ring/ring_all_reduce.cu:20–39）；QP 数（…/rdma_route/rdma_route.cpp:15–21）。“不用按 rank 分格子”"
             "的原因是我的理解。这几样绑定初始化时的当前 GPU。", FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- allocation sequence

def fig_alloc():
    f = Fig("pgi_alloc", W, 100, "内存是什么时候、由谁分配的",
            "从进程启动到第一次 all_reduce 之前。例子：world 容量 5，组的容量 5。每个进程都各做一遍。")
    lanes = [("MooncakePGContext", "每个进程一次", BLUE, 40, 300),
             ("DeviceTransferService + RdmaRoute", "两大块显存和 QP 都归它", GREEN, 370, 380),
             ("MooncakeCommunicator", "每建一个组一次", PURPLE, 780, 280),
             ("DeviceCollectiveRuntime", "含 SimpleResources、Ring 算法", PURPLE, 1090, 350)]
    top = 110
    rows = [
        "阶段一：进程启动，Context 初始化。每个进程一次",
        [(0, "1  建 DeviceTransferService", ["对端可写 96 MiB，本机暂存 32 MiB", "暂存只记下大小，先不分配"], 1),
         (1, "2  分配对端可写区域", ["一整块 96 MiB 显存"], None)],
        [(1, "3  加载 RDMA 路由（RdmaRoute::create）", ["IBGDA：控制缓冲区 + 40 个 QP", "（world 容量 5 × 每个 rank 8 个）"], None)],
        [(1, "4  把 96 MiB 注册给网卡", ["得到 rkey；对端凭它写这块显存"], None)],
        [(1, "5  几块小内存", ["路由表和句柄（显存）、路由表的主机副本", "暂停信箱（主机内存，映射给 GPU）"], None)],
        [(0, "6  建 DeviceCollectiveWorkspace", ["要 32 MiB 的工作区"], 1),
         (1, "7  从 96 MiB 里切 32 MiB", ["= 工作区，所有组共用"], None)],
        [(0, "8  连 Coordinator：registerAgent", ["带上区域的地址和大小、rkey、QP 号", "和工作区在区域里的偏移、大小"], None)],
        "阶段二：建组，MooncakeCommunicator::initialize()。每个组一次",
        [(2, "9  建 DeviceCollectiveRuntime", ["把 Context 的传输服务、工作区", "和 StrongStream 传进去"], 3),
         (3, "运行时开始建自己的东西", ["下面 10–16 都在它的 create() 里"], None)],
        [(3, "10  要视图号信号", ["组容量 5 × 8 字节 = 40 字节"], 1),
         (1, "11  从 96 MiB 里切 40 字节", ["初值写成“无效 epoch”"], None)],
        [(3, "12  自己分配两小块", ["本次调用的状态（显存）", "控制信箱（主机内存，映射给 GPU）"], None)],
        [(3, "13  SimpleResources：要传输信号", ["32 通道 × 5 × (1 + 2 + 2) = 800 个", "× 8 字节 = 6400 字节"], 1),
         (1, "14  从 96 MiB 里切 6400 字节", ["清零"], None)],
        [(3, "15  SimpleResources：自己分配", ["进度：32 × 5 × 24 字节 = 3840 字节（显存）", "对端信号位置的表（显存）"], None)],
        [(3, "16  Ring 算法：自己分配", ["Ring 状态（显存），计划就放在里面"], None)],
        [(2, "17  发布本组的端点", ["两段信号在区域里的偏移", "→ publishLocalEndpoint → GroupView"], None)],
        "阶段三：第一次算出带邻居的 Ring 计划（applyGroupView）。整个进程只做一次",
        [(3, "18  算计划时发现要暂存区", ["后继走 RDMA，它的显存不能直接寻址", "发之前要先把数据写进本机暂存区"], 1),
         (1, "19  分配本机暂存区域 32 MiB", ["注册给网卡；暂停 kernel，重发句柄和路由表，放行"], None)],
        [(1, "20  从里面切 32 MiB = 暂存区", ["之后所有组复用"], None)],
    ]
    rh = 78
    bottom = top + 62 + sum(46 if isinstance(r, str) else rh for r in rows)
    L = lanes_header(f, lanes, top, bottom)
    y = top + 66
    for row in rows:
        if isinstance(row, str):
            f.rect(X0, y, FW, 34, stroke=ORANGE, fill=SOFT[ORANGE], rx=8)
            f.text(X0 + 16, y + 23, row, size=14, fill=ORANGE, bold=True)
            y += 46
            continue
        for lane, hd, lines, to in row:
            lx, lw, lc = L[lane]
            f.box(lx, y, lw, rh - 12, hd, lines, color=lc, head_size=14, line_size=12)
            if to is not None:
                tx, tw, _ = L[to]
                p1, p2 = ((lx + lw, y + 33), (tx, y + 33)) if tx > lx else ((lx, y + 33), (tx + tw, y + 33))
                f.arrow([p1, p2], lc)
        y += rh
    y = bottom + 34
    y = para(f, X0, y, "结果：对端可写的 96 MiB = 工作区 32 MiB + 每个组两段信号（这个例子是 40 + 6400 字节）+ 还没用的；"
             "本机暂存的 32 MiB 整块就是暂存区。大块显存都由 DeviceTransferService 分配并注册，其他对象只从里面切。", FW, size=15, gap=24)
    y = para(f, X0, y, "对端怎么知道往哪写：第 8 步把区域和工作区的位置告诉 Coordinator（进程级）；第 17 步把这个组的两段信号的偏移放进 GroupView（组级）。"
             "“显存”指普通的 cudaMalloc，不注册给网卡，对端写不到。", FW, size=14, gap=22)
    y = para(f, X0, y, "没画的：同一个 initialize() 里还会分配 legacy 路径的收发缓冲和 P2PProxy；第 16 步前后还会建 Tree、twoshot 算法的状态；"
             "RdmaRoute 另有一块 8 字节的显存也注册给了网卡。IBGDA 内部怎么把队列映射给 GPU 在 Transfer Engine 里，只看了接口。",
             FW, size=14, fill=MUTED, gap=22)
    y = para(f, X0, y + 2, "代码：大小（src/mooncake_communicator.cpp:45–55）；阶段一（src/mooncake_communicator.cpp:252–280、"
             "src/device_comm/device_transfer/transfer_service.cpp:89–170、197–237、…/rdma_route/rdma_route.cpp:15–21、84–114、124–132、"
             "src/device_comm/device_collective/device_collective_workspace.cpp:23–41、src/control_plane/agent_host.cpp:588–597）；"
             "阶段二（src/mooncake_communicator.cpp:577–596、711–714、807、src/device_comm/device_collective/device_collective.cpp:86–173、"
             "…/protocols/simple/simple_resources.cpp:27–62、include/…/simple_types.cuh:47–80、…/algorithms/ring/ring_all_reduce.cpp:11–35）；"
             "阶段三（…/algorithms/ring/ring_all_reduce.cpp:54–84、…/simple_resources.cpp:127–141、device_collective_workspace.cpp:47–55、"
             "transfer_service.cpp:365–382、660–677）。上游 3c1cfbf6。", FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- ring

def fig_ring():
    f = Fig("pgi_ring", W, 100, "Ring：数据怎么在环上算出 10",
            "rank 0–3 各出 1、2、3、4。张量切成 4 份，这里跟着第 0 份走；另外 3 份同时在转，只是起点不同。")
    y = 128
    f.text(X0, y, "① 第 0 份走的路：先沿环传 3 次加起来，再传 3 次发下去", size=16, bold=True)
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
           ("写 WQE，敲 doorbell", "RDMA WRITE 数据 + “到了”加 1，不等完成（队列满了才等）")]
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
    y = para(f, X0, y, "两个槽轮流用：对同一个对端的第 n 次传输用槽 n % 2，收的人等这个槽的“到了”数到 n / 2 + 1。"
             "n 跨 all_reduce 一直往上数，换视图或故障恢复时才清零。所以发的人最多领先收的人两次；"
             "收的人没读完，发的人就停在第一步。", FW, size=15, gap=24)
    y = para(f, X0, y + 2, "代码：Ring 的 7 步（src/device_comm/device_collective/algorithms/ring/ring_all_reduce.cu:132–179）；"
             "收发原语（include/device_comm/device_collective/protocols/simple/simple_primitives.cuh:103–207、355–379）；"
             "等信号（include/device_comm/device_transfer/transfer_lane.cuh:182–215）。", FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 14)


# ---------------------------------------------------------------- view change

def fig_view():
    f = Fig("pgi_view", W, 100, "epoch 6 的视图怎么进到 kernel 里",
            "接着上一张图：rank 3 被激活。每个 rank 的设备运行时把视图变成一份 Ring 计划，kernel 在下一次 all_reduce 开头换上。")
    y = 128
    f.text(X0, y, "① Ring 怎么变：按座位号排一圈，只算 Active 的 rank", size=16, bold=True)
    y += 18

    def ring(x, title, ranks, c, new=None):
        f.text(x, y + 14, title, size=14, fill=c, bold=True)
        bw, gap = 96, 34
        for k, r in enumerate(ranks):
            xx = x + k * (bw + gap)
            hot = r == new
            f.rect(xx, y + 26, bw, 40, stroke=c, fill=SOFT[c], rx=8, sw=3 if hot else 1.8)
            f.text(xx + bw / 2, y + 52, "rank %d" % r, size=14, fill=c, anchor="middle", bold=True)
            if k:
                f.arrow([(xx - gap, y + 46), (xx, y + 46)], c)
        x_last = x + (len(ranks) - 1) * (bw + gap) + bw / 2
        f.arrow([(x_last, y + 66), (x_last, y + 88), (x + bw / 2, y + 88), (x + bw / 2, y + 66)], c)
        f.text((x + bw / 2 + x_last) / 2, y + 106, "最后一个的后继是第一个", size=12, fill=MUTED, anchor="middle")

    ring(X0, "epoch 5：rank 0、1、2", [0, 1, 2], MUTED)
    ring(X0 + 620, "epoch 6：rank 0、1、2、3", [0, 1, 2, 3], GREEN, new=3)
    y += 132
    cw4 = (FW - 3 * 16) / 4
    cards = [("rank 0", "前驱：rank 2 → rank 3", "后继：rank 1（不变）", GREEN),
             ("rank 1", "前驱：rank 0（不变）", "后继：rank 2（不变）", MUTED),
             ("rank 2", "前驱：rank 1（不变）", "后继：rank 0 → rank 3", GREEN),
             ("rank 3", "epoch 5 时只有自己", "现在前驱：rank 2，后继：rank 0", GREEN)]
    for k, (nm, l1, l2, c) in enumerate(cards):
        x = X0 + k * (cw4 + 16)
        f.rect(x, y, cw4, 76, stroke=c if c != MUTED else LINE, fill="#ffffff", rx=8)
        f.text(x + 14, y + 24, nm, size=14, fill=c if c != MUTED else INK, bold=True)
        f.text(x + 14, y + 46, l1, size=13)
        f.text(x + 14, y + 66, l2, size=13)
    y += 96
    y = para(f, X0, y, "每个 rank 只从前驱收、往后继发。rank 1 的邻居没变，但它也要换计划：计划里带着视图的 epoch。", FW, size=14, gap=22)
    y += 16

    f.line([(X0, y - 10), (W - 40, y - 10)], LINE)
    f.text(X0, y + 16, "② 以 rank 2 为例：主机算计划，放进信箱；kernel 在开头取出来换上", size=16, bold=True)
    top = y + 34
    lanes = [("主机：Agent 的执行线程", "在 applyGroupState() 里，调 applyGroupView()", BLUE, 40, 500),
             ("控制信箱", "每组 1 个；主机内存，映射给 GPU", PURPLE, 590, 300),
             ("GPU：下一个 all_reduce 的 kernel", "排在用户的流上", GREEN, 940, 500)]
    L = lanes_header(f, lanes, top, top + 52 + 4 * 80 + 10)
    step, link = make_step(f, L), make_link(f, L)
    y = top + 70
    step(0, y, "1  挑出 Active 的 rank", ["视图 6：rank 0、1、2、3", "rank 2 在其中排第 2 个（从 0 数）"], h=68)
    y5 = step(2, y, "5  最先到的线程块取出更新", ["其他线程块等它做完", "照更新里的顺序写进显存：先清零，后计划"], h=68)
    y += 80
    step(0, y, "2  算 Ring 计划", ["view_epoch = 6，participant_count = 4", "前驱 rank 1，后继 rank 3"], h=68)
    step(2, y, "6  把 6 写给前驱和后继", ["写到 rank 1、rank 3 显存里的视图号信号", "8 字节的 RDMA WRITE，等写完成"], h=68)
    y += 80
    step(0, y, "3  打包成一次更新", ["对端信号的位置 + 传输信号清零", "+ 每个对端的进度清零 + 新计划"], h=68)
    step(2, y, "7  等 rank 1、rank 3 写来的视图号", ["盯着自己显存里的两个信号，等到 6", "每个最多等 10 s"], h=68)
    y += 80
    y4 = step(0, y, "4  放进控制信箱，不等 kernel", ["接着发布 epoch、回 ViewUpdateAck", "上一份还没被取走，就被这一份替换"], h=68)
    step(2, y, "8  都是 6：开始传数据", ["写不过去、没等到、或写来的比 6 大：", "按那个 rank 出故障处理"], h=68)
    mx, mw, _ = L[1]
    f.rect(mx + 30, y4 - 30, mw - 60, 60, stroke=PURPLE, fill=SOFT[PURPLE], rx=8)
    f.text(mx + mw / 2, y4 - 6, "一份更新", size=14, fill=PURPLE, anchor="middle", bold=True)
    f.text(mx + mw / 2, y4 + 16, "epoch 6 的计划", size=12, anchor="middle")
    f.arrow([(L[0][0] + L[0][1], y4), (mx + 30, y4)], BLUE)
    f.arrow([(mx + mw - 30, y4 - 14), (mx + mw - 6, y4 - 14), (mx + mw - 6, y5), (L[2][0], y5)], GREEN)
    f.text(mx + mw - 14, (y4 + y5) / 2, "下一次 all_reduce", size=12, fill=GREEN, anchor="end", bold=True)
    f.text(mx + mw - 14, (y4 + y5) / 2 + 18, "开头来取", size=12, fill=GREEN, anchor="end", bold=True)
    y += 68 + 34
    y = para(f, X0, y, "主机从不直接改 kernel 正在用的数据，只往信箱里放；只有 kernel 在开头换，而同一个 Context 里同一时刻只有一个 all_reduce kernel。"
             "所以计划不会换到一半。", FW, size=14, gap=22)
    y = para(f, X0, y, "第 6–8 步每次 all_reduce 都做，不只是换计划的那一次。两个 rank 换计划的时刻不一样：一边已经是 6、另一边还是 5，"
             "已经是 6 的那边最多等 10 s，等对方也写来 6；还是 5 的那边如果看到 6，按故障处理。", FW, size=14, gap=22)
    y += 18

    f.line([(X0, y - 10), (W - 40, y - 10)], LINE)
    f.text(X0, y + 16, "③ 前面几版视图各换了什么计划", size=16, bold=True)
    y += 34
    tx = [X0, X0 + 150, X0 + 790]
    for x, t in zip(tx, ("视图", "rank 0、1、2 的计划", "rank 3 的计划")):
        f.text(x, y, t, size=13, fill=MUTED, bold=True)
    y += 10
    for nm, a1, a2, b1, b2 in [
            ("epoch 3、4、5", "Ring 不变：3 个人，rank 0 → 1 → 2 → 0", "但每一版都重发计划：view_epoch 跟着变，信号和进度清零",
             "只有自己：participant_count = 1", "all_reduce 把输入拷到输出；不和任何人对视图号"),
            ("epoch 6", "4 个人，rank 0 → 1 → 2 → 3 → 0", "view_epoch = 6，信号和进度清零",
             "4 个人，前驱 rank 2，后继 rank 0", "view_epoch = 6，信号和进度清零")]:
        f.rect(X0, y, FW, 58, stroke=LINE, fill="#ffffff", rx=8)
        f.text(tx[0] + 14, y + 35, nm, size=14, bold=True)
        f.text(tx[1], y + 24, a1, size=13, bold=True)
        f.text(tx[1], y + 45, a2, size=13)
        f.text(tx[2], y + 24, b1, size=13, bold=True)
        f.text(tx[2], y + 45, b2, size=13)
        y += 66
    y += 12
    y = para(f, X0, y, "rank 3 在激活前后用的是同一个 kernel，变的只是它读到的计划。", FW, size=14, gap=22)
    y += 18

    f.line([(X0, y - 10), (W - 40, y - 10)], LINE)
    f.text(X0, y + 16, "④ 前提：到 rank 3 的 RDMA 连接在这之前已经装好（进程级的事，不在 GroupView 里）", size=16, bold=True)
    y += 30
    steps = [("注册 Agent", ["带上设备传输端点：显存区域", "的地址和大小、各路由的连接信息"], "rank 3 的进程启动时"),
             ("出一份端点快照", ["所有没掉线的 rank 的端点", "带版本号，推给它们"], "Coordinator"),
             ("让 kernel 停一下", ["正在跑的等它跑完", "新来的停在入口"], "每个 rank 的 Agent"),
             ("连 QP，换路由表", ["按快照连上到 rank 3 的 QP", "然后放行 kernel"], "同上"),
             ("回执", ["都回执了，rank 3 的", "设备链路才算通"], "同上 → Coordinator")]
    n = len(steps)
    gap = 24
    bw = (FW - (n - 1) * gap) / n
    for k, (hd, lines, who) in enumerate(steps):
        x = X0 + k * (bw + gap)
        f.text(x + bw / 2, y + 14, who, size=12, fill=MUTED, anchor="middle")
        f.box(x, y + 22, bw, 80, hd, lines, color=ORANGE, head_size=14, line_size=12)
        if k:
            f.arrow([(x - gap, y + 62), (x, y + 62)], MUTED)
    y += 126
    y = para(f, X0, y, "这是上一张图里 epoch 6 能被批准的条件之一：设备链路没装好的 rank 不算和别人互通。20 s 内没回执的 rank 按掉线处理。", FW, size=14,
             gap=22)
    y = para(f, X0, y + 2, "代码：applyGroupView、挑 Active 的 rank、打包发布（src/device_comm/device_collective/device_collective.cpp:232–262、406–467、469–528）；"
             "算 Ring 计划（…/algorithms/ring/ring_all_reduce.cpp:54–84）；清零（…/protocols/simple/simple_resources.cpp:143–152）；"
             "kernel 开头取更新、对视图号（include/device_comm/device_collective/device_collective_kernel.cuh:86–102、38–84）；"
             "信箱的替换规则（include/device_comm/device_utils/h2d_request_slot_types.h:17–39）；"
             "端点快照和设备链路（src/control_plane/coordinator.cpp:1021–1098）；装端点（src/device_comm/device_transfer/transfer_service.cpp:679–723）。",
             FW, size=13, fill=MUTED, gap=20)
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
    step(0, y, "② 记下出错的 rank", ["先发现的线程块记下 rank 3（只记一个）", "没有广播中止：其他线程块跑完或各自超时"])
    y += 76
    y3 = step(0, y, "③ 最后一个线程块收尾", ["把发了一半的 RDMA 排空（逐个 QP，每个最多 5 s）", "故障报告写进控制信箱"])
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
    y6 = step(1, y, "⑥ syncAfterFailure()", ["等 Coordinator 的裁决", "这一步可以关掉，那样成员表不变"])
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
             ("恢复线程出错", ["问控制面失败有兜底：计划作废，kernel 退出，", "之后的 all_reduce 报“计划未就绪”。", "发布更新失败或抛异常：kernel 永远停在 GPU 上。"], RED)]
    for k, (hd, lines, c) in enumerate(notes):
        x = X0 + k * (cw3 + 24)
        f.rect(x, y, cw3, 112, stroke=c if c != INK else LINE, fill="#ffffff", rx=10)
        f.text(x + 16, y + 28, hd, size=15, fill=c, bold=True)
        for i, ln in enumerate(lines):
            f.text(x + 16, y + 54 + i * 22, ln, size=13)
    y += 140
    y = para(f, X0, y, "代码：kernel 里的收尾和等待（include/device_comm/device_collective/device_collective_kernel.cuh:"
             "144–213）；恢复线程（src/device_comm/device_collective/device_collective_recovery.cpp:23–84）；"
             "回调：上报 + syncAfterFailure（src/mooncake_communicator.cpp:735–764）；钉住的更新"
             "（src/device_comm/device_collective/device_collective.cpp:534–568）；排空 QP"
             "（include/device_comm/device_transfer/routes/rdma_route/rdma_route.cuh:193–223）。", FW, size=13,
             fill=MUTED, gap=20)
    finish(f, y - 14)


FIGS = [fig_task, fig_memory, fig_alloc, fig_ring, fig_view, fig_failure]

if __name__ == "__main__":
    for old in OUT.glob("pgi_*.svg"):
        old.unlink()
    for fn in FIGS:
        fn()
    print("\n".join(sorted(p.name for p in OUT.glob("pgi_*.svg"))))
