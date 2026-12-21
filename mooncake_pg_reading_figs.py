"""Generate the SVG figures used by mooncake_pg_reading.md.

Usage: python3 mooncake_pg_reading_figs.py   (no dependencies; writes pgr_*.svg next to this file)
"""

from pathlib import Path

OUT = Path(__file__).parent / "figures" / "pgreading"
FONT = "'Noto Sans CJK SC','Microsoft YaHei','PingFang SC','WenQuanYi Zen Hei',sans-serif"

INK, MUTED, LINE = "#1f2937", "#6b7280", "#d1d5db"
BLUE, GREEN, ORANGE, RED, PURPLE = "#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed"
SOFT = {
    BLUE: "#eff6ff", GREEN: "#ecfdf5", ORANGE: "#fffbeb", RED: "#fef2f2",
    PURPLE: "#f5f3ff", MUTED: "#f9fafb", INK: "#f9fafb",
}


class Fig:
    def __init__(self, name, w, h, title, desc):
        self.name, self.w, self.h = name, w, h
        self.parts = []
        self.title, self.desc = title, desc
        self.text(40, 50, title, size=26, bold=True)
        self.text(40, 82, desc, size=17, fill=MUTED)

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=17, fill=INK, anchor="start", bold=False):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        weight = "bold" if bold else "normal"
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def rect(self, x, y, w, h, stroke=LINE, fill="#ffffff", dash=False, rx=12, sw=1.8):
        d = ' stroke-dasharray="6 5"' if dash else ""
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st}{d}/>')

    def box(self, x, y, w, h, head, lines=(), color=INK, fill="#ffffff", dash=False,
            head_size=18, line_size=15, align="middle"):
        """A rounded box with a bold heading and optional body lines, vertically centred."""
        self.rect(x, y, w, h, stroke=color, fill=fill, dash=dash)
        gap = line_size + 8
        total = head_size + len(lines) * gap
        ty = y + (h - total) / 2 + head_size - 2
        tx = x + w / 2 if align == "middle" else x + 14
        self.text(tx, ty, head, size=head_size, fill=color, anchor=align, bold=True)
        for i, ln in enumerate(lines):
            self.text(tx, ty + (i + 1) * gap, ln, size=line_size, fill=INK, anchor=align)

    def arrow(self, pts, color=MUTED, dash=False, both=False, sw=2.2):
        # Heads are drawn as polygons, not SVG markers: some renderers ignore marker orientation.
        def head(tip, back):
            (x, y), (bx, by) = tip, back
            d = ((x - bx) ** 2 + (y - by) ** 2) ** 0.5 or 1
            ux, uy = (x - bx) / d, (y - by) / d
            ax, ay = x - ux * 11, y - uy * 11
            self.add(f'<polygon points="{x:.1f},{y:.1f} {ax - uy * 5:.1f},{ay + ux * 5:.1f} '
                     f'{ax + uy * 5:.1f},{ay - ux * 5:.1f}" fill="{color}"/>')
            return (x - ux * 8, y - uy * 8)

        pts = list(pts)
        end = head(pts[-1], pts[-2])
        start = head(pts[0], pts[1]) if both else pts[0]
        pts = [start] + pts[1:-1] + [end]
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        da = ' stroke-dasharray="7 5"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
                 f'stroke-linejoin="round"{da}/>')

    def line(self, pts, color=LINE, dash=False, sw=1.8):
        d = "M" + " L".join(f"{x} {y}" for x, y in pts)
        da = ' stroke-dasharray="6 5"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da}/>')

    def seat(self, x, y, value, state="on", label=None, w=86, h=56):
        color, fill = {
            "on": (GREEN, SOFT[GREEN]), "off": (MUTED, "#f3f4f6"),
            "bad": (RED, SOFT[RED]), "new": (GREEN, SOFT[GREEN]),
        }[state]
        stroke = LINE if state == "off" else color
        self.rect(x, y, w, h, stroke=stroke, fill=fill, sw=3.2 if state == "new" else 1.8)
        self.text(x + w / 2, y + h / 2 + 9, str(value), size=26, fill=color, anchor="middle", bold=True)
        if label:
            self.text(x + w / 2, y - 12, label, size=15, fill=MUTED, anchor="middle")

    def save(self):
        markers = "".join(
            f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'
            for c in (MUTED, BLUE, GREEN, ORANGE, RED, PURPLE))
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" role="img" '
                f'aria-labelledby="title desc">\n<title id="title">{self.title}</title>\n'
                f'<desc id="desc">{self.desc}</desc>\n<defs>{markers}</defs>\n'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n')
        (OUT / f"{self.name}.svg").write_text(head + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")


def fig_seats():
    f = Fig("pgr_seats", 1280, 760, "贯穿全文的例子：一个组的六个阶段",
            "容量 5 的组，rank 0–3 建组，每个 rank 给 all_reduce 贡献 rank + 1。座位固定，变的只是 active_ranks 这张掩码。")
    rows = [
        ("① 初始", "4 个 rank 入座，留 1 个空位", [1, 1, 1, 1, 0], ["on", "on", "on", "on", "off"],
         "10", GREEN, "1 + 2 + 3 + 4"),
        ("② 故障", "rank 3 进程退出，成员表还没改", [1, 1, 1, 1, 0], ["on", "on", "on", "bad", "off"],
         "6，作废", RED, "等不到 rank 3，传输失败"),
        ("③ 摘除", "Coordinator 摘掉 rank 3，座位还在", [1, 1, 1, 0, 0], ["on", "on", "on", "off", "off"],
         "6", GREEN, "1 + 2 + 3"),
        ("④ 接回", "替换进程坐回 rank 3", [1, 1, 1, 1, 0], ["on", "on", "on", "new", "off"],
         "10", GREEN, "1 + 2 + 3 + 4"),
        ("⑤ 扩容", "新进程占用预留的 rank 4", [1, 1, 1, 1, 1], ["on", "on", "on", "on", "new"],
         "15", GREEN, "1 + 2 + 3 + 4 + 5"),
        ("⑥ 缩容", "rank 4 主动离开", [1, 1, 1, 1, 0], ["on", "on", "on", "on", "off"],
         "10", GREEN, "1 + 2 + 3 + 4"),
    ]
    x0, step = 380, 100
    f.text(940, 136, "all_reduce 结果", size=15, fill=MUTED)
    for r, (head, sub, vals, seats, res, rc, how) in enumerate(rows):
        y = 160 + r * 90
        f.text(40, y + 26, head, size=20, bold=True)
        f.text(40, y + 52, sub, size=15, fill=MUTED)
        for i, (v, st) in enumerate(zip(vals, seats)):
            f.seat(x0 + i * step, y, v, st, label=f"rank {i}" if r == 0 else None)
        f.text(940, y + 28, res, size=22, fill=rc, bold=True)
        f.text(940, y + 52, how, size=14, fill=MUTED)
    f.line([(40, 706), (1240, 706)])
    f.text(40, 736, "后面每一章讲的都是这六步里的某一步。讲局部机制时只画其中两个 rank（一般是 rank 0 和 rank 3）。",
           size=16, fill=MUTED)
    f.save()


def fig_roles():
    f = Fig("pgr_roles", 1280, 828, "每个进程里有什么，谁和谁说话",
            "画了例子里的 rank 0–2（rank 3 和 rank 1、2 相同）。每个进程的内部结构相同，只有 rank 0 多一个 Coordinator。")
    px = [40, 450, 860]
    pw = 380
    for i, x in enumerate(px):
        f.rect(x, 108, pw, 560, stroke=LINE, fill="#f9fafb")
        f.text(x + 20, 138, f"rank {i} 进程", size=19, bold=True)
        if i == 0:
            f.box(x + 20, 154, 340, 66, "Coordinator（全局唯一）", ["裁决成员，下发 GroupView"],
                  color=ORANGE, fill=SOFT[ORANGE])
        else:
            f.text(x + pw - 20, 138, "没有 Coordinator", size=15, fill=MUTED, anchor="end")
        # control plane
        f.box(x + 50, 270, 160, 70, "Agent", ["注册、心跳、上报"], color=BLUE, fill=SOFT[BLUE])
        f.box(x + 230, 270, 130, 70, "LinkManager", ["探测链路"], color=BLUE, fill="#ffffff",
              head_size=16)
        f.arrow([(x + 230, 305), (x + 214, 305)], BLUE)
        # communicator
        f.box(x + 50, 376, 310, 70, "Communicator", ["接 PyTorch 调用，持有 active_ranks"],
              color=INK)
        f.arrow([(x + 135, 340), (x + 135, 372)], BLUE)
        f.text(x + 145, 362, "应用视图", size=14, fill=BLUE)
        # data plane
        f.box(x + 50, 482, 148, 70, "Worker", ["集合通信"], color=GREEN, fill=SOFT[GREEN])
        f.box(x + 212, 482, 148, 70, "P2P Proxy", ["send / recv"], color=GREEN, fill=SOFT[GREEN])
        f.arrow([(x + 124, 446), (x + 124, 478)], MUTED)
        f.arrow([(x + 286, 446), (x + 286, 478)], MUTED)
        f.text(x + 205, 468, "任务", size=14, fill=MUTED, anchor="middle")
        f.box(x + 50, 588, 310, 56, "Transfer Engine（RDMA）", color=GREEN, head_size=17)
        f.arrow([(x + 124, 552), (x + 124, 584)], GREEN)
        f.arrow([(x + 286, 552), (x + 286, 584)], GREEN)
        # failure evidence: worker -> agent, along the left edge
        f.arrow([(x + 50, 517), (x + 26, 517), (x + 26, 305), (x + 46, 305)], RED)

    # Agent <-> Coordinator
    f.arrow([(145, 270), (145, 224)], BLUE, both=True)
    f.arrow([(545, 270), (545, 198), (404, 198)], BLUE, both=True)
    f.arrow([(955, 270), (955, 176), (404, 176)], BLUE, both=True)
    f.text(640, 166, "RPC：上行 注册、心跳（1 秒）、链路报告", size=15, fill=BLUE, anchor="middle")
    f.text(560, 226, "下行 GroupView（成员视图）", size=15, fill=BLUE)

    # TE <-> TE
    f.arrow([(400, 616), (500, 616)], GREEN, both=True)
    f.arrow([(810, 616), (910, 616)], GREEN, both=True)
    f.arrow([(245, 644), (245, 690), (1065, 690), (1065, 644)], GREEN, both=True)
    f.text(655, 716, "数据直接写进对端注册好的缓冲区，不经过 Coordinator", size=16, fill=GREEN,
           anchor="middle")

    f.rect(40, 738, 14, 14, stroke=None, fill=BLUE, rx=3)
    f.text(62, 751, "控制面：决定谁在组里，走 RPC，秒级", size=15)
    f.rect(400, 738, 14, 14, stroke=None, fill=GREEN, rx=3)
    f.text(422, 751, "数据面：把数据送到，不做成员决定", size=15)
    f.rect(740, 738, 14, 14, stroke=None, fill=RED, rx=3)
    f.text(762, 751, "失败观察：Worker 和 P2P Proxy 只上报，不改成员", size=15)
    f.text(40, 782, "Communicator 每个组一个；Agent、LinkManager、Transfer Engine 每个 Context 一个；Worker 每设备一个。",
           size=15, fill=MUTED)
    f.text(40, 810, "图里是角色名。对应的类：Coordinator = CoordinatorHost，Agent = AgentHost，Communicator = MooncakeCommunicator，Worker = MooncakeWorker，P2P Proxy = P2PProxy。",
           size=15, fill=MUTED)
    f.save()


def fig_states():
    f = Fig("pgr_states", 1280, 750, "Coordinator 手里的两套状态",
            "两套状态互相独立。被激活时必须是 Healthy；集合通信要求自己是 Active；默认配置下不 Healthy 的 Active 成员会被自动摘除。")
    bx = [150, 520, 890]
    bw, bh = 240, 78

    def panel(y, color, head, sub, names, notes, fwd, back, back_from_all=None):
        f.rect(40, y, 1200, 220, stroke=None, fill=SOFT[color])
        f.text(64, y + 36, head, size=20, fill=color, bold=True)
        f.text(64 + len(head) * 20 + 60, y + 36, sub, size=16, fill=MUTED)
        by = y + 62
        for i, (n, note) in enumerate(zip(names, notes)):
            f.box(bx[i], by, bw, bh, n, [note], color=color, line_size=14)
        for i, lab in enumerate(fwd):
            x1, x2 = bx[i] + bw, bx[i + 1]
            f.arrow([(x1 + 4, by + 28), (x2 - 4, by + 28)], color)
            f.text((x1 + x2) / 2, by + 18, lab, size=14, fill=color, anchor="middle")
        return by

    by = panel(110, BLUE, "进程状态 RankState", "和组无关：这个进程能不能通信",
               ["Offline", "Synced", "Healthy"],
               ["没有可用的 Agent 会话", "Agent 已连上，链路还不够", "和其他健康 rank 双向连通"],
               ["Agent 注册", "链路互通"], None)
    f.arrow([(bx[2] - 4, by + 56), (bx[1] + bw + 4, by + 56)], MUTED)
    f.text((bx[1] + bw + bx[2]) / 2, by + 74, "链路变差", size=14, fill=MUTED, anchor="middle")
    f.arrow([(bx[2] + bw / 2, by + bh), (bx[2] + bw / 2, by + bh + 34), (bx[0] + bw / 2, by + bh + 34),
             (bx[0] + bw / 2, by + bh + 4)], RED)
    f.line([(bx[1] + bw / 2, by + bh), (bx[1] + bw / 2, by + bh + 34)], RED, sw=2.2)
    f.text((bx[0] + bx[1] + bw) / 2, by + bh + 56, "心跳 30 秒没到，或 Agent 会话断开", size=14,
           fill=RED, anchor="middle")

    by = panel(350, GREEN, "组成员状态 GroupMemberState", "每个组各一份：这个 rank 在这个组里的身份",
               ["Inactive", "AwaitingActivation", "Active"],
               ["已登记，还没准备好", "已调 join_group，等检查通过", "参与集合通信"],
               ["join_group", "activate_ranks"], None)
    f.arrow([(bx[2] + bw / 2, by + bh), (bx[2] + bw / 2, by + bh + 34), (bx[0] + bw / 2, by + bh + 34),
             (bx[0] + bw / 2, by + bh + 4)], RED)
    f.text((bx[0] + bx[2] + bw) / 2, by + bh + 56, "故障被摘除，或 deactivate_ranks 计划缩容", size=14,
           fill=RED, anchor="middle")
    f.text(1216, 386, "创始成员建组时直接是 Active", size=14, fill=MUTED, anchor="end")

    f.text(40, 612, "GroupView：Coordinator 每改一次成员状态就发一份，Agent 照着它改本地的 active_ranks，然后回确认", size=16, bold=True)
    f.rect(40, 628, 640, 84, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(56, 652, "GroupView", size=15, fill=ORANGE, bold=True)
    f.text(160, 652, "epoch = 7（每发一份加一，旧的会被丢弃）", size=14)
    for i, st in enumerate(("Active", "Active", "Active", "Inactive", "Active")):
        on = st == "Active"
        c = GREEN if on else MUTED
        f.rect(56 + i * 122, 666, 114, 32, stroke=c if on else LINE, fill="#ffffff", rx=6)
        f.text(56 + i * 122 + 57, 687, f"rank {i}：{st}", size=13, fill=c, anchor="middle")
    f.arrow([(680, 670), (800, 670)], BLUE)
    f.text(740, 660, "Agent 应用", size=13, fill=BLUE, anchor="middle")
    f.text(820, 652, "本地的 active_ranks", size=14, fill=MUTED)
    for i, v in enumerate((1, 1, 1, 0, 1)):
        c = GREEN if v else MUTED
        f.rect(820 + i * 62, 666, 54, 32, stroke=c if v else LINE, fill=SOFT[GREEN] if v else "#f3f4f6", rx=6)
        f.text(820 + i * 62 + 27, 688, str(v), size=16, fill=c, anchor="middle", bold=True)
    f.save()


def fig_allreduce():
    f = Fig("pgr_allreduce", 1280, 720, "一次 all_reduce：数据面怎么走",
            "例子里有 4 个活跃 rank，这里画 rank 0–2，而且只画 rank 1 发出去的数据；其余 rank 同时做同样的事。全程不经过 Coordinator。")
    px, pw = [40, 450, 860], 380
    rows_y = [262, 336, 410]
    for i, x in enumerate(px):
        f.rect(x, 108, pw, 432, stroke=LINE, fill="#f9fafb")
        f.text(x + 20, 138, f"rank {i} 进程", size=19, bold=True)
        f.box(x + 20, 154, 340, 50, "用户张量", color=INK, head_size=17)
        f.text(x + 20, 248, "已注册的缓冲区", size=14, fill=MUTED)
        for j, y in enumerate(rows_y):
            if j == i:
                f.box(x + 20, y, 280, 62, "发送区", ["自己的数据"], color=INK if i != 1 else GREEN,
                      fill="#ffffff", head_size=16, line_size=14)
            elif j == 1:
                f.box(x + 20, y, 280, 62, "接收格：来自 rank 1", ["数据已写入 · 标志已到"], color=GREEN,
                      fill=SOFT[GREEN], head_size=16, line_size=14)
            else:
                f.box(x + 20, y, 280, 62, f"接收格：来自 rank {j}", ["（同理，未画）"], color=MUTED,
                      fill="#ffffff", head_size=16, line_size=14)
        f.box(x + 20, 486, 340, 40, "Worker 线程驱动 ②③ 和 ④ 的等待", color=GREEN, fill=SOFT[GREEN], head_size=15)

    # rank 1: copy in via the right-hand channel, then write out to both neighbours
    f.arrow([(785, 204), (785, 352), (754, 352)], GREEN)
    f.text(797, 290, "①", size=16, fill=GREEN, bold=True)
    y_data, y_flag = 358, 382
    f.arrow([(470, y_data), (344, y_data)], GREEN, sw=2.6)
    f.arrow([(470, y_flag), (344, y_flag)], ORANGE, sw=2.6)
    f.arrow([(754, y_data + 12), (876, y_data + 12)], GREEN, sw=2.6)
    f.arrow([(754, y_flag + 6), (876, y_flag + 6)], ORANGE, sw=2.6)
    f.text(407, 348, "② 数据", size=14, fill=GREEN, anchor="middle", bold=True)
    f.text(407, 402, "③ 标志", size=14, fill=ORANGE, anchor="middle", bold=True)
    f.text(835, 360, "② 数据", size=14, fill=GREEN, anchor="middle", bold=True)
    f.text(835, 408, "③ 标志", size=14, fill=ORANGE, anchor="middle", bold=True)

    steps = [
        ("①", "用户数据拷进发送区。"),
        ("②", "通过 Transfer Engine 把数据直接写进每个活跃成员（含自己）的接收缓冲区里属于自己的那一格。"),
        ("③", "再给每个 peer 写一个同步标志，表示“我的数据到了”。"),
        ("④", "等所有活跃 peer 给自己的标志到齐，对各格数据做归约，写回用户张量。"),
    ]
    for k, (n, t) in enumerate(steps):
        y = 578 + k * 27
        f.text(40, y, n, size=16, fill=GREEN, bold=True)
        f.text(66, y, t, size=16)
    f.text(40, 696, "传输失败，或超时 10 秒且探测到对端不存活：记进 failed_ranks_hint，把观察交给 Agent。对端活着就继续等。Worker 自己不改成员。", size=16, fill=RED)
    f.save()


def lane(f, y, color, head, sub, steps, w=190, gap=12, h=118, x0=40):
    f.text(x0, y, head, size=21, fill=color, bold=True)
    f.text(x0 + len(head) * 21 + 24, y, sub, size=16, fill=MUTED)
    for i, (who, c, lines) in enumerate(steps):
        x = x0 + i * (w + gap)
        f.rect(x, y + 18, w, h, stroke=c, fill=SOFT[c])
        f.text(x + 12, y + 44, who, size=14, fill=c, bold=True)
        for k, ln in enumerate(lines):
            f.text(x + 12, y + 70 + k * 22, ln, size=15)
        if i:
            f.arrow([(x - gap - 1, y + 18 + h / 2), (x - 1, y + 18 + h / 2)], MUTED, sw=1.8)


def fig_build():
    f = Fig("pgr_build", 1280, 580, "建组：NCCL 和 Mooncake PG 各做了什么",
            "差别在最后一格：NCCL 建完组后控制面就没有了，Mooncake 的控制面一直在跑。")
    w, gap = 232, 10
    lane(f, 136, PURPLE, "NCCL", "bootstrap.cc → init.cc 的 initTransportsRank", [
        ("① 起 root", PURPLE, ["rank 0 调 ncclGetUniqueId，", "起一个一次性的 root 线程"]),
        ("② 配成环", PURPLE, ["各 rank 向 root 报到，", "只拿到下一个 rank 的地址，", "连成一个 TCP 环"]),
        ("③ 环上交换信息", PURPLE, ["两次 AllGather：", "peer 信息、算法图", "（ring / tree 等）"]),
        ("④ 连传输", PURPLE, ["启动 proxy 线程，", "建通道，连 P2P / 网络"]),
        ("建完之后", MUTED, ["root 已退出。留下 TCP 环", "和地址表。没有协调者，", "没有心跳"]),
    ], w=w, gap=gap, h=112)
    lane(f, 326, ORANGE, "Mooncake PG", "MooncakePGContext::initialize → MooncakeCommunicator::initialize", [
        ("① 起 Coordinator", ORANGE, ["rank 0 启动 Coordinator，", "其他进程按地址连上去"]),
        ("② Agent 注册", BLUE, ["每个进程的 Agent 注册，", "开始每 1 秒发心跳"]),
        ("③ 建链路", BLUE, ["LinkManager 建 TE 链路，", "Coordinator 把互通的 rank", "标成 Healthy"]),
        ("④ 登记组", INK, ["Communicator 注册缓冲区，", "登记组，发布端点，", "等组就绪"]),
        ("建完之后", ORANGE, ["Coordinator 和 Agent", "一直运行：心跳、链路报告、", "成员裁决"]),
    ], w=w, gap=gap, h=112)
    f.line([(40, 498), (1240, 498)])
    f.text(40, 530, "NCCL 的握手是一次性的，所以之后的成员变更（Split / Shrink / Grow）都要重新握手、新建一个 comm。",
           size=16, fill=MUTED)
    f.text(40, 556, "Mooncake 的控制面常驻，所以成员变更只是 Coordinator 下发一份新视图。", size=16, fill=MUTED)
    f.save()


def fig_fault():
    f = Fig("pgr_fault_vs", 1280, 800, "一个 rank 死了之后：NCCL 和 Mooncake PG 的处理路径",
            "为了看出 NCCL 会重新编号，这里让中间的 rank 1 退出（全文例子里是 rank 3）。紫色的步骤要框架自己做。")
    lane(f, 136, PURPLE, "NCCL", "库只报错，判定和对齐都在框架", [
        ("① 传输层", MUTED, ["IB 的 QP 重试耗尽，", "返回 ncclRemoteError"]),
        ("② proxy 线程", MUTED, ["把错误记进异步结果。", "GPU kernel 还在", "自旋等待"]),
        ("③ 框架", PURPLE, ["轮询", "ncclCommGetAsyncError", "只知道 comm 出错了"]),
        ("④ 框架", PURPLE, ["带外判定是谁死了，", "在幸存者之间", "对齐排除名单"]),
        ("⑤ 框架", PURPLE, ["每个幸存者各自调", "ncclCommShrink，", "带 SHRINK_ABORT"]),
        ("⑥ 结果", MUTED, ["得到一个新 comm，", "rank 重新编号；", "旧 comm 由框架销毁"]),
    ])
    lane(f, 326, ORANGE, "Mooncake PG", "默认模式：库判定、库摘除", [
        ("① Worker", GREEN, ["等 rank 1 的标志", "10 秒超时，", "记进 failed_ranks_hint"]),
        ("② Agent", BLUE, ["把观察上报给", "Coordinator"]),
        ("③ Coordinator", ORANGE, ["开 30 秒对账窗口，", "等其他 rank 的报告", "也到"]),
        ("④ Coordinator", ORANGE, ["算出互相连通的", "健康集合，把 rank 1", "改成 Inactive"]),
        ("⑤ Agent", BLUE, ["收到新 GroupView，", "更新本地的", "active_ranks"]),
        ("⑥ 结果", MUTED, ["失败的操作返回。", "还是同一个组，", "rank 编号不变"]),
    ])
    f.line([(40, 500), (1240, 500)])
    f.text(40, 536, "结果对比", size=21, bold=True)

    def seats(y, label, sub, items, x0=400, step=104):
        f.text(40, y + 26, label, size=18, bold=True)
        f.text(40, y + 50, sub, size=15, fill=MUTED)
        for i, (v, s, lab) in enumerate(items):
            if v is None:
                continue
            f.seat(x0 + i * step, y, v, s, label=lab)

    seats(580, "NCCL：新 comm", "3 个 rank，重新压缩编号",
          [("0", "on", "原 rank 0"), ("1", "new", "原 rank 2"), ("2", "new", "原 rank 3")])
    f.text(730, 606, "原来的 rank 2 变成 1，rank 3 变成 2。", size=16)
    f.text(730, 630, "框架里所有按 rank 索引的状态都要跟着改。", size=16, fill=MUTED)
    seats(686, "Mooncake PG：原来的组", "active_ranks 改一位",
          [(1, "on", "rank 0"), (0, "bad", "rank 1"), (1, "on", "rank 2"), (1, "on", "rank 3")])
    f.text(834, 712, "编号不变，rank 1 的座位留着。", size=16)
    f.text(834, 736, "之后可以原位接回或换新进程。", size=16, fill=MUTED)
    f.text(40, 782, "NCCL 的 RAS 约 60 到 80 秒也能判出 rank 1 已死，但结果只能用 ncclras 查，不会通知应用，也不会触发 Shrink。",
           size=15, fill=MUTED)
    f.save()


def fig_ownership():
    f = Fig("pgr_ownership", 1480, 1010, "include/ 里的类：谁拥有谁",
            "按归属范围分三栏：world 级、设备级、group 级。实线箭头是拥有，虚线箭头是只引用。")
    W_ = "#ffffff"
    # context spans the world-level and device-level columns
    f.rect(40, 100, 780, 700, stroke=LINE, fill="#f9fafb")
    f.text(60, 132, "MooncakePGContext（每个 world 1 个；PyTorch 下每进程 1 个）", size=19, bold=True)
    lx, rx, w = 64, 474, 322
    f.rect(52, 148, 346, 640, stroke=None, fill=SOFT[BLUE], rx=10)
    f.text(lx, 172, "world 级：每个 world 1 份", size=15, fill=BLUE, bold=True)
    f.rect(462, 148, 346, 640, stroke=None, fill=SOFT[GREEN], rx=10)
    f.text(rx, 172, "设备级：每个设备 1 份，同设备的组共用", size=15, fill=GREEN, bold=True)

    ys = [184, 268, 352, 436, 520, 604]
    f.box(lx, ys[0], w, 64, "CoordinatorHost", ["状态机 + 执行线程 + RPC；仅 rank 0 创建"],
          color=ORANGE, fill=W_, head_size=17, line_size=13)
    f.box(lx, ys[1], w, 64, "AgentHost", ["AgentStateMachine + 执行线程 + RPC"],
          color=BLUE, fill=W_, head_size=17, line_size=13)
    f.box(lx, ys[2], w, 64, "LinkManager", ["探测链路，1 个轮询线程"], color=BLUE, fill=W_, head_size=17, line_size=13)
    f.box(lx, ys[3], w, 64, "TransferEngine", ["底层传输；自建或外部传入"], color=MUTED, fill=W_, head_size=17,
          line_size=13)
    f.box(lx, ys[4], w, 64, "MooncakeWorkerManager", ["按设备号查表，没有就新建"], color=BLUE, fill=W_,
          head_size=17, line_size=13)
    f.box(lx, ys[5], w, 64, "P2PDeviceWorkerManager", ["按设备号查表，没有就新建"], color=BLUE, fill=W_,
          head_size=17, line_size=13)
    f.box(lx, 688, w, 86, "v2 数据面（仅 CUDA）",
          ["StrongStream、DeviceTransferService、", "DeviceCollectiveWorkspace、…RecoveryWorker"],
          color=PURPLE, fill=W_, dash=True, head_size=16, line_size=13)
    f.box(rx, ys[4], w, 64, "MooncakeWorker", ["1 个线程，4 个任务槽（带组的裸指针）"],
          color=GREEN, fill=W_, head_size=17, line_size=13)
    f.box(rx, ys[5], w, 64, "P2PDeviceWorker", ["收发 2 个线程，2 个内存池"],
          color=GREEN, fill=W_, head_size=17, line_size=13)
    f.text(rx, 700, "MooncakeWorker 建了就活到 Context 销毁。", size=13, fill=MUTED)
    f.text(rx, 722, "P2PDeviceWorker 随同设备最后一个", size=13, fill=MUTED)
    f.text(rx, 744, "Communicator 销毁。", size=13, fill=MUTED)

    # manager -> worker
    f.arrow([(lx + w, ys[4] + 32), (rx, ys[4] + 32)], GREEN)
    f.text(430, ys[4] + 24, "shared_ptr", size=12, fill=GREEN, anchor="middle")
    f.text(430, ys[4] + 48, "一直保活", size=12, fill=GREEN, anchor="middle")
    f.arrow([(lx + w, ys[5] + 20), (rx, ys[5] + 20)], GREEN, dash=True)
    f.text(430, ys[5] + 12, "weak_ptr", size=12, fill=GREEN, anchor="middle")
    f.text(430, ys[5] + 36, "只查表", size=12, fill=GREEN, anchor="middle")
    # agent -> link manager
    f.arrow([(lx + 60, ys[1] + 64), (lx + 60, ys[2])], BLUE, dash=True)
    f.text(lx + 72, ys[2] - 6, "link_manager_（引用）", size=12, fill=BLUE)

    # group-level column
    f.rect(948, 148, 504, 640, stroke=None, fill=SOFT[PURPLE], rx=10)
    f.text(960, 172, "group 级：每个组 1 份（两个组就有两套）", size=15, fill=PURPLE, bold=True)
    f.box(960, 184, 480, 56, "MooncakeBackend", ["继承 c10d::ProcessGroup，经 C API 调下层"],
          color=MUTED, fill=W_, head_size=17, line_size=13)
    f.arrow([(1200, 240), (1200, 264)], MUTED)
    f.text(1212, 257, "comm_", size=13, fill=MUTED)
    f.rect(960, 264, 480, 510, stroke=INK, fill=W_)
    f.text(980, 296, "MooncakeCommunicator", size=19, bold=True)
    cx, cw = 980, 440
    f.box(cx, 312, cw, 74, "TransferGroupMeta", ["active_ranks、rank_order、各 peer 的缓冲区地址", "shared_ptr，可能比 Communicator 活得久"],
          color=PURPLE, fill=W_, head_size=16, line_size=13)
    f.box(cx, 406, cw, 54, "收发缓冲区", ["send_buffer_ / recv_buffer_，各两半"], color=PURPLE, fill=W_, head_size=16,
          line_size=13)
    f.box(cx, 480, cw, 54, "DeviceCollectiveRuntime", ["仅 v2，unique_ptr"], color=PURPLE, fill=W_,
          dash=True, head_size=16, line_size=13)
    f.box(cx, 598, cw, 78, "P2PProxy", ["每个 peer 的收发队列，credit / ack 控制区", "shared_ptr；它的 meta_ 指向 TransferGroupMeta"],
          color=PURPLE, fill=W_, head_size=16, line_size=13)
    f.text(cx, 716, "线程和大块内存都不在这一栏：组再多，", size=13, fill=MUTED)
    f.text(cx, 738, "线程数和内存池也不涨。", size=13, fill=MUTED)

    # group -> world / device
    def ref(y, x_to, name, kind, c, dash):
        f.arrow([(960, y), (x_to, y)], c, dash=dash)
        f.text(880, y - 8, name, size=12, fill=c, anchor="middle")
        f.text(880, y + 16, kind, size=12, fill=c, anchor="middle")
    ref(ys[1] + 32, lx + w, "agent_", "引用", BLUE, True)
    ref(ys[3] - 28, 820, "context_", "引用", MUTED, True)
    ref(ys[4] + 32, rx + w, "worker_", "shared_ptr", GREEN, False)
    ref(ys[5] + 16, rx + w, "p2p_device_worker_", "shared_ptr", GREEN, False)
    f.arrow([(rx + w, ys[5] + 48), (cx, ys[5] + 48)], ORANGE)
    f.text(880, ys[5] + 78, "proxies_：shared_ptr，传完才放", size=12, fill=ORANGE, anchor="middle")

    # legend
    f.arrow([(40, 832), (100, 832)], INK)
    f.text(112, 837, "拥有（shared_ptr）", size=14)
    f.arrow([(290, 832), (350, 832)], INK, dash=True)
    f.text(362, 837, "不拥有（引用、weak_ptr）", size=14)
    f.text(590, 837, "画在 Context 或 Communicator 框里面 = 它的成员（值成员、unique_ptr 或 shared_ptr）", size=14, fill=MUTED)

    f.text(40, 884, "三条主线怎么穿过这些类", size=19, bold=True)
    rows = [
        ("一次 all_reduce", GREEN, "Backend → Communicator → MooncakeWorker → TransferGroupMeta → TransferEngine"),
        ("一次成员变更", ORANGE, "CoordinatorHost → AgentHost → Communicator → TransferGroupMeta"),
        ("一次失败上报", RED, "MooncakeWorker / P2PProxy → AgentHost → CoordinatorHost"),
    ]
    for i, (h, c, t) in enumerate(rows):
        y = 918 + i * 30
        f.text(40, y, h, size=16, fill=c, bold=True)
        f.text(190, y, t, size=16)
    f.save()


if __name__ == "__main__":
    for fn in (fig_seats, fig_roles, fig_states, fig_allreduce, fig_build, fig_fault, fig_ownership):
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgr_*.svg"))))
