"""Generate the SVG figures used by mooncake_pg_reading.md.

Usage: python3 mooncake_pg_reading_figs.py   (no dependencies; writes figures/pgreading/pgr_*.svg)
"""

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).parent / "figures" / "pgreading"
FONT = "'Noto Sans CJK SC','Microsoft YaHei','PingFang SC','WenQuanYi Zen Hei',sans-serif"

INK, MUTED, LINE = "#1f2937", "#6b7280", "#d1d5db"
BLUE, GREEN, ORANGE, RED, PURPLE = "#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed"
SOFT = {
    BLUE: "#eff6ff", GREEN: "#ecfdf5", ORANGE: "#fffbeb", RED: "#fef2f2",
    PURPLE: "#f5f3ff", MUTED: "#f9fafb", INK: "#f9fafb",
}
# Keep lines bright, but give small labels enough contrast against tinted fills.
TEXT = {GREEN: "#047857", ORANGE: "#92400e", RED: "#b91c1c", MUTED: "#4b5563"}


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
        fill = TEXT.get(fill, fill)
        weight = "bold" if bold else "normal"
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')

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

    def seat(self, x, y, value, state="on", w=86, h=56):
        color, fill = {
            "on": (GREEN, SOFT[GREEN]), "off": (MUTED, "#f3f4f6"),
            "bad": (RED, SOFT[RED]), "new": (GREEN, SOFT[GREEN]),
        }[state]
        stroke = LINE if state == "off" else color
        self.rect(x, y, w, h, stroke=stroke, fill=fill, sw=3.2 if state == "new" else 1.8)
        self.text(x + w / 2, y + h / 2 + 9, str(value), size=26, fill=color, anchor="middle", bold=True)

    def save(self):
        # Narrow figures were drawn with large type. Show them at 72 % so that their text is about as
        # large on screen as that of the 1480-wide figures, which the page already scales down.
        k = 0.72 if self.w <= 1280 else 1
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{round(self.w * k)}" height="{round(self.h * k)}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" role="img" '
                f'aria-labelledby="title desc">\n<title id="title">{escape(self.title)}</title>\n'
                f'<desc id="desc">{escape(self.desc)}</desc>\n'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n')
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{self.name}.svg").write_text(head + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")


def fig_seats():
    f = Fig("pgr_seats", 1080, 606, "同一个组的六个阶段：两个 6，哪个能用？",
            "5 个座位，每人贡献 rank + 1。格子是发起时的名单（active_ranks）：1 表示在名单上，0 表示不在。")
    # A failed process is still on the list when the second operation starts.
    rows = [
        ("① 正常", "rank 0–3 建组，预留 rank 4", ("on", "on", "on", "on", "off"),
         "10", "1 + 2 + 3 + 4", None),
        ("② 故障", "rank 3 退出，发起时名单未更新", ("on", "on", "on", "bad", "off"),
         "6", "作废 · 应到 4 份，实到 3 份", False),
        ("③ 摘除", "摘除 rank 3，剩下 3 人重新求和", ("on", "on", "on", "off", "off"),
         "6", "有效 · 应到 3 份，实到 3 份", True),
        ("④ 接回", "新进程顶替 rank 3", ("on", "on", "on", "new", "off"),
         "10", "1 + 2 + 3 + 4", None),
        ("⑤ 扩容", "rank 4 加入", ("on", "on", "on", "on", "new"),
         "15", "1 + 2 + 3 + 4 + 5", None),
        ("⑥ 缩容", "按计划停用 rank 4", ("on", "on", "on", "on", "off"),
         "10", "1 + 2 + 3 + 4", None),
    ]
    x0, step, w = 310, 78, 62
    f.text(40, 124, "阶段", fill=MUTED)
    for i in range(5):
        f.text(x0 + i * step + w / 2, 124, f"rank {i}", fill=MUTED, anchor="middle")
    f.text(730, 124, "all_reduce 求和", fill=MUTED)
    f.line([(40, 136), (1040, 136)])
    for r, (head, event, seats, result, note, success) in enumerate(rows):
        y = 150 + r * 76
        f.text(40, y + 18, head, size=20, bold=True)
        f.text(40, y + 44, event)
        for i, state in enumerate(seats):
            f.seat(x0 + i * step, y, int(state != "off"), state, w=w, h=46)
        color = RED if success is False else GREEN
        if success is None:
            f.text(786, y + 30, note, size=19)
        else:
            f.rect(710, y - 8, 330, 62, stroke=None, fill=SOFT[color])
            f.text(786, y + 18, note, size=18, fill=color, bold=True)
            f.text(786, y + 43, f"local_success={success}")
        f.text(748, y + 33, result, size=29, fill=color, anchor="middle", bold=True)
    f.save()


def fig_roles():
    f = Fig("pgr_roles", 1080, 466, "摘除 rank 3：谁上报，谁裁决，谁应用？",
            "rank 3 已退出，画剩下的三个进程。每个进程都有 Agent、Communicator、Worker；只有 rank 0 多一个 Coordinator。")
    pw = 330
    xs = [40, 375, 710]
    for i, px in enumerate(xs):
        f.rect(px, 110, pw, 276, stroke=LINE, fill="#f9fafb")
        f.text(px + 16, 136, f"rank {i} 进程", size=17, bold=True)
        f.box(px + 20, 236, pw - 40, 50, "Agent", color=BLUE, fill=SOFT[BLUE], head_size=17)
        f.box(px + 20, 316, 140, 50, "Communicator", color=GREEN, fill=SOFT[GREEN], head_size=16)
        f.box(px + 170, 316, 140, 50, "Worker", color=MUTED, head_size=16)
        f.arrow([(px + 90, 286), (px + 90, 316)], GREEN)
        f.text(px + 100, 307, "④", size=15, fill=GREEN, bold=True)
    f.box(60, 150, pw - 40, 50, "Coordinator", color=ORANGE, fill=SOFT[ORANGE], head_size=17)

    def num(x, y, t, c):
        f.text(x, y, t, size=15, fill=c, bold=True)

    # 1: rank 1's Worker fails to write to rank 3 and tells its Agent
    f.arrow([(xs[1] + 240, 316), (xs[1] + 240, 286)], RED)
    num(xs[1] + 250, 307, "①", RED)
    # 2: the Agent reports to the Coordinator
    f.arrow([(xs[1] + 60, 236), (xs[1] + 60, 164), (350, 164)], BLUE)
    num(xs[1] + 30, 158, "②", BLUE)
    # 3: the Coordinator sends the new view to every Agent
    f.arrow([(205, 200), (205, 236)], ORANGE)
    num(215, 224, "③", ORANGE)
    f.line([(350, 186), (xs[2] + 165, 186)], ORANGE, sw=2.2)
    for px in xs[1:]:
        f.arrow([(px + 165, 186), (px + 165, 236)], ORANGE)
        num(px + 175, 224, "③", ORANGE)

    steps = [("①", RED, "Worker 写 rank 3 失败，告诉本进程的 Agent"), ("②", BLUE, "Agent 上报"),
             ("③", ORANGE, "Coordinator 裁决，把新视图发给每个 Agent"), ("④", GREEN, "Communicator 改名单")]
    for k, (n, c, t) in enumerate(steps):
        x, y = 40 + (k % 2) * 520, 416 + (k // 2) * 28
        f.text(x, y, n, size=16, fill=c, bold=True)
        f.text(x + 24, y, t, size=16)
    f.save()


def fig_states():
    f = Fig("pgr_states", 1080, 608, "Coordinator 看两件事：进程健康，组内资格",
            "Normal 模式按本组的 Active 名单做集合通信。Isolated 模式下，新人可以只用自己预热。")

    def path(y, color, title, note, states, actions):
        f.text(40, y, title, size=20, fill=color, bold=True)
        f.text(1040, y, note, fill=MUTED, anchor="end")
        for i, (state, meaning) in enumerate(states):
            x = 40 + i * 376
            f.box(x, y + 17, 248, 76, state, [meaning], color=color, fill=SOFT[color],
                  head_size=19, line_size=17)
            if i:
                f.text(x - 64, y + 45, actions[i - 1], fill=color, anchor="middle")
                f.arrow([(x - 122, y + 60), (x - 6, y + 60)], color)

    path(126, BLUE, "进程健康 · RankState", "各组共用。失去互通可退回 Synced；心跳超时可转为 Offline。",
         [("Offline", "没有有效的 Agent 会话"), ("Synced", "已注册，不在健康集合中"),
          ("Healthy", "满足连通性要求")], ["Agent 注册", "检查通过"])
    path(258, GREEN, "组内资格 · GroupMemberState", "每组单独记录。创始成员直接是 Active，新人激活需 Healthy。",
         [("Inactive", "已登记，未激活"), ("AwaitingActivation", "已就绪，等待激活"),
          ("Active", "在本组通信名单上")], ["join_group", "激活获批"])
    f.arrow([(916, 352), (916, 390), (164, 390), (164, 355)])
    f.text(540, 380, "故障摘除或计划停用", fill=MUTED, anchor="middle")

    # Step 3 of mooncake_pg_demo: rank 4 has not yet registered with the group.
    members = ("Active", "Active", "Active", "Inactive", "未入组")
    mask = [int(state == "Active") for state in members]
    f.rect(40, 416, 1000, 126, fill=SOFT[MUTED])
    f.text(64, 450, "③ 摘除 rank 3 后", size=20, bold=True)
    f.text(64, 482, "GroupView · epoch = 3", size=18)
    f.text(64, 514, f"active_ranks = {mask}", size=18)
    for i, state in enumerate(members):
        color = GREEN if mask[i] else MUTED
        f.box(420 + i * 122, 441, 108, 76, f"rank {i}", [state], color=color, line_size=17)
    f.text(40, 581, "epoch 是视图版本，不是推送次数。显式退组变为 Left 时可不推送，重复注册可推送同一版。", fill=MUTED)
    f.save()


def fig_allreduce():
    f = Fig("pgr_allreduce", 1080, 492, "一次 all_reduce：4 人各自算出 10",
            "CPU / legacy GPU 路径：每人都写给全组（含自己）。这里只画发往 rank 1 的部分，数据不经过 Coordinator。")
    rows = [
        (154, BLUE, "复制到发送区", "各自从用户张量取值"),
        (266, GREEN, "先写数据", "rank 1 的接收区"),
        (344, ORANGE, "再写同步标志", "rank 1 的标志区"),
        (438, INK, "本地求和", "本轮标志收齐、写完"),
    ]
    for y, color, action, note in rows:
        f.text(40, y, action, size=20, fill=color, bold=True)
        f.text(40, y + 26, note)

    # Columns are indexed by sender, including rank 1 itself. Data and flags
    # have separate destinations; the receiver does not generate the flags.
    for i in range(4):
        x = 248 + i * 202
        label = "rank 1（自己）" if i == 1 else f"rank {i}"
        value = str(i + 1)
        f.rect(x, 110, 158, 98, fill=SOFT[MUTED])
        f.text(x + 79, 138, label, size=18, anchor="middle", bold=True)
        f.box(x + 12, 150, 134, 46, value, color=BLUE, fill=SOFT[BLUE], head_size=24)
        f.arrow([(x + 79, 209), (x + 79, 242)], GREEN)
        f.box(x, 244, 158, 54, value, color=GREEN, fill=SOFT[GREEN], head_size=24)
        f.arrow([(x + 158, 134), (x + 181, 134), (x + 181, 349), (x + 160, 349)],
                ORANGE, dash=True)
        f.box(x, 324, 158, 50, "数据已到", color=ORANGE, fill=SOFT[ORANGE])

    f.line([(40, 400), (1040, 400)])
    f.text(425, 454, "1 + 2 + 3 + 4 = 10", size=28, fill=GREEN, anchor="middle", bold=True)
    f.arrow([(604, 445), (704, 445)], GREEN)
    f.text(872, 452, "写回 rank 1 的用户张量", size=20, anchor="middle", bold=True)
    f.save()


def fig_build():
    f = Fig("pgr_build", 1080, 528, "建组之后，能在原组里换人吗？",
            "NCCL 和 Mooncake PG 都有常驻服务。区别在于成员变化时，是否需要新建通信组（comm）。")
    f.text(40, 127, "NCCL 2.32.7", size=21, fill=PURPLE, bold=True)
    f.text(238, 127, "RAS 默认常驻，负责诊断和保活，不调整通信组的成员。")
    nccl = [
        (40, 192, "引导连接", "分发唯一 ID"),
        (280, 226, "交换信息", "各 rank 交换地址和拓扑"),
        (554, 194, "配置通信通道", "规划环、树等路径"),
        (796, 244, "原 comm 成员不变", "扩缩容时创建新 comm"),
    ]
    for x, w, head, note in nccl:
        f.box(x, 145, w, 90, head, [note], color=PURPLE,
              fill=SOFT[PURPLE] if x == 796 else "#ffffff", head_size=19, line_size=17)
        if x > 40:
            f.arrow([(x - 44, 190), (x - 4, 190)])

    f.line([(40, 266), (1040, 266)])
    f.text(40, 305, "Mooncake PG", size=21, fill=ORANGE, bold=True)
    f.text(238, 305, "链路探测可与组注册并行。首次安装设备端点可能要等到组注册。")
    f.box(40, 350, 192, 122, "Coordinator", ["由 rank 0 启动", "各进程的 Agent 注册"],
          color=ORANGE, head_size=19, line_size=17)

    # Health is a condition for bootstrap completion, not for registration.
    f.line([(232, 411), (256, 411)], sw=2.2, color=MUTED)
    for y, head, note in ((325, "探测链路", "LinkManager 检查连通性"),
                          (421, "注册组", "再发布端点（缓冲区地址）")):
        f.arrow([(256, 411), (256, y + 38), (277, y + 38)])
        f.box(280, y, 226, 76, head, [note], color=BLUE, head_size=19, line_size=17)
        f.line([(506, y + 38), (530, y + 38), (530, 411)], sw=2.2, color=MUTED)
    f.arrow([(530, 411), (551, 411)])
    f.box(554, 350, 194, 122, "组就绪 Ready", ["成员均为 Healthy", "端点齐、视图已确认"],
          color=GREEN, head_size=19, line_size=17)
    f.arrow([(752, 411), (792, 411)])
    f.box(796, 350, 244, 122, "在原组里更新成员", ["Coordinator 持续裁决", "下发新视图，编号不变"],
          color=ORANGE, fill=SOFT[ORANGE], head_size=19, line_size=17)
    f.save()


def fig_fault():
    f = Fig("pgr_fault_vs", 1080, 468, "如果摘掉中间的 rank 1，原来的 rank 3 变成几号？",
            "初始成员都是 0–3。列标题是组内编号，蓝框跟踪原来的 rank 3。只有 Mooncake 预留第 5 个座位。")
    for i in range(5):
        f.text(378 + 148 * i, 132, f"编号 {i}", size=18, fill=MUTED, anchor="middle")
    rows = [
        (156, "初始成员", "四人通信", [0, 1, 2, 3]),
        (246, "Mooncake PG", "原组 · 保留空位", [0, "停用", 2, 3, "预留"]),
        (336, "NCCL 2.32.7", "ncclCommShrink · 新组", [0, 2, 3]),
    ]
    for y, name, note, members in rows:
        f.text(40, y + 24, name, size=21, bold=True)
        f.text(40, y + 52, note, size=18, fill=MUTED)
        for i, value in enumerate(members):
            occupied = isinstance(value, int)
            color = BLUE if value == 3 else GREEN if occupied else MUTED
            f.box(310 + 148 * i, y, 136, 62, f"原 rank {value}" if occupied else value,
                  color=color, fill=SOFT[color], dash=not occupied, head_size=19)
    f.text(762, 374, "原 rank 3 变为编号 2", size=19, fill=BLUE, bold=True)
    f.text(40, 440, "Mooncake：active_ranks = [1,0,1,1,0]，3 人参与；最高活跃编号仍为 3，所以 getSize() = 4。",
           size=19, bold=True)
    f.save()


def fig_ownership():
    f = Fig("pgr_ownership", 1280, 812, "再建一个组，哪些对象可以共用？",
            "例：一个进程在 GPU 0 上先后建了组 A 和组 B。两个 Manager 各是一张“设备号 → Worker”的表。")
    GREY = "#f3f4f6"

    # ---- column 1: the Context and what it owns
    f.rect(40, 110, 380, 630, stroke=None, fill=SOFT[BLUE])
    f.text(60, 138, "MooncakePGContext（每个 world 一个）", size=17, fill=BLUE, bold=True)
    for y, name, note, dash in ((152, "CoordinatorHost", "仅 global rank 0", True), (200, "AgentHost", "", False),
                                (248, "LinkManager", "", False), (296, "TransferEngine", "自建或外部传入", False)):
        f.rect(60, y, 340, 40, stroke=BLUE, dash=dash, rx=8)
        f.text(74, y + 26, name, size=16, fill=BLUE, bold=True)
        if note:
            f.text(386, y + 26, note, size=13, fill=MUTED, anchor="end")

    def manager(y, name, ptr):
        f.rect(60, y, 340, 180, stroke=BLUE, rx=10)
        f.text(74, y + 26, name, size=16, fill=BLUE, bold=True)
        f.text(74, y + 48, f"workers_：设备号 → {ptr}", size=13, fill=MUTED)
        for k, (key, val) in enumerate((("0（GPU 0）", ptr), ("1（GPU 1）", None), ("-1（CPU）", None))):
            ry = y + 60 + k * 38
            f.rect(74, ry, 120, 30, stroke=LINE, fill="#ffffff", rx=5)
            f.text(134, ry + 21, key, size=14, anchor="middle")
            f.rect(198, ry, 188, 30, stroke=GREEN if val else LINE, fill=SOFT[GREEN] if val else GREY, rx=5)
            f.text(292, ry + 21, val or "空：这个设备上还没有组", size=14 if val else 12, fill=GREEN if val else MUTED,
                   anchor="middle", bold=bool(val))
        return y + 75

    my = manager(352, "MooncakeWorkerManager", "shared_ptr")
    py = manager(548, "P2PDeviceWorkerManager", "weak_ptr")

    # ---- column 2: how a worker is obtained, and the per-device workers
    f.rect(470, 110, 370, 630, stroke=None, fill=SOFT[GREEN])
    f.text(490, 138, "每个设备一份，同设备的组共用", size=17, fill=GREEN, bold=True)
    f.text(490, 170, "建组时向 Manager 要 Worker：", size=14)
    for k, (who, what, c) in enumerate((("① 组 A：GetCUDAWorker(0)", "表里没有 → 新建，记进表", ORANGE),
                                        ("② 组 B：GetCUDAWorker(0)", "表里有 → 返回同一个", GREEN))):
        ry = 184 + k * 76
        f.rect(490, ry, 330, 64, stroke=c, fill="#ffffff", rx=8)
        f.text(504, ry + 26, who, size=15, fill=c, bold=True)
        f.text(504, ry + 50, what, size=14)

    f.rect(490, 352, 330, 180, stroke=GREEN, rx=10)
    f.text(504, 378, "MooncakeWorker（GPU 0）", size=16, fill=GREEN, bold=True)
    f.rect(504, 392, 96, 30, stroke=ORANGE, fill=SOFT[ORANGE], rx=5)
    f.text(552, 413, "1 个线程", size=14, fill=ORANGE, anchor="middle", bold=True)
    f.text(612, 413, "轮流推进 4 个任务槽", size=13)
    for k, t in enumerate(("CPU 槽", "CPU 槽", "GPU 槽", "GPU 槽")):
        f.rect(504 + k * 76, 432, 70, 30, stroke=GREEN, fill=SOFT[GREEN], rx=5)
        f.text(539 + k * 76, 453, t, size=13, fill=GREEN, anchor="middle")
    f.text(504, 486, "槽里带着所属组的 TransferGroupMeta 指针", size=13)
    f.text(504, 516, "Manager 一直持有 → 活到 Context 销毁", size=13, fill=MUTED)

    f.rect(490, 548, 330, 180, stroke=GREEN, rx=10)
    f.text(504, 574, "P2PDeviceWorker（GPU 0）", size=16, fill=GREEN, bold=True)
    for k, t in enumerate(("发线程", "收线程")):
        f.rect(504 + k * 86, 586, 80, 28, stroke=ORANGE, fill=SOFT[ORANGE], rx=5)
        f.text(544 + k * 86, 606, t, size=14, fill=ORANGE, anchor="middle", bold=True)
    for r, t in enumerate(("发送池", "接收池")):
        ry = 624 + r * 32
        f.text(504, ry + 19, t, size=13)
        for k in range(8):
            f.rect(556 + k * 32, ry, 28, 26, stroke=GREEN, fill=SOFT[GREEN], rx=4)
    f.text(504, 712, "只有各组持有 → 最后一个组销毁时释放", size=13, fill=MUTED)

    f.arrow([(386, my), (490, my)], GREEN)
    f.text(438, my - 8, "shared_ptr", size=13, fill=GREEN, anchor="middle")
    f.arrow([(386, py), (490, py)], MUTED, dash=True)
    f.text(438, py - 8, "weak_ptr", size=13, fill=MUTED, anchor="middle")

    # ---- column 3: one Communicator per group
    f.rect(890, 110, 350, 630, stroke=None, fill=SOFT[PURPLE])
    f.text(910, 138, "每个组一份", size=17, fill=PURPLE, bold=True)
    rows = ("worker_", "p2p_device_worker_", "TransferGroupMeta", "收发缓冲区（各两块）", "P2PProxy")
    ends = {}
    for g, (name, y) in enumerate((("组 A 的 MooncakeCommunicator", 152), ("组 B 的 MooncakeCommunicator", 450))):
        f.rect(906, y, 318, 276, stroke=PURPLE, rx=10)
        f.text(920, y + 28, name, size=16, fill=PURPLE, bold=True)
        for k, t in enumerate(rows):
            ry = y + 44 + k * 44
            ptr = k < 2
            c = (GREEN, ORANGE)[k] if ptr else PURPLE
            f.rect(920, ry, 290, 36, stroke=c, fill="#ffffff" if ptr else SOFT[PURPLE], rx=6)
            f.text(1065, ry + 24, t, size=14, fill=c, anchor="middle", bold=ptr)
            if ptr:
                ends[(g, k)] = ry + 18
    for (g, k), ey in ends.items():
        c = (GREEN, ORANGE)[k]
        lane = 850 + (g * 2 + k) * 10
        ty = (400, 600)[k] + g * 34
        f.arrow([(920, ey), (lane, ey), (lane, ty), (820, ty)], c)
    f.text(40, 778, "实线箭头：shared_ptr，持有对象。虚线箭头：weak_ptr，只在表里记着，不持有。", size=15, fill=MUTED)
    f.text(40, 800, "所以再建一个同设备的组，新增的只有右边一整块；线程、任务槽和点对点内存池不变。", size=15)
    f.save()


if __name__ == "__main__":
    for fn in (fig_seats, fig_roles, fig_states, fig_allreduce, fig_build, fig_fault, fig_ownership):
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgr_*.svg"))))
