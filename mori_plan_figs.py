"""Generate the figures (mp_*.svg) of MORI_PLAN.md.

Usage: python3 mori_plan_figs.py   (no dependencies; writes figures/moriplan/)

Colours mean the same thing in every figure: green = exists and is used as is (RAS, MORI-IO),
orange = exists and has to change (CCO, EP), purple = new (mori-pg). Red is for faults only.
"""

import re
from pathlib import Path

OUT = Path(__file__).parent / "figures" / "moriplan"
FONT = "'PingFang SC','Noto Sans CJK SC','Microsoft YaHei','WenQuanYi Zen Hei',sans-serif"

# Visual rules: a pale canvas, white cards with a soft shadow, and flat tints without outlines.
# Colour says who owns a part; a solid or outlined accent is reserved for the point of the figure.
# Kept low in contrast on purpose: no pure white, no near-black, no large saturated fills.
CANVAS, WHITE = "#f0f1f3", "#f9f9f8"
INK, MUTED, LINE = "#434a58", "#737b89", "#dcdfe5"
GREEN, ORANGE, RED, PURPLE = "#5f9a88", "#b98a5c", "#bd7580", "#8683b8"
SOFT = {GREEN: "#e3eee9", ORANGE: "#f3eadf", RED: "#f3e5e6", PURPLE: "#e8e7f1", MUTED: "#eaecef", INK: "#e2e5ea"}
BODY, HEADER, LEAN = "#555d6b", "#d9dde5", "#d6d4e8"


class Fig:
    def __init__(self, name, w, h, title, desc):
        self.name, self.w, self.h, self.title, self.desc = name, w, h, title, desc
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=17, fill=INK, anchor="start", bold=False):
        fill = DARK.get(fill, fill)
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-weight="{500 if bold else 400}">{s}</text>')

    def rect(self, x, y, w, h, stroke=LINE, fill=WHITE, dash=False, rx=12, sw=1.8):
        """White = raised card; tint = flat, no outline; sw >= 2.4 = emphasised; dash = absent or optional."""
        extra = ""
        if dash:
            extra = f' stroke="{stroke}" stroke-opacity=".55" stroke-width="1.5" stroke-dasharray="5 5"'
        elif sw >= 2.4:
            extra = f' stroke="{stroke}" stroke-width="2.2"'
        if fill == WHITE and not dash:
            extra += ' filter="url(#card)"'
        self.add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}" fill="{fill}"{extra}/>')

    def box(self, x, y, w, h, head, lines=(), color=INK, fill=WHITE, dash=False,
            head_size=18, line_size=15, solid=False):
        self.rect(x, y, w, h, stroke=color, fill=HEADER if solid else fill, dash=dash)
        gap = line_size + 8
        ty = y + (h - head_size - len(lines) * gap) / 2 + head_size - 2
        self.text(x + w / 2, ty, head, size=head_size, anchor="middle", bold=True,
                  fill=color)
        for i, ln in enumerate(lines):
            self.text(x + w / 2, ty + (i + 1) * gap, ln, size=line_size, anchor="middle",
                      fill=BODY)

    def line(self, pts, color=LINE, dash=False, sw=1.4):
        self.path(pts, color, dash, sw)

    def path(self, pts, color, dash, sw):
        """Polyline with rounded corners."""
        d = f"M{pts[0][0]:g} {pts[0][1]:g}"
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            def toward(p, q, r=12):
                n = ((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2) ** 0.5 or 1
                r = min(r, n / 2)
                return p[0] + (q[0] - p[0]) * r / n, p[1] + (q[1] - p[1]) * r / n
            (x1, y1), (x2, y2) = toward(b, a), toward(b, c)
            d += f" L{x1:g} {y1:g} Q{b[0]:g} {b[1]:g} {x2:g} {y2:g}"
        d += f" L{pts[-1][0]:g} {pts[-1][1]:g}"
        da = ' stroke-dasharray="5 5"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"{da}/>')

    def arrow(self, pts, color=MUTED, dash=False, both=False, sw=1.8):
        def head(tip, back):
            (x, y), (bx, by) = tip, back
            n = ((x - bx) ** 2 + (y - by) ** 2) ** 0.5 or 1
            ux, uy = (x - bx) / n, (y - by) / n
            ax, ay = x - ux * 9, y - uy * 9
            self.add(f'<path d="M{ax - uy * 4.5:.1f} {ay + ux * 4.5:.1f} L{x:.1f} {y:.1f} L{ax + uy * 4.5:.1f} '
                     f'{ay - ux * 4.5:.1f}Z" fill="{color}" stroke="{color}" stroke-width="1.4" stroke-linejoin="round"/>')
            return x - ux * 8, y - uy * 8
        pts = list(pts)
        end = head(pts[-1], pts[-2])
        start = head(pts[0], pts[1]) if both else pts[0]
        self.path([start] + pts[1:-1] + [end], color, dash, min(sw, 2))

    def save(self):
        # Figures are laid out with 40 px margins from y = 108; the frame trims that to 20 px and y = 78.
        w, h = self.w - 40, self.h - 30
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                f'viewBox="0 0 {w} {h}" font-family="{FONT}" role="img" aria-labelledby="title desc">\n'
                f'<title id="title">{self.title}</title>\n<desc id="desc">{self.desc}</desc>\n'
                '<defs><filter id="card" x="-10%" y="-10%" width="120%" height="130%">'
                '<feDropShadow dx="0" dy="2" stdDeviation="5" flood-color="#27324f" flood-opacity=".06"/>'
                f'</filter></defs>\n<rect width="{w}" height="{h}" rx="14" fill="{CANVAS}"/>\n'
                f'<text x="20" y="36" font-size="25" font-weight="500" fill="{INK}">{self.title}</text>\n'
                f'<text x="20" y="61" font-size="15.5" fill="{MUTED}">{self.desc}</text>\n'
                '<g transform="translate(-20 -30)">\n')
        (OUT / f"{self.name}.svg").write_text(head + "\n".join(self.parts) + "\n</g>\n</svg>\n", encoding="utf-8")


def legend(f, x, y, items, step=140):
    x, y = f.w - 40 - step * len(items), 48
    for i, (c, s) in enumerate(items):
        xx = x + i * step
        f.rect(xx, y + 2, 14, 14, fill=c, rx=7)
        f.text(xx + 22, y + 15, s, size=15, fill=MUTED)


OWNER = ((GREEN, "RAS / MORI-IO"), (ORANGE, "CCO / EP"), (PURPLE, "mori-pg"))
# Keep labels legible on the tinted backgrounds at Markdown preview widths.
DARK = {PURPLE: "#5a5690", GREEN: "#3d6f60", ORANGE: "#85602f", RED: "#94505b"}


def path_legend(f):
    for x, label, color, dash in ((728, "数据路径", INK, False), (896, "控制消息", PURPLE, True)):
        f.arrow([(x, 57), (x + 48, 57)], color, dash=dash, sw=2.8)
        f.text(x + 58, 63, label, size=17)


def component(f, x, y, w, h, color, title, *lines):
    f.box(x, y, w, h, title, lines, color=DARK[color], fill=SOFT[color],
          head_size=22, line_size=19)


def fig_layers():
    f = Fig("mp_layers", 1080, 712, "SGLang 接入 MORI：三条数据路径，一个控制面",
            "SGLang 通过 torch.distributed（dist）和 MORI EP 收发数据。mori.pg 用独立通道管理成员、上报故障。")
    path_legend(f)

    # One column per payload. The shared view and fault reports span all three.
    f.rect(28, 110, 720, 574, rx=16)
    f.line([(28, 168), (748, 168)])
    f.line([(28, 618), (748, 618)])
    f.text(84, 148, "数据面", size=23, bold=True, anchor="middle")
    f.text(438, 147, "PG 和 EP 按已放行的成员视图通信（在岗名单与 epoch）", size=20,
           fill=DARK[PURPLE], anchor="middle")
    for y, label in ((211, "框架层"), (329, "API 层"), (444, "通信逻辑"), (564, "传输层")):
        f.text(84, y, label, size=20, bold=True, anchor="middle")
    f.text(84, 241, "SGLang", size=19, anchor="middle")
    f.text(84, 658, "故障上报", size=20, fill=DARK[RED], bold=True, anchor="middle")
    for x in (135, 337, 539):
        f.line([(x, 184), (x, 602)], sw=1.2)

    paths = [
        ("集合通信", "调度同步、负载统计", ("dist.all_reduce", "dist.all_gather"),
         (PURPLE, "mori-pg", "收集、归约、分发"),
         (PURPLE, "自写传输", "TCP 或 GPU 直传"), "PG 超时"),
        ("expert 权重", "EPLB 点对点迁移", ("dist.isend", "dist.irecv"),
         (PURPLE, "mori-pg", "匹配发送和接收"),
         (GREEN, "MORI-IO", "只在指定两端传输"), "IO 传输失败"),
        ("EP token", "MoE 层前向计算", ("ep.dispatch", "ep.combine"),
         (ORANGE, "MORI EP v2", "按路由分发、合并"),
         (ORANGE, "CCO", "GPU 单边通信"), "EP / CCO 超时"),
    ]
    for i, (title, use, api, logic, transport, fault) in enumerate(paths):
        x = 236 + 202 * i
        f.text(x, 211, title, size=24, bold=True, anchor="middle")
        f.text(x, 241, use, size=19, anchor="middle")
        for y, call in zip((311, 341), api):
            f.text(x, y, call, size=20, anchor="middle")
        component(f, x - 92, 396, 184, 82, *logic)
        component(f, x - 92, 516, 184, 82, *transport)
        for start, end in ((254, 282), (353, 390), (482, 510)):
            f.arrow([(x, start), (x, end)], INK, sw=2.6)
        f.text(x, 658, fault, size=19, fill=DARK[RED], anchor="middle")

    # Only the local Agent bridges the two planes. RAS supplies evidence, not decisions.
    f.rect(800, 110, 252, 574, fill=SOFT[MUTED], rx=16)
    f.text(926, 148, "控制面 · mori.pg", size=23, bold=True, anchor="middle")
    component(f, 814, 184, 224, 112, PURPLE, "Coordinator",
              "在 rank 0 进程里", "决定谁在岗、能否交付")
    component(f, 814, 364, 224, 112, PURPLE, "Agent",
              "每个进程一个", "上报证据、安装视图")
    component(f, 814, 550, 224, 112, GREEN, "RAS",
              "监测心跳与断链", "不决定成员去留")
    f.arrow([(819, 361), (819, 300)], PURPLE, dash=True)
    f.text(830, 337, "请求、证据", size=18, fill=DARK[PURPLE])
    f.arrow([(936, 299), (936, 360)], PURPLE, dash=True)
    f.text(947, 337, "视图、裁决", size=18, fill=DARK[PURPLE])
    f.arrow([(874, 546), (874, 480)], GREEN, dash=True)
    f.text(890, 520, "链路状态", size=19)
    f.arrow([(814, 395), (774, 395), (774, 139), (752, 139)], PURPLE, dash=True, sw=2.6)
    f.arrow([(748, 651), (774, 651), (774, 445), (810, 445)], RED, dash=True, sw=2.6)
    f.save()


def fig_pg_runtime():
    f = Fig("mp_pg_runtime", 1080, 616, "mori-pg 内部：谁传张量，谁做裁决？",
            "以 all_reduce 为例，根 rank 负责计算，Coordinator 只收回执、裁决本轮成败。两者是不同的线程。")
    path_legend(f)
    component(f, 32, 118, 270, 108, PURPLE, "通信器 · 每组一个",
              "mori / mori-cpu", "保存 epoch 和在岗名单")
    component(f, 424, 118, 242, 108, PURPLE, "Agent · 每进程一个", "维护独立控制通道")
    component(f, 794, 118, 254, 108, PURPLE, "Coordinator", "每个 world 的 rank 0")
    for left, right, request, response in (
        (302, 424, "请求、就绪", "已提交视图"),
        (666, 794, "请求、回执", "视图、裁决"),
    ):
        x = (left + right) / 2
        f.arrow([(left, 154), (right - 4, 154)], PURPLE, dash=True)
        f.text(x, 143, request, size=18, fill=DARK[PURPLE], anchor="middle")
        f.arrow([(right, 188), (left + 4, 188)], PURPLE, dash=True)
        f.text(x, 214, response, size=18, fill=DARK[PURPLE], anchor="middle")

    component(f, 32, 322, 208, 104, PURPLE, "点对点匹配", "匹配后交 MORI-IO")
    component(f, 424, 322, 242, 104, PURPLE, "集合通信线程", "暂存结果，放行才写回")
    f.box(794, 322, 254, 104, "同组其他 rank", ["对端的集合通信线程"],
          color=MUTED, fill=SOFT[MUTED], head_size=22, line_size=19)
    f.arrow([(75, 226), (75, 318)], INK)
    f.text(90, 281, "send / recv", size=19)
    f.arrow([(272, 226), (272, 374), (420, 374)], INK)
    f.text(346, 361, "all_reduce", size=19, anchor="middle")
    f.arrow([(666, 374), (794, 374)], INK, both=True)
    f.text(730, 361, "PG 专用 TCP", size=18, anchor="middle")
    f.arrow([(441, 322), (441, 230)], PURPLE, dash=True)
    f.text(453, 280, "暂存回执", size=18, fill=DARK[PURPLE])
    f.arrow([(547, 226), (547, 318)], PURPLE, dash=True)
    f.text(559, 280, "放行或中止", size=18, fill=DARK[PURPLE])

    f.line([(32, 458), (1048, 458)])
    f.text(32, 497, "示例：world W 的 G 组更换 rank 3 的进程，座位不变，世代从 1 升到 2。", size=20, bold=True)
    component(f, 32, 520, 320, 76, GREEN, "RAS · RuntimeUuid", "新进程的 UUID，多个组共享")
    component(f, 380, 520, 320, 76, PURPLE, "PG 会话", "G 组 · 座位 3 · 第 2 代")
    component(f, 728, 520, 320, 76, GREEN, "MORI-IO · EngineKey", "仅点对点：W / G / 3 / 2")
    f.save()


def fig_collective():
    f = Fig("mp_collective", 1040, 356, "集合通信：主机 TCP，根归约",
            "容量 4，rank 0–2 在岗，一起求和。")
    for x, label in ((40, "① 提交输入"), (344, "② 根 rank 在主机上归约"), (800, "③ 各自暂存")):
        f.text(x, 124, label, size=16, fill=DARK[PURPLE], bold=True)
    f.box(344, 134, 352, 146, "rank 0 的集合通信线程", ["all_reduce(SUM) · e7 #12", "按来源收齐 3 份输入", "1 + 2 + 3 = 6"], color=PURPLE, fill=SOFT[PURPLE])
    for i in range(3):
        y = 134 + i * 50
        f.box(40, y, 200, 42, f"rank {i} 出 {i + 1}", head_size=16)
        f.box(800, y, 200, 42, f"rank {i} 暂存 6", color=PURPLE, fill=SOFT[PURPLE], head_size=16)
        for x in (240, 696):
            f.arrow([(x, y + 26), (x + 100, y + 26)], MUTED if i == 0 else PURPLE)
            f.text(x + 50, y + 19, "本地" if i == 0 else "TCP", size=14, fill=MUTED, anchor="middle")
    f.box(40, 292, 200, 42, "rank 3 不在岗", color=MUTED, fill=SOFT[MUTED], dash=True, head_size=16)
    f.text(262, 308, "④ Coordinator 收齐 3 份回执，发 RELEASE，各 rank 才写回结果。", size=16, fill=DARK[PURPLE])
    f.text(262, 332, "缺输入或缺回执：超时后中止本轮，不交付部分和。", size=15, fill=DARK[RED])
    f.save()


def fig_cco():
    f = Fig("mp_cco", 1040, 498, "CCO 和 EP：从“全员一起做”到“对单个 peer 做”",
            "按座位准备资源，旧操作排空后才能换表。设备上的收发和等待也要能退出。")
    f.text(40, 126, "现在", size=17, bold=True)
    f.text(560, 126, "要补", size=17, fill=ORANGE, bold=True)
    rows = [
        ("ccoCommCreate(nRanks, rank)", "拓扑靠在场 rank 的 Allgather",
         "ccoCommCreate(maxRanks, 座位布局)", "按容量固定 LSA 布局，空座位不参加初始化"),
        ("ccoWindowRegister", "句柄和 rkey：全员 Allgather",
         "attach_peer / detach_peer", "按座位和世代维护映射、rkey 和窗口目录"),
        ("ccoDevCommCreate", "QP 句柄：全员 AllToAll",
         "connect_peer(seat)", "经元数据通道交换句柄；独立建 QP，排空后才换 endpoints"),
        ("EP 构造和 reset", "隐含 comm.barrier()，部分配置检查还用默认组",
         "按实际参与者校验配置、确认清零完成", "只启动 2 人即可运行；晚到者不拉原成员重建"),
        ("ccoDevComm 按值传进 kernel", "worldSize 是快照，没有 epoch",
         "设备内存里的视图块", "一对 dispatch / combine 共用同一份 epoch 和掩码"),
        ("waitSqSpaceUntil / quietUntil", "可能无限等待，部分 CQE 错误触发断言",
         "发送、接收、flush 和 barrier 都有超时", "出错时各线程块协同退出，向上层报告失败"),
    ]
    for i, (lh, ll, rh, rl) in enumerate(rows):
        y = 136 + i * 58
        f.box(40, y, 460, 50, lh, [ll], color=INK, head_size=16, line_size=14)
        f.box(560, y, 440, 50, rh, [rl], color=ORANGE, fill=SOFT[ORANGE], head_size=16, line_size=14)
        f.arrow([(500, y + 25), (556, y + 25)], ORANGE)
    f.save()


def fig_rail():
    f = Fig("mp_rail", 1280, 474, "跨节点 EP：少一张卡，为什么要删同编号的一对？",
            "v2 / v2_ll 走 RAIL：跨节点只连本地编号相同的卡，再由它在节点内转发。两节点各 8 卡。")
    panels = [
        ("平时：rank 11 → rank 3 → rank 0", MUTED, "11 先发给同编号的 3，3 再转给 0。", "8 条跨节点路径都通。"),
        ("rank 3 挂了：只删它，路就断", RED, "11 没有中继，到不了节点 0 的任何卡。", "只屏蔽 3，11 不会改走直连。"),
        ("3 和 11 一起删：剩下的都通", GREEN, "其余 7 条路径不经过这两张卡，", "每边剩 7 张，照常互通。"),
    ]
    for p, (title, c, l1, l2) in enumerate(panels):
        x = 40 + p * 405
        f.rect(x, 108, 390, 244, stroke=c, sw=2.8 if p == 2 else 1)
        f.text(x + 14, 134, title, size=17, bold=True, fill=DARK.get(c, INK))
        f.text(x + 14, 160, "节点 1", size=14, fill=MUTED)
        f.text(x + (376 if p == 0 else 14), 300, "节点 0", size=14, fill=MUTED, anchor="end" if p == 0 else "start")
        for k in range(8):
            sx = x + 14 + k * 46
            for y, r in ((168, 8 + k), (244, k)):
                if p == 1 and r == 3:
                    col, dash = RED, True
                elif p == 1 and r == 11:
                    col, dash = ORANGE, False
                elif p == 2 and k == 3:
                    col, dash = MUTED, True
                elif p == 0 and r in (11, 3, 0):
                    col, dash = PURPLE, False
                else:
                    col, dash = (GREEN if p == 2 else MUTED), False
                f.rect(sx, y, 40, 36, stroke=col, fill=SOFT[col] if not dash else WHITE, dash=dash, rx=7)
                f.text(sx + 20, y + 24, str(r), size=16, fill=DARK.get(col, col), anchor="middle", bold=col != MUTED)
            if k == 3 and p == 1:
                f.line([(sx + 20, 206), (sx + 20, 242)], RED, dash=True, sw=2.2)
                f.text(sx + 34, 231, "×", size=22, fill=RED, anchor="middle", bold=True)
            elif k == 3 and p == 2:
                pass
            elif k == 3 and p == 0:
                f.arrow([(sx + 20, 205), (sx + 20, 242)], PURPLE)
            else:
                f.line([(sx + 20, 206), (sx + 20, 242)], GREEN if p == 2 else "#c3cad8", sw=1.8)
        if p == 0:
            f.arrow([(x + 172, 282), (x + 172, 294), (x + 34, 294), (x + 34, 283)], PURPLE)
        f.text(x + 14, 322, l1, size=15)
        f.text(x + 14, 342, l2, size=15)
    f.text(40, 384, "三种做法各少几张卡？", size=17, bold=True)
    for i, (h, t, c) in enumerate((("删同编号的一组", "每节点少 1 张：2 节点少 2，N 节点少 N", GREEN), ("删整个节点", "少 8 张。节点数超过 8 时才更划算", ORANGE),
                                   ("换掉 rank 3", "不少，但要有备用卡，并隔离旧写", PURPLE))):
        x = 40 + i * 405
        note(f, x, 394, 390, 62, c, h, size=16)
        f.text(x + 18, 446, t, size=15)
    f.h = 476
    f.save()


LANES = (212, 547, 882)
ACT_W = 310


def Y(y):
    return 108 + (y - 108) * 0.8


def lanes(f):
    names = ("新进程（rank 3）", "Coordinator（在 rank 0 进程里）", "现有成员（rank 0–2）")
    for x, name in zip(LANES, names):
        f.box(x - ACT_W / 2, 108, ACT_W, 34, name, color=INK, solid=True, head_size=16)
        f.line([(x, 142), (x, f.h - 20)], "#c3cad8", dash=True)


def act(f, lane, y, head, lines, color, h=62):
    f.box(LANES[lane] - ACT_W / 2, Y(y), ACT_W, h * 0.8, head, lines, color=color, fill=SOFT[color],
          head_size=16, line_size=14)


def msg(f, y, src, dst, label, color=PURPLE):
    y = Y(y)
    f.arrow([(LANES[src], y), (LANES[dst], y)], color)
    f.text((LANES[src] + LANES[dst]) / 2, y - 7, label, size=14, fill=color, anchor="middle")


def fig_switch():
    f = Fig("mp_switch", 1077, 746, "视图切换：哪一步开始用新名单？",
            "单机从 3 个 rank 扩到 4 个。第 100 步用旧视图 e7，第 101 步才用新视图 e8。")
    legend(f, 930, 34, OWNER[1:])
    lanes(f)

    # The pause is only the part between the last old step and RESUME.
    f.rect(20, Y(172), 26, 176 * 0.8, stroke=GREEN, fill=SOFT[GREEN], rx=6)
    f.rect(20, Y(354), 26, 454 * 0.8, stroke=RED, fill=SOFT[RED], rx=6)
    f.rect(20, Y(814), 26, 82 * 0.8, stroke=GREEN, fill=SOFT[GREEN], rx=6)
    for y, word, c in ((222, "照常服务", GREEN), (545, "业务停顿", RED), (838, "恢复", GREEN)):
        for k, ch in enumerate(word):
            f.text(33, Y(y) + k * 21, ch, size=15, fill=c, anchor="middle", bold=True)
    act(f, 0, 172, "异步 join 已返回 Change", ["连接已试通，权重已加载，仍屏蔽"], PURPLE)
    act(f, 1, 172, "① Prepare：约好切换点", ["第 100 步末和最后一轮集合通信"], PURPLE)
    act(f, 2, 172, "取得同一变更的 Change", ["继续使用 e7，确认切换点和新布局"], PURPLE)
    msg(f, 264, 0, 1, "READY：加入方已就绪")
    msg(f, 264, 2, 1, "READY：同意切换点")

    act(f, 1, 282, "② Quiesce：停发并排空", ["等原成员完成约定的最后一步"], PURPLE)
    msg(f, 374, 1, 0, "保持屏蔽")
    msg(f, 374, 1, 2, "第 100 步后停发")
    act(f, 0, 392, "等待激活", ["不参加旧视图的 barrier"], PURPLE)
    act(f, 2, 392, "dispatch 和 combine 都用 e7", ["排空集合通信、点对点和设备在途写"], ORANGE)
    msg(f, 484, 2, 1, "DRAINED：原成员都已排空")

    act(f, 1, 502, "③ Commit：提交 e8", ["rank 0–3 在岗，暂不放行"], PURPLE)
    for lane in (0, 2):
        msg(f, 594, 1, lane, "wait_commit() 返回安装方案")
        act(f, lane, 612, "换表，仍不发业务", ["切换端点、掩码和布局，复位信号和计数"], ORANGE)
        msg(f, 704, lane, 1, "APPLIED：设备、权重和路由已就绪")

    act(f, 1, 722, "④ Resume：统一放行", ["收齐 4 个 rank 的 APPLIED"], PURPLE)
    for lane in (0, 2):
        msg(f, 814, 1, lane, "RESUME(e8)")
        act(f, lane, 832, "wait_resume() 返回", ["新组可通信，框架就绪后再跑第 101 步"], PURPLE)
    f.save()


def fig_join():
    f = Fig("mp_join", 1077, 764, "加入：rank 3 怎样把通信准备好？",
            "这是 Prepare 的通信部分。集合通信、点对点和 EP 分别试通；不用点对点的组跳过 MORI-IO。")
    legend(f, 760, 34, OWNER)
    lanes(f)

    act(f, 1, 172, "预留座位 3", ["首次分配，或旧进程已被隔离"], PURPLE)
    msg(f, 264, 1, 0, "① 分配座位和新世代号")
    act(f, 0, 282, "启动或复用 RAS", ["检查运行状态、端点和 UUID"], GREEN)
    act(f, 2, 282, "继续使用 e7", ["rank 3 还不参加集合通信和 EP"], PURPLE)

    msg(f, 374, 0, 1, "② 登记 PG 数据地址和 RAS 端点")
    act(f, 1, 392, "座位 3 记为 Inactive", ["只登记候选人，当前 epoch 不变"], PURPLE)
    msg(f, 484, 1, 0, "③ 原成员的端点和窗口目录")
    msg(f, 484, 1, 2, "③ 新成员的端点和世代号")
    act(f, 0, 502, "建立集合通信的数据连接", ["只发测试消息，不参加 e7"], PURPLE)
    act(f, 2, 502, "验证 rank 3 的 PG 连接", ["核对世代和测试消息"], PURPLE)
    act(f, 0, 580, "点对点（启用时）", ["IO 注册对端，双向试写"], GREEN)
    act(f, 2, 580, "点对点（启用时）", ["IO 注册 rank 3，双向试写"], GREEN)
    act(f, 0, 658, "重放窗口，逐个挂接", ["在测试区验证映射和收发"], ORANGE)
    act(f, 2, 658, "CCO attach_peer(3)", ["试通实际路径，保持屏蔽"], ORANGE)
    act(f, 0, 736, "异步调用 join_group", ["取得 Change，尚未获得通信权限"], PURPLE)
    act(f, 2, 736, "确认可以接纳", ["连接已试通，应用已准备好"], PURPLE)
    msg(f, 828, 0, 1, "④ 加入方就绪")
    msg(f, 828, 2, 1, "④ 原成员就绪")
    act(f, 1, 846, "收齐回执，发起变更", ["约定切换点，进入第 4 节的流程"], PURPLE)
    f.save()


def fig_fault():
    f = Fig("mp_fault", 1180, 524, "故障后，什么时候可以继续？",
            "超时是证据，不是判决。Coordinator 先自动停发，等旧写隔离好了，再改名单。")
    legend(f, 0, 0, OWNER)
    for x, s in ((40, "证据来源"), (372, "每个进程"), (584, "rank 0 进程"), (858, "每个幸存进程都要确认")):
        f.text(x, 122, s, size=14, fill=MUTED)
    y0 = 132
    for i, (hd, ln, c) in enumerate((
            ("RAS", "链路断开，或心跳超时", GREEN), ("PG 集合通信", "输入或回执超时，连接断开", PURPLE),
            ("MORI-IO 点对点", "PopPeerFailure 或传输出错", GREEN), ("CCO / EP", "发送、接收、flush 或 barrier 超时", ORANGE))):
        y = y0 + i * 60
        f.box(40, y, 280, 52, hd, [ln], color=c, fill=SOFT[c], head_size=16, line_size=14)
        f.arrow([(320, y + 26), (368, y + 26)], RED)
    f.box(372, y0, 150, 232, "Agent", ["记录步号和世代", "暂停新任务", "上报，不改成员"], color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(522, 248), (580, 248)], RED)
    f.text(551, 239, "证据", size=14, fill=RED, anchor="middle")
    f.box(584, y0, 212, 232, "Coordinator", ["失败步作废，自动停发", "汇总各方证据", "算出新名单", "补齐同编号的一组", "检查 expert 来源"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(796, 248), (854, 248)], PURPLE)
    f.text(825, 239, "通知", size=14, fill=PURPLE, anchor="middle")
    for i, (hd, ln, c) in enumerate((
            ("PG 集合通信", "关闭旧连接，丢弃过期消息", PURPLE), ("点对点（启用时）", "旧 IO key 的围栏须返回 Ok()", GREEN),
            ("EP", "失败步作废，排空或中止", ORANGE), ("CCO", "隔离旧 QP、SDMA 队列和映射", ORANGE))):
        f.box(858, y0 + i * 60, 282, 52, hd, [ln], color=c, fill=SOFT[c], head_size=16, line_size=14)
    f.arrow([(999, 364), (999, 384), (590, 384), (590, 408)], PURPLE)
    f.text(790, 402, "回报排空和隔离结果", size=14, fill=PURPLE, anchor="middle")
    f.box(430, 412, 320, 62, "所有幸存者都确认安全？", ["已排空、旧写已隔离、新路径可用"], color=PURPLE, fill=SOFT[PURPLE], head_size=17, line_size=14)
    f.arrow([(430, 443), (364, 443)], RED)
    f.text(397, 435, "否", size=15, fill=RED, anchor="middle")
    f.box(40, 412, 320, 62, "禁止复用旧窗口", ["C 换新窗口重建组，或 D 全部重启"], color=RED, fill=SOFT[RED], head_size=17, line_size=14)
    f.arrow([(750, 443), (816, 443)], PURPLE)
    f.text(783, 435, "是", size=15, fill=PURPLE, anchor="middle")
    f.box(820, 412, 320, 62, "A 降级 或 B 原位替换", ["按预设策略选，提交后收齐 APPLIED 才放行"], color=GREEN, fill=SOFT[GREEN], head_size=17, line_size=14)
    f.text(40, 508, "心跳超时不能证明进程退出。只给 token 加世代号，也挡不住旧进程写共享计数器。", size=15, fill=RED)
    f.save()


# ---- option comparisons. A purple card marks the current leaning; it is not a decision.

def width(s, size):
    return sum(size if ord(c) > 0x2e80 else size * 0.56 for c in s)


def para(f, x, y, s, w, size=15, fill=INK, bold=False, gap=6):
    """Wrap s to width w and return the next free baseline. ASCII words stay whole."""
    line = ""
    for tok in re.findall(r"[\x21-\x7e]+|.", s):
        if line and width(line + tok, size) > w and tok not in "，。；：、）":
            f.text(x, y, line, size=size, fill=fill, bold=bold)
            y, line = y + size + gap, ""
        line += tok
    if line:
        f.text(x, y, line, size=size, fill=fill, bold=bold)
        y += size + gap
    return y


def chip(f, x, y, w, s, color, h=30, size=15, dash=False, fill=None):
    f.rect(x, y, w, h, stroke=color, fill=fill or SOFT[color], rx=7, dash=dash)
    f.text(x + w / 2, y + h / 2 + size * 0.36, s, size=size, fill=DARK.get(color, color), anchor="middle")


def cards(f, y, h, titles, lean, x0=40, w=1200, gap=16):
    """Draw one titled card per option; return [(x, card width)]."""
    cw = (w - gap * (len(titles) - 1)) / len(titles)
    out = []
    for i, t in enumerate(titles):
        x = x0 + i * (cw + gap)
        on = i in lean
        f.rect(x, y, cw, h, stroke=PURPLE if on else LINE, fill=WHITE, sw=3.2 if on else 1.8)
        f.text(x + 14, y + 30, t, size=18, fill=DARK[PURPLE] if on else INK, bold=True)
        if on:
            f.rect(x + cw - 62, y - 13, 50, 26, fill=LEAN, rx=13, sw=1)
            f.text(x + cw - 37, y + 6, "倾向", size=15, fill=PURPLE, anchor="middle")
        out.append((x, cw))
    return out


def note(f, x, y, w, h, color, title, size=17):
    """White card whose title carries the colour, marked by a short bar."""
    f.rect(x, y, w, h)
    f.rect(x, y + 14, 4, 22, fill=color, rx=2)
    f.text(x + 18, y + 31, title, size=size, fill=DARK.get(color, color), bold=True)


def facts(f, x, y, w, items):
    """(label, text, colour) lines under a card's drawing."""
    for label, s, c in items:
        f.rect(x + 16, y - 9, 8, 8, fill=c, rx=4)
        f.text(x + 32, y, label, size=15, fill=MUTED)
        y = para(f, x + 72, y, s, w - 86) + 7
    return y


def fig_decisions():
    f = Fig("mp_decisions", 1280, 628, "哪些已经定了，哪些还要选？",
            "打勾的已定。下面四行还在讨论：紫色格是目前倾向，每格第二行是主要代价，最右一列会改变倾向。")
    fixed = [
        ("size", "在岗座位的上界", "和 Mooncake 一致", "2.1"),
        ("集合通信", "mori-pg 自己写", "不用 Gloo、RCCL", "2.3"),
        ("点对点", "包一层 MORI-IO", "mori-pg 只管配对和确认", "2.2"),
        ("Coordinator 位置", "在 rank 0 进程里", "rank 0 挂了就全部重启", "2.4"),
        ("成员变更", "由 Coordinator 发起", "应用只报就绪和请求", "5.1"),
    ]
    for i, (q, a, b, sec) in enumerate(fixed):
        x = 40 + i * 242
        f.rect(x, 108, 232, 88)
        f.rect(x + 12, 118, 18, 18, fill=GREEN, rx=9)
        f.path([(x + 16.5, 127), (x + 19.7, 130.5), (x + 26, 123.5)], WHITE, False, 2)
        f.text(x + 37, 132, q, size=15, fill=MUTED)
        f.text(x + 220, 132, sec, size=15, fill=MUTED, anchor="end")
        f.text(x + 12, 158, a, size=18, fill=DARK[GREEN], bold=True)
        f.text(x + 12, 182, b, size=15)
    for i, c in enumerate("ABCD"):
        f.text(180 + i * 212 + 101, 222, c, size=16, fill=MUTED, anchor="middle", bold=True)
    f.text(1036, 222, "什么会改变倾向", size=15, fill=MUTED)
    rows = [
        ("集合通信怎么传", "2.3", [("TCP，根归约", "根是瓶颈"), ("TCP，环形", "断一处全环停"),
         ("GPU 直传", "要再防一遍旧写"), None], {0}, "张量大小和频率"),
        ("连接归谁管", "3.4", [("重建 comm", "保留方也要重建"), ("随 comm 逐个挂接", "N 个 comm 挂 N 次"),
         ("归进程，QP 独占", "新增进程级对象"), ("归进程，QP 共用", "改发送和 flush 语义")], {1}, "comm 个数、是否并发"),
        ("切换停多久", "4.2", [("从头停到尾", "停顿含加载权重"), ("只停换表", "建连要用独立资源"),
         ("新旧视图并存", "窗口和计数器翻倍"), None], {1}, "停顿花在哪一段"),
        ("故障后怎么办", "6.2", [("降级", "缺 expert 要补"), ("原位替换", "要证明旧写已隔离"),
         ("留进程重建组", "窗口要换新内存"), ("全部重启", "停得最久")], {3}, "各做法耗时、有无备用卡"),
    ]
    for r, (q, sec, opts, lean, change) in enumerate(rows):
        y = 232 + r * 66
        f.text(40, y + 26, q, size=17, bold=True)
        f.text(40, y + 47, f"{sec} 节", size=15, fill=MUTED)
        for i, o in enumerate(opts):
            if not o:
                continue
            x, on = 180 + i * 212, i in lean
            f.rect(x, y, 202, 58, fill=LEAN if on else WHITE)
            f.text(x + 101, y + 25, o[0], size=17, fill=PURPLE if on else INK, anchor="middle", bold=True)
            f.text(x + 101, y + 47, o[1], size=15, fill=BODY if on else MUTED, anchor="middle")
        f.text(1036, y + 35, change, size=16)
    f.text(40, 520, "选了一个，会限制另一个", size=17, bold=True)
    links = [
        ("rank 0 → 故障处理", "裁决者和 rank 0 同进程。rank 0 挂了，只能走 D 全部重启。"),
        ("GPU 直传 → 旧写隔离", "多一条旧进程能写进来的路，隔离时也要一起断。"),
        ("降级 / 替换 → 连接", "要能切断所有旧连接。comm 多时更适合归进程管。"),
        ("RAIL → 降级", "跨节点不能只少一个，要把同编号的一组一起删。"),
    ]
    for i, (h, t) in enumerate(links):
        x = 40 + i * 303
        note(f, x, 530, 291, 78, RED, h, size=16)
        para(f, x + 18, 579, t, 262, fill=BODY, gap=4)
    f.save()


def fig_numbering():
    f = Fig("mp_numbering", 1040, 418, "size = 最大在岗座位号 + 1",
            "容量 4，rank i 出 i + 1。座位号始终不变，变的只有掩码和 size；两者跟着视图一起切换。")
    f.rect(40, 108, 960, 260)
    for x, h, a in ((58, "成员变化", "start"), (262, "座位（灰色是空位，补 0）", "start"), (668, "size", "middle"),
                    (744, "人数", "middle"), (814, "求和", "middle"), (860, "all_gather", "start")):
        f.text(x, 130, h, size=15, fill=MUTED, anchor=a)
    rows = [
        ("启动 0、1", "还有两个空位", "1100"), ("扩容 2、3", "尾部增加，size 变大", "1111"),
        ("rank 1 退出", "中间空一个，size 不变", "1011"), ("rank 3 也退出", "尾部减少，size 变小", "1010"),
    ]
    for r, (h, sub, mask) in enumerate(rows):
        y = 140 + r * 56
        on = [c == "1" for c in mask]
        size = max(i for i, a in enumerate(on) if a) + 1
        vals = [i + 1 if a else 0 for i, a in enumerate(on)]
        f.text(58, y + 21, h, size=17, bold=True)
        f.text(58, y + 42, sub, size=15, fill=MUTED)
        f.rect(257, y, size * 92 + 3, 50, stroke=PURPLE, fill="#f5f5f7", rx=10, dash=True)
        for i in range(4):
            c = GREEN if on[i] else MUTED
            f.rect(262 + i * 92, y + 5, 86, 40, stroke=c, fill=SOFT[c], rx=8)
            f.text(280 + i * 92, y + 31, str(i), size=15, fill=MUTED, anchor="middle")
            f.text(314 + i * 92, y + 33, str(vals[i]), size=21, fill=c, anchor="middle", bold=True)
        f.text(668, y + 33, str(size), size=22, fill=DARK[PURPLE], bold=True, anchor="middle")
        f.text(744, y + 33, str(sum(on)), size=20, anchor="middle")
        f.text(814, y + 33, str(sum(vals)), size=20, anchor="middle")
        f.text(860, y + 32, str(vals[:size]), size=18)
    f.text(40, 394, "size 不是人数：第三、四行都比人数大。判断谁在岗看 active_ranks，数人数时数其中的 1。", size=16, fill=DARK[RED])
    f.save()


def fig_transport():
    f = Fig("mp_transport", 1280, 616, "自己写集合通信，数据怎么传？",
            "以 4 个 rank 的 all_reduce 为例。接口、配对和裁决都一样，只换中间的传输，可以按组、按大小选。")
    names = ["A. 主机 TCP，根归约", "B. 主机 TCP，环形", "C. GPU 直传（XGMI / RDMA）"]
    fs = [
        [("好处", "最简单；只和新人建连接，超时自己定", GREEN), ("代价", "根要收发全部数据，张量或人数一大就慢", RED),
         ("适合", "调度同步、统计这类小张量", MUTED)],
        [("好处", "流量平摊到每个 rank，不需要新硬件路径", GREEN), ("代价", "一个 rank 卡住，整环都停；换人要重排环", RED),
         ("适合", "中等张量，或人数较多", MUTED)],
        [("好处", "不经主机，大张量快；Mooncake 也是这样做", GREEN), ("代价", "旧写隔离、flush、超时都要再做一遍", RED),
         ("适合", "TP 组这类每步都有的大张量", MUTED)],
    ]
    for i, ((x, w), ft) in enumerate(zip(cards(f, 116, 296, names, {0}), fs)):
        if i == 0:
            chip(f, x + 145, 160, 100, "rank 0 根", PURPLE, h=36)
            for k in range(3):
                xx = x + 24 + k * 122
                chip(f, xx, 236, 98, f"rank {k + 1}", MUTED, h=36)
                f.arrow([(x + 165 + k * 30, 198), (xx + 49, 234)], PURPLE, both=True)
            f.text(x + w / 2, 294, "GPU → 主机暂存 → TCP → GPU", size=15, fill=MUTED, anchor="middle")
        elif i == 1:
            pos = [(x + 60, 160), (x + 230, 160), (x + 230, 236), (x + 60, 236)]
            for k, (a, b) in enumerate(pos):
                chip(f, a, b, 100, f"rank {k}", MUTED, h=36)
            f.arrow([(x + 160, 178), (x + 226, 178)], PURPLE)
            f.arrow([(x + 280, 196), (x + 280, 234)], PURPLE)
            f.arrow([(x + 230, 254), (x + 164, 254)], PURPLE)
            f.arrow([(x + 110, 236), (x + 110, 200)], PURPLE)
            f.text(x + w / 2, 294, "GPU → 主机暂存 → TCP → GPU", size=15, fill=MUTED, anchor="middle")
        else:
            pos = [(x + 60, 160), (x + 230, 160), (x + 60, 236), (x + 230, 236)]
            for k, (a, b) in enumerate(pos):
                chip(f, a, b, 100, f"GPU {k}", ORANGE, h=36)
            f.arrow([(x + 160, 178), (x + 230, 178)], ORANGE, both=True)
            f.arrow([(x + 160, 254), (x + 230, 254)], ORANGE, both=True)
            f.arrow([(x + 110, 196), (x + 110, 236)], ORANGE, both=True)
            f.arrow([(x + 280, 196), (x + 280, 236)], ORANGE, both=True)
            f.text(x + w / 2, 294, "GPU → 对端 GPU 工作区", size=15, fill=MUTED, anchor="middle")
        facts(f, x, 328, w, ft)
    f.text(40, 446, "每次都要“全员收齐才写回”吗？看失败时有没有别人兜底", size=18, bold=True)
    life = [
        ("启动", "求最小显存、分发 CCO ID", "要。失败就启动失败", GREEN),
        ("forward 内", "MLP 同步、DP attention", "可以省。整步裁决会作废失败步", PURPLE),
        ("扩缩容 / 恢复", "分发位置表、元数据、权重", "可以省。不回 APPLIED 就不放行", PURPLE),
        ("其他时候", "EPLB 统计、在线更新权重", "一定要。没有别的兜底，最容易漏", RED),
    ]
    for i, (h, ex, who, c) in enumerate(life):
        x = 40 + i * 304
        note(f, x, 460, 288, 104, c, h, size=18)
        f.text(x + 18, 517, ex, size=15, fill=MUTED)
        f.text(x + 18, 544, who, size=16)
    f.text(40, 594, "省掉这一轮，每次少一次到 Coordinator 的往返；代价是有的 rank 已写回、有的没有，只能靠上层作废。",
           size=16, fill=MUTED)
    f.save()


def fig_coordinator():
    f = Fig("mp_coordinator", 1080, 442, "Coordinator 和 rank 0 在同一个进程",
            "每个进程都有 Agent，只有 rank 0 多一个 Coordinator。右边是不同 rank 失联时的结果。")
    f.rect(40, 108, 304, 256, stroke=PURPLE, sw=2.8)
    f.text(54, 133, "rank 0 进程", size=18, bold=True)
    f.box(54, 144, 276, 78, "Coordinator", ["独立线程，串行处理消息", "不等 GPU，也不等框架"], color=PURPLE, fill=SOFT[PURPLE])
    f.box(54, 246, 132, 48, "Agent", ["同其他进程"], color=PURPLE, fill=SOFT[PURPLE], head_size=16, line_size=14)
    f.box(198, 246, 132, 48, "TCPStore", ["发布地址"], color=MUTED, fill=SOFT[MUTED], head_size=16, line_size=14)
    f.arrow([(120, 244), (120, 224)], PURPLE, both=True)
    f.box(54, 304, 276, 48, "框架、EP、GPU", ["和其他 rank 一样参加业务"], color=INK, fill=SOFT[INK], head_size=16, line_size=14)
    for k in range(3):
        y = 108 + k * 88
        f.rect(432, y, 216, 80)
        f.text(446, y + 25, f"rank {k + 1} 进程", size=16, bold=True)
        chip(f, 446, y + 36, 78, "Agent", PURPLE, h=32)
        chip(f, 534, y + 36, 100, "框架、EP", INK, h=32)
        f.path([(432, y + 52), (388, y + 52), (388, 183), (372, 183)], PURPLE, False, 1.6)
    f.arrow([(376, 183), (334, 183)], PURPLE)
    for y, c, h, ls in (
        (108, ORANGE, "rank 1、2、3 失联", ("Coordinator 还在：自动停发、收集证据", "再发起降级、替换或重建组", "跨节点时，同编号的一组一起处理")),
        (240, RED, "rank 0 失联", ("裁决者和 Store 一起没了，不自动选主", "其他 Agent 到期收不到回应，自己停发", "只能全部重启，换新的 world_id"))):
        note(f, 680, y, 360, 124, c, h)
        for k, t in enumerate(ls):
            f.text(698, y + 58 + k * 25, t, size=16)
    f.text(40, 390, "由此固定的限制：rank 0 不能缩掉，也不能原位替换；它那一组同编号的卡也要保留。", size=16, fill=DARK[RED])
    f.text(40, 416, "rank 0 的 GPU 卡住但进程还在时，Coordinator 仍能工作：线程不依赖 GPU，也不被 Python 锁挡住。", size=16)
    f.save()


def fig_p2p():
    f = Fig("mp_p2p", 1077, 552, "点对点：mori-pg 管配对和确认，MORI-IO 管传输",
            "rank 1 把一块 expert 权重发给 rank 2。只有这两个 rank 参加，不经过 Coordinator。")
    legend(f, 930, 34, ((PURPLE, "mori-pg"), (GREEN, "MORI-IO")))
    names = ("rank 1（发送方）", "MORI-IO", "rank 2（接收方）")
    for x, name in zip(LANES, names):
        f.box(x - ACT_W / 2, 108, ACT_W, 34, name, color=INK, solid=True, head_size=16)
        f.line([(x, 142), (x, Y(576))], "#c3cad8", dash=True)
    act(f, 0, 170, "dist.isend(权重, dst=2)", ["登记请求，立即返回 Work"], PURPLE)
    act(f, 2, 170, "dist.irecv(缓冲, src=1)", ["登记请求，准备暂存区"], PURPLE)
    f.arrow([(LANES[0], Y(262)), (LANES[2], Y(262))], PURPLE, both=True)
    f.text(LANES[1], Y(262) - 7, "① 配对：组、视图、座位、世代、tag、顺序；核对长度和类型", size=15, fill=PURPLE, anchor="middle")
    f.arrow([(LANES[2], Y(304)), (LANES[0], Y(304))], PURPLE)
    f.text(LANES[1], Y(304) - 7, "② 暂存区的 MemoryDesc", size=15, fill=PURPLE, anchor="middle")
    act(f, 1, 326, "③ RDMA 写入暂存区", ["带 TransferUniqueId 的完成通知"], GREEN)
    f.arrow([(LANES[0], Y(357)), (LANES[1] - ACT_W / 2 - 4, Y(357))], GREEN)
    f.arrow([(LANES[1] + ACT_W / 2, Y(357)), (LANES[2], Y(357))], GREEN)
    act(f, 0, 410, "本地写完成", ["还不能算发送成功"], GREEN)
    act(f, 2, 410, "④ PopInboundTransferStatus", ["全部到达后，才拷到用户缓冲"], GREEN)
    f.arrow([(LANES[2], Y(502)), (LANES[0], Y(502))], PURPLE)
    f.text(LANES[1], Y(502) - 7, "⑤ 回执", size=15, fill=PURPLE, anchor="middle")
    act(f, 0, 520, "Work 成功", ["双方都确认过"], PURPLE)
    act(f, 2, 520, "Work 成功", ["新权重等整批成功才启用"], PURPLE)
    f.text(40, 512, "失败时：通知丢失、重复或世代不符，都不交付；暂存区先隔离，确认不会再被写才回收。", size=16, fill=DARK[RED])
    f.text(40, 538, "一批里有一个失败，整批权重作废。先只支持能按 peer 围栏的 RDMA，不悄悄换成别的路径。", size=16)
    f.save()


def fig_conn():
    f = Fig("mp_conn", 1280, 504, "rank 3 加入时，rank 0 要新建哪些连接？",
            "rank 0 有两个 comm（两种 EP 配置），已连 rank 1、2。橙线是这次新建的，灰线不动。假设每个 comm 对每个 peer 一条 QP。")
    names = ["A. 重建 comm", "B. 随 comm 逐个挂接", "C. 归进程，QP 独占", "D. 归进程，QP 共用"]
    fs = [
        [("好处", "CCO 几乎不改", GREEN), ("代价", "保留方也重建窗口和 EP，显存短时翻倍", RED), ("适合", "只用于故障后重建组", MUTED)],
        [("好处", "comm 互不影响，行为不变", GREEN), ("代价", "每个 comm 挂一次；断开时漏一个就留下旧写入口", RED), ("适合", "comm 少，建连够快", MUTED)],
        [("好处", "断开只有一个入口，不漏", GREEN), ("代价", "新增进程级对象和引用计数，QP 数不减", RED), ("适合", "comm 多，或更看重隔离", MUTED)],
        [("好处", "新建 comm 不用重连", GREEN), ("代价", "发送队列和 flush 要重做，一条出错波及多个 comm", RED), ("适合", "频繁建销毁 comm", MUTED)],
    ]
    count = ["新建 6 条", "新建 2 条", "新建 2 条", "新建 1 条（或按池大小）"]
    for i, ((x, w), ft) in enumerate(zip(cards(f, 116, 376, names, {1}), fs)):
        f.rect(x + 12, 160, 118, 186, stroke=LINE, fill=SOFT[MUTED])
        f.text(x + 71, 340, "rank 0", size=15, fill=MUTED, anchor="middle")
        cy = (196, 270)
        for k, y in enumerate(cy):
            chip(f, x + 20, y - 16, 62 if i > 1 else 102, f"comm {k + 1}", ORANGE, h=34)
        if i > 1:
            f.rect(x + 92, 172, 32, 142, stroke=PURPLE, fill=SOFT[PURPLE], rx=6)
            for k, ch in enumerate("连接管理"):
                f.text(x + 108, 204 + k * 26, ch, size=15, fill=DARK[PURPLE], anchor="middle")
        for p in range(3):
            py = 186 + p * 56
            new = p == 2
            chip(f, x + w - 78, py - 17, 66, f"rank {p + 1}", GREEN if new else MUTED, h=34)
            x0 = x + (124 if i > 1 else 122)
            if i == 3:
                f.line([(x0, 186 + p * 56), (x + w - 78, py)], ORANGE if new else MUTED, sw=3.6)
            else:
                for k, y in enumerate(cy):
                    c = ORANGE if new or i == 0 else "#b6bcc6"
                    yy = py - 6 + 12 * k
                    f.line([(x0, yy if i == 2 else y - 5 + p * 5), (x + w - 78, yy)], c, sw=2.4)
        f.text(x + 14, 376, count[i], size=17, bold=True, fill=DARK[ORANGE])
        facts(f, x, 406, w, ft)
    f.save()


def fig_pause():
    f = Fig("mp_pause", 1240, 484, "切换时停多久？",
            "红色底是业务停顿。长度只表示先后和包含关系，不是实测时间。")
    f.rect(40, 108, 1160, 228)
    G, O, V = GREEN, ORANGE, PURPLE
    rows = [
        (118, "A. 从头停到尾", "最容易做对", (322, 1000, 50), [(200, 114, "旧步", G), (328, 250, "建连、加载权重", O), (586, 80, "排空", V),
         (674, 120, "换表、确认", V), (802, 192, "重捕获 graph", O), (1008, 180, "新步", G)], []),
        (178, "B. 只停换表", "倾向", (580, 800, 78), [(200, 374, "旧步照常", G), (586, 80, "排空", V), (674, 120, "换表、确认", V),
         (808, 186, "新步（先用 eager）", G), (1002, 186, "新步", G)], [(328, 246, "建连、加载权重", O), (808, 186, "重捕获 graph，若需要", O)]),
        (262, "C. 新旧并存", "窗口、计数器各两份", None, [(200, 466, "旧步用旧视图", G)],
         [(328, 246, "建连、加载权重", O), (630, 558, "新步直接用新视图", G)]),
    ]
    for r, (y, n, sub, stop, main, back) in enumerate(rows):
        if stop:
            f.rect(stop[0], y, stop[1] - stop[0], stop[2] - 4, fill=SOFT[RED], stroke=RED, rx=8)
        f.text(54, y + 26, n, size=17, bold=True, fill=DARK[PURPLE] if r == 1 else INK)
        f.text(54, y + 47, sub, size=15, fill=PURPLE if r == 1 else MUTED)
        for x, w, t, c in main:
            chip(f, x, y + 7, w, t, c, h=32)
        for x, w, t, c in back:
            chip(f, x, y + 41, w, t, c, h=28, dash=c == O)
    f.text(1188, 262 + 28, "几乎不停，但仍要约定切换步", size=15, fill=MUTED, anchor="end")
    can = [
        ("能提前做", G, ["PG 和 EP 建连、试通、注册窗口", "新人从磁盘或备份加载权重"]),
        ("有条件才能提前", O, ["保留方接手 expert：要有备用槽", "graph：换表后能重放就不用重捕获"]),
        ("只能停着做", RED, ["排空、换表、清计数", "全员确认"]),
    ]
    for i, (h, c, ls) in enumerate(can):
        x = 40 + i * 390
        note(f, x, 350, 380, 98, c, h)
        for k, t in enumerate(ls):
            f.text(x + 18, 407 + k * 24, t, size=15)
    f.h = 468
    f.save()


def fig_change():
    f = Fig("mp_change", 1240, 470, "成员变更由 Coordinator 发起",
            "别人只提供信息：谁想进来、谁要退、谁失联、谁已就绪。算名单、约切换点、提交，都由 Coordinator 做。")
    src = [
        ("新进程登记", "连接已试通，权重已加载", GREEN), ("框架或编排器请求", "目标规模，或要退出的 rank", INK),
        ("RAS、PG、EP 上报", "心跳断、通信超时", RED),
    ]
    for i, (h, t, c) in enumerate(src):
        y = 108 + i * 66
        f.box(40, y, 262, 56, h, [t], color=c, fill=SOFT[c], head_size=17)
        f.arrow([(302, y + 28), (358, y + 28)], MUTED)
    f.rect(362, 108, 500, 188, stroke=PURPLE, sw=2.8)
    f.text(380, 134, "Coordinator", size=18, bold=True, fill=DARK[PURPLE])
    steps = [("查", "容量够不够，expert 是否都有来源"), ("补", "跨节点时，把同编号的一组补齐"), ("问", "等各 rank 回“就绪”，应用没准备好就不切"),
             ("切", "一次提交整份新名单，不出中间视图")]
    for k, (a, t) in enumerate(steps):
        y = 146 + k * 36
        chip(f, 380, y, 30, a, PURPLE, h=28)
        f.text(422, y + 20, t, size=16)
    outs = [("扩容", "名单加 2、3", GREEN), ("缩容", "退出方排空后离开", INK), ("故障", "先停发，再按预设策略改名单", RED)]
    for i, (h, t, c) in enumerate(outs):
        y = 108 + i * 66
        f.arrow([(862, y + 28), (918, y + 28)], PURPLE)
        f.box(922, y, 278, 56, h, [t], color=c, fill=SOFT[c], head_size=17)
    f.text(40, 326, "例：两节点各 8 卡，rank 3 失联", size=17, bold=True)
    flow = [("rank 3 失联", "旧名单 {0..15}", 168, RED), ("自动停发", "失败步作废", 150, PURPLE), ("算出新名单", "3 和 11 同编号，一起删", 208, PURPLE),
            ("各方确认", "3 的旧写已隔离，11 已排空", 238, ORANGE), ("一次提交", "14 个 rank 继续", 146, PURPLE), ("补 expert", "收齐确认后放行", 150, GREEN)]
    x = 40
    for k, (h, t, w, c) in enumerate(flow):
        f.box(x, 338, w, 58, h, [t] if t else [], color=c, fill=SOFT[c], head_size=16)
        if k < len(flow) - 1:
            f.arrow([(x + w, 367), (x + w + 18, 367)], MUTED)
        x += w + 20
    f.text(40, 424, "应用不再提议，但仍有否决权：不回“就绪”，Coordinator 就不能提交。计划变更到期没收齐就取消；故障时到期就全部重启。", size=16)
    f.text(40, 450, "Mooncake 也会自动移出失联的 rank，但只移出它一个；加入则要在岗成员来提议。", size=16, fill=MUTED)
    f.save()


def fig_recovery():
    f = Fig("mp_recovery", 1280, 484, "rank 3 故障后，四种做法各保留了什么？",
            "单节点 4 卡为例。绿色保留，橙色部分重做，红色全部重来。越往下停得越久，对隔离的要求越低。")
    for x, h in ((54, "做法"), (208, "进程"), (462, "权重"), (576, "窗口"), (690, "连接"), (804, "graph"), (926, "成立的前提")):
        f.text(x, 122, h, size=15, fill=MUTED)
    K, P_, R = GREEN, ORANGE, RED
    rows = [
        ("A. 降级", "少一个 rank", "ooo-", [("补缺的", P_), ("保留", K), ("断开 1 个", K), ("看能否重放", P_)],
         "旧写已隔离；expert 有副本或能重载；跨节点时删同编号的一组"),
        ("B. 原位替换", "容量不变", "ooon", [("新人加载", P_), ("换 1 份", P_), ("换 1 个", P_), ("看能否重放", P_)],
         "旧写已隔离；有备用 GPU。跨节点时一张都不用少"),
        ("C. 留进程重建组", "人数按新名单", "ooo?", [("本地保留", K), ("全换新内存", R), ("全部重建", R), ("重新捕获", R)],
         "幸存进程健康；不再碰旧窗口；被远端注册过的权重要隔离"),
        ("D. 全部重启", "必须始终可用", "nnnn", [("重新加载", R), ("重建", R), ("重建", R), ("重新捕获", R)],
         "旧进程确认都已退出；有人负责拉起；在途请求丢失或重算"),
    ]
    for r, (n, sub, seats, cells, need) in enumerate(rows):
        y = 132 + r * 72
        f.rect(40, y, 1200, 64, stroke=PURPLE, sw=3 if r == 3 else 1)
        f.text(54, y + 28, n, size=17, bold=True)
        f.text(54, y + 50, sub, size=15, fill=PURPLE if r == 3 else MUTED)
        for k, st in enumerate(seats):
            xx = 208 + k * 60
            c, t, d = {"o": (GREEN, "原", False), "n": (ORANGE, "新", False), "-": (MUTED, "空", True),
                       "?": (MUTED, "新/空", True)}[st]
            f.rect(xx, y + 8, 54, 48, stroke=c, fill=SOFT[c], dash=d, rx=8)
            f.text(xx + 27, y + 28, str(k), size=16, fill=c, anchor="middle", bold=True)
            f.text(xx + 27, y + 48, t, size=14, fill=c, anchor="middle")
        for k, (t, c) in enumerate(cells):
            chip(f, 456 + k * 114, y + 8, 108, t, c, h=48)
        para(f, 926, y + 27, need, 304)
    f.text(40, 444, "旧进程只是卡住时，同机映射撤不回来，A、B 也得换物理内存，和 C 的差别就小了。", size=16, fill=DARK[RED])
    f.text(40, 470, "坏的是 rank 0 时，Coordinator 也没了，只能 D。A、B 可以组合：先降级恢复服务，再原位接回。", size=16)
    f.save()


def fig_frameworks():
    f = Fig("mp_frameworks", 1180, 552, "两套框架各改哪些文件？",
            "SGLang 换掉 Mooncake PG；vLLM 保留自己的换组和编排，只复用 MORI EP。")
    legend(f, 930, 34, OWNER[1:])
    cols = [
        (40, 582, "SGLang（python/sglang/srt/）", PURPLE, [
            ("启动", "parallel_hook.py · bootstrap.py · parallel_state.py", "加 mori / mori-cpu 选项和独立 Store；去掉 Mooncake 硬依赖", PURPLE),
            ("调度同步", "dp_attn.py · dp_attention.py", "空位填 IDLE；graph 配置只比较在岗行", PURPLE),
            ("EP", "moriep.py", "复用同一个 EP 对象，绑定布局版本", ORANGE),
            ("扩缩容", "elastic_ep.py · model_runner.py", "改用 Change；以 Coordinator 快照为准，不再本地改位", PURPLE),
            ("EPLB", "expert_distribution.py · expert_location_updater.py", "先写备用槽，整批成功才发布；按座位表找节点", PURPLE),
            ("输出", "调度器输出队列", "等整步裁决后才发 token", PURPLE)]),
        (636, 504, "vLLM（vllm/）", ORANGE, [
            ("生命周期", "all2all.py", "窗口、op、连接从 manager 里拿出来长期持有", ORANGE),
            ("能力检查", "config/parallel.py", "没验证的拓扑报错，不退回 v1", ORANGE),
            ("扩缩容", "elastic_execute.py", "预连 → 隔离预热 → 排空 → 换表", ORANGE),
            ("graph", "can_reuse_fused_moe_kernel", "重放测试通过才复用，否则重捕获", ORANGE),
            ("故障", "gpu_worker_sentinel.py", "接 mask 四个钩子，声明 v2 支持容错", ORANGE),
            ("编排器", "retry / scale_down", "补整步裁决和旧写隔离", INK)]),
    ]
    for x, w, t, c, rows in cols:
        f.text(x, 122, t, size=17, bold=True, fill=DARK[c])
        for r, (stage, files, what, col) in enumerate(rows):
            y = 132 + r * 62
            f.rect(x, y, w, 55)
            f.rect(x, y + 13, 4, 29, fill=col, rx=2)
            f.text(x + 20, y + 34, stage, size=17, bold=True, fill=DARK.get(col, col))
            f.text(x + 104, y + 22, files, size=14, fill=MUTED)
            f.text(x + 104, y + 45, what, size=16)
    f.text(40, 526, "SGLang 先按 PP=1、attention DP 验收；缩容先用 attn_tp_size=1。", size=16, fill=MUTED)
    f.text(636, 526, "vLLM 按 Ray DP、PP=1、开 EPLB 验收；原位接回只在 SGLang 验收。", size=16, fill=MUTED)
    f.save()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fig in (fig_layers, fig_pg_runtime, fig_collective, fig_cco, fig_rail,
                fig_switch, fig_join, fig_fault, fig_decisions, fig_numbering, fig_transport,
                fig_coordinator, fig_p2p, fig_conn, fig_pause, fig_change, fig_recovery, fig_frameworks):
        fig()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("mp_*.svg"))))
