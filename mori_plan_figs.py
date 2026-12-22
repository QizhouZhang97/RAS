"""Generate the figures (mp_*.svg) of MORI_PLAN.md.

Usage: python3 mori_plan_figs.py   (no dependencies; writes figures/moriplan/)

Colours mean the same thing in every figure: green = exists and is used as is (RAS, MORI-IO),
orange = exists and has to change (CCO, EP), purple = new (mori-pg). Red is for faults only.
"""

from pathlib import Path

import mooncake_pg_reading_figs as base
from mooncake_pg_reading_figs import GREEN, INK, LINE, MUTED, ORANGE, PURPLE, RED, SOFT, Fig

OUT = Path(__file__).parent / "figures" / "moriplan"


def legend(f, x, y, items, step=170):
    for i, (c, s) in enumerate(items):
        xx = x + i * step
        f.rect(xx, y, 18, 18, stroke=c, fill=SOFT[c], rx=4)
        f.text(xx + 26, y + 15, s, size=15, fill=MUTED)


STATUS = ((GREEN, "已有，直接用"), (ORANGE, "要改造"), (PURPLE, "新写"))
OWNER = ((GREEN, "RAS / MORI-IO"), (ORANGE, "CCO / EP"), (PURPLE, "mori-pg"))


def fig_layers():
    f = Fig("mp_layers", 1280, 770, "分层：谁管什么",
            "PG 核心只管成员。RAS 出证据，MORI-IO 做 PG 的主机侧通信，CCO 做 EP 的 GPU 数据面。")
    legend(f, 760, 34, STATUS)

    f.box(40, 112, 1200, 52, "框架：SGLang / vLLM", color=MUTED, fill=SOFT[MUTED])
    f.arrow([(320, 164), (320, 206)], MUTED)
    f.arrow([(960, 164), (960, 206)], MUTED)

    f.box(40, 210, 560, 74, "torch 后端 mori + mori.pg",
          ["dist.* 集合通信；join_group / activate_ranks / deactivate_ranks"],
          color=PURPLE, fill=SOFT[PURPLE], line_size=14)
    f.box(680, 210, 560, 74, "MORI EP（elastic 接口）", ["dispatch / combine；connect_ranks、mask"],
          color=ORANGE, fill=SOFT[ORANGE], line_size=14)

    f.arrow([(320, 284), (320, 336)], PURPLE)
    f.box(40, 340, 560, 110, "mori-pg 核心",
          ["Coordinator（rank 0）+ Agent（每个进程）", "GroupView：epoch、座位表、active 掩码"],
          color=PURPLE, fill=SOFT[PURPLE])

    f.box(40, 530, 260, 96, "RAS", ["心跳 1 s，超时 20 s", "每个进程一个 UUID"],
          color=GREEN, fill=SOFT[GREEN])
    f.box(340, 530, 260, 96, "MORI-IO", ["运行时增删 peer、读写", "故障事件、围栏"],
          color=GREEN, fill=SOFT[GREEN])
    f.box(680, 530, 560, 96, "CCO", ["GPU 发起的单边通信", "要补：座位化，按 peer 挂接和断开"],
          color=ORANGE, fill=SOFT[ORANGE])

    f.arrow([(170, 526), (170, 454)], GREEN)
    f.text(182, 496, "存活证据", size=14, fill=GREEN)
    f.arrow([(470, 454), (470, 526)], GREEN, both=True)
    f.text(482, 496, "集合通信、点对点", size=14, fill=GREEN)

    f.arrow([(600, 372), (640, 372), (640, 247), (676, 247)], PURPLE)
    f.text(650, 318, "掩码、世代号", size=14, fill=PURPLE)
    f.arrow([(600, 420), (820, 420), (820, 526)], PURPLE)
    f.text(612, 410, "挂接 / 断开 peer", size=14, fill=PURPLE)
    f.arrow([(1060, 284), (1060, 526)], ORANGE)
    f.text(1072, 410, "数据面", size=14, fill=ORANGE)

    f.line([(40, 656), (1240, 656)])
    f.text(40, 686, "一个座位，三个身份（Coordinator 的座位表把它们绑在一起）", size=16, bold=True)
    f.box(40, 702, 360, 46, "rank：座位号，固定不变", color=MUTED, fill=SOFT[MUTED], head_size=15)
    f.box(460, 702, 360, 46, "IO EngineKey：pg/组/座位/代号", color=GREEN, fill=SOFT[GREEN], head_size=15)
    f.box(880, 702, 360, 46, "RAS RuntimeUuid：每个进程一个", color=GREEN, fill=SOFT[GREEN], head_size=15)
    f.text(430, 731, "＝", size=18, fill=MUTED, anchor="middle")
    f.text(850, 731, "＝", size=18, fill=MUTED, anchor="middle")
    f.save()


def fig_inbox():
    f = Fig("mp_inbox", 1280, 540, "PG 的集合通信怎么走 MORI-IO",
            "all_reduce 的例子：rank 0–2 在岗，各出 rank + 1；rank 3 是空座位。")
    for i, (s, c) in enumerate((("① 把数据写进对方收件区里自己那一格", INK),
                                ("② 数据写成功后，再写提交字", INK),
                                ("③ 等齐在岗座位的提交字，本地归约", INK))):
        f.text(40, 160 + i * 38, s, size=16, fill=c)
    f.text(40, 300, "等某一格超时：上报证据，不改成员", size=16, fill=RED)
    f.text(40, 344, "空座位直接跳过", size=15, fill=MUTED)
    f.text(40, 372, "每个 rank 都有一份收件区，图里只画 rank 0 的", size=15, fill=MUTED)

    x0, step, w = 484, 186, 166
    f.rect(x0 - 12, 250, 3 * step + w + 24, 140, stroke=LINE, fill="#f9fafb")
    f.text(x0, 380, "rank 0 的收件区（主机内存，按座位分格）", size=14, fill=MUTED)
    for i in range(4):
        x = x0 + i * step
        cx = x + w / 2
        if i < 3:
            f.box(x, 130, w, 64, f"rank {i}", [f"出 {i + 1}"], color=INK)
            c = MUTED if i == 0 else GREEN
            f.arrow([(cx, 194), (cx, 258)], c)
            f.text(cx + 10, 232, "本地拷贝" if i == 0 else "IO 写", size=14, fill=c)
            f.box(x, 262, w, 84, f"座位 {i}", [f"数据 {i + 1}", "提交字 e7 #12"],
                  color=c, fill="#ffffff", head_size=16, line_size=14)
        else:
            f.box(x, 130, w, 64, "rank 3", ["不在岗"], color=MUTED, dash=True)
            f.box(x, 262, w, 84, "座位 3", ["空"], color=MUTED, fill="#f3f4f6", dash=True,
                  head_size=16, line_size=14)
    mid = x0 + (3 * step + w) / 2
    f.arrow([(mid, 390), (mid, 436)], PURPLE)
    f.box(mid - 200, 440, 400, 56, "本地归约：1 + 2 + 3 = 6", color=PURPLE, fill=SOFT[PURPLE])
    f.save()


def fig_cco():
    f = Fig("mp_cco", 1280, 500, "CCO 要补什么：从“全员一起做”到“对单个 peer 做”",
            "左边是现在的四个入口，右边是对应要补的入口。")
    f.text(40, 136, "现在", size=17, bold=True)
    f.text(700, 136, "要补", size=17, fill=ORANGE, bold=True)
    rows = [
        ("ccoCommCreate(nRanks, rank)", "拓扑靠在场 rank 的 Allgather",
         "ccoCommCreate(maxRanks, 座位布局)", "拓扑从布局算，允许空座位"),
        ("ccoWindowRegister", "句柄和 rkey：全员 Allgather",
         "attach_peer / detach_peer", "导入映射 + rkey；mapPeer 已是单 peer 函数"),
        ("ccoDevCommCreate", "QP 句柄：全员 AllToAll",
         "connect_peer(seat)", "QP 句柄经 PG 转发，原地改 endpoints 表"),
        ("ccoDevComm 按值传进 kernel", "worldSize 是快照，没有 epoch",
         "设备内存里的视图块", "epoch + active 掩码，kernel 开头读"),
    ]
    for i, (lh, ll, rh, rl) in enumerate(rows):
        y = 152 + i * 82
        f.box(40, y, 540, 64, lh, [ll], color=MUTED, fill=SOFT[MUTED], head_size=16, line_size=14)
        f.box(700, y, 540, 64, rh, [rl], color=ORANGE, fill=SOFT[ORANGE], head_size=16, line_size=14)
        f.arrow([(580, y + 32), (696, y + 32)], ORANGE)
    f.save()


LANES = (220, 640, 1060)
ACT_W = 330


def act(f, lane, y, head, lines, color, h=62):
    f.box(LANES[lane] - ACT_W / 2, y, ACT_W, h, head, lines, color=color, fill=SOFT[color],
          head_size=16, line_size=14)


def msg(f, y, src, dst, label, color=PURPLE):
    f.arrow([(LANES[src], y), (LANES[dst], y)], color)
    f.text((LANES[src] + LANES[dst]) / 2, y - 9, label, size=14, fill=color, anchor="middle")


def fig_join():
    h = 900
    f = Fig("mp_join", 1280, h, "加入：rank 3 进组（扩容和替换是同一条流程）",
            "加入方准备好并声明，现有成员提议，Coordinator 检查后提交。")
    legend(f, 760, 34, OWNER)
    for x, s in zip(LANES, ("新进程（rank 3）", "Coordinator（在 rank 0 进程里）", "现有成员（rank 0–2 的 Agent）")):
        f.box(x - ACT_W / 2, 108, ACT_W, 44, s, color=INK, fill=SOFT[INK], head_size=16)
        f.line([(x, 152), (x, h - 30)], dash=True)

    act(f, 0, 172, "建 IOEngine", ["RAS 随之启动"], GREEN)

    msg(f, 264, 0, 1, "① 注册：座位 3、EngineDesc、进程代号")
    act(f, 1, 282, "座位 3 记为 Inactive", ["epoch + 1"], PURPLE)

    msg(f, 374, 1, 2, "② 推视图")
    msg(f, 374, 1, 0, "② 窗口目录")
    act(f, 2, 392, "IO 注册 peer 3", ["RAS 链路和心跳自动建立"], GREEN)
    act(f, 0, 392, "重放全部窗口", ["attach 每个在岗 peer"], ORANGE)
    act(f, 2, 470, "CCO attach_peer(3)", ["映射和 QP 建好，保持屏蔽"], ORANGE)
    act(f, 0, 470, "join_group()", ["等待激活"], PURPLE)

    msg(f, 562, 2, 1, "③ 回执")
    msg(f, 562, 0, 1, "③ 已就绪")
    act(f, 2, 580, "activate_ranks([3])", [], PURPLE, h=48)

    msg(f, 658, 2, 1, "④ 提案")
    act(f, 1, 676, "检查后提交新 epoch", ["回执齐全；链路矩阵两两 CONNECTED"], PURPLE)

    msg(f, 768, 1, 2, "⑤ 新视图")
    msg(f, 768, 1, 0, "⑤ 新视图")
    act(f, 2, 786, "掩码翻位，世代号更新", ["EP kernel 下一次开头生效"], ORANGE)
    act(f, 0, 786, "掩码翻位，世代号更新", ["join_group 返回"], ORANGE)
    f.save()


def fig_fault():
    f = Fig("mp_fault", 1280, 570, "故障摘除：rank 3 的进程没了",
            "数据面只上报，成员只由 Coordinator 改。")
    legend(f, 760, 34, OWNER)
    for x, s in ((40, "证据来源"), (500, "每个进程"), (750, "rank 0 进程"), (1030, "每个幸存进程落地")):
        f.text(x, 136, s, size=14, fill=MUTED)

    y0 = 150
    sources = [
        ("RAS", "链路断开，或心跳超时", GREEN),
        ("MORI-IO", "PopPeerFailure：发送时 QP 出错", GREEN),
        ("EP kernel", "等 peer 超时，置本地 mask", ORANGE),
        ("PG 集合通信", "等收件格超时", PURPLE),
    ]
    for i, (hd, ln, c) in enumerate(sources):
        y = y0 + i * 74
        f.box(40, y, 380, 56, hd, [ln], color=c, fill=SOFT[c], head_size=16, line_size=14)
        f.arrow([(420, y + 28), (496, y + 28)], RED)

    f.box(500, y0, 170, 278, "Agent", ["只上报", "不改成员"], color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(670, y0 + 139), (746, y0 + 139)], RED)
    f.text(708, y0 + 129, "证据", size=14, fill=RED, anchor="middle")
    f.box(750, y0, 200, 278, "Coordinator", ["对账窗口", "算健康集合", "提交新视图", "epoch + 1"],
          color=PURPLE, fill=SOFT[PURPLE])

    actions = [
        ("EP：屏蔽座位 3", ORANGE),
        ("CCO：detach_peer(3)", ORANGE),
        ("IO：围栏旧 EngineKey", GREEN),
    ]
    for i, (hd, c) in enumerate(actions):
        y = y0 + 26 + i * 85
        f.arrow([(950, y + 28), (1026, y + 28)], PURPLE)
        f.box(1030, y, 210, 56, hd, color=c, fill=SOFT[c], head_size=16)
    f.text(988, y0 + 44, "新视图", size=14, fill=PURPLE, anchor="middle")

    f.line([(40, 466), (1240, 466)])
    f.text(40, 500, "替换进程用新的 EngineKey 注册，旧 key 一直围着，不用解除。", size=15)
    f.text(40, 530, "同节点的 XGMI / LSA 映射切不掉：靠 RAS 确认进程已退出，或在数据里带世代号。",
           size=15, fill=RED)
    f.save()


def fig_roadmap():
    f = Fig("mp_roadmap", 1280, 420, "顺序",
            "1a 和 1b 互不依赖，可以并行。每一步都有单独的验收。")
    f.box(40, 124, 270, 110, "1a  PG 核心",
          ["Coordinator / Agent / 视图", "集合通信走 MORI-IO", "验收：两个 world 的 epoch 表"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.text(175, 260, "并行", size=14, fill=MUTED, anchor="middle")
    f.box(40, 274, 270, 110, "1b  CCO 按 peer 挂接",
          ["座位化；attach / connect", "验收：挂接后 put 和 signal 通"],
          color=ORANGE, fill=SOFT[ORANGE])
    f.arrow([(310, 179), (336, 179), (336, 236), (356, 236)], MUTED)
    f.arrow([(310, 329), (336, 329), (336, 272), (356, 272)], MUTED)
    f.box(360, 199, 270, 110, "2  计划内加入和缩容",
          ["PG 视图驱动 CCO 和 EP", "验收：EP 2 → 4 → 2 不重建"],
          color=ORANGE, fill=SOFT[ORANGE])
    f.arrow([(630, 254), (676, 254)], MUTED)
    f.box(680, 199, 270, 110, "3  故障摘除",
          ["四路证据、围栏、裁决", "验收：杀进程后幸存者继续"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(950, 254), (996, 254)], MUTED)
    f.box(1000, 199, 240, 110, "4  接框架",
          ["SGLang 后端和 dispatcher", "vLLM manager 钩子"],
          color=MUTED, fill=SOFT[MUTED], line_size=14)
    f.save()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    base.OUT = OUT
    for fig in (fig_layers, fig_inbox, fig_cco, fig_join, fig_fault, fig_roadmap):
        fig()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("mp_*.svg"))))
