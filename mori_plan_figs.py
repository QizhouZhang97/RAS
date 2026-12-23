"""Generate the figures (mp_*.svg) of MORI_PLAN.md.

Usage: python3 mori_plan_figs.py   (no dependencies; writes figures/moriplan/)

The look (white page, outlined boxes, pale fills) and the drawing class come from mooncake_pg_reading_figs.py, so
these figures match the survey and the reading notes. Colours: orange = Coordinator, blue = Agent / mori-pg,
green = EP / CCO and running members, purple = RAS / MORI-IO, red = faults. In option figures blue marks the leaning.
"""

import re
from pathlib import Path

import mooncake_pg_join_example_fig as je
import mooncake_pg_reading_figs as base
from mooncake_pg_reading_figs import BLUE, GREEN, INK, LINE, MUTED, ORANGE, PURPLE, RED, SOFT

OUT = Path(__file__).parent / "figures" / "moriplan"
WHITE, BODY = "#ffffff", INK


class Fig(base.Fig):
    def save(self):
        keep, base.OUT = base.OUT, OUT
        try:
            super().save()
        finally:
            base.OUT = keep


def legend(f, x, y, items, step=140):
    x, y = f.w - 40 - step * len(items), 48
    for i, (c, s) in enumerate(items):
        xx = x + i * step
        f.rect(xx, y + 2, 14, 14, stroke=None, fill=c, rx=3)
        f.text(xx + 22, y + 15, s, size=15, fill=MUTED)


OWNER = ((PURPLE, "RAS / MORI-IO"), (GREEN, "CCO / EP"), (BLUE, "mori-pg"))

def path_legend(f):
    for x, label, color, dash in ((728, "数据路径", INK, False), (896, "控制消息", BLUE, True)):
        f.arrow([(x, 40), (x + 48, 40)], color, dash=dash, sw=2.8)
        f.text(x + 58, 46, label, size=17)


def component(f, x, y, w, h, color, title, *lines):
    f.box(x, y, w, h, title, lines, color=color, fill=SOFT[color],
          head_size=22, line_size=19)


def fig_components():
    f = Fig("mp_components", 1410, 1250, "每个进程里有什么，哪些由 MORI 现有模块来做",
            "结构照 Mooncake PG（阅读笔记第 2 章）。每个进程都一样，只有 rank 0 多一个 Coordinator；rank 1 左右翻过来画，对端的模块正好相对。")
    PW = 600
    for i, x in enumerate((40, 770)):
        flip = i == 1  # rank 1 is drawn mirrored, so RAS faces RAS and ccoDevComm faces ccoDevComm

        def X(a, w=0):
            return x + PW - a - w if flip else x + a

        def box(a, y, w, h, *args, **kw):
            f.box(X(a, w), y, w, h, *args, **kw)

        def arrow(pts, *args, **kw):
            f.arrow([(X(a), y) for a, y in pts], *args, **kw)

        def text(a, y, t, anchor="start", **kw):
            if flip:
                anchor = {"start": "end", "end": "start"}.get(anchor, anchor)
            f.text(X(a), y, t, anchor=anchor, **kw)

        f.rect(x, 108, PW, 644, fill="#f9fafb")
        f.text(x + 20, 138, f"rank {i} 进程", size=19, bold=True)
        if i == 0:
            f.box(x + 50, 150, 530, 70, "Coordinator（全局唯一）",
                  ["成员变更：自己发起、裁决、下发 GroupView", "每一步、每次集合通信：收齐回执才放行"],
                  color=ORANGE, fill=SOFT[ORANGE], line_size=14)
        else:
            f.text(x + PW - 20, 138, "没有 Coordinator", size=15, fill=MUTED, anchor="end")
        # control plane: Agent <- LinkManager <- RAS; the Agent also tells RAS who the peers are
        box(50, 270, 170, 74, "Agent", ["注册、心跳、上报"], color=BLUE, fill=SOFT[BLUE])
        box(250, 270, 164, 74, "LinkManager", ["按 uuid 对到座位"], color=BLUE, fill=SOFT[BLUE], line_size=14)
        box(446, 270, 134, 74, "MORI RAS", ["进程间 TCP 心跳"], color=PURPLE, fill=SOFT[PURPLE], line_size=14)
        arrow([(250, 307), (224, 307)], BLUE)
        arrow([(446, 307), (418, 307)], PURPLE)
        arrow([(196, 270), (196, 250), (513, 250), (513, 266)], PURPLE, dash=True)
        text(354, 243, "启动 RAS，登记 peer 端点（要补）", size=14, fill=PURPLE, anchor="middle")
        # the Backend wraps its ccoComms, as MooncakeBackend wraps MooncakeCommunicator: the view enters once
        f.rect(X(178, 402), 396, 402, 76, stroke=BLUE, fill=SOFT[BLUE])
        f.text(X(298), 419, "MoriBackend", size=18, fill=BLUE, anchor="middle", bold=True)
        f.text(X(298), 441, "接 PyTorch 调用，每组一个", size=14, anchor="middle")
        f.text(X(298), 463, "主机名单和 epoch；包住 ccoComm", size=14, anchor="middle")
        box(424, 404, 150, 60, "ccoComm", ["Communicator，0 到多个"], color=GREEN, fill=SOFT[GREEN], head_size=16, line_size=12)
        arrow([(200, 344), (200, 392)], BLUE)
        text(212, 370, "GroupView：带着 ccoComm 一起换，换完回 ACK", size=14, fill=BLUE)
        # the recovery thread is control plane: a column of its own beside the data stack, under the Agent
        box(50, 396, 118, 298, "恢复线程", ["收两层的故障", "报给 Agent", "不改成员"], color=BLUE, fill=SOFT[BLUE], head_size=16, line_size=14)
        arrow([(109, 396), (109, 348)], RED)
        # data plane: one layer of operations, one layer of routes
        ops = [(178, 124, "Collective", "根归约", BLUE, 16), (312, 124, "p2p", "配对、确认", BLUE, 16),
               (446, 134, "dispatch/combine", "EP v2", GREEN, 14)]
        for oa, w, h1, l1, c1, hs in ops:
            box(oa, 510, w, 66, h1, [l1], color=c1, fill=SOFT[c1], head_size=hs, line_size=14)
            arrow([(oa + w / 2, 472), (oa + w / 2, 506)], MUTED)
        text(248, 495, "all_reduce", size=14, fill=MUTED)
        text(382, 495, "isend / irecv", size=14, fill=MUTED)
        # routes: host TCP is always there; XGMI / SDMA / RDMA are the connections a ccoDevComm holds
        box(178, 624, 122, 76, "主机 TCP", ["PG 自己的连接", "一直都在"], color=BLUE, fill=SOFT[BLUE], head_size=16, line_size=13)
        f.rect(X(312, 268), 624, 268, 76, stroke=GREEN, fill=SOFT[GREEN])
        text(322, 642, "ccoDevComm 持有的连接", size=13, fill=GREEN, bold=True)
        for ra, h1, l1 in ((320, "XGMI", "同机映射"), (406, "SDMA", "同机拷贝"), (492, "RDMA", "跨节点 QP")):
            box(ra, 650, 80, 44, h1, [l1], color=GREEN, fill=WHITE, head_size=14, line_size=11)
        # Collective and p2p share one choice of route: TCP first, a ccoDevComm later for big tensors
        f.line([(X(240), 576), (X(240), 596), (X(374), 596), (X(374), 576)], BLUE, sw=2.2)
        arrow([(240, 596), (240, 620)], BLUE)
        arrow([(374, 596), (374, 620)], BLUE, dash=True)
        text(248, 614, "先走这条", size=12, fill=BLUE)
        text(382, 614, "以后：大张量", size=12, fill=BLUE)
        arrow([(513, 576), (513, 620)], GREEN)
        # ccoComm has to reach the DevComms built on it: that registry does not exist yet
        arrow([(580, 434), (591, 434), (591, 606), (556, 606), (556, 620)], GREEN, dash=True)
        text(585, 599, "换表", size=14, fill=GREEN, anchor="end")
        for da in (239, 446):
            f.line([(X(da), 700), (X(da), 722)], RED, sw=2.2)
        arrow([(446, 722), (109, 722), (109, 698)], RED)
        text(124, 742, "超时、报错", size=14, fill=RED)

    # between the processes: Agent <-> Coordinator, RAS <-> RAS, ccoDevComm <-> ccoDevComm
    f.arrow([(175, 270), (175, 224)], BLUE, both=True)
    f.arrow([(1235, 270), (1235, 165), (624, 165)], BLUE, both=True)
    f.text(800, 188, "上行：注册、心跳、链路、停发回执、ACK、每步结果", size=14, fill=BLUE)
    f.text(800, 210, "下行：GroupView、停发请求、放行或作废", size=14, fill=BLUE)
    for y, c, t in ((307, PURPLE, "RAS 心跳"), (661, GREEN, "EP 数据")):
        f.arrow([(620, y), (790, y)], c, both=True)
        f.text(705, y - 10, t, size=14, fill=c, anchor="middle")

    for x, c, t in ((40, BLUE, "mori-pg，新写（Coordinator 也是）"), (340, PURPLE, "MORI RAS：现成的，要补 peer 登记"),
                    (660, GREEN, "MORI 现有的，要改"), (870, RED, "故障只上报，不改成员"),
                    (1090, MUTED, "虚线：现在没有，要补")):
        f.rect(x, 770, 14, 14, stroke=None, fill=c, rx=3)
        f.text(x + 22, 783, t, size=15)

    f.text(40, 826, "和 Mooncake PG 逐个对照", size=18, bold=True)
    X = (56, 220, 580, 1130)
    for x, t in zip(X, ("模块", "Mooncake 怎么做", "MORI 怎么做", "从哪来")):
        f.text(x, 852, t, size=14, fill=MUTED)
    rows = [
        ("Coordinator", "CoordinatorHost + 状态机", "照着写；加自己发起、停发、同编号一起删、每步放行", "新写", ORANGE),
        ("Agent", "AgentHost + 状态机", "照着写；加停发请求和回执；启动 RAS 并登记 peer", "新写", BLUE),
        ("LinkManager", "经 Transfer Engine 写对端的签到表", "RAS 快照按 uuid 对到座位，再加 PG、CCO 的试通结果", "新写一层，底下用 RAS", PURPLE),
        ("MORI RAS", "没有对应模块", "现在只跟着 IOEngine 建链；补不靠引擎的 peer 登记", "现有，要补 peer 登记", PURPLE),
        ("MoriBackend", "MooncakeBackend：包一个 Communicator", "照着写；包住 ccoComm；CPU 组没有它，名单放 MoriBackend", "新写，薄薄一层", BLUE),
        ("Communicator", "MooncakeCommunicator", "ccoComm：窗口、LSA 已有；补 active_ranks、epoch、换视图", "现有，要改", GREEN),
        ("ccoDevComm", "并在 Communicator 里", "持有 XGMI、SDMA、RDMA 的连接；要登记到 comm 上才能换表", "现有，要改", GREEN),
        ("恢复线程", "只接 all_reduce kernel 的故障", "接主机 TCP 和 ccoDevComm 两层的故障", "新写", BLUE),
        ("Collective", "集合通信：GPU kernel 自己发 RDMA", "先走主机 TCP，根归约；大张量以后走 ccoDevComm（2.3）", "新写", BLUE),
        ("p2p", "点对点：主机线程经 Transfer Engine", "配对和确认自己写；先走主机 TCP，先不用 MORI-IO（2.2）", "新写", BLUE),
        ("dispatch / combine", "Mooncake EP，不在 PG 里", "MORI EP v2，成员从 ccoComm 读；补屏蔽和超时（第 3 章）", "现有，要改", GREEN),
        ("框架", "停发、排空、搬 expert", "同左；再加暂存输出，整步放行才发 token（图里没画）", "SGLang、vLLM 要改", INK),
    ]
    for r, (m, a, b, src, c) in enumerate(rows):
        y = 862 + r * 31
        f.rect(40, y, 1330, 27, rx=6, sw=1.4)
        for x, t, col in zip(X, (m, a, b, src), (c, INK, INK, c)):
            f.text(x, y + 19, t, size=15, fill=col, bold=x == X[0])
    f.save()


def fig_components_v2():
    """Candidate redraw of mp_components, not referenced by the plan yet."""
    f = Fig("mp_components_v2", 1410, 1322, "候选：每个进程里有什么（按调用路径重画）",
            "和现在的图相比：EP 由框架直接调；ccoComm 放到它持有的连接上；Collective 由根放行；RAS 标成可选。rank 1 左右翻过来画。")
    PW = 600
    for i, x in enumerate((40, 770)):
        flip = i == 1

        def X(a, w=0):
            return x + PW - a - w if flip else x + a

        def box(a, y, w, h, *args, **kw):
            f.box(X(a, w), y, w, h, *args, **kw)

        def arrow(pts, *args, **kw):
            f.arrow([(X(a), y) for a, y in pts], *args, **kw)

        def text(a, y, t, anchor="start", **kw):
            if flip:
                anchor = {"start": "end", "end": "start"}.get(anchor, anchor)
            f.text(X(a), y, t, anchor=anchor, **kw)

        f.rect(x, 108, PW, 708, fill="#f9fafb")
        f.text(x + 20, 138, f"rank {i} 进程", size=19, bold=True)
        if i == 0:
            f.box(x + 50, 150, 530, 70, "Coordinator（全局唯一）",
                  ["成员变更：自己发起、裁决、下发 GroupView", "每一步：收齐各 rank 的结果才放行（Collective 由根放行）"],
                  color=ORANGE, fill=SOFT[ORANGE], line_size=14)
        else:
            f.text(x + PW - 20, 138, "没有 Coordinator", size=15, fill=MUTED, anchor="end")
        # control plane
        box(50, 270, 170, 74, "Agent", ["注册、心跳、上报"], color=BLUE, fill=SOFT[BLUE])
        box(250, 270, 164, 74, "LinkManager", ["各 rank 的试通结果"], color=BLUE, fill=SOFT[BLUE], line_size=14)
        box(446, 270, 134, 74, "MORI RAS", ["可选：主机心跳", "第一版可先不用"], color=PURPLE, fill=WHITE, dash=True, head_size=16, line_size=13)
        arrow([(250, 307), (224, 307)], BLUE)
        arrow([(446, 307), (418, 307)], PURPLE, dash=True)
        # the framework is the caller of both paths, and the other end of the per-step protocol
        box(236, 384, 344, 50, "框架（SGLang / vLLM）", ["停发、排空、暂存输出"], color=INK, fill=WHITE, head_size=16, line_size=13)
        arrow([(250, 384), (250, 366), (210, 366), (210, 348)], BLUE, both=True)
        text(258, 372, "停发请求和回执、每步结果和放行", size=13, fill=BLUE)
        arrow([(300, 434), (300, 462)], MUTED)
        text(308, 453, "dist.*", size=14, fill=MUTED)
        arrow([(513, 434), (513, 570)], MUTED)
        text(521, 500, "直接调", size=14, fill=MUTED)
        # MoriBackend: only the PG operations go through it; it keeps a registry of ccoComms for view changes
        box(178, 466, 258, 70, "MoriBackend", ["接 PyTorch 调用，每组一个", "名单、epoch；登记的 ccoComm"], color=BLUE, fill=SOFT[BLUE], line_size=14)
        arrow([(185, 344), (185, 462)], BLUE)
        text(177, 440, "GroupView", size=14, fill=BLUE, anchor="end")
        # operations
        for oa, w, h1, l1, c1, hs in ((178, 124, "Collective", "根归约、根放行", BLUE, 16), (312, 124, "p2p", "配对、确认", BLUE, 16),
                                      (446, 134, "dispatch/combine", "EP v2", GREEN, 14)):
            box(oa, 574, w, 66, h1, [l1], color=c1, fill=SOFT[c1], head_size=hs, line_size=14)
        arrow([(240, 536), (240, 570)], MUTED)
        arrow([(374, 536), (374, 570)], MUTED)
        # routes
        box(178, 688, 122, 76, "主机 TCP", ["PG 自己的连接", "一直都在"], color=BLUE, fill=SOFT[BLUE], head_size=16, line_size=13)
        f.rect(X(312, 268), 688, 268, 76, stroke=GREEN, fill=SOFT[GREEN])
        text(322, 706, "ccoComm 和它的 ccoDevComm", size=13, fill=GREEN, bold=True)
        for ra, h1, l1 in ((320, "XGMI", "comm 的窗口"), (406, "SDMA", "comm 的队列"), (492, "RDMA", "DevComm 的 QP")):
            box(ra, 714, 80, 44, h1, [l1], color=GREEN, fill=WHITE, head_size=14, line_size=10)
        f.line([(X(240), 640), (X(240), 660), (X(374), 660), (X(374), 640)], BLUE, sw=2.2)
        arrow([(240, 660), (240, 684)], BLUE)
        arrow([(374, 660), (374, 684)], BLUE, dash=True)
        text(248, 678, "先走这条", size=12, fill=BLUE)
        text(382, 678, "以后", size=12, fill=BLUE)
        arrow([(513, 640), (513, 684)], GREEN)
        # view change reaches the ccoComm through the registry: this path does not exist yet
        arrow([(436, 501), (441, 501), (441, 684)], BLUE, dash=True)
        text(447, 559, "换视图", size=13, fill=BLUE)
        # recovery thread: a watchdog beside the data plane
        box(50, 574, 118, 190, "恢复线程", ["看门狗", "收超时、报错", "报给 Agent"], color=BLUE, fill=SOFT[BLUE], head_size=16, line_size=14)
        arrow([(80, 574), (80, 348)], RED)
        for da in (239, 446):
            f.line([(X(da), 764), (X(da), 786)], RED, sw=2.2)
        arrow([(446, 786), (109, 786), (109, 768)], RED)
        text(124, 806, "超时、报错", size=14, fill=RED)

    f.arrow([(175, 270), (175, 224)], BLUE, both=True)
    f.arrow([(1235, 270), (1235, 165), (624, 165)], BLUE, both=True)
    f.text(800, 188, "上行：注册、心跳、链路、停发回执、ACK、每步结果", size=14, fill=BLUE)
    f.text(800, 210, "下行：GroupView、停发请求、整步放行或作废", size=14, fill=BLUE)
    f.arrow([(620, 307), (790, 307)], PURPLE, both=True, dash=True)
    f.text(705, 297, "RAS 心跳（可选）", size=14, fill=PURPLE, anchor="middle")
    f.arrow([(620, 726), (790, 726)], GREEN, both=True)
    f.text(705, 716, "EP 数据", size=14, fill=GREEN, anchor="middle")

    for x, c, t in ((40, BLUE, "mori-pg，新写（Coordinator 也是）"), (340, PURPLE, "MORI RAS：可选"),
                    (500, GREEN, "MORI 现有的，要改"), (690, RED, "故障只上报，不改成员"), (900, MUTED, "虚线：现在没有，要补，或可选"),
                    (1160, INK, "灰箭头：调用路径")):
        f.rect(x, 834, 14, 14, stroke=None, fill=c, rx=3)
        f.text(x + 22, 847, t, size=15)

    f.text(40, 890, "和 Mooncake PG 逐个对照", size=18, bold=True)
    X4 = (56, 220, 580, 1130)
    for x, t in zip(X4, ("模块", "Mooncake 怎么做", "MORI 怎么做", "从哪来")):
        f.text(x, 916, t, size=14, fill=MUTED)
    rows = [
        ("Coordinator", "CoordinatorHost + 状态机", "成员变更和整步放行；Collective 的放行交给根", "新写", ORANGE),
        ("Agent", "AgentHost + 状态机", "照着写；加停发请求和回执、每步结果", "新写", BLUE),
        ("LinkManager", "经 Transfer Engine 写对端的签到表", "汇总 PG、CCO 的试通结果；有 RAS 时再加它的快照", "新写", BLUE),
        ("MORI RAS", "没有对应模块", "可选。进程死活 Agent 心跳已能发现；要用就补 peer 登记", "现有，可先不用", PURPLE),
        ("MoriBackend", "MooncakeBackend：创建并拥有 Communicator", "只接 dist.*；持有名单；登记框架建的 ccoComm", "新写", BLUE),
        ("Communicator", "MooncakeCommunicator", "ccoComm：管窗口和 SDMA 队列；补 active_ranks、epoch、换视图", "现有，要改", GREEN),
        ("ccoDevComm", "并在 Communicator 里", "RDMA 的 QP 在这里；要登记到 comm 上才能换表", "现有，要改", GREEN),
        ("恢复线程", "只接 all_reduce kernel 的故障", "看门狗；收主机 TCP 和 CCO 的超时、报错", "新写", BLUE),
        ("Collective", "集合通信：GPU kernel 自己发 RDMA", "先走主机 TCP；根归约，也由根放行（2.3）", "新写", BLUE),
        ("p2p", "点对点：主机线程经 Transfer Engine", "配对和确认自己写；先走主机 TCP，先不用 MORI-IO（2.2）", "新写", BLUE),
        ("dispatch / combine", "Mooncake EP，不在 PG 里", "框架直接调，不经过 PG；成员从 ccoComm 读（第 3 章）", "现有，要改", GREEN),
        ("框架", "停发、排空、搬 expert", "同左；再加暂存输出，整步放行才发 token", "SGLang、vLLM 要改", INK),
    ]
    for r, (m, a, b, src, c) in enumerate(rows):
        y = 926 + r * 31
        f.rect(40, y, 1330, 27, rx=6, sw=1.4)
        for x, t, col in zip(X4, (m, a, b, src), (c, INK, INK, c)):
            f.text(x, y + 19, t, size=15, fill=col, bold=x == X4[0])
    f.save()


def fig_pg_runtime():
    f = Fig("mp_pg_runtime", 1080, 616, "mori-pg 内部：谁传张量，谁做裁决？",
            "以 all_reduce 为例，根 rank 负责计算，Coordinator 只收回执、裁决本轮成败。两者是不同的线程。")
    path_legend(f)
    component(f, 32, 118, 270, 108, BLUE, "MoriBackend",
              "每组一个：mori / mori-cpu", "主机侧的 epoch 和名单")
    component(f, 424, 118, 242, 108, BLUE, "Agent · 每进程一个", "维护独立控制通道")
    component(f, 794, 118, 254, 108, ORANGE, "Coordinator", "每个 world 的 rank 0")
    for left, right, request, response in (
        (302, 424, "请求、就绪", "GroupView"),
        (666, 794, "请求、回执", "视图、裁决"),
    ):
        x = (left + right) / 2
        f.arrow([(left, 154), (right - 4, 154)], BLUE, dash=True)
        f.text(x, 143, request, size=18, fill=BLUE, anchor="middle")
        f.arrow([(right, 188), (left + 4, 188)], BLUE, dash=True)
        f.text(x, 214, response, size=18, fill=BLUE, anchor="middle")

    component(f, 32, 322, 208, 104, GREEN, "点对点匹配", "匹配后走主机 TCP")
    component(f, 424, 322, 242, 104, GREEN, "集合通信线程", "暂存结果，放行才写回")
    f.box(794, 322, 254, 104, "同组其他 rank", ["对端的集合通信线程"],
          color=MUTED, fill=SOFT[MUTED], head_size=22, line_size=19)
    f.arrow([(75, 226), (75, 318)], INK)
    f.text(90, 281, "send / recv", size=19)
    f.arrow([(272, 226), (272, 374), (420, 374)], INK)
    f.text(346, 361, "all_reduce", size=19, anchor="middle")
    f.arrow([(666, 374), (794, 374)], INK, both=True)
    f.text(730, 361, "PG 专用 TCP", size=18, anchor="middle")
    f.arrow([(441, 322), (441, 230)], BLUE, dash=True)
    f.text(453, 280, "暂存回执", size=18, fill=BLUE)
    f.arrow([(547, 226), (547, 318)], BLUE, dash=True)
    f.text(559, 280, "放行或中止", size=18, fill=BLUE)

    f.line([(32, 458), (1048, 458)])
    f.text(32, 497, "示例：world W 的 G 组更换 rank 3 的进程，座位不变，rank_epoch 从 1 变成 2。", size=20, bold=True)
    component(f, 32, 520, 320, 76, PURPLE, "RAS · RuntimeUuid", "新进程的 UUID，多个组共享")
    component(f, 380, 520, 320, 76, BLUE, "PG 会话", "G 组 · 座位 3 · 第 2 代")
    component(f, 728, 520, 320, 76, GREEN, "CCO 端点", "窗口和 QP：座位 3 · 第 2 代")
    f.save()


def fig_collective():
    f = Fig("mp_collective", 1040, 356, "集合通信：主机 TCP，根归约",
            "容量 4，rank 0–2 在岗，一起求和。")
    for x, label in ((40, "① 提交输入"), (344, "② 根 rank 在主机上归约"), (800, "③ 各自暂存")):
        f.text(x, 124, label, size=16, fill=GREEN, bold=True)
    f.box(344, 134, 352, 146, "rank 0 的集合通信线程", ["all_reduce(SUM) · epoch 7 第 12 次", "按来源收齐 3 份输入", "1 + 2 + 3 = 6"], color=GREEN, fill=SOFT[GREEN])
    for i in range(3):
        y = 134 + i * 50
        f.box(40, y, 200, 42, f"rank {i} 出 {i + 1}", head_size=16)
        f.box(800, y, 200, 42, f"rank {i} 暂存 6", color=GREEN, fill=SOFT[GREEN], head_size=16)
        for x in (240, 696):
            f.arrow([(x, y + 26), (x + 100, y + 26)], MUTED if i == 0 else GREEN)
            f.text(x + 50, y + 19, "本地" if i == 0 else "TCP", size=14, fill=MUTED, anchor="middle")
    f.box(40, 292, 200, 42, "rank 3 不在岗", color=MUTED, fill=SOFT[MUTED], dash=True, head_size=16)
    f.text(262, 308, "④ Coordinator 收齐 3 份回执，发 RELEASE，各 rank 才写回结果。", size=16, fill=ORANGE)
    f.text(262, 332, "缺输入或缺回执：超时后中止本轮，不交付部分和。", size=15, fill=RED)
    f.save()


def fig_cco():
    f = Fig("mp_cco", 1040, 614, "CCO 和 EP：从“全员一起做”到“对单个 peer 做”",
            "按座位准备资源，旧操作排空后才能换表。设备上的收发和等待也要能退出。")
    f.text(40, 126, "现在", size=17, bold=True)
    f.text(560, 126, "要补", size=17, fill=GREEN, bold=True)
    rows = [
        ("ccoCommCreate(nRanks, rank)", "rank 0 等齐全员后关闭监听；拓扑靠 Allgather",
         "ccoCommCreate(maxRanks, 座位布局)", "不走 bootstrap，元数据经 Agent；空座位不参加"),
        ("ccoWindowRegister", "句柄和 rkey：全员 Allgather",
         "attach_peer / detach_peer", "按座位和 rank_epoch 维护映射、rkey 和窗口目录"),
        ("ccoDevCommCreate", "QP 句柄：全员交换；comm 不记录建出的 DevComm",
         "DevComm 登记表 + connect_peer(seat)", "逐个建 QP；排空后原地改表，kernel 下次启动生效"),
        ("EP 构造和 reset", "隐含 comm.barrier()，部分配置检查还用默认组",
         "按实际参与者校验配置、确认清零完成", "只启动 2 人即可运行；晚到者不拉原成员重建"),
        ("ccoDevComm 按值传进 kernel", "里面是指针；没有 epoch，也不知道谁在岗",
         "设备内存里的视图块", "一对 dispatch / combine 共用同一份 epoch 和掩码"),
        ("EP kernel 的自旋、waitSqSpaceUntil / quietUntil", "约 17 处加两个循环，都没有超时；部分 CQE 错误触发断言",
         "发送、接收、flush 和 barrier 都有超时", "出错时各线程块协同退出，向上层报告失败"),
        ("路由：DroppedExpert", "只丢弃编号越界的 expert；空位上的照发",
         "按 active_ranks 检查", "路由到空位报错，不当 padding 丢掉"),
        ("hip 和 flydsl 两个后端", "跨节点、AsyncLL 只有 hip；SGLang 已固定 hip",
         "只做 hip", "vLLM 改成指定 hip；flydsl 下开弹性直接报错"),
    ]
    for i, (lh, ll, rh, rl) in enumerate(rows):
        y = 136 + i * 58
        f.box(40, y, 460, 50, lh, [ll], color=INK, head_size=16, line_size=14)
        f.box(560, y, 440, 50, rh, [rl], color=GREEN, fill=SOFT[GREEN], head_size=16, line_size=14)
        f.arrow([(500, y + 25), (556, y + 25)], GREEN)
    f.save()


def fig_kernels():
    f = Fig("mp_kernels", 1010, 478, "三种 kernel 的“连接”不一样",
            "每节点画 4 张卡。绿框是同机映射，紫线是跨节点 QP。红色虚线是删掉 rank 3 后断开的连接。")
    panels = [
        (40, "IntraNode（单节点）", None, ["没有 QP：同机映射和 SDMA 队列", "加入是映射，退出是撤销映射",
                                        "旧写只能靠进程退出或换物理内存"]),
        (360, "v2 / v2_ll（跨节点）", "rail", ["QP 只连同编号的卡（RAIL）", "删 rank 3，rank 7 就断路",
                                           "所以同编号的一组一起删（3.3）"]),
        (680, "AsyncLL（跨节点）", "full", ["每对跨节点 rank 都有 QP", "断的只是连到 3 的，不用一起删",
                                         "加入一个 rank 要建的 QP 多得多"]),
    ]
    S, G = 42, 14
    for x, title, mode, notes in panels:
        f.rect(x, 108, 290, 350, fill="#f9fafb")
        f.text(x + 18, 138, title, size=18, bold=True)
        mids = {}
        for n in range(2 if mode else 1):
            ny = 152 + n * 124
            f.rect(x + 18, ny, 254, 74, stroke=GREEN, fill=SOFT[GREEN], rx=10)
            f.text(x + 28, ny + 18, f"节点 {n} · 同机映射", size=13, fill=GREEN)
            for k in range(4):
                r, sx = n * 4 + k, x + 30 + k * (S + G)
                c = RED if (mode and r == 3) else ORANGE if (mode == "rail" and r == 7) else GREEN
                f.rect(sx, ny + 26, S, S, stroke=c, fill=SOFT[c] if c != GREEN else WHITE, rx=8, dash=c == RED)
                f.text(sx + S / 2, ny + 26 + S / 2 + 6, str(r), size=17, fill=c, anchor="middle", bold=True)
                mids[r] = sx + S / 2
        if mode is None:
            f.text(x + 145, 318, "没有跨节点连接", size=14, fill=MUTED, anchor="middle")
        else:
            pairs = [(k, 4 + k) for k in range(4)] if mode == "rail" else [(a, 4 + b) for a in range(4) for b in range(4)]
            for a, b in sorted(pairs, key=lambda ab: ab[0] == 3):
                cut = a == 3
                f.line([(mids[a], 226), (mids[b], 276)], RED if cut else PURPLE, dash=cut,
                       sw=2.4 if mode == "rail" else 1.4)
        for i, t in enumerate(notes):
            f.text(x + 18, 386 + i * 26, t, size=15, bold=i == 0)
    f.save()


def fig_work():
    COLS = [("① 非满员启动", "容量 4 只启动 0、1 就能服务"), ("② 计划加减", "2 → 4 → 2，保留方不重建 EP"),
            ("③ 故障", "限时恢复或报错；失败的一步不交付"), ("④ 跨节点", "同编号的一组卡一起增减")]
    N, E = BLUE, GREEN  # N: 现在没有，新写；E: 现有，要改
    ROWS = [
        ("mori-pg", [
            [("Coordinator、Agent、MoriBackend 注册", "没有；照 Mooncake PG 写", "大", N),
             ("集合通信：主机 TCP，根归约", "没有", "大", N)],
            [("点对点：配对、确认、分块传", "先走主机 TCP，先不用 MORI-IO", "中", N),
             ("停发、换视图、收 ACK", "没有", "中", N)],
            [("整步裁决、全部重启", "没有", "大", N)],
            [("按拓扑补齐同编号的一组", "没有；拓扑在注册时上报", "小", N)],
        ]),
        ("RAS", [
            [],
            [],
            [("不靠 IOEngine 登记 peer", "现在只跟着 IOEngine 建链", "小", E)],
            [],
        ]),
        ("CCO", [
            [("不走 bootstrap 建 comm；留空位", "现在 rank 0 等齐全员才建，建完关监听", "大", E)],
            [("DevComm 登记表；逐个建连、断连", "comm 不记录 DevComm；建连是全员一起", "大", E),
             ("active_ranks、epoch、换视图", "没有", "中", N)],
            [("两个等待循环加超时", "waitSqSpaceUntil、quietUntil 无界", "中", E),
             ("旧写隔离：断连、换物理内存", "同机映射撤不回来", "大", N)],
            [("跨节点 QP 逐个建", "现在全员交换句柄", "中", E)],
        ]),
        ("EP v2（hip）", [
            [("屏蔽；按 active_ranks 路由", "只有 return_routing；空位上的照发", "中", N)],
            [("本地复位；barrier 跳过空位", "reset() 清整个 arena 并等全组", "中", E),
             ("路由句柄带视图", "句柄已有，没有校验", "小", E)],
            [("约 17 处自旋加超时，协同退出", "一处超时都没有", "大", N)],
            [("v2 / v2_ll 同编号一起删", "AsyncLL 单独验证", "中", E)],
        ]),
        ("框架", [
            [("指定 hip；建 comm 不等全员", "SGLang 已固定 hip，vLLM 没有", "小", E)],
            [("停发点、排空、搬 expert", "SGLang 有 mlp_sync 可借", "中", E)],
            [("暂存输出，放行才发 token", "没有；失败后决定是否重算", "中", N)],
            [],
        ]),
    ]
    DONE = ["到场 2 个，真实 dist.* 和 EP 能跑", "反复加减结果正确，资源回到基线", "杀掉或卡住任一 rank，限时有结论",
            "一次删 3 和 11，剩下 14 张互通"]
    X0, CW, CH, GAP = 170, 318, 50, 8
    heights = [max(1, max(len(c) for c in cells)) * (CH + GAP) + 10 for _, cells in ROWS]
    H = 196 + sum(heights) + 74
    f = Fig("mp_work", X0 + 4 * CW + 40, H, "工作量：按模块和阶段",
            "每格一项工作，第二行是现在有什么。前三个阶段在单节点 IntraNode 上做完，第四个阶段才需要 QP。")
    f.rect(X0, 100, 3 * CW - 10, 26, stroke=None, fill=SOFT[GREEN], rx=6)
    f.text(X0 + (3 * CW - 10) / 2, 119, "单节点 IntraNode：没有 QP", size=14, fill=GREEN, anchor="middle")
    f.rect(X0 + 3 * CW, 100, CW - 10, 26, stroke=None, fill=SOFT[PURPLE], rx=6)
    f.text(X0 + 3 * CW + (CW - 10) / 2, 119, "v2 / v2_ll / AsyncLL", size=14, fill=PURPLE, anchor="middle")
    for c, (h, sub) in enumerate(COLS):
        f.text(X0 + c * CW + 4, 152, h, size=18, bold=True)
        f.text(X0 + c * CW + 4, 174, sub, size=13, fill=MUTED)
    SIZE = {"大": RED, "中": ORANGE, "小": MUTED}
    y = 190
    for (name, cells), rh in zip(ROWS, heights):
        f.line([(40, y - 3), (X0 + 4 * CW - 10, y - 3)], LINE, sw=1.2)
        f.text(40, y + 30, name, size=17, bold=True)
        for c, items in enumerate(cells):
            for k, (t, sub, size, col) in enumerate(items):
                bx, by = X0 + c * CW, y + 6 + k * (CH + GAP)
                f.rect(bx, by, CW - 10, CH, stroke=col, fill=SOFT[col], rx=8, sw=1.6)
                f.text(bx + 10, by + 21, t, size=15, fill=col, bold=True)
                f.text(bx + 10, by + 41, sub, size=13)
                f.rect(bx + CW - 40, by + 6, 24, 20, stroke=None, fill=SIZE[size], rx=5)
                f.text(bx + CW - 28, by + 21, size, size=13, fill=WHITE, anchor="middle", bold=True)
        y += rh
    f.line([(40, y - 3), (X0 + 4 * CW - 10, y - 3)], LINE, sw=1.2)
    f.text(40, y + 26, "怎样算做到", size=17, bold=True)
    for c, t in enumerate(DONE):
        f.text(X0 + c * CW + 4, y + 26, t, size=14, fill=ORANGE, bold=True)
    ly = y + 56
    for x, c, t in ((40, N, "现在没有，新写"), (220, E, "现有，要改")):
        f.rect(x, ly - 12, 14, 14, stroke=None, fill=c, rx=3)
        f.text(x + 22, ly, t, size=14)
    for i, (k, c) in enumerate(SIZE.items()):
        f.rect(400 + i * 34, ly - 15, 24, 20, stroke=None, fill=c, rx=5)
        f.text(412 + i * 34, ly, k, size=13, fill=WHITE, anchor="middle", bold=True)
    f.text(510, ly, "量级是读代码的估计，没有拆到人天。每一格都依赖它左边那一列。", size=14, fill=MUTED)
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
        f.text(x + 14, 134, title, size=17, bold=True, fill=c if p else INK)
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
                    col, dash = BLUE, False
                else:
                    col, dash = (GREEN if p == 2 else MUTED), False
                f.rect(sx, y, 40, 36, stroke=col, fill=SOFT[col] if not dash else WHITE, dash=dash, rx=7, sw=1.6)
                f.text(sx + 20, y + 24, str(r), size=16, fill=col, anchor="middle", bold=col != MUTED)
            if k == 3 and p == 1:
                f.line([(sx + 20, 206), (sx + 20, 242)], RED, dash=True, sw=2.2)
                f.text(sx + 34, 231, "×", size=22, fill=RED, anchor="middle", bold=True)
            elif k == 3 and p == 2:
                pass
            elif k == 3 and p == 0:
                f.arrow([(sx + 20, 205), (sx + 20, 242)], BLUE)
            else:
                f.line([(sx + 20, 206), (sx + 20, 242)], GREEN if p == 2 else LINE, sw=1.8)
        if p == 0:
            f.arrow([(x + 172, 282), (x + 172, 294), (x + 34, 294), (x + 34, 283)], BLUE)
        f.text(x + 14, 322, l1, size=15)
        f.text(x + 14, 342, l2, size=15)
    f.text(40, 384, "三种做法各少几张卡？", size=17, bold=True)
    for i, (h, t, c) in enumerate((("删同编号的一组", "每节点少 1 张：2 节点少 2，N 节点少 N", GREEN), ("删整个节点", "少 8 张。节点数超过 8 时才更划算", ORANGE),
                                   ("换掉 rank 3", "不少，但要有备用卡，并隔离旧写", BLUE))):
        x = 40 + i * 405
        note(f, x, 394, 390, 62, c, h, size=16)
        f.text(x + 18, 446, t, size=15)
    f.h = 476
    f.save()


LANES = (212, 547, 882)
ACT_W = 310


def Y(y):
    return 108 + (y - 108) * 0.8


def act(f, lane, y, head, lines, color, h=62):
    f.box(LANES[lane] - ACT_W / 2, Y(y), ACT_W, h * 0.8, head, lines, color=color, fill=SOFT[color],
          head_size=16, line_size=14)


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
    f.text(x + w / 2, y + h / 2 + size * 0.36, s, size=size, fill=color, anchor="middle")


def cards(f, y, h, titles, lean, x0=40, w=1200, gap=16):
    """Draw one titled card per option; return [(x, card width)]."""
    cw = (w - gap * (len(titles) - 1)) / len(titles)
    out = []
    for i, t in enumerate(titles):
        x = x0 + i * (cw + gap)
        on = i in lean
        f.rect(x, y, cw, h, stroke=BLUE if on else LINE, sw=3 if on else 1.8)
        f.text(x + 14, y + 30, t, size=18, fill=BLUE if on else INK, bold=True)
        if on:
            f.rect(x + cw - 62, y - 13, 50, 26, stroke=BLUE, rx=13)
            f.text(x + cw - 37, y + 6, "倾向", size=15, fill=BLUE, anchor="middle")
        out.append((x, cw))
    return out


def note(f, x, y, w, h, color, title, size=17):
    """Outlined card with a coloured title."""
    f.rect(x, y, w, h, stroke=color)
    f.text(x + 18, y + 31, title, size=size, fill=color, bold=True)


def facts(f, x, y, w, items):
    """(label, text, colour) lines under a card's drawing."""
    for label, s, c in items:
        f.rect(x + 16, y - 9, 8, 8, stroke=None, fill=c, rx=4)
        f.text(x + 32, y, label, size=15, fill=MUTED)
        y = para(f, x + 72, y, s, w - 86) + 7
    return y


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
        f.rect(257, y, size * 92 + 3, 50, stroke=BLUE, fill=WHITE, rx=10, dash=True)
        for i in range(4):
            c = GREEN if on[i] else MUTED
            f.rect(262 + i * 92, y + 5, 86, 40, stroke=c, fill=SOFT[c], rx=8)
            f.text(280 + i * 92, y + 31, str(i), size=15, fill=MUTED, anchor="middle")
            f.text(314 + i * 92, y + 33, str(vals[i]), size=21, fill=c, anchor="middle", bold=True)
        f.text(668, y + 33, str(size), size=22, fill=BLUE, bold=True, anchor="middle")
        f.text(744, y + 33, str(sum(on)), size=20, anchor="middle")
        f.text(814, y + 33, str(sum(vals)), size=20, anchor="middle")
        f.text(860, y + 32, str(vals[:size]), size=18)
    f.text(40, 394, "size 不是人数：第三、四行都比人数大。判断谁在岗看 active_ranks，数人数时数其中的 1。", size=16, fill=RED)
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
            chip(f, x + 145, 160, 100, "rank 0 根", BLUE, h=36)
            for k in range(3):
                xx = x + 24 + k * 122
                chip(f, xx, 236, 98, f"rank {k + 1}", MUTED, h=36)
                f.arrow([(x + 165 + k * 30, 198), (xx + 49, 234)], BLUE, both=True)
            f.text(x + w / 2, 294, "GPU → 主机暂存 → TCP → GPU", size=15, fill=MUTED, anchor="middle")
        elif i == 1:
            pos = [(x + 60, 160), (x + 230, 160), (x + 230, 236), (x + 60, 236)]
            for k, (a, b) in enumerate(pos):
                chip(f, a, b, 100, f"rank {k}", MUTED, h=36)
            f.arrow([(x + 160, 178), (x + 226, 178)], BLUE)
            f.arrow([(x + 280, 196), (x + 280, 234)], BLUE)
            f.arrow([(x + 230, 254), (x + 164, 254)], BLUE)
            f.arrow([(x + 110, 236), (x + 110, 200)], BLUE)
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
        ("forward 内", "MLP 同步、DP attention", "可以省。整步裁决会作废失败步", BLUE),
        ("扩缩容 / 恢复", "分发位置表、元数据、权重", "可以省。ACK 收不齐就不放行", BLUE),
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
    f.rect(40, 108, 304, 256, fill="#f9fafb")
    f.text(54, 133, "rank 0 进程", size=18, bold=True)
    f.box(54, 144, 276, 78, "Coordinator", ["独立线程，串行处理消息", "不等 GPU，也不等框架"], color=ORANGE, fill=SOFT[ORANGE])
    f.box(54, 246, 132, 48, "Agent", ["同其他进程"], color=BLUE, fill=SOFT[BLUE], head_size=16, line_size=14)
    f.box(198, 246, 132, 48, "TCPStore", ["发布地址"], color=MUTED, fill=SOFT[MUTED], head_size=16, line_size=14)
    f.arrow([(120, 244), (120, 224)], BLUE, both=True)
    f.box(54, 304, 276, 48, "框架、EP、GPU", ["和其他 rank 一样参加业务"], color=INK, fill=SOFT[INK], head_size=16, line_size=14)
    for k in range(3):
        y = 108 + k * 88
        f.rect(432, y, 216, 80, fill="#f9fafb")
        f.text(446, y + 25, f"rank {k + 1} 进程", size=16, bold=True)
        chip(f, 446, y + 36, 78, "Agent", BLUE, h=32)
        chip(f, 534, y + 36, 100, "框架、EP", INK, h=32)
        f.line([(432, y + 52), (388, y + 52), (388, 183), (372, 183)], BLUE)
    f.arrow([(376, 183), (334, 183)], BLUE)
    for y, c, h, ls in (
        (108, BLUE, "rank 1、2、3 失联", ("Coordinator 还在：自动停发、收集证据", "再发起降级、替换或重建组", "跨节点时，同编号的一组一起处理")),
        (240, RED, "rank 0 失联", ("裁决者和 Store 一起没了，不自动选主", "其他 Agent 到期收不到回应，自己停发", "只能全部重启，换新的 world_id"))):
        note(f, 680, y, 360, 124, c, h)
        for k, t in enumerate(ls):
            f.text(698, y + 58 + k * 25, t, size=16)
    f.text(40, 390, "由此固定的限制：rank 0 不能缩掉，也不能原位替换；它那一组同编号的卡也要保留。", size=16, fill=RED)
    f.text(40, 416, "rank 0 的 GPU 卡住但进程还在时，Coordinator 仍能工作：线程不依赖 GPU，也不被 Python 锁挡住。", size=16)
    f.save()


def fig_p2p():
    f = Fig("mp_p2p", 1077, 552, "点对点：配对、分块传、两端确认，先走主机 TCP",
            "rank 1 把一块 expert 权重发给 rank 2。只有这两个 rank 参加，不经过 Coordinator。")
    legend(f, 930, 34, ((BLUE, "配对和确认"), (PURPLE, "传输")))
    names = ("rank 1（发送方）", "PG 的 TCP 连接", "rank 2（接收方）")
    for x, name, c in zip(LANES, names, (BLUE, PURPLE, BLUE)):
        f.box(x - ACT_W / 2, 108, ACT_W, 34, name, color=c, fill=SOFT[c], head_size=16)
        f.line([(x, 142), (x, Y(576))], LINE, dash=True)
    act(f, 0, 170, "dist.isend(权重, dst=2)", ["登记请求，立即返回 Work"], BLUE)
    act(f, 2, 170, "dist.irecv(缓冲, src=1)", ["登记请求，准备暂存区"], BLUE)
    f.arrow([(LANES[0], Y(262)), (LANES[2], Y(262))], BLUE, both=True)
    f.text(LANES[1], Y(262) - 7, "① 配对：组、epoch、座位、rank_epoch、tag、顺序；核对长度和类型", size=15, fill=BLUE, anchor="middle")
    f.arrow([(LANES[2], Y(304)), (LANES[0], Y(304))], BLUE)
    f.text(LANES[1], Y(304) - 7, "② 暂存区就绪，可以发", size=15, fill=BLUE, anchor="middle")
    act(f, 1, 326, "③ 分块发到暂存区", ["每块带 seq 和长度"], PURPLE)
    f.arrow([(LANES[0], Y(357)), (LANES[1] - ACT_W / 2 - 4, Y(357))], PURPLE)
    f.arrow([(LANES[1] + ACT_W / 2, Y(357)), (LANES[2], Y(357))], PURPLE)
    act(f, 0, 410, "本地发完", ["还不能算发送成功"], PURPLE)
    act(f, 2, 410, "④ 收齐并核对", ["全部到达后，才拷到用户缓冲"], PURPLE)
    f.arrow([(LANES[2], Y(502)), (LANES[0], Y(502))], BLUE)
    f.text(LANES[1], Y(502) - 7, "⑤ 回执", size=15, fill=BLUE, anchor="middle")
    act(f, 0, 520, "Work 成功", ["双方都确认过"], BLUE)
    act(f, 2, 520, "Work 成功", ["新权重等整批成功才启用"], BLUE)
    f.text(40, 512, "失败时：缺块、重复或 rank_epoch 不符，都不交付；关掉这条连接，暂存区就不会再被写。", size=16, fill=RED)
    f.text(40, 538, "一批里有一个失败，整批权重作废。同机以后可以改走 ccoDevComm，配对和确认不变。", size=16)
    f.save()


def fig_conn():
    f = Fig("mp_conn", 1280, 512, "rank 3 加入时，rank 0 要新建哪些连接？",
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
            f.rect(x + 92, 172, 32, 142, stroke=BLUE, fill=SOFT[BLUE], rx=6)
            for k, ch in enumerate("连接管理"):
                f.text(x + 108, 204 + k * 26, ch, size=15, fill=BLUE, anchor="middle")
        for p in range(3):
            py = 186 + p * 56
            new = p == 2
            chip(f, x + w - 78, py - 17, 66, f"rank {p + 1}", GREEN if new else MUTED, h=34)
            x0 = x + (124 if i > 1 else 122)
            if i == 3:
                f.line([(x0, 186 + p * 56), (x + w - 78, py)], ORANGE if new else MUTED, sw=3.6)
            else:
                for k, y in enumerate(cy):
                    c = ORANGE if new or i == 0 else LINE
                    yy = py - 6 + 12 * k
                    f.line([(x0, yy if i == 2 else y - 5 + p * 5), (x + w - 78, yy)], c, sw=2.4)
        f.text(x + 14, 376, count[i], size=17, bold=True, fill=ORANGE)
        facts(f, x, 406, w, ft)
    f.save()


def fig_pause():
    f = Fig("mp_pause", 1240, 484, "切换时停多久？",
            "序号对应上一张图的步骤。红色底是业务停顿。长度只表示先后和包含关系，不是实测时间。")
    f.rect(40, 108, 1160, 228)
    G, O, V = GREEN, ORANGE, BLUE
    rows = [
        (118, "A. 从头停到尾", "最容易做对", (322, 1000, 50), [(200, 114, "旧步", G), (328, 250, "④⑤ 建连、加载权重", O), (586, 80, "⑧ 排空", V),
         (674, 120, "⑨⑩ 换视图", V), (802, 192, "重捕获 graph", O), (1008, 180, "新步", G)], []),
        (178, "B. 只停换表", "倾向", (580, 800, 78), [(200, 374, "旧步照常", G), (586, 80, "⑧ 排空", V), (674, 120, "⑨⑩ 换视图", V),
         (808, 186, "新步（先用 eager）", G), (1002, 186, "新步", G)], [(328, 246, "④⑤ 建连、加载权重", O), (808, 186, "重捕获 graph，若需要", O)]),
        (262, "C. 新旧并存", "窗口、计数器各两份", None, [(200, 466, "旧步用旧视图", G)],
         [(328, 246, "④⑤ 建连、加载权重", O), (630, 558, "新步直接用新视图", G)]),
    ]
    for r, (y, n, sub, stop, main, back) in enumerate(rows):
        if stop:
            f.rect(stop[0], y, stop[1] - stop[0], stop[2] - 4, fill=SOFT[RED], stroke=RED, rx=8)
        f.text(54, y + 26, n, size=17, bold=True, fill=BLUE if r == 1 else INK)
        f.text(54, y + 47, sub, size=15, fill=BLUE if r == 1 else MUTED)
        for x, w, t, c in main:
            chip(f, x, y + 7, w, t, c, h=32)
        for x, w, t, c in back:
            chip(f, x, y + 41, w, t, c, h=28, dash=c == O)
    f.text(1188, 262 + 28, "几乎不停，但仍要约定切换步", size=15, fill=MUTED, anchor="end")
    can = [
        ("能提前做", G, ["PG 和 EP 建连、试通、注册窗口", "新人从磁盘或备份加载权重"]),
        ("有条件才能提前", O, ["保留方接手 expert：要有备用槽", "graph：换表后能重放就不用重捕获"]),
        ("只能停着做", RED, ["排空，applyGroupState（换表、清计数）", "等全员 ViewUpdateAck"]),
    ]
    for i, (h, c, ls) in enumerate(can):
        x = 40 + i * 390
        note(f, x, 350, 380, 98, c, h)
        for k, t in enumerate(ls):
            f.text(x + 18, 407 + k * 24, t, size=15)
    f.h = 468
    f.save()


def fig_frameworks():
    f = Fig("mp_frameworks", 1180, 552, "两套框架各改哪些文件？",
            "SGLang 换掉 Mooncake PG；vLLM 保留自己的换组和编排，只复用 MORI EP。")
    legend(f, 930, 34, OWNER[1:])
    cols = [
        (40, 582, "SGLang（python/sglang/srt/）", BLUE, [
            ("启动", "parallel_hook.py · bootstrap.py · parallel_state.py", "加 mori / mori-cpu 选项和独立 Store；去掉 Mooncake 硬依赖", BLUE),
            ("调度同步", "dp_attn.py · dp_attention.py", "空位填 IDLE；graph 配置只比较在岗行", BLUE),
            ("EP", "moriep.py", "复用同一个 EP 对象，换视图时更新连接和屏蔽位", GREEN),
            ("扩缩容", "elastic_ep.py · model_runner.py", "不再提议激活；停发标志走 mlp_sync，名单以视图为准", BLUE),
            ("EPLB", "expert_distribution.py · expert_location_updater.py", "先写备用槽，整批成功才发布；按座位表找节点", BLUE),
            ("输出", "调度器输出队列", "等整步裁决后才发 token", BLUE)]),
        (636, 504, "vLLM（vllm/）", GREEN, [
            ("生命周期", "all2all.py", "窗口、op、连接从 manager 里拿出来长期持有", GREEN),
            ("能力检查", "config/parallel.py", "没验证的拓扑报错，不退回 v1", GREEN),
            ("扩缩容", "elastic_execute.py", "预连 → 隔离预热 → 排空 → 换表", GREEN),
            ("graph", "can_reuse_fused_moe_kernel", "重放测试通过才复用，否则重捕获", GREEN),
            ("故障", "gpu_worker_sentinel.py", "接 mask 四个钩子，声明 v2 支持容错", GREEN),
            ("编排器", "retry / scale_down", "补整步裁决和旧写隔离", INK)]),
    ]
    for x, w, t, c, rows in cols:
        f.text(x, 122, t, size=17, bold=True, fill=c)
        for r, (stage, files, what, col) in enumerate(rows):
            y = 132 + r * 62
            f.rect(x, y, w, 55)
            f.rect(x, y + 13, 4, 29, stroke=None, fill=col, rx=2)
            f.text(x + 20, y + 34, stage, size=17, bold=True, fill=col)
            f.text(x + 104, y + 22, files, size=14, fill=MUTED)
            f.text(x + 104, y + 45, what, size=16)
    f.text(40, 526, "SGLang 先按 PP=1、attention DP 验收；缩容先用 attn_tp_size=1。", size=16, fill=MUTED)
    f.text(636, 526, "vLLM 按 Ray DP、PP=1、开 EPLB 验收；原位接回只在 SGLang 验收。", size=16, fill=MUTED)
    f.save()


# ---- chapters 4-6: same lanes, states and epochs as mooncake_pg_reading.md. "MORI" tags what Mooncake does not do.

def tag(f, x, y):
    """Black MORI tag on the top-left corner (x, y) of a box."""
    f.rect(x - 6, y - 9, 46, 18, stroke=None, fill=INK, rx=9)
    f.text(x + 17, y + 5, "MORI", size=12, fill=WHITE, anchor="middle", bold=True)


def tag_legend(f, x, y=50):
    tag(f, x, y - 5)
    f.text(x + 50, y, "= 和 Mooncake 不同的地方", size=15, fill=MUTED)


def step(f, lane, y, head, lines=(), new=False, size=13):
    je.box(f, lane, y, head, lines, size=size)
    if new:
        h = 56 if len(lines) < 2 else 76
        tag(f, je.LX[lane] - je.bw(lane) / 2, y - h / 2)


def chain(f, y, *pairs):
    for a, b in pairs:
        je.go(f, a, b, y)


def fig_join():
    S3, C3, A3, CO, A0, C0, S0 = range(7)
    L = je.LX
    f = Fig("mp_join", je.W, 1882, "例子：rank 3 加入正在跑的组 {0, 1, 2}",
            "和阅读笔记 4.4 是同一个例子：每个 rank 出 rank + 1，加入前 all_reduce = 6，加入后 = 10。容量 4，座位 3 空着。")
    tag_legend(f, 1390)
    heads = [("SGLang", "elastic_ep.py"), ("PG + CCO", "MoriBackend、ccoComm"), ("Agent", "每进程一个"), ("Coordinator", "成员的唯一裁决者"),
             ("Agent", "每进程一个"), ("PG + CCO", "MoriBackend、ccoComm"), ("SGLang", "调度器、model_runner")]
    for a, b, name, c in ((S3, A3, "rank 3 的进程（新启动）", BLUE), (CO, CO, "在 rank 0 的进程里", ORANGE),
                          (A0, S0, "rank 0、1、2 的进程（三个都一样）", GREEN)):
        x0, x1 = L[a] - je.bw(a) / 2, L[b] + je.bw(b) / 2
        f.rect(x0, 104, x1 - x0, 30, stroke=None, fill=SOFT[c], rx=8)
        f.text((x0 + x1) / 2, 125, name, size=14, fill=c, anchor="middle", bold=True)
    for i, (h, w) in enumerate(heads):
        f.line([(L[i], 196), (L[i], f.h - 30)], dash=True)
        f.box(L[i] - je.bw(i) / 2, 142, je.bw(i), 54, h, [w], color=je.COLOR[i], fill=WHITE, head_size=15, line_size=12)
    old = [1, 1, 1, 0]
    je.snapshot(f, 210, 2, ("空", False), None, (old, ["all_reduce = 6", "EP 只发给 rank 0–2"]))

    je.phase(f, 316, "一、rank 3 启动、登记、连好：组里多了一个名字，但还不参加通信")
    y = 394
    step(f, S3, y, "① init_process_group", ["rank=3，is_extension=True"])
    step(f, C3, y, "建 MoriBackend、ccoComm", ["都按容量 4 建"])
    step(f, A3, y, "registerAgent", ["我是 rank 3"])
    step(f, CO, y, "分配 rank_epoch", ["rank 3：Offline → Synced"])
    step(f, A0, y, "onPeerJoined", ["开始探测 rank 3"])
    chain(f, y, (S3, C3), (C3, A3), (A3, CO), (CO, A0))
    y += 82
    step(f, C3, y, "② 注册到组", ["rank_order = [0,1,2,3]"])
    step(f, A3, y, "registerGroup")
    step(f, CO, y, "改 GroupView", ["rank 3：空 → Inactive，epoch 3"])
    step(f, A0, y, "收到视图 3")
    step(f, C0, y, "applyGroupState", ["active_ranks 不变"])
    chain(f, y, (C3, A3), (A3, CO), (CO, A0), (A0, C0))
    y += 90
    step(f, C3, y, "③ 发布端点", ["PG 的 TCP 地址", "ccoComm 的窗口和 QP"], True)
    step(f, A3, y, "publishLocalEndpoint")
    step(f, CO, y, "改 GroupView", ["记下 rank 3 的端点，epoch 4"])
    step(f, A0, y, "收到视图 4")
    step(f, C0, y, "applyGroupState", ["连上 rank 3，仍屏蔽", "connect_ranks([3], False)"], True)
    chain(f, y, (C3, A3), (A3, CO), (CO, A0), (A0, C0))
    y += 90
    step(f, C3, y, "④ 试通", ["PG、CCO 各发一次", "测试数据"], True)
    step(f, A3, y, "上报链路", ["到 rank 0、1、2 都通"])
    step(f, CO, y, "updateRankStates", ["两边都说通：Synced → Healthy"])
    step(f, A0, y, "上报链路", ["到 rank 3 通"])
    step(f, C0, y, "试通", ["PG、CCO 各收一次", "测试数据"], True)
    chain(f, y, (C3, A3), (A3, CO), (C0, A0), (A0, CO))
    je.snapshot(f, y + 50, 4, ("Inactive", False), ([0, 0, 0, 1], ["Isolated：只有自己", "all_reduce = 4"]),
                (old, ["成员不变，all_reduce = 6", "GPU 上的表还是 epoch 2"]))

    y += 156
    je.phase(f, y, "二、rank 3 说“我准备好了”，然后停下来等")
    y += 84
    step(f, S3, y, "⑤ 先加载权重", ["再调 join_group(world)"], True)
    step(f, C3, y, "joinGroup", ["Isolated → Quiescing"])
    step(f, A3, y, "confirmReadyForActivation", size=12)
    step(f, CO, y, "改 GroupView", ["rank 3：Inactive →", "AwaitingActivation，epoch 5"])
    step(f, A0, y, "收到视图 5")
    step(f, C0, y, "applyGroupState", ["active_ranks 不变"])
    chain(f, y, (S3, C3), (C3, A3), (A3, CO), (CO, A0), (A0, C0))
    je.snapshot(f, y + 50, 5, ("等待激活", False), ([0, 0, 0, 1], ["Quiescing", "all_reduce 会被拒绝"]),
                (old, ["成员不变，all_reduce = 6", "GPU 上的表还是 epoch 2"]))

    y += 156
    je.phase(f, y, "三、Coordinator 让 rank 3 进来：先停发，再把四个 rank 一起切到新名单")
    y += 84
    step(f, CO, y, "⑥ 自己发起激活", ["四个 rank 健康且两两互通", "不等 activate_ranks"], True)
    step(f, A0, y, "收到停发请求", (), True)
    step(f, C0, y, "记下停发标志", (), True)
    step(f, S0, y, "⑦ mlp_sync 带上标志", ["有一个 rank 要停", "大家同一步停"], True)
    chain(f, y, (CO, A0), (A0, C0), (C0, S0))
    y += 90
    step(f, S0, y, "第 100 步做完", ["不发第 101 步"], True)
    step(f, C0, y, "⑧ 排空", ["dispatch 和 combine", "都用完 epoch 2 的表"], True)
    step(f, A0, y, "停发回执", ["三个 rank 各一份"], True)
    step(f, CO, y, "收齐才改 GroupView", ["rank 3 → Active，epoch 6"], True)
    chain(f, y, (S0, C0), (C0, A0), (A0, CO))
    y += 90
    step(f, CO, y, "⑨ 把视图 6 推给四个 rank")
    step(f, A3, y, "收到视图 6")
    step(f, C3, y, "applyGroupState", ["Quiescing → Normal", "ccoComm 换表、清计数"], True)
    step(f, A0, y, "收到视图 6")
    step(f, C0, y, "applyGroupState", ["ccoComm 换表、清计数", "解除 rank 3 的屏蔽"], True)
    chain(f, y, (CO, A3), (A3, C3), (CO, A0), (A0, C0))
    y += 86
    step(f, A3, y, "⑩ ViewUpdateAck")
    step(f, CO, y, "commitBarrier", ["四份 ACK 收齐，才放行"])
    step(f, A0, y, "ViewUpdateAck", ["三个 rank 各一份"])
    step(f, S3, y, "join_group 返回", ["可以跑第 101 步"])
    step(f, S0, y, "恢复 forward", ["第 101 步"])
    chain(f, y, (A3, CO), (A0, CO))
    f.line([(L[CO], y + 28), (L[CO], y + 42)], MUTED, dash=True)
    for lane in (S3, S0):
        f.arrow([(L[CO], y + 42), (L[lane], y + 42), (L[lane], y + 30)], MUTED, dash=True)
    new = ([1, 1, 1, 1], ["Normal，all_reduce = 10", "GPU 上的表是 epoch 6"])
    je.snapshot(f, y + 56, 6, ("Active", True), new, new)
    f.h = int(y + 172)
    f.save()


def members(f, x, y, states, w=100, h=48):
    """Member-table cells. states: (label, sub, kind) with kind on / off / none / chg."""
    for i, (label, sub, kind) in enumerate(states):
        c, fill = {"on": (GREEN, SOFT[GREEN]), "off": (MUTED, "#f3f4f6"), "none": (LINE, "#f9fafb"),
                   "chg": (ORANGE, SOFT[ORANGE])}[kind]
        f.rect(x + i * (w + 6), y, w, h, stroke=c, fill=fill, dash=kind == "none", rx=6, sw=3 if kind == "chg" else 1.8)
        tc = MUTED if kind == "none" else c
        f.text(x + i * (w + 6) + w / 2, y + (20 if sub else 29), label, size=14, fill=tc, anchor="middle", bold=True)
        if sub:
            f.text(x + i * (w + 6) + w / 2, y + 39, sub, size=12, fill=INK, anchor="middle")


def bits(f, x, y, vals):
    for i, b in enumerate(vals):
        c = GREEN if b else MUTED
        f.rect(x + i * 36, y, 31, 30, stroke=c if b else LINE, fill=SOFT[GREEN] if b else "#f3f4f6", rx=5)
        f.text(x + i * 36 + 15.5, y + 21, str(b), size=16, fill=c, anchor="middle", bold=True)


def fig_shrink():
    f = Fig("mp_shrink", 1480, 560, "计划缩容：rank 3 离开，视图怎么变",
            "接着上一章：四个 rank 都在岗，epoch 6。和阅读笔记 5.6 一样，每行是一步，粗框是这一步改动的那一格。")
    tag_legend(f, 1220)
    for x, s in ((60, "epoch"), (130, "谁做了什么"), (520, "Coordinator 做什么"), (866, "成员表 rank 0–3"), (1306, "active_ranks")):
        f.text(x, 124, s, size=14, fill=MUTED)
    A = ("Active", None, "on")
    rows = [
        ("6", "框架请求退出 rank 3", "deactivate_ranks([3]) 现在只是请求", "先检查，不改视图", "剩余容量够；3 的 expert 都有来源", [A, A, A, A], [1, 1, 1, 1], True),
        ("6", "搬走 rank 3 的 expert", "还在服务；没有备用槽就留到停发后做", "发停发请求", "全员同一步停，等 4 份停发回执", [A, A, A, A], [1, 1, 1, 1], True),
        ("7", "四个 rank 停发、排空", "rank 3 做完最后一步", "回执收齐，改 GroupView", "rank 3：Active → Inactive", [A, A, A, ("Inactive", "进程还在", "chg")], [1, 1, 1, 0], True),
        ("7", "各 rank 回 ViewUpdateAck", "EP 已屏蔽 rank 3，计数已清", "commitBarrier：收齐才放行", "rank 0–2 恢复，all_reduce = 6", [A, A, A, ("Inactive", "进程还在", "off")], [1, 1, 1, 0], False),
        ("7", "断开 rank 3，它的进程退出", "disconnect_ranks([3])，释放窗口", "只改进程状态，视图不变", "rank 3：Healthy → Offline", [A, A, A, ("Inactive", "Offline", "off")], [1, 1, 1, 0], False),
    ]
    for r, (e, h1, l1, h2, l2, st, mk, new) in enumerate(rows):
        y = 136 + r * 70
        f.rect(40, y, 1400, 62, rx=8)
        f.text(76, y + 40, e, size=24, fill=ORANGE, anchor="middle", bold=True)
        f.text(130, y + 27, h1, size=15, bold=True)
        f.text(130, y + 48, l1, size=13, fill=MUTED)
        f.text(520, y + 27, h2, size=15, fill=ORANGE, bold=True)
        f.text(520, y + 48, l2, size=13)
        members(f, 866, y + 7, st)
        bits(f, 1294, y + 16, mk)
        if new:
            tag(f, 446, y + 31)
    f.text(40, 512, "跨节点时（两节点各 8 卡），epoch 7 里 rank 3 和 rank 11 一起改成 Inactive，见 3.3。", size=16)
    f.text(40, 538, "中途 rank 3 失联，就按下一章的故障处理；停发回执迟迟收不齐，就取消，继续用 epoch 6。", size=16, fill=MUTED)
    f.save()


def fig_fault():
    X, BW = (40, 520, 1000), (380, 380, 440)
    CX = [x + w / 2 for x, w in zip(X, BW)]
    COL = (GREEN, BLUE, ORANGE)
    f = Fig("mp_fault", 1480, 1080, "dispatch 跑到一半，rank 3 挂了",
            "和阅读笔记 4.3 是同一个例子，换成 EP。单机 4 个 rank，epoch 6；这里画 A 降级：摘掉 rank 3，剩下的继续。")
    tag_legend(f, 1220)
    def band(y, epoch, seat3, kind, mk, note_):
        f.rect(40, y, 1400, 66, stroke=MUTED, dash=True, rx=8)
        f.text(60, y + 39, f"Coordinator 的成员表，epoch {epoch}", size=14, fill=ORANGE, bold=True)
        members(f, 320, y + 9, [("rank %d" % i, "Active", "on") for i in range(3)] + [("rank 3", seat3, kind)])
        f.text(780, y + 39, "本地 active_ranks", size=14, fill=GREEN, bold=True)
        bits(f, 910, y + 18, mk)
        f.text(1080, y + 39, note_, size=14)
    band(104, 6, "Active", "on", [1, 1, 1, 1], "all_reduce = 10")
    for i, (h, s) in enumerate((("GPU：dispatch / combine kernel", "rank 2，正在等 rank 3"), ("主机：恢复线程和框架", "每个幸存 rank 都一样"),
                                ("Agent 和 Coordinator", "控制面"))):
        f.line([(CX[i], 236), (CX[i], 876)], dash=True)
        f.box(X[i], 184, BW[i], 52, h, [s], color=COL[i], fill=SOFT[COL[i]], head_size=16, line_size=13)
    def b(lane, row, head, lines, new=False, color=None):
        y = 250 + row * 78
        c = color or COL[lane]
        f.box(X[lane], y, BW[lane], 66, head, lines, color=c, head_size=15, line_size=13)
        if new:
            tag(f, X[lane], y)
    def go(a, z, row, label):
        y = 283 + row * 78
        x0, x1 = (X[a] + BW[a], X[z]) if z > a else (X[a], X[z] + BW[z])
        f.arrow([(x0, y), (x1, y)], COL[a])
        f.text((x0 + x1) / 2, y - 8, label, size=13, fill=COL[a], anchor="middle")
    b(0, 0, "① 等不到", ["等 rank 3 的信号超过 peer_wait_timeout_ms"], color=RED)
    b(0, 1, "② 所有线程块一起退出", ["记下 rank 3；kernel 直接返回，不停在 GPU 上等"], True)
    b(1, 1, "③ 这一步作废", ["停发；token 不发给用户，等着重算"], True)
    go(0, 1, 1, "报告")
    b(1, 2, "④ 上报链路故障", ["只是证据：rank 2 → rank 3 不通"])
    b(2, 2, "记下证据，开对账窗口", ["等其他 rank 的报告；RAS 的心跳也算证据"])
    go(1, 2, 2, "上报")
    b(2, 3, "⑤ 裁决：rank 3 Healthy → Offline", ["定要摘谁：单机是 3；跨节点是 3 和 11"], True)
    b(1, 4, "⑥ 隔离 rank 3 的旧写", ["断 QP，排空 SDMA；同机映射要确认进程已退出"], True)
    f.arrow([(X[2] + 60, 550), (X[2] + 60, 595), (X[1] + BW[1], 595)], ORANGE)
    f.text(980, 587, "要求隔离", size=13, fill=ORANGE, anchor="middle")
    b(2, 5, "⑦ 收齐隔离回执，改 GroupView", ["rank 3：Active → Inactive，epoch 7"], True)
    f.arrow([(X[1] + BW[1] - 60, 628), (X[1] + BW[1] - 60, 673), (X[2], 673)], BLUE)
    f.text(920, 665, "已隔离", size=13, fill=BLUE, anchor="middle")
    b(1, 6, "⑧ applyGroupState", ["ccoComm 屏蔽 rank 3、换表、清计数"], True)
    f.arrow([(X[2] + 60, 706), (X[2] + 60, 751), (X[1] + BW[1], 751)], ORANGE)
    f.text(980, 743, "新视图", size=13, fill=ORANGE, anchor="middle")
    b(2, 7, "commitBarrier", ["rank 0–2 的 ViewUpdateAck 收齐，放行"])
    f.arrow([(X[1] + BW[1] - 60, 784), (X[1] + BW[1] - 60, 829), (X[2], 829)], BLUE)
    f.text(920, 821, "ACK", size=13, fill=BLUE, anchor="middle")
    b(0, 7, "⑨ 重算这一步", ["框架先补 rank 3 的 expert，再用 epoch 7 发"], True)
    band(886, 7, "Inactive", "chg", [1, 1, 1, 0], "all_reduce = 6")
    for i, (h, ls, c) in enumerate((
            ("隔离回执收不齐", ["说明旧进程可能还会写进来。", "不改视图，走 C 重建组或 D 全部重启。"], RED),
            ("rank 3 只是慢", ["对账窗口内又通了，就不摘人。", "epoch 加 1，清掉残留再重算。"], GREEN),
            ("挂的是 rank 0", ["Coordinator 也没了，没人能裁决。", "各 Agent 自己计时停发，全部重启。"], RED))):
        x = 40 + i * 475
        note(f, x, 966, 450, 94, c, h)
        for k, t in enumerate(ls):
            f.text(x + 16, 1020 + k * 24, t, size=15)
    f.save()


def fig_recovery():
    f = Fig("mp_recovery", 1480, 540, "rank 3 挂了以后，四种做法各走到哪",
            "挂之前：四个 rank 都在岗，epoch 6，都是第 1 代进程（rank_epoch = 1）。绿色保留，橙色部分重做，红色全部重来。")
    for x, h in ((60, "做法"), (222, "最后的成员表"), (670, "组视图"), (866, "权重"), (946, "窗口"), (1026, "连接"), (1106, "graph"), (1196, "什么时候能用")):
        f.text(x, 124, h, size=14, fill=MUTED)
    K, P_, R = GREEN, ORANGE, RED
    a1, a2 = ("Active", "第 1 代", "on"), ("Active", "第 2 代", "chg")
    rows = [
        ("A. 降级", "少一个 rank", [a1, a1, a1, ("Inactive", "Offline", "off")], "同一个组，epoch 7", "摘掉 3 就继续",
         [("补 3 的", P_), ("保留", K), ("断 3", K), ("看重放", P_)], ["旧写已隔离，expert 有副本", "跨节点时 3 和 11 一起删"]),
        ("B. 原位替换", "人数不变", [a1, a1, a1, a2], "同一个组", "epoch 7 摘掉，再走第 4 章",
         [("3 加载", P_), ("换 3 的", P_), ("换 3 的", P_), ("看重放", P_)], ["旧写已隔离，有备用 GPU", "跨节点直接换，不经过缺 3 的视图"]),
        ("C. 留进程重建组", "按新名单建", [a1, a1, a1, ("空或 Active", "第 2 代", "none")], "新的组，epoch 从头", "旧组销毁",
         [("保留", K), ("全换", R), ("重建", R), ("重捕获", R)], ["旧写隔离不掉，但幸存进程健康", "窗口换新的物理内存"]),
        ("D. 全部重启", "必须始终可用", [("Active", "新进程", "chg")] * 4, "新的 world", "新的 world_id",
         [("重载", R), ("重建", R), ("重建", R), ("重捕获", R)], ["什么都不能确认，或挂的是 rank 0", "先确认旧进程都已退出"]),
    ]
    for r, (n, sub, st, v1, v2, cells, need) in enumerate(rows):
        y = 136 + r * 80
        lean = r == 3
        f.rect(40, y, 1400, 70, stroke=BLUE if lean else LINE, sw=3 if lean else 1.8, rx=8)
        f.text(60, y + 31, n, size=17, bold=True)
        f.text(60, y + 54, sub, size=14, fill=BLUE if lean else MUTED)
        members(f, 222, y + 11, st)
        f.text(670, y + 31, v1, size=15, fill=ORANGE, bold=True)
        f.text(670, y + 54, v2, size=13)
        for k, (t, c) in enumerate(cells):
            chip(f, 864 + k * 80, y + 17, 72, t, c, h=36, size=14)
        for k, t in enumerate(need):
            f.text(1196, y + 31 + k * 23, t, size=14)
    f.text(40, 486, "旧进程只是卡住时，同机映射撤不回来，A、B 也得换物理内存，和 C 的差别就小了。", size=16, fill=RED)
    f.text(40, 512, "A、B 可以接着用：先降级恢复服务，等有了备用 GPU，再按第 4 章把 rank 3 接回来。", size=16)
    f.save()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figs = [v for k, v in sorted(globals().items()) if k.startswith("fig_")]
    for fig in figs:
        fig()
    print(f"wrote {len(figs)} figures to {OUT}")
