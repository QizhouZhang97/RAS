#!/usr/bin/env python3
"""Layered call sequences for joining a group (figures/pgreading/pgt_call_*.svg).

Lanes are layers, from the framework down to the Coordinator. Each box sits on the lane of the
callee and carries the function name; arrows are calls, dashed arrows are returns.
"""
from mooncake_pg_reading_figs import (Fig, INK, MUTED, LINE, BLUE, GREEN, ORANGE, PURPLE, SOFT)

W = 1570
LX = [120 + 210 * i for i in range(6)] + [1420]
BW = 200          # box width on ordinary lanes
CW = 250          # box width on the Coordinator lane
Y0, PITCH = 268, 86

LANES = [
    ("SGLang", "model_runner.py、elastic_ep.py", BLUE),
    ("mooncake.pg", "pg.py + pg_py.cpp（pybind）", GREEN),
    ("MooncakeBackend", "torch 后端 + C 接口", GREEN),
    ("MooncakeCommunicator", "mooncake_communicator.cpp", PURPLE),
    ("AgentHost", "agent_host.cpp、agent.cpp", PURPLE),
    ("数据面", "Worker、P2PProxy、TE", MUTED),
    ("Coordinator", "coordinator_host.cpp、coordinator.cpp", ORANGE),
]
BANDS = [("框架", 0, 0, BLUE), ("PG 的 torch 接入层", 1, 2, GREEN), ("PG 核心", 3, 4, PURPLE),
         ("通信库", 5, 5, MUTED), ("rank 0 进程", 6, 6, ORANGE)]


def width(lane):
    return CW if lane == 6 else BW


def frame(f, process):
    for name, a, b, c in BANDS:
        x0, x1 = LX[a] - width(a) / 2, LX[b] + width(b) / 2
        f.rect(x0, 108, x1 - x0, 30, stroke=None, fill=SOFT[c], rx=8)
        f.text((x0 + x1) / 2, 129, name, size=14, fill=c, anchor="middle", bold=True)
    for x, (name, where, c) in zip(LX, LANES):
        w = width(LX.index(x))
        f.box(x - w / 2, 148, w, 54, name, [where], color=c, fill="#ffffff", head_size=13, line_size=11)
        f.line([(x, 202), (x, f.h - 34)], dash=True)
    # Process boundary: everything left of it runs in one process.
    bx = (LX[5] + BW / 2 + LX[6] - CW / 2) / 2
    f.line([(bx, 100), (bx, f.h - 34)], color=ORANGE, dash=True)
    f.text(bx - 8, f.h - 14, process, size=13, fill=MUTED, anchor="end")
    f.text(bx + 8, f.h - 14, "跨进程：coro_rpc", size=13, fill=ORANGE)


def row(i, shift=0):
    return Y0 + PITCH * i + shift


def box(f, lane, y, head, lines, head_size=13):
    c, w = LANES[lane][2], width(lane)
    h = 56 if len(lines) < 2 else 74
    f.box(LX[lane] - w / 2, y - h / 2, w, h, head, lines, color=c, fill=SOFT[c],
          head_size=head_size, line_size=12)


def call(f, src, dst, y, head, lines, label=None, from_box=False, head_size=13):
    """Draw the callee box on lane dst and the call arrow from lane src."""
    box(f, dst, y, head, lines, head_size)
    right = dst > src
    x0 = LX[src] + (width(src) / 2 if right else -width(src) / 2) if from_box else LX[src]
    x1 = LX[dst] - width(dst) / 2 if right else LX[dst] + width(dst) / 2
    c = LANES[src][2]
    f.arrow([(x0, y), (x1, y)], c)
    if label:
        f.text((x0 + x1) / 2, y - 8, label, size=12, fill=c, anchor="middle")


def ret(f, src, dst, y, label):
    f.arrow([(LX[src], y), (LX[dst], y)], MUTED, dash=True)
    f.text((LX[src] + LX[dst]) / 2, y - 8, label, size=13, fill=MUTED, anchor="middle")


def fig_call_join():
    f = Fig("pgt_call_join", W, 1500, "加入方：join_group 一层层调到哪",
            "每个框画在被调用的那一层上，框里是函数名。实线是调用，虚线是返回。时间从上往下。")
    frame(f, "加入方进程")
    box(f, 0, row(0), "join_process_groups()", ["加入方启动时调用"])
    call(f, 0, 1, row(1), "join_group(pg)", ["pybind 到 joinGroup"])
    call(f, 1, 2, row(2), "joinGroup()", ["经 C 接口转给核心"])
    call(f, 2, 3, row(3), "joinGroup()", ["置 Quiescing，拒绝新操作"])
    call(f, 3, 5, row(4), "drainTasks()", ["排空 P2PProxy 和 Worker"])
    call(f, 3, 4, row(5), "publishLocalEndpoint()", ["只在原位接回时"])
    call(f, 4, 6, row(5), "handlePublishEndpoint()", ["存端点，epoch++，推视图"], from_box=True)
    call(f, 3, 4, row(6), "confirmReadyForActivation()", ["同步 RPC"], head_size=12)
    call(f, 4, 6, row(6), "handleConfirmReadyForActivation()", ["Inactive → AwaitingActivation，推视图"],
         from_box=True, head_size=12)
    call(f, 3, 4, row(7), "waitUntilRankActive()", ["挂一个 promise，最多等 300 s"])
    box(f, 6, row(8), "tryAdmitPendingProposals()", ["幸存者的提案到了（见另一张图）", "加入方标 Active，建 barrier"])
    call(f, 6, 4, row(9, 10), "postViewUpdate()", ["applyGroupView"], label="onViewUpdate：新视图")
    call(f, 4, 3, row(10, 10), "applyGroupState()", ["Quiescing → Normal"])
    call(f, 3, 5, row(11, 10), "TransferGroupMeta", ["activeRanks 里有自己了"])
    box(f, 4, row(12, 10), "NotifyRanksActivated", ["兑现 promise，再回 ACK"])
    f.arrow([(LX[4] + BW / 2, row(12, 10)), (LX[6], row(12, 10))], PURPLE)
    f.text((LX[4] + BW / 2 + LX[6]) / 2, row(12, 10) - 8, "ViewUpdateAck", size=12, fill=PURPLE, anchor="middle")
    ret(f, 4, 0, row(12, 66), "waitUntilRankActive 返回，joinGroup 逐层返回")
    box(f, 0, row(13, 40), "_refresh_ep_members()", ["刷新 EP 成员"])
    f.save()


def fig_call_recover():
    f = Fig("pgt_call_recover", W, 1480, "幸存者：recover_ranks 一层层调到哪",
            "SGLang 里每个幸存的 rank 都走一遍。recover_ranks 到了核心层就是 activateRanks。")
    frame(f, "幸存者进程")
    box(f, 0, row(0), "maybe_join_ep_ranks()", ["每次 forward 后检查", "有 rank 等着接回"])
    call(f, 0, 1, row(1), "get_peer_state(pg, ranks)", ["pybind 到 getPeerState"])
    call(f, 1, 2, row(2), "getPeerState()", ["经 C 接口转给核心"])
    call(f, 2, 3, row(3), "getPeerState()", ["读本地 maybeActivatable", "不发 RPC"])
    ret(f, 3, 0, row(3, 62), "全是 True 才继续，否则下一轮 forward 后再试")
    s = 46
    call(f, 0, 1, row(4, s), "recover_ranks(pg, ranks)", ["pybind 到 recoverRanks"])
    call(f, 1, 2, row(5, s), "activateRanks()", ["recover 和 activate 同一入口"])
    call(f, 2, 3, row(6, s), "activateRanks()", ["检查组有效、rank 在范围内"])
    call(f, 3, 4, row(7, s), "proposeActivate()", ["同步 RPC，调用线程阻塞"])
    call(f, 4, 6, row(7, s), "handleProposeViewUpdate()", ["提案入队；加入方就绪且互通时", "改视图，epoch++，建 barrier"],
         label="proposeViewUpdate", from_box=True)
    call(f, 6, 4, row(8, s + 10), "postViewUpdate()", ["applyGroupView"], label="onViewUpdate：新视图")
    call(f, 4, 3, row(9, s + 10), "applyGroupState()", ["在岗名单加上加入方"])
    call(f, 3, 5, row(10, s + 10), "TransferGroupMeta", ["activeRanks、epoch、activeSize"])
    call(f, 4, 6, row(11, s + 10), "handleViewUpdateAck()", ["全员 ACK 收齐", "commitBarrier"], label="ViewUpdateAck")
    ret(f, 6, 0, row(11, s + 70), "ProposeViewUpdateResponse：Applied，逐层返回")
    box(f, 0, row(12, s + 50), "_activate() 的后半", ["翻 active mask", "刷新 EP 成员"])
    f.save()


if __name__ == "__main__":
    fig_call_join()
    fig_call_recover()
    print("wrote pgt_call_join.svg, pgt_call_recover.svg")
