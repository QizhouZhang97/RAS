#!/usr/bin/env python3
"""Worked example: rank 3 joins the running group {0, 1, 2} (figures/pgreading/pgt_join_example.svg).

Lanes are layers. rank 3 is on the left, ranks 0-2 on the right, the Coordinator in the middle.
After each phase a snapshot band shows the member table and each side's local active_ranks.
"""
from mooncake_pg_reading_figs import (Fig, INK, MUTED, BLUE, GREEN, ORANGE, PURPLE, SOFT)

W = 1640
LX = [124, 350, 576, 820, 1064, 1290, 1516]
BW, CW = 200, 256
S3, C3, A3, CO, A0, C0, S0 = range(7)
COLOR = [BLUE, BLUE, BLUE, ORANGE, GREEN, GREEN, GREEN]
HEADS = [("SGLang", "elastic_ep.py"), ("PG", "Backend + Communicator"), ("Agent", "agent_host.cpp"),
         ("Coordinator", "coordinator.cpp"),
         ("Agent", "agent_host.cpp"), ("PG", "Backend + Communicator"), ("SGLang", "model_runner.py")]


def bw(lane):
    return CW if lane == CO else BW


def box(f, lane, y, head, lines=(), size=13):
    h = 56 if len(lines) < 2 else 76
    c = COLOR[lane]
    f.box(LX[lane] - bw(lane) / 2, y - h / 2, bw(lane), h, head, lines, color=c, fill=SOFT[c],
          head_size=size, line_size=12)


def go(f, a, b, y, dash=False, start_edge=True, end_edge=True):
    d = 1 if b > a else -1
    x0 = LX[a] + (d * bw(a) / 2 if start_edge else 0)
    x1 = LX[b] - (d * bw(b) / 2 if end_edge else 0)
    f.arrow([(x0, y), (x1, y)], MUTED if dash else COLOR[a], dash=dash)


def phase(f, y, text):
    f.rect(24, y, W - 48, 34, stroke=None, fill="#e5e7eb", rx=6)
    f.text(40, y + 23, text, size=16, bold=True)


def mask(f, x, y, who, bits, note, color):
    f.text(x, y + 16, who, size=13, fill=color, bold=True)
    for i, b in enumerate(bits):
        f.rect(x + i * 40, y + 26, 34, 32, stroke=color if b else MUTED, fill=SOFT[color] if b else "#f3f4f6", rx=5)
        f.text(x + i * 40 + 17, y + 48, str(b), size=17, fill=color if b else MUTED, anchor="middle", bold=True)
    for i, ln in enumerate(note):
        f.text(x + 172, y + 38 + i * 20, ln, size=13, fill=INK)


def snapshot(f, y, epoch, seat3, left, right):
    """left / right: (bits, notes); left is None while the rank 3 process does not exist."""
    f.rect(24, y, W - 48, 92, stroke=MUTED, fill="#ffffff", dash=True, rx=8)
    if left:
        mask(f, 40, y + 12, "rank 3 本地的 active_ranks", left[0], left[1], BLUE)
    else:
        f.text(40, y + 52, "rank 3 的进程还没启动", size=14, fill=MUTED)
    f.text(LX[CO], y + 26, f"Coordinator 的成员表，epoch {epoch}", size=13, fill=ORANGE, anchor="middle", bold=True)
    w = 104
    x0 = LX[CO] - 2 * w
    for i in range(4):
        label, on = ("Active", True) if i < 3 else seat3
        c = GREEN if on else MUTED
        f.rect(x0 + i * w + 3, y + 36, w - 6, 46, stroke=c if i < 3 else ORANGE,
               fill=SOFT[GREEN] if on else "#f3f4f6", rx=6, sw=1.8 if i < 3 else 3)
        f.text(x0 + i * w + w / 2, y + 54, f"rank {i}", size=12, fill=MUTED, anchor="middle")
        f.text(x0 + i * w + w / 2, y + 73, label, size=12, fill=c, anchor="middle", bold=True)
    mask(f, 1190, y + 12, "rank 0、1、2 本地的 active_ranks", right[0], right[1], GREEN)


def main():
    f = Fig("pgt_join_example", W, 1690, "例子：rank 3 加入正在跑的组 {0, 1, 2}",
            "all_reduce 里每个 rank 出 rank + 1：加入前 1+2+3 = 6，加入后 1+2+3+4 = 10。组的容量是 4，座位 3 一直空着。")
    for a, b, name, c in ((S3, A3, "rank 3 的进程（新启动）", BLUE), (CO, CO, "在 rank 0 的进程里", ORANGE),
                          (A0, S0, "rank 0、1、2 的进程（三个都一样）", GREEN)):
        x0, x1 = LX[a] - bw(a) / 2, LX[b] + bw(b) / 2
        f.rect(x0, 104, x1 - x0, 30, stroke=None, fill=SOFT[c], rx=8)
        f.text((x0 + x1) / 2, 125, name, size=14, fill=c, anchor="middle", bold=True)
    for i, (h, w) in enumerate(HEADS):
        f.line([(LX[i], 196), (LX[i], f.h - 30)], dash=True)
        f.box(LX[i] - bw(i) / 2, 142, bw(i), 54, h, [w], color=COLOR[i], fill="#ffffff", head_size=15, line_size=12)

    snapshot(f, 214, 2, ("空", False), None, ([1, 1, 1, 0], ["all_reduce = 6"]))

    # ---- phase 1: start the process and register ------------------------
    phase(f, 326, "一、rank 3 启动并登记：组里多了一个名字，但还不参加通信")
    y = 408
    box(f, S3, y, "① init_process_group", ["rank=3，is_extension=True"])
    box(f, C3, y, "建 Backend", ["再建 Communicator"])
    box(f, A3, y, "registerAgent", ["我是 rank 3"])
    box(f, CO, y, "handleRegisterAgent", ["rank 3：Offline → Synced"])
    box(f, A0, y, "onPeerJoined", ["开始探测 rank 3"])
    for a, b in ((S3, C3), (C3, A3), (A3, CO), (CO, A0)):
        go(f, a, b, y)
    y = 494
    box(f, A3, y, "② 上报链路", ["到 rank 0、1、2 都通"])
    box(f, CO, y, "updateRankStates", ["两边都说通：Synced → Healthy"])
    box(f, A0, y, "上报链路", ["到 rank 3 通"])
    go(f, A3, CO, y)
    go(f, A0, CO, y)
    f.text(LX[C3], y + 5, "和 ③④ 同时进行", size=13, fill=MUTED, anchor="middle")
    y = 580
    box(f, C3, y, "③ 注册到组", ["rank_order = [0,1,2,3]"])
    box(f, A3, y, "registerGroup")
    box(f, CO, y, "processGroupRegistration", ["rank 3：空 → Inactive，epoch 3"])
    box(f, A0, y, "postViewUpdate", ["收到视图 3"])
    box(f, C0, y, "applyGroupState", ["active_ranks 不变"])
    for a, b in ((C3, A3), (A3, CO), (CO, A0), (A0, C0)):
        go(f, a, b, y)
    y = 666
    box(f, C3, y, "④ 发布端点", ["我的收发缓冲在哪"])
    box(f, A3, y, "publishLocalEndpoint")
    box(f, CO, y, "handlePublishEndpoint", ["记下 rank 3 的端点，epoch 4"])
    box(f, A0, y, "postViewUpdate", ["收到视图 4"])
    box(f, C0, y, "applyGroupState", ["记下 rank 3 的地址"])
    for a, b in ((C3, A3), (A3, CO), (CO, A0), (A0, C0)):
        go(f, a, b, y)
    snapshot(f, 712, 4, ("Inactive", False), ([0, 0, 0, 1], ["Isolated：只有自己", "all_reduce = 4"]),
             ([1, 1, 1, 0], ["成员不变，epoch 变了", "all_reduce = 6（见正文）"]))

    # ---- phase 2: rank 3 declares itself ready ----------------------------
    phase(f, 824, "二、rank 3 说“我准备好了”，然后停下来等")
    y = 908
    box(f, S3, y, "⑤ join_group(world)")
    box(f, C3, y, "joinGroup", ["Isolated → Quiescing", "排空自己的旧任务"])
    box(f, A3, y, "confirmReadyForActivation", size=12)
    box(f, CO, y, "handleConfirmReadyForActivation", ["rank 3：Inactive →", "AwaitingActivation，epoch 5"], size=12)
    box(f, A0, y, "postViewUpdate", ["收到视图 5"])
    box(f, C0, y, "applyGroupState", ["maybeActivatable[3] = true"])
    for a, b in ((S3, C3), (C3, A3), (A3, CO), (CO, A0), (A0, C0)):
        go(f, a, b, y)
    y = 994
    box(f, A3, y, "waitUntilRankActive", ["开始等，最多 300 s"])
    go(f, C3, A3, y, start_edge=False)
    snapshot(f, 1040, 5, ("等待激活", False), ([0, 0, 0, 1], ["Quiescing", "all_reduce 会被拒绝"]),
             ([1, 1, 1, 0], ["成员不变，epoch 变了", "all_reduce = 6（见正文）"]))

    # ---- phase 3: ranks 0-2 let it in -------------------------------------
    phase(f, 1152, "三、rank 0、1、2 说“让它进来”，Coordinator 把四个 rank 切到新名单")
    y = 1234
    box(f, S0, y, "⑥ get_peer_state([3])", ["每次 forward 后问一次"])
    box(f, C0, y, "getPeerState", ["读本地标记：True"])
    go(f, S0, C0, y)
    y = 1326
    box(f, S0, y, "⑦ recover_ranks([3])", ["三个 rank 各调一次"])
    box(f, C0, y, "activateRanks([3])")
    box(f, A0, y, "proposeActivate([3])", ["阻塞等结果"])
    box(f, CO, y, "tryAdmitPendingProposals", ["四个 rank 健康且两两互通", "rank 3 → Active，epoch 6"])
    for a, b in ((S0, C0), (C0, A0), (A0, CO)):
        go(f, a, b, y)
    y = 1418
    box(f, CO, y, "⑧ 把视图 6 推给四个 rank")
    box(f, A3, y, "postViewUpdate", ["收到视图 6"])
    box(f, C3, y, "applyGroupState", ["Quiescing → Normal", "[0,0,0,1] → [1,1,1,1]"])
    box(f, A0, y, "postViewUpdate", ["收到视图 6"])
    box(f, C0, y, "applyGroupState", ["[1,1,1,0] → [1,1,1,1]"])
    for a, b in ((CO, A3), (A3, C3), (CO, A0), (A0, C0)):
        go(f, a, b, y)
    y = 1510
    box(f, A3, y, "⑨ ViewUpdateAck")
    box(f, CO, y, "commitBarrier", ["四份 ACK 收齐，提议完成"])
    box(f, A0, y, "ViewUpdateAck", ["三个 rank 各一份"])
    box(f, S3, y, "join_group 返回")
    box(f, S0, y, "recover_ranks 返回", ["Applied"])
    go(f, A3, CO, y)
    go(f, A0, CO, y)
    go(f, A3, S3, y, dash=True)
    # The reply runs below the ACK boxes, back to the caller.
    f.arrow([(LX[CO], y + 28), (LX[CO], y + 42), (LX[S0], y + 42), (LX[S0], y + 30)], MUTED, dash=True)
    snapshot(f, 1570, 6, ("Active", True), ([1, 1, 1, 1], ["Normal", "all_reduce = 10"]),
             ([1, 1, 1, 1], ["Normal", "all_reduce = 10"]))
    f.save()


if __name__ == "__main__":
    main()
    print("wrote pgt_join_example.svg")
