#!/usr/bin/env python3
"""Sequence of MooncakeCommunicator::joinGroup() (figures/pgreading/pgt_join_seq.svg)."""
from mooncake_pg_reading_figs import (Fig, INK, MUTED, BLUE, GREEN, ORANGE, PURPLE, SOFT)

LANES = (220, 640, 1060)
ACT_W = 340


def act(f, lane, y, head, lines, color, h=62):
    f.box(LANES[lane] - ACT_W / 2, y, ACT_W, h, head, lines, color=color, fill=SOFT[color],
          head_size=15, line_size=14)


def msg(f, y, src, dst, label, color=PURPLE):
    f.arrow([(LANES[src], y), (LANES[dst], y)], color)
    f.text((LANES[src] + LANES[dst]) / 2, y - 9, label, size=14, fill=color, anchor="middle")


def phase(f, y, label):
    f.line([(40, y), (1240, y)], dash=True)
    f.text(40, y + 22, label, size=15, fill=MUTED, bold=True)


def fig_join_seq():
    f = Fig("pgt_join_seq", 1280, 1150, "joinGroup() 的三行：Coordinator 在每一行做什么",
            "蓝色是新人本地的动作，紫色是 Coordinator 的动作和消息，橙色是在岗成员。时间从上往下。")
    names = ("新人（调 joinGroup 的 rank）", "Coordinator（rank 0 进程里）", "在岗成员")
    for x, name in zip(LANES, names):
        f.box(x - ACT_W / 2, 108, ACT_W, 44, name, color=INK, fill=SOFT[INK], head_size=16)
        f.line([(x, 152), (x, f.h - 30)], dash=True)

    phase(f, 168, "进入函数：只在本地")
    act(f, 0, 200, "置 Quiescing，拒绝新操作", ["排空点对点和集合通信任务"], BLUE)
    act(f, 1, 200, "不知情", [], MUTED, h=62)

    phase(f, 284, "第 1 行  publishLocalEndpoint（只在原地重新加入时）")
    msg(f, 336, 0, 1, "PublishEndpoint RPC", BLUE)
    act(f, 1, 350, "存端点，分配新的 endpoint_epoch", ["组 epoch++"], PURPLE)
    msg(f, 440, 1, 0, "回成功 + 推视图")
    msg(f, 440, 1, 2, "推视图：新人的端点")

    phase(f, 462, "第 2 行  confirmReadyForActivation")
    msg(f, 514, 0, 1, "ConfirmReadyForActivation RPC", BLUE)
    act(f, 1, 528, "新人：Inactive → AwaitingActivation", ["组 epoch++，不建 barrier，不等 ACK"], PURPLE)
    msg(f, 618, 1, 0, "回成功 + 推视图")
    msg(f, 618, 1, 2, "推视图：新人已就绪")

    phase(f, 640, "第 3 行  waitUntilRankActive（不发 RPC，本地最多等 300 s）")
    f.box(LANES[0] - ACT_W / 2, 676, ACT_W, 226, "本地等待", ["等一份「自己在岗」的视图", "Coordinator 不会主动激活"],
          color=BLUE, fill=SOFT[BLUE], dash=True, head_size=15, line_size=14)
    msg(f, 692, 2, 1, "activate_ranks 提案", ORANGE)
    act(f, 1, 706, "检查能否激活",
        ["新人 Healthy、已就绪、有端点", "和未来在岗的每个人两两互通", "没齐：每次 tick 重试，20 s 后拒绝"],
        PURPLE, h=110)
    act(f, 1, 832, "新人标 Active，组 epoch++", ["建 barrier：等新旧在岗成员的 ACK"], PURPLE)
    msg(f, 922, 1, 0, "推视图：新人在岗")
    msg(f, 922, 1, 2, "推视图：新人在岗")
    act(f, 0, 936, "装视图：Quiescing → Normal", ["joinGroup() 返回"], BLUE)
    act(f, 2, 936, "装视图", ["在岗名单加上新人"], ORANGE)
    msg(f, 1026, 0, 1, "ACK", BLUE)
    msg(f, 1026, 2, 1, "ACK", ORANGE)
    act(f, 1, 1040, "ACK 收齐，提交 barrier", [], PURPLE, h=44)
    msg(f, 1112, 1, 2, "回提案方：Applied")
    f.save()


if __name__ == "__main__":
    fig_join_seq()
    print("wrote pgt_join_seq.svg")
