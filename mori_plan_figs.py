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
    f = Fig("mp_layers", 1280, 920, "分层：谁管什么",
            "集合通信由 mori-pg 实现，MORI-IO 只做点对点传输，EP 的 token 走 CCO。")
    legend(f, 760, 34, STATUS)

    f.box(40, 112, 1200, 52, "框架：SGLang / vLLM 约定停发时机、调整 expert 布局、处理失败请求",
          color=MUTED, fill=SOFT[MUTED])
    f.arrow([(300, 164), (300, 192)], MUTED)
    f.arrow([(1080, 164), (1080, 192)], MUTED)

    f.box(40, 196, 520, 96, "torch 后端 mori + mori.pg",
          ["dist.* 集合通信和点对点", "join_group / activate_ranks / deactivate_ranks"],
          color=PURPLE, fill=SOFT[PURPLE], line_size=14)
    f.box(620, 196, 240, 96, "Coordinator", ["只在 rank 0 进程", "座位表、GroupView", "变更、放行、故障裁决"],
          color=PURPLE, fill=SOFT[PURPLE], line_size=14)
    f.box(920, 196, 320, 96, "MORI EP（elastic 接口）", ["dispatch / combine", "connect_ranks、mask"],
          color=ORANGE, fill=SOFT[ORANGE], line_size=14)

    # mori-pg inside one process: four roles and what passes between them.
    f.rect(40, 340, 820, 290, stroke=PURPLE, fill=SOFT[PURPLE], dash=True)
    f.text(56, 366, "每个进程里的 mori-pg", size=15, fill=PURPLE, bold=True)

    def role(x, y, w, h, head, lines):
        f.box(x, y, w, h, head, lines, color=PURPLE, fill="#ffffff", head_size=16, line_size=14)

    role(60, 384, 400, 80, "通信器（每组一个）", ["接 dist.* 调用，持有 epoch 和在岗名单"])
    role(60, 520, 190, 90, "点对点匹配", ["按座位、tag、顺序"])
    role(270, 520, 190, 90, "集合通信线程", ["归约、广播、barrier"])
    role(640, 384, 200, 226, "Agent", ["每个进程一个", "控制通道", "上报证据和回执", "落地已提交的视图"])

    f.arrow([(260, 292), (260, 380)], PURPLE)

    f.arrow([(700, 380), (700, 296)], PURPLE)
    f.text(692, 330, "提案、回执、证据", size=14, fill=PURPLE, anchor="end")
    f.arrow([(780, 296), (780, 380)], PURPLE)
    f.text(788, 330, "视图、放行", size=14, fill=PURPLE)

    f.arrow([(460, 406), (636, 406)], PURPLE)
    f.text(548, 396, "成员提案", size=14, fill=PURPLE, anchor="middle")
    f.arrow([(640, 444), (464, 444)], PURPLE)
    f.text(552, 464, "已提交的视图", size=14, fill=PURPLE, anchor="middle")

    f.arrow([(155, 464), (155, 516)], PURPLE)
    f.text(163, 496, "send / recv", size=14, fill=PURPLE)
    f.arrow([(365, 464), (365, 516)], PURPLE)
    f.text(373, 496, "集合通信", size=14, fill=PURPLE)

    f.arrow([(460, 546), (636, 546)], PURPLE)
    f.text(548, 536, "暂存回执、超时", size=14, fill=PURPLE, anchor="middle")
    f.arrow([(640, 584), (464, 584)], PURPLE)
    f.text(552, 604, "RELEASE / ABORT", size=14, fill=PURPLE, anchor="middle")

    # What each role stands on.
    f.box(60, 680, 190, 90, "MORI-IO", ["send / recv 的数据", "点对点连接围栏"],
          color=GREEN, fill=SOFT[GREEN], head_size=16, line_size=14)
    f.box(270, 680, 190, 90, "其他 rank", ["同组的集合通信线程"],
          color=MUTED, fill=SOFT[MUTED], dash=True, head_size=16, line_size=14)
    f.box(640, 680, 200, 90, "RAS", ["默认每 1 s 发心跳", "20 s 无消息报超时"],
          color=GREEN, fill=SOFT[GREEN], head_size=16, line_size=14)
    f.box(920, 680, 320, 90, "CCO", ["GPU 发起的单边通信", "要补：按 peer 挂接、隔离，等待加超时"],
          color=ORANGE, fill=SOFT[ORANGE], line_size=14)

    f.arrow([(155, 610), (155, 676)], GREEN, both=True)
    f.text(163, 660, "传数据", size=14, fill=GREEN)
    f.arrow([(365, 610), (365, 676)], PURPLE, both=True)
    f.text(373, 660, "PG 专用 TCP", size=14, fill=PURPLE)
    f.arrow([(740, 676), (740, 614)], GREEN)
    f.text(748, 660, "存活证据", size=14, fill=GREEN)

    f.arrow([(840, 420), (890, 420), (890, 244), (916, 244)], PURPLE)
    f.text(898, 330, "统一切换掩码和世代号", size=14, fill=PURPLE)
    f.arrow([(840, 580), (890, 580), (890, 725), (916, 725)], PURPLE)
    f.text(898, 650, "挂接 / 断开 peer", size=14, fill=PURPLE)
    f.arrow([(1080, 292), (1080, 676)], ORANGE)
    f.text(1092, 490, "数据面", size=14, fill=ORANGE)

    f.line([(40, 800), (1240, 800)])
    f.text(40, 830, "Coordinator 的座位表：换进程时座位不动，世代递增。只有点对点需要 EngineKey。", size=16, bold=True)
    f.box(40, 846, 360, 46, "RAS RuntimeUuid：每个进程一个", color=GREEN, fill=SOFT[GREEN], head_size=15)
    f.box(460, 846, 360, 46, "PG 会话：组、座位、世代", color=PURPLE, fill=SOFT[PURPLE], head_size=15)
    f.box(880, 846, 360, 46, "IO EngineKey：world/组/座位/世代", color=GREEN, fill=SOFT[GREEN],
          head_size=15, dash=True)
    for x in (430, 850):
        f.arrow([(x - 23, 869), (x + 23, 869)], MUTED, both=True)
    f.save()


def fig_collective():
    f = Fig("mp_collective", 1280, 640, "PG：集合通信和点对点走两条路",
            "同一个组，rank 0–2 在岗。上面是三个 rank 一起求和，下面是 rank 1 单独传一块 expert 权重给 rank 2。")
    legend(f, 880, 34, ((PURPLE, "mori-pg"), (GREEN, "MORI-IO")))

    for x, label in ((40, "① 在岗成员提交输入"), (460, "② 根 rank 在主机上归约"), (1000, "③ 各自暂存结果")):
        f.text(x, 136, label, size=17, fill=PURPLE, bold=True)
    f.box(460, 156, 360, 186, "rank 0 的 PG 工作线程",
          ["all_reduce(SUM) · e7 #12", "按来源收齐 3 份输入", "1 + 2 + 3 = 6"],
          color=PURPLE, fill=SOFT[PURPLE])
    for i in range(3):
        y = 156 + i * 68
        f.box(40, y, 240, 50, f"rank {i}   出 {i + 1}", color=INK, head_size=16)
        f.box(1000, y, 240, 50, f"rank {i}   暂存 6", color=PURPLE, fill=SOFT[PURPLE], head_size=16)
        c, label = (MUTED, "本地") if i == 0 else (PURPLE, "PG 专用 TCP")
        for x in (280, 820):
            f.arrow([(x, y + 25), (x + 176, y + 25)], c)
            f.text(x + 90, y + 15, label, size=14, fill=c, anchor="middle")

    f.box(40, 370, 240, 56, "rank 3   不在岗", color=MUTED, fill=SOFT[MUTED], dash=True, head_size=16)
    f.text(330, 391, "④ Coordinator 收齐 3 份暂存回执，发 RELEASE，各 rank 才交付结果。", size=16, fill=PURPLE)
    f.text(330, 421, "缺输入或缺回执：超时后中止本轮，不交付部分和。", size=15, fill=RED)

    f.line([(40, 458), (1240, 458)])
    f.text(40, 497, "点对点：mori-pg 匹配收发请求，只有这两个 rank 参与", size=17, fill=GREEN, bold=True)
    f.box(40, 522, 240, 82, "rank 1", ["dist.isend(…, dst=2)"], color=INK)
    f.box(460, 522, 360, 82, "MORI-IO", ["写入 rank 2 登记的目标缓冲区"], color=GREEN, fill=SOFT[GREEN])
    f.box(1000, 522, 240, 82, "rank 2", ["dist.irecv(…, src=1)"], color=INK)
    for x in (280, 820):
        f.arrow([(x, 563), (x + 176, 563)], GREEN)
    f.save()


def fig_cco():
    f = Fig("mp_cco", 1280, 580, "CCO 要补什么：从“全员一起做”到“对单个 peer 做”",
            "按座位准备资源，旧操作排空后才能换表。设备上的收发和等待也要能退出。")
    f.text(40, 136, "现在", size=17, bold=True)
    f.text(700, 136, "要补", size=17, fill=ORANGE, bold=True)
    rows = [
        ("ccoCommCreate(nRanks, rank)", "拓扑靠在场 rank 的 Allgather",
         "ccoCommCreate(maxRanks, 座位布局)", "按容量固定 LSA 布局，空座位不参加初始化"),
        ("ccoWindowRegister", "句柄和 rkey：全员 Allgather",
         "attach_peer / detach_peer", "按座位和世代维护映射、rkey 和窗口目录"),
        ("ccoDevCommCreate", "QP 句柄：全员 AllToAll",
         "connect_peer(seat)", "经 PG 控制通道交换句柄；独立建 QP，排空后才换 endpoints"),
        ("ccoDevComm 按值传进 kernel", "worldSize 是快照，没有 epoch",
         "设备内存里的视图块", "一对 dispatch / combine 共用同一份 epoch 和掩码"),
        ("waitSqSpaceUntil / quietUntil", "可能无限等待，部分 CQE 错误触发断言",
         "发送、接收、flush 和 barrier 都有超时", "出错时各线程块协同退出，向上层报告失败"),
    ]
    for i, (lh, ll, rh, rl) in enumerate(rows):
        y = 152 + i * 82
        f.box(40, y, 540, 64, lh, [ll], color=MUTED, fill=SOFT[MUTED], head_size=16, line_size=14)
        f.box(700, y, 540, 64, rh, [rl], color=ORANGE, fill=SOFT[ORANGE], head_size=16, line_size=14)
        f.arrow([(580, y + 32), (696, y + 32)], ORANGE)
    f.save()


def fig_rail():
    f = Fig("mp_rail", 1280, 550, "跨节点 EP：摘掉一个 rank 会断哪条路？",
            "v2 / v2_ll 走 RAIL。两台机器各 8 张卡，rank 11 有一个 token 要交给 rank 0 的 expert。")
    for x, w, name in ((40, 320, "节点 1（rank 8–15）"), (560, 680, "节点 0（rank 0–7）")):
        f.rect(x, 108, w, 328, stroke=LINE, fill=SOFT[MUTED])
        f.text(x + 22, 144, name, size=18, bold=True)
        f.line([(x + 20, 290), (x + w - 20, 290)])

    for y, failed in ((174, False), (320, True)):
        f.box(64, y, 272, 84, "rank 11", ["仍然在岗" if failed else "发送方，本地编号 3"],
              color=ORANGE, fill=SOFT[ORANGE])
        c = RED if failed else ORANGE
        f.arrow([(336, y + 42), (580, y + 42)], c, dash=failed)
        f.text(460, y + 31, "没有同编号的中继" if failed else "① RDMA（同一条 rail）",
               size=15, fill=c, anchor="middle")
        f.box(584, y, 262, 84, "rank 3 被摘除" if failed else "rank 3",
              ["这条路径断了" if failed else "中继，本地编号 3"], color=c, fill=SOFT[c], dash=failed)
        if failed:
            f.text(900, y + 50, "×", size=26, fill=RED, bold=True, anchor="middle")
        else:
            f.arrow([(846, y + 42), (950, y + 42)], ORANGE)
            f.text(900, y + 31, "② XGMI", size=15, fill=ORANGE, anchor="middle")
        f.box(954, y, 262, 84, "rank 0", ["仍在岗，收不到这个 token" if failed else "目标 expert 在这里"],
              color=ORANGE, fill=SOFT[ORANGE])

    f.text(40, 480, "中继座位号 = 目标节点号 × 每节点卡数 + 发送方本地编号 = 0 × 8 + 3 = 3",
           size=16, bold=True)
    f.text(40, 514, "只屏蔽 rank 3 不会让 rank 11 改走直连。第一版跨节点按整节点增减。", size=15, fill=MUTED)
    f.save()


LANES = (220, 640, 1060)
ACT_W = 330


def lanes(f):
    names = ("新进程（rank 3）", "Coordinator（在 rank 0 进程里）", "现有成员（rank 0–2 的 Agent）")
    for x, name in zip(LANES, names):
        f.box(x - ACT_W / 2, 108, ACT_W, 44, name, color=INK, fill=SOFT[INK], head_size=16)
        f.line([(x, 152), (x, f.h - 30)], dash=True)


def act(f, lane, y, head, lines, color, h=62):
    f.box(LANES[lane] - ACT_W / 2, y, ACT_W, h, head, lines, color=color, fill=SOFT[color],
          head_size=16, line_size=14)


def msg(f, y, src, dst, label, color=PURPLE):
    f.arrow([(LANES[src], y), (LANES[dst], y)], color)
    f.text((LANES[src] + LANES[dst]) / 2, y - 9, label, size=14, fill=color, anchor="middle")


def fig_switch():
    f = Fig("mp_switch", 1280, 930, "视图切换：哪一步开始用新名单？",
            "单机从 3 个 rank 扩到 4 个。第 100 步用旧视图 e7，第 101 步才用新视图 e8。")
    legend(f, 930, 34, OWNER[1:])
    lanes(f)

    act(f, 0, 172, "连接已试通", ["新座位保持屏蔽"], ORANGE)
    act(f, 1, 172, "① Prepare：约好切换点", ["第 100 步末和最后一轮集合通信"], PURPLE)
    act(f, 2, 172, "继续使用 e7", ["确认切换点和新布局"], PURPLE)
    msg(f, 264, 0, 1, "READY：加入方已就绪")
    msg(f, 264, 2, 1, "READY：同意切换点")

    act(f, 1, 282, "② Quiesce：停发并排空", ["等原成员完成约定的最后一步"], PURPLE)
    msg(f, 374, 1, 0, "保持屏蔽")
    msg(f, 374, 1, 2, "第 100 步后停发")
    act(f, 0, 392, "等待激活", ["不参加旧视图的 barrier"], PURPLE)
    act(f, 2, 392, "dispatch 和 combine 都用 e7", ["排空集合通信、点对点和设备在途写"], ORANGE)
    msg(f, 484, 2, 1, "DRAINED：原成员都已排空")

    act(f, 1, 502, "③ Commit：提交 e8", ["rank 0–3 在岗，暂不放行"], PURPLE)
    msg(f, 594, 1, 0, "安装 e8 和新布局")
    msg(f, 594, 1, 2, "安装 e8 和新布局")
    act(f, 0, 612, "初始化信号和计数", ["装好端点、掩码和 expert 布局"], ORANGE)
    act(f, 2, 612, "清旧信号，复位计数", ["切换端点、掩码和 expert 布局"], ORANGE)
    msg(f, 704, 0, 1, "APPLIED：设备和布局已就绪")
    msg(f, 704, 2, 1, "APPLIED：设备和布局已就绪")

    act(f, 1, 722, "④ Resume：统一放行", ["收齐 4 个 rank 的 APPLIED"], PURPLE)
    msg(f, 814, 1, 0, "RESUME(e8)")
    msg(f, 814, 1, 2, "RESUME(e8)")
    act(f, 0, 832, "join_group() 返回", ["第 101 步用 e8，集合通信从 #1 开始"], PURPLE)
    act(f, 2, 832, "activate_ranks([3]) 返回", ["第 101 步用 e8，集合通信从 #1 开始"], PURPLE)
    f.save()


def fig_join():
    f = Fig("mp_join", 1280, 948, "加入：rank 3 怎样把通信准备好？",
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
    act(f, 0, 736, "join_group()", ["声明就绪，等到 Resume 才返回"], PURPLE)
    act(f, 2, 736, "activate_ranks([3])", ["每个 Agent 回执，一名成员提议"], PURPLE)
    msg(f, 828, 0, 1, "④ 加入方就绪")
    msg(f, 828, 2, 1, "④ 连接回执和激活提案")
    act(f, 1, 846, "检查双方回执", ["就绪后按第 4 节排空、提交、放行"], PURPLE)
    f.save()


def fig_fault():
    f = Fig("mp_fault", 1280, 680, "故障摘除：什么时候可以继续？",
            "超时是证据。Coordinator 先提出候选名单，等幸存者确认旧写已隔离，才能提交新视图。")
    legend(f, 760, 34, OWNER)
    for x, s in ((40, "证据来源"), (470, "每个进程"), (720, "rank 0 进程"), (990, "每个幸存进程都要确认")):
        f.text(x, 136, s, size=14, fill=MUTED)

    y0 = 150
    sources = [
        ("RAS", "链路断开，或心跳超时", GREEN),
        ("PG 集合通信", "输入或回执超时，数据连接断开", PURPLE),
        ("MORI-IO 点对点", "PopPeerFailure 或传输出错", GREEN),
        ("CCO / EP", "发送、接收、flush 或 barrier 超时", ORANGE),
    ]
    for i, (hd, ln, c) in enumerate(sources):
        y = y0 + i * 74
        f.box(40, y, 360, 56, hd, [ln], color=c, fill=SOFT[c], head_size=16, line_size=14)
        f.arrow([(400, y + 28), (466, y + 28)], RED)

    f.box(470, y0, 170, 278, "Agent", ["记录座位世代", "暂停新任务", "上报，不改成员"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(640, 289), (716, 289)], RED)
    f.text(678, 279, "证据", size=14, fill=RED, anchor="middle")
    f.box(720, y0, 210, 278, "Coordinator",
          ["汇总各方证据", "检查中继和容量", "提出候选名单", "暂不提交"], color=PURPLE, fill=SOFT[PURPLE])

    f.arrow([(930, 289), (986, 289)], PURPLE)
    f.text(960, 279, "通知", size=14, fill=PURPLE, anchor="middle")
    f.rect(990, y0, 250, 278, stroke=LINE, fill=SOFT[MUTED])
    actions = [
        ("PG 集合通信", "关闭旧连接，丢弃过期消息", PURPLE),
        ("点对点（启用时）", "旧 IO key 的围栏须返回 Ok()", GREEN),
        ("EP", "失败步作废，排空或中止", ORANGE),
        ("CCO", "切断旧 QP，隔离旧映射", ORANGE),
    ]
    for i, (hd, ln, c) in enumerate(actions):
        y = y0 + 12 + i * 67
        f.box(1000, y, 230, 54, hd, [ln], color=c, fill=SOFT[c], head_size=16, line_size=14)
    f.arrow([(1115, 428), (1115, 468), (640, 468), (640, 500)], PURPLE)
    f.text(882, 458, "回报排空和隔离结果", size=14, fill=PURPLE, anchor="middle")

    f.box(450, 504, 380, 80, "所有幸存者都确认安全？", ["已排空、旧写已隔离、新路径可用"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(450, 544), (354, 544)], RED)
    f.text(400, 534, "否", size=15, fill=RED, anchor="middle")
    f.box(40, 504, 310, 80, "禁止复用旧窗口", ["限时失败，交由上层重建"], color=RED, fill=SOFT[RED])
    f.arrow([(830, 544), (926, 544)], PURPLE)
    f.text(880, 534, "是", size=15, fill=PURPLE, anchor="middle")
    f.box(930, 504, 310, 80, "按第 4 节提交新视图", ["收齐 APPLIED 后再放行"], color=PURPLE, fill=SOFT[PURPLE])

    f.line([(40, 614), (1240, 614)])
    f.text(40, 648, "心跳超时不能证明进程退出。只给 token 加世代号，也挡不住旧进程写共享计数器。",
           size=15, fill=RED)
    f.save()


def fig_roadmap():
    f = Fig("mp_roadmap", 1280, 420, "实施顺序和验收",
            "1a 和 1b 可以并行。先分别验证 PG 和 CCO，再让 EP 在运行中换人。")
    f.box(40, 124, 270, 110, "1a  PG 核心",
          ["不建 IOEngine 跑集合通信", "再单独验证点对点收发", "验收：不串轮、不交付部分和"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.text(175, 260, "并行", size=14, fill=MUTED, anchor="middle")
    f.box(40, 274, 270, 110, "1b  CCO 按 peer 挂接",
          ["反复挂接、断开、换进程", "逐次检查 put 和 signal", "验收：旧写隔离，资源可回收"],
          color=ORANGE, fill=SOFT[ORANGE])
    f.arrow([(310, 179), (336, 179), (336, 236), (356, 236)], MUTED)
    f.arrow([(310, 329), (336, 329), (336, 272), (356, 272)], MUTED)
    f.box(360, 199, 270, 110, "2  计划内加入和缩容",
          ["先跑 100 步，再做 2 → 4 → 2", "延迟一个 APPLIED", "验收：不重建 EP，每步结果正确"],
          color=ORANGE, fill=SOFT[ORANGE])
    f.arrow([(630, 254), (676, 254)], MUTED)
    f.box(680, 199, 270, 110, "3  故障摘除",
          ["暂停后恢复、进程退出", "CQ 错误、中继缺失", "验收：安全恢复或限时失败"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(950, 254), (996, 254)], MUTED)
    f.box(1000, 199, 240, 110, "4  接框架",
          ["SGLang 后端和 dispatcher", "vLLM manager 钩子", "验收：失败步不交付"],
          color=MUTED, fill=SOFT[MUTED], line_size=14)
    f.save()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    base.OUT = OUT
    for fig in (fig_layers, fig_collective, fig_cco, fig_rail, fig_switch, fig_join, fig_fault, fig_roadmap):
        fig()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("mp_*.svg"))))
