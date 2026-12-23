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


OWNER = ((GREEN, "RAS / MORI-IO"), (ORANGE, "CCO / EP"), (PURPLE, "mori-pg"))
# Keep labels legible on the tinted backgrounds at Markdown preview widths.
DARK = {PURPLE: "#5b21b6", GREEN: "#046349", ORANGE: "#92400e", RED: "#b91c1c"}


def path_legend(f):
    for x, label, color, dash in ((728, "数据路径", INK, False), (896, "控制消息", PURPLE, True)):
        f.arrow([(x, 43), (x + 48, 43)], color, dash=dash, sw=2.8)
        f.text(x + 58, 50, label, size=19)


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
         (PURPLE, "PG 专用 TCP", "在岗 rank 间传输"), "PG 超时"),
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
              "每个 world 的 rank 0", "决定谁在岗、能否交付")
    component(f, 814, 364, 224, 112, PURPLE, "Agent",
              "每个进程一个", "上报证据、安装视图")
    component(f, 814, 550, 224, 112, GREEN, "RAS",
              "监测心跳与断链", "不决定成员去留")
    f.arrow([(819, 361), (819, 300)], PURPLE, dash=True)
    f.text(830, 337, "提案、证据", size=18, fill=DARK[PURPLE])
    f.arrow([(936, 299), (936, 360)], PURPLE, dash=True)
    f.text(947, 337, "视图、裁决", size=18, fill=DARK[PURPLE])
    f.arrow([(874, 546), (874, 480)], GREEN, dash=True)
    f.text(890, 520, "链路状态", size=19)
    f.arrow([(814, 395), (774, 395), (774, 139), (752, 139)], PURPLE, dash=True, sw=2.6)
    f.arrow([(748, 651), (774, 651), (774, 445), (810, 445)], RED, dash=True, sw=2.6)
    f.save()


def fig_pg_runtime():
    f = Fig("mp_pg_runtime", 1080, 616, "mori-pg 内部：谁传张量，谁做裁决？",
            "以 all_reduce 为例，根 rank 负责计算，Coordinator 只收回执、裁决本轮成败。两者不必在同一进程。")
    path_legend(f)
    component(f, 32, 118, 270, 108, PURPLE, "通信器 · 每组一个",
              "mori / mori-cpu", "保存 epoch 和在岗名单")
    component(f, 424, 118, 242, 108, PURPLE, "Agent · 每进程一个", "维护独立控制通道")
    component(f, 794, 118, 254, 108, PURPLE, "Coordinator", "每个 world 的 rank 0")
    for left, right, request, response in (
        (302, 424, "成员提案", "已提交视图"),
        (666, 794, "提案、回执", "视图、裁决"),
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
    f = Fig("mp_collective", 1280, 640, "PG：集合通信和点对点走两条路",
            "同一个组，rank 0–2 在岗。上面是三个 rank 一起求和，下面是 rank 1 单独传一块 expert 权重给 rank 2。")
    legend(f, 880, 34, ((PURPLE, "mori-pg"), (GREEN, "MORI-IO")))

    for x, label in ((40, "① 在岗成员提交输入"), (460, "② 根 rank 在主机上归约"), (1000, "③ 各自暂存结果")):
        f.text(x, 136, label, size=17, fill=PURPLE, bold=True)
    f.box(460, 156, 360, 186, "rank 0 的集合通信线程",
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
    f.box(460, 522, 360, 82, "MORI-IO", ["写入 rank 2 登记的暂存区", "接收方确认全部分片后拷回并回执"],
          color=GREEN, fill=SOFT[GREEN])
    f.box(1000, 522, 240, 82, "rank 2", ["dist.irecv(…, src=1)"], color=INK)
    for x in (280, 820):
        f.arrow([(x, 563), (x + 176, 563)], GREEN)
    f.save()


def fig_cco():
    f = Fig("mp_cco", 1280, 660, "CCO 和 EP：从“全员一起做”到“对单个 peer 做”",
            "按座位准备资源，旧操作排空后才能换表。设备上的收发和等待也要能退出。")
    f.text(40, 136, "现在", size=17, bold=True)
    f.text(700, 136, "要补", size=17, fill=ORANGE, bold=True)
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
    names = ("新进程（rank 3）", "Coordinator（在 rank 0 进程里）", "现有成员（rank 0–2）")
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

    act(f, 0, 172, "异步 join 已返回 Change", ["连接已试通，新座位仍屏蔽"], PURPLE)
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
        act(f, lane, 612, "安装权重和路由，仍不发业务", ["切换端点和掩码，复位信号和计数"], ORANGE)
        msg(f, 704, lane, 1, "APPLIED：设备、权重和路由已就绪")

    act(f, 1, 722, "④ Resume：统一放行", ["收齐 4 个 rank 的 APPLIED"], PURPLE)
    for lane in (0, 2):
        msg(f, 814, 1, lane, "RESUME(e8)")
        act(f, lane, 832, "wait_resume() 返回", ["新组可通信，框架就绪后再跑第 101 步"], PURPLE)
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
    act(f, 0, 736, "异步调用 join_group", ["取得 Change，尚未获得通信权限"], PURPLE)
    act(f, 2, 736, "异步调用 activate_ranks", ["一名成员提议，各方分别推进 Change"], PURPLE)
    msg(f, 828, 0, 1, "④ 加入方就绪")
    msg(f, 828, 2, 1, "④ 连接回执和激活提案")
    act(f, 1, 846, "检查双方回执，约定切换点", ["进入第 4 节的 READY 和排空流程"], PURPLE)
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

    f.box(470, y0, 170, 278, "Agent", ["记录步号和世代", "暂停新任务", "上报，不改成员"],
          color=PURPLE, fill=SOFT[PURPLE])
    f.arrow([(640, 289), (716, 289)], RED)
    f.text(678, 279, "证据", size=14, fill=RED, anchor="middle")
    f.box(720, y0, 210, 278, "Coordinator",
          ["失败步 STEP_ABORT", "汇总各方证据", "检查中继和容量", "提出候选名单", "暂不提交"],
          color=PURPLE, fill=SOFT[PURPLE])

    f.arrow([(930, 289), (986, 289)], PURPLE)
    f.text(960, 279, "通知", size=14, fill=PURPLE, anchor="middle")
    f.rect(990, y0, 250, 278, stroke=LINE, fill=SOFT[MUTED])
    actions = [
        ("PG 集合通信", "关闭旧连接，丢弃过期消息", PURPLE),
        ("点对点（启用时）", "旧 IO key 的围栏须返回 Ok()", GREEN),
        ("EP", "失败步作废，排空或中止", ORANGE),
        ("CCO", "隔离旧 QP、SDMA 队列和映射", ORANGE),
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
    f = Fig("mp_roadmap", 1280, 554, "MORI PG + Elastic EP：实施与验收",
            "1a、1b、1c 并行开发。两套框架可先用模拟接口开发，阶段 4 分别用真实后端验收。")
    f.box(40, 108, 1200, 60, "0  前置验证：非满员建组、HIP 映射与旧写隔离、RDMA 接收确认、无 IO 的 RAS 心跳",
          color=INK, fill=SOFT[INK])

    tracks = [
        ("1a  mori-pg", ["CPU / GPU 进程组", "集合通信与 Work"], PURPLE),
        ("1b  CCO / EP", ["空位启动、按座位挂接", "设备超时与本地复位"], ORANGE),
        ("1c  点对点", ["MORI-IO 批量传输", "双端完成、围栏和回收"], GREEN),
    ]
    for i, (title, lines, color) in enumerate(tracks):
        y = 240 + i * 118
        f.box(40, y - 48, 215, 96, title, lines, color=color, fill=SOFT[color])
        f.line([(255, y), (282, y)], MUTED)
    f.line([(282, 240), (282, 476)], MUTED)
    f.arrow([(282, 358), (310, 358)])
    f.box(314, 290, 190, 136, "2  计划扩缩容",
          ["100 步后 2 → 4 → 2", "多组一起切换", "保留方不重建 EP"],
          color=ORANGE, fill=SOFT[ORANGE])
    f.arrow([(504, 358), (542, 358)])
    f.box(546, 290, 210, 136, "3  故障与原位接回",
          ["失败步不交付", "隔离旧写、同座位换人", "不能隔离则限时失败"],
          color=PURPLE, fill=SOFT[PURPLE])

    for y, title, lines in (
        (283, "4S  SGLang", ["替换 WORLD 和子组", "调度、EPLB、dispatcher"]),
        (433, "4V  vLLM", ["换组保留窗口和 EP", "manager 与故障编排"]),
    ):
        f.arrow([(784, 358), (784, y), (810, y)])
        f.box(814, y - 55, 215, 110, title, lines, color=MUTED, fill=SOFT[MUTED])
        f.line([(1029, y), (1056, y)], MUTED)
    f.line([(756, 358), (784, 358)], MUTED)
    f.line([(1056, 283), (1056, 433)], MUTED)
    f.arrow([(1056, 358), (1081, 358)])
    f.box(1085, 290, 155, 136, "5  发布验收",
          ["实机回归", "资源上限", "诊断与示例"], color=INK, fill=SOFT[INK])
    f.save()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    base.OUT = OUT
    for fig in (fig_layers, fig_pg_runtime, fig_collective, fig_cco, fig_rail,
                fig_switch, fig_join, fig_fault, fig_roadmap):
        fig()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("mp_*.svg"))))
