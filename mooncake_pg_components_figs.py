"""Generate the per-component figures (pgc_*.svg) used by chapter 5 of mooncake_pg_reading.md.

Usage: python3 mooncake_pg_components_figs.py   (no dependencies)

Line numbers refer to Mooncake upstream main 3c1cfbf6, paths relative to mooncake-pg/.
"""

from mooncake_pg_reading_figs import (BLUE, GREEN, INK, LINE, MUTED, ORANGE, OUT, PURPLE, RED, SOFT, Fig)

MAP_X = 40      # left panel: where the code lives
RIGHT_X = 610   # right panel: how the component works


def filemap(f, y, path, total, rows, scale):
    """One file as rows of `start-end | bar proportional to line count | what is there`."""
    f.text(MAP_X, y, path, size=16, bold=True)
    f.text(MAP_X + 520, y, f"{total} 行", size=14, fill=MUTED, anchor="end")
    y += 12
    for start, end, label, color in rows:
        n = end - start + 1
        f.text(MAP_X + 88, y + 17, f"{start}–{end}", size=13, fill=MUTED, anchor="end")
        f.rect(MAP_X + 98, y + 5, max(3, n * scale), 14, stroke=None, fill=color, rx=2)
        f.text(MAP_X + 98 + max(3, n * scale) + 8, y + 17, label, size=14)
        y += 25
    return y + 24


def panel_title(f, x, y, s):
    f.text(x, y, s, size=18, bold=True)


def table(f, x, y, rows, col2, size=14, gap=25, color=INK):
    """Two-column text rows; first column bold."""
    for a, b in rows:
        f.text(x, y, a, size=size, fill=color, bold=True)
        f.text(x + col2, y, b, size=size)
        y += gap
    return y


def fig_coordinator_host():
    f = Fig("pgc_coordinator_host", 1480, 1050, "CoordinatorHost：全世界唯一的决策者",
            "每个 world 1 个，跑在 global rank 0 的进程里。宿主只管线程和收发，所有判断都在状态机里。")
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    sc = 0.30
    y = filemap(f, 160, "src/control_plane/coordinator_host.cpp", 372, [
        (12, 65, "RPC 入口：10 个 handler，只转发", BLUE),
        (67, 87, "构造、设置对账窗口", MUTED),
        (89, 125, "start()", MUTED),
        (127, 151, "shutdown()", MUTED),
        (153, 259, "post*()：10 种请求进执行线程", BLUE),
        (261, 276, "两种回执进执行线程", BLUE),
        (278, 325, "runEffects()：执行 7 种 effect", ORANGE),
        (327, 372, "带回执的两种推送", ORANGE),
    ], sc)
    y = filemap(f, y, "src/control_plane/coordinator.cpp（状态机）", 2175, [
        (16, 135, "校验辅助、构造", MUTED),
        (137, 343, "Agent 注册、心跳、注销", GREEN),
        (345, 478, "组注册、确认可激活、退组", GREEN),
        (480, 574, "发布端点", GREEN),
        (576, 737, "提案入队、链路报告、对账窗口", GREEN),
        (740, 795, "两种回执", GREEN),
        (797, 887, "tick()：全部超时检查", RED),
        (889, 1088, "判 Offline、关停、设备端点", RED),
        (1090, 1249, "健康集合、自动摘除", PURPLE),
        (1251, 1483, "提案准入、等回执", PURPLE),
        (1485, 1661, "能否激活、选 GPU 后端", PURPLE),
        (1663, 1710, "组 Bootstrapping → Ready", PURPLE),
        (1712, 2031, "建组：校验、两种策略、删组", PURPLE),
        (2033, 2175, "回执到齐后提交、回复 sync", PURPLE),
    ], 0.30 * 372 / 1200)
    f.text(MAP_X, y, "头文件：coordinator_host.h（201 行），coordinator.h（374 行）", size=14, fill=MUTED)
    f.text(MAP_X, y + 24, "两个文件的条形比例尺不同。", size=13, fill=MUTED)

    # ---- right: threads and message flow
    x = RIGHT_X
    panel_title(f, x, 126, "三类线程，一条流水线")
    f.box(x, 150, 150, 96, "各进程的 Agent", ["发 10 种请求"], color=BLUE, fill=SOFT[BLUE], head_size=16, line_size=14)
    f.box(x + 210, 150, 200, 96, "RPC 服务端", ["端口由系统分配", "2 个线程"], color=MUTED, head_size=16, line_size=14)
    f.arrow([(x + 150, 198), (x + 210, 198)], BLUE)
    f.rect(x + 470, 150, 360, 250, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 650, 178, "执行线程 “CoordinatorHost”", size=16, fill=ORANGE, anchor="middle", bold=True)
    f.box(x + 490, 192, 320, 74, "状态机", ["handleXxx(请求) → 响应 + effects", "不做 I/O，不开线程，无锁"],
          color=INK, head_size=15, line_size=13)
    f.box(x + 490, 276, 320, 50, "runEffects(effects)", ["先执行 effect，再回复请求"], color=INK, head_size=15, line_size=13)
    f.box(x + 490, 336, 320, 50, "tick()", ["每批任务后调用；空闲时最多隔 50 ms"], color=RED, fill="#ffffff",
          head_size=15, line_size=13)
    f.arrow([(x + 410, 198), (x + 470, 198)], MUTED)
    f.text(x + 440, 188, "post", size=13, fill=MUTED, anchor="middle")
    f.box(x + 210, 290, 200, 96, "RPC 客户端", ["连接 3 s 超时", "请求 30 s 超时，不重试"], color=MUTED,
          head_size=16, line_size=14)
    f.arrow([(x + 470, 338), (x + 410, 338)], ORANGE)
    f.box(x, 290, 150, 96, "各进程的 Agent", ["收 4 种推送"], color=BLUE, fill=SOFT[BLUE], head_size=16, line_size=14)
    f.arrow([(x + 210, 338), (x + 150, 338)], ORANGE)
    f.text(x, 420, "无回执：onRankStateUpdate、onPeerJoined。", size=14)
    f.text(x, 444, "有回执：onViewUpdate、onTransferEndpointUpdate；回执再 post 回执行线程。推送失败不重试。", size=14)

    panel_title(f, x, 494, "7 种 effect，宿主各做什么（coordinator_host.cpp:278–325）")
    y = table(f, x, 524, [
        ("BroadcastRankState", "给所有非 Offline 的 rank 发 onRankStateUpdate"),
        ("BroadcastPeerJoined", "给新人以外所有非 Offline 的 rank 发 onPeerJoined"),
        ("PushViewUpdate", "给组里非 None / Left、非 Offline 的成员发整份新视图（:327–351）"),
        ("PushTransferEndpointUpdate", "给设备端点快照里的 rank 发 onTransferEndpointUpdate（:353–370）"),
        ("ReplyProposal", "按 propose_id 找出之前存下的请求，到这时才回复提案者"),
        ("ReplySync", "按 sync_id 找出之前存下的请求，到这时才回复 syncAfterFailure"),
        ("ShutdownCoordinatorHost", "所有 rank 都 Offline 了，通知 shutdown() 可以停"),
    ], 240)

    panel_title(f, x, y + 30, "宿主自己只存这些（coordinator_host.h:153–181）")
    y = table(f, x, y + 60, [
        ("state_machine_", "全部业务状态：rank 表、组表、等回执的更新、排队的提案、对账窗口"),
        ("executor_", "上面那个执行线程"),
        ("pending_proposal_resps_", "propose_id → 还没回复的提案请求"),
        ("pending_sync_resps_", "sync_id → 还没回复的 syncAfterFailure 请求"),
    ], 240)

    panel_title(f, x, y + 30, "tick() 里按顺序检查（coordinator.cpp:797–887）")
    table(f, x, y + 60, [
        ("①", "30 s 没心跳的 rank → Offline"),
        ("②", "设备端点安装 20 s 没回执 → Offline"),
        ("③", "成员变更 20 s 没回执 → 没回的 rank Offline，变更照样提交"),
        ("④", "对账窗口到期 → 重算健康集合、自动摘除、回复等待的 sync"),
        ("⑤", "每个组队首的提案再试一次；⑥ 关停是否可以完成"),
    ], 34)
    f.save()


def fig_agent_host():
    f = Fig("pgc_agent_host", 1480, 1060, "AgentHost：每个进程的控制面客户端",
            "每个 Context 1 个。四路输入都排进同一个执行线程，由状态机算出要做的事，再分四路发出去。")
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    sc = 0.30
    y = filemap(f, 160, "src/control_plane/agent_host.cpp", 844, [
        (24, 58, "辅助：会话号、带检查的 RPC", MUTED),
        (60, 77, "RPC 入口：4 种推送，只转发", BLUE),
        (79, 103, "构造", MUTED),
        (105, 145, "start()", MUTED),
        (147, 183, "shutdown()、unregisterAgent()", MUTED),
        (185, 280, "三个等待：注册 / 组就绪 / rank 激活", GREEN),
        (282, 347, "registerGroup、摘回调、退组", GREEN),
        (349, 374, "确认可激活、发布端点", GREEN),
        (376, 391, "发链路报告", GREEN),
        (393, 421, "提案：激活 / 停用", GREEN),
        (423, 469, "pushLinkEvent、syncAfterFailure", GREEN),
        (471, 558, "post*()：4 种推送进执行线程并回执", BLUE),
        (560, 674, "startAgentRegistration()", RED),
        (676, 722, "tick()：重连、心跳", RED),
        (724, 842, "runEffects()：执行 16 种 effect", ORANGE),
    ], sc)
    y = filemap(f, y, "src/control_plane/agent.cpp（状态机）", 499, [
        (11, 61, "构造、拼 effect 的辅助", MUTED),
        (63, 92, "组的登记、注销、查询", PURPLE),
        (94, 132, "rank 换 epoch 时重置", PURPLE),
        (134, 214, "处理 onPeerJoined、onRankStateUpdate", PURPLE),
        (216, 311, "处理新视图、设备端点", PURPLE),
        (313, 413, "心跳、处理注册响应、reset", PURPLE),
        (415, 497, "链路事件：记录、报告、确认", PURPLE),
    ], sc)
    f.text(MAP_X, y, "头文件：agent_host.h（278 行），agent.h（106 行）", size=14, fill=MUTED)

    x = RIGHT_X
    panel_title(f, x, 126, "四路进，四路出")
    # inputs
    ins = [
        ("Coordinator", "4 种推送，经 RPC 服务端", BLUE),
        ("Communicator（应用线程）", "阻塞调用：建组、join、提案…", GREEN),
        ("LinkManager 轮询线程", "回调：某条链路通了", MUTED),
        ("集合通信 / 点对点线程", "pushLinkEvent：对端成功或失败", RED),
    ]
    for i, (h, s, c) in enumerate(ins):
        yy = 150 + i * 78
        f.box(x, yy, 250, 64, h, [s], color=c, fill=SOFT[c], head_size=15, line_size=13)
        f.arrow([(x + 250, yy + 32), (x + 300, yy + 32)], c)
    # executor
    f.rect(x + 300, 150, 250, 298, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 425, 178, "执行线程 “AgentHost”", size=16, fill=ORANGE, anchor="middle", bold=True)
    f.box(x + 316, 194, 218, 92, "状态机", ["输入 → effects", "自己的 rank epoch、", "各 rank 状态、各组视图"],
          color=INK, head_size=15, line_size=13)
    f.box(x + 316, 298, 218, 50, "runEffects()", ["按顺序执行 effect"], color=INK, head_size=15, line_size=13)
    f.box(x + 316, 360, 218, 74, "tick()", ["没连上：重连并注册", "连上了：每 1 s 心跳"], color=RED,
          fill="#ffffff", head_size=15, line_size=13)
    outs = [
        ("Coordinator", "10 种请求，经 RPC 客户端", BLUE),
        ("Communicator", "回调：applyGroupState 等 4 个", GREEN),
        ("LinkManager", "开始探测、断开、健康检查…", MUTED),
        ("被阻塞的调用者", "兑现 promise，唤醒它们", PURPLE),
    ]
    for i, (h, s, c) in enumerate(outs):
        yy = 150 + i * 78
        f.box(x + 600, yy, 250, 64, h, [s], color=c, fill=SOFT[c], head_size=15, line_size=13)
        f.arrow([(x + 550, yy + 32), (x + 600, yy + 32)], c)
    f.text(x, 476, "另有一个执行线程 “TransferEndpointInstaller”，专门做会阻塞的设备端点安装。", size=14)

    panel_title(f, x, 522, "收到新视图时，effect 的顺序是固定的（agent.cpp:216–287）")
    steps = [
        ("① 刷新端点变了的", "对端链路", MUTED),
        ("② 回调 Communicator", "applyGroupState", GREEN),
        ("③ 唤醒等", "“某 rank 激活”的人", PURPLE),
        ("④ 唤醒等", "“组就绪”的人", PURPLE),
        ("⑤ Communicator", "重新解析对端 segment", GREEN),
    ]
    for i, (a, b, c) in enumerate(steps):
        xx = x + i * 172
        f.box(xx, 540, 160, 62, a, [b], color=c, fill=SOFT[c], head_size=13, line_size=13)
        if i:
            f.arrow([(xx - 12, 571), (xx, 571)], MUTED)
    f.text(x, 628, "②完成之后才给 Coordinator 发 onViewUpdate 的回执（agent_host.cpp:497–502）。", size=14)
    f.text(x, 652, "joinGroup 在③返回，建组在④返回，所以它们返回时数据面已经换成新成员表。", size=14)

    panel_title(f, x, 700, "和 Coordinator 的连接状态（agent_host.cpp:560–722）")
    f.box(x, 720, 170, 56, "Disconnected", ["初始"], color=MUTED, head_size=15, line_size=13)
    f.box(x + 250, 720, 190, 56, "AgentRegistering", ["已发注册请求"], color=ORANGE, fill=SOFT[ORANGE],
          head_size=15, line_size=13)
    f.box(x + 520, 720, 170, 56, "Connected", ["每 1 s 心跳"], color=GREEN, fill=SOFT[GREEN], head_size=15, line_size=13)
    f.arrow([(x + 170, 738), (x + 250, 738)], MUTED)
    f.text(x + 210, 730, "tick 重连", size=12, fill=MUTED, anchor="middle")
    f.arrow([(x + 250, 760), (x + 170, 760)], RED)
    f.text(x + 210, 778, "注册失败", size=12, fill=RED, anchor="middle")
    f.arrow([(x + 440, 738), (x + 520, 738)], GREEN)
    f.text(x + 480, 730, "注册成功", size=12, fill=GREEN, anchor="middle")
    f.arrow([(x + 520, 760), (x + 440, 760)], ORANGE)
    f.text(x + 480, 778, "会话失效", size=12, fill=ORANGE, anchor="middle")
    f.text(x, 812, "心跳请求失败：直接忽略，连接状态不变（:711）。Coordinator 挂了，Agent 不会从心跳发现。", size=14, fill=RED)
    y = table(f, x, 850, [
        ("注册请求带什么", "rank、自己的 RPC 地址、引擎地址、签到表地址、会话号（:583–598）"),
        ("注册成功拿到什么", "rank epoch、所有 rank 的状态、所有组的视图、其他 rank 的连接信息"),
        ("会话失效", "心跳成功但 Coordinator 说 require_new_session → 会话号加 1，重新注册"),
    ], 150)

    panel_title(f, x, y + 26, "等待靠三张 promise 表（agent_host.h:216–237）")
    table(f, x, y + 56, [
        ("agent_registration_promises_", "等第一次注册成功（建组时等 30 s）"),
        ("group_ready_promises_", "组 → 等组就绪（建组时等 300 s）"),
        ("rank_active_promises_", "组 → rank → 等该 rank 变 Active（joinGroup 等 300 s）"),
    ], 270)
    f.save()


def fig_link_manager():
    f = Fig("pgc_link_manager", 1480, 960, "LinkManager：两个 rank 之间的链路",
            "每个 Context 1 个，1 个轮询线程。它只报“通了”，从不报“断了”。")
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    sc = 0.9
    y = filemap(f, 160, "src/control_plane/link_manager.cpp", 555, [
        (19, 43, "是否可以跳过握手（fabric 显存）", MUTED),
        (45, 82, "init()：分配并注册签到表", GREEN),
        (84, 107, "start()：自己连自己，起线程", GREEN),
        (109, 157, "stop()、shutdown()", MUTED),
        (159, 164, "本机引擎地址、签到表地址", MUTED),
        (166, 233, "Agent 下的 4 个命令", BLUE),
        (235, 261, "isConnected、resolvePeer：无锁读", ORANGE),
        (263, 281, "refreshPeerSegment", BLUE),
        (283, 330, "发布通 / 断、拆链路、发事件", PURPLE),
        (332, 381, "pollerLoop()", RED),
        (383, 436, "advanceHealthCheck()", RED),
        (438, 553, "advanceConnection()：状态机", RED),
    ], sc)
    y = filemap(f, y, "include/control_plane/link_manager.h", 161, [
        (23, 26, "TELinkUpEvent", MUTED),
        (82, 110, "PeerLinkState、PeerLink", PURPLE),
        (115, 121, "PeerReadState：给数据面读的原子量", ORANGE),
        (155, 156, "轮询间隔：空闲 200 ms，有活 10 ms", MUTED),
    ], sc)

    x = RIGHT_X
    panel_title(f, x, 126, "每个对端一个状态机（link_manager.cpp:438–553）")
    f.text(x + 300, 160, "写入失败：关 segment，退避时间翻倍（1 s 起，最多 10 s）", size=13, fill=RED, anchor="middle")
    f.box(x, 240, 180, 64, "Idle", ["没连，或等退避到期"], color=MUTED, head_size=16, line_size=13)
    f.box(x + 330, 190, 220, 64, "WaitingWarmupTransfer", ["我写了对端的签到表"], color=ORANGE, fill=SOFT[ORANGE],
          head_size=15, line_size=13)
    f.box(x + 330, 290, 220, 64, "WaitingPeerWarmup", ["等对端写我的签到表"], color=ORANGE, fill=SOFT[ORANGE],
          head_size=15, line_size=13)
    f.box(x + 660, 240, 170, 64, "Connected", ["发 TELinkUpEvent"], color=GREEN, fill=SOFT[GREEN],
          head_size=16, line_size=13)
    f.arrow([(x + 180, 258), (x + 215, 258), (x + 215, 222), (x + 330, 222)], MUTED)
    f.arrow([(x + 180, 286), (x + 215, 286), (x + 215, 322), (x + 330, 322)], MUTED)
    f.text(x + 226, 214, "对端 rank ≤ 我", size=12, fill=MUTED)
    f.text(x + 226, 340, "对端 rank ＞ 我", size=12, fill=MUTED)
    f.arrow([(x + 550, 222), (x + 605, 222), (x + 605, 258), (x + 660, 258)], GREEN)
    f.arrow([(x + 550, 322), (x + 605, 322), (x + 605, 286), (x + 660, 286)], GREEN)
    f.text(x + 556, 214, "写入完成", size=12, fill=GREEN)
    f.text(x + 556, 340, "看到非 0", size=12, fill=GREEN)
    f.arrow([(x + 440, 190), (x + 440, 170), (x + 90, 170), (x + 90, 240)], RED, dash=True)
    f.arrow([(x + 745, 304), (x + 745, 384), (x + 90, 384), (x + 90, 304)], RED, dash=True)
    f.text(x + 418, 404, "拆链路（对端换了 epoch、Agent 要求断开）：仍是候选，轮询线程会重连", size=13, fill=RED,
           anchor="middle")
    f.text(x, 440, "离开 Idle 的第一步是 openSegment(对端引擎地址)。可跳过握手时，打开成功就直接 Connected。", size=14)
    f.text(x, 464, "WaitingPeerWarmup 没有超时。", size=14)

    panel_title(f, x, 514, "握手就是往对方的“签到表”写 4 个字节（:467–482、:528–546）")

    def sign_table(x0, y0, owner, cells, mark):
        f.text(x0, y0 - 10, owner, size=14, bold=True)
        for i, c in enumerate(cells):
            hit = i == mark
            f.rect(x0 + i * 62, y0, 56, 40, stroke=GREEN if hit else LINE, fill=SOFT[GREEN] if hit else "#ffffff", rx=6)
            f.text(x0 + i * 62 + 28, y0 + 26, c, size=15, fill=GREEN if hit else MUTED, anchor="middle", bold=hit)
            f.text(x0 + i * 62 + 28, y0 + 58, f"[{i}]", size=12, fill=MUTED, anchor="middle")

    sign_table(x, 562, "rank 1 的签到表：int32[world 容量]", ["0", "0", "0", "1"], 3)
    f.box(x + 480, 554, 200, 56, "rank 3", ["rank 号大的一方写"], color=ORANGE, fill=SOFT[ORANGE], head_size=15,
          line_size=13)
    f.arrow([(x + 480, 582), (x + 250, 582)], ORANGE)
    f.text(x + 365, 572, "引擎 WRITE，4 字节", size=13, fill=ORANGE, anchor="middle")
    f.text(x, 654, "rank 3 靠“写入完成”知道通了；rank 1 靠轮询自己的表知道通了，看到后把格子清零。", size=14)
    f.text(x, 678, "写入位置 = 对端签到表地址 + 我的 rank × 4。签到表地址是对端进程里的裸地址，注册 Agent 时上报。", size=14)

    panel_title(f, x, 728, "谁调它，它调谁")
    y = table(f, x, 758, [
        ("AgentHost → enablePeerProbe", "给出对端的引擎地址、签到表地址、rank epoch，开始探测（:166–192）"),
        ("AgentHost → disconnect", "拆链路，但轮询线程之后会重连（:194–200）"),
        ("AgentHost → stopReconnect", "不再探测，但已有链路保留（:221–233）"),
        ("AgentHost → requestHealthCheck", "再写一次签到表；失败只退避重试，不拆链路（:383–436）"),
        ("它 → AgentHost", "TELinkUpEvent 回调，在轮询线程上、持锁时调用，回调里不能再调它"),
        ("数据面 → resolvePeer", "读 read_state_ 里的原子量拿 segment ID，不加锁（:246–261）"),
    ], 270)
    f.text(x, y + 14, "轮询线程每轮只处理一个对端，rank 号小的优先（:334–381）。", size=14)
    f.save()


def chain(f, x, y, items, w, h=64, gap=14, head_size=14, line_size=12):
    """A left-to-right chain of boxes joined by arrows. items: (head, [lines], color)."""
    for i, (head, lines, c) in enumerate(items):
        xx = x + i * (w + gap)
        f.box(xx, y, w, h, head, lines, color=c, fill=SOFT[c], head_size=head_size, line_size=line_size)
        if i:
            f.arrow([(xx - gap, y + h / 2), (xx, y + h / 2)], MUTED)


def fig_worker():
    f = Fig("pgc_worker", 1480, 1050, "MooncakeWorkerManager 和 MooncakeWorker：集合通信的执行者",
            "Manager 是“设备号 → Worker”的表。Worker 是 4 个任务槽加 1 个线程，同一设备上所有组共用。")
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    sc = 0.42
    y = filemap(f, 160, "include/mooncake_worker.cuh", 365, [
        (29, 125, "缓冲区大小、同步标志的内存布局", ORANGE),
        (129, 155, "WorkCompletion", MUTED),
        (157, 179, "CollectiveExtensionState", MUTED),
        (181, 261, "TransferGroupMeta", PURPLE),
        (271, 345, "MooncakeWorker", GREEN),
        (347, 361, "MooncakeWorkerManager", BLUE),
    ], sc)
    y = filemap(f, y, "include/mooncake_worker_kernels.cuh", 99, [
        (12, 30, "Task：一个任务槽", GREEN),
        (32, 95, "kernel 声明", MUTED),
    ], sc)
    y = filemap(f, y, "src/mooncake_worker_host.cpp", 353, [
        (17, 143, "归约：GPU 分发、CPU 实现", MUTED),
        (145, 183, "构造、析构：分配 4 个槽", GREEN),
        (185, 257, "putTaskCpu()", GREEN),
        (259, 351, "putTaskCuda()", GREEN),
    ], sc)
    y = filemap(f, y, "src/mooncake_worker_thread.cpp", 934, [
        (14, 101, "状态枚举、读计数辅助", MUTED),
        (103, 169, "Start、drainTasks、等任务提交", GREEN),
        (171, 244, "线程入口、扫描 4 个槽", RED),
        (246, 302, "IDLE", RED),
        (304, 579, "AWAITING_READERS", RED),
        (580, 692, "TRANSFERRED_1", RED),
        (693, 773, "SIGNALED_1", RED),
        (774, 911, "任务收尾", RED),
        (913, 932, "Manager：查找或创建 Worker", BLUE),
    ], sc)
    y = filemap(f, y, "src/mooncake_worker.cu", 246, [
        (19, 65, "填槽 kernel、读计数 kernel", GREEN),
        (67, 145, "归约 kernel", MUTED),
        (160, 244, "launch 包装、预加载", MUTED),
    ], sc)

    x = RIGHT_X
    panel_title(f, x, 126, "Manager：设备号 → Worker（mooncake_worker_thread.cpp:913–932）")
    for i, (k, v) in enumerate((("-1", "CPU Worker"), ("0", "cuda:0 Worker"), ("1", "cuda:1 Worker"))):
        xx = x + i * 270
        f.rect(xx, 146, 60, 48, stroke=BLUE, fill=SOFT[BLUE], rx=8)
        f.text(xx + 30, 177, k, size=18, fill=BLUE, anchor="middle", bold=True)
        f.arrow([(xx + 60, 170), (xx + 90, 170)], BLUE)
        f.box(xx + 90, 146, 150, 48, v, color=GREEN, fill=SOFT[GREEN], head_size=15)
    f.text(x, 222, "所有 CPU 组共用一个 Worker，每块 GPU 一个 Worker。表只增不删，Worker 活到 Context 销毁。", size=14)
    f.text(x, 246, "查到的 Worker 还没起线程；Communicator 建组时调 Start() 才起（幂等）。", size=14)

    panel_title(f, x, 296, "一个 Worker = 4 个任务槽 + 1 个线程（mooncake_worker.cuh:322–344）")
    for i, (lab, c) in enumerate((("槽 0", BLUE), ("槽 1", BLUE), ("槽 2", GREEN), ("槽 3", GREEN))):
        f.rect(x + 250 + i * 84, 316, 76, 50, stroke=c, fill=SOFT[c], rx=8)
        f.text(x + 288 + i * 84, 347, lab, size=15, fill=c, anchor="middle", bold=True)
    f.text(x + 334, 388, "CPU 任务", size=13, fill=BLUE, anchor="middle")
    f.text(x + 502, 388, "CUDA 任务", size=13, fill=GREEN, anchor="middle")
    f.box(x, 316, 200, 50, "putTaskCpu / putTaskCuda", ["往槽里填任务"], color=INK, head_size=14, line_size=12)
    f.arrow([(x + 200, 341), (x + 250, 341)], MUTED)
    f.box(x + 630, 316, 200, 50, "Worker 线程", ["不停扫描 4 个槽"], color=RED, fill=SOFT[RED], head_size=14,
          line_size=12)
    f.arrow([(x + 630, 341), (x + 586, 341)], RED)
    y = table(f, x, 424, [
        ("CPU 任务怎么进槽", "第一个分片由调用线程填；之后每个分片由 Worker 线程在上一片的回调里填"),
        ("CUDA 任务怎么进槽", "在 CUDA stream 上排一个小 kernel，它填槽后原地空转，等 Worker 线程清掉 active"),
        ("怎么分片", "每片 = 16 MiB ÷ 座位数，向下取整到 256 字节（mooncake_worker_host.cpp:193）"),
        ("调用方怎么知道完成", "CPU：WorkCompletion 里的 future；CUDA：靠 stream 上的先后顺序"),
        ("一个槽属于哪个组", "槽里存着 TransferGroupMeta 的指针，Worker 本身不分组"),
    ], 170)

    panel_title(f, x, y + 30, "每个槽的状态机（mooncake_worker_thread.cpp:246–911）")
    cy = y + 50
    chain(f, x, cy, [
        ("IDLE", ["246–302"], MUTED),
        ("AWAITING_READERS", ["304–579"], ORANGE),
        ("TRANSFERRED_1", ["580–692"], ORANGE),
        ("SIGNALED_1", ["693–773"], ORANGE),
        ("收尾", ["774–911"], GREEN),
    ], 154, h=54)
    f.arrow([(x + 749, cy + 54), (x + 749, cy + 74), (x + 77, cy + 74), (x + 77, cy + 54)], MUTED, dash=True)
    y = table(f, x, cy + 108, [
        ("IDLE", "清本次的失败记录，选用哪一组同步标志；不调引擎"),
        ("AWAITING_READERS", "读对端的“已读计数”，确认对端已读完这半缓冲区上一轮的数据；"),
        ("", "确认后把自己的数据 WRITE 到每个成员（含自己）的接收缓冲区"),
        ("TRANSFERRED_1", "等数据 WRITE 完成；然后给每个成员 WRITE 一个 16 字节的同步标志"),
        ("SIGNALED_1", "等标志 WRITE 完成，并且收到每个成员本轮的标志"),
        ("收尾", "写失败提示数组 → 向 Agent 推链路事件 → 可选 syncAfterFailure →"),
        ("", "槽回到 IDLE、清 active → 跑回调（CPU：归约并拷到用户缓冲区，再发下一片）"),
    ], 170, gap=24)

    panel_title(f, x, y + 30, "什么时候判对端失败")
    y = table(f, x, y + 60, [
        ("判失败", "引擎报这次传输 FAILED；或者等待超过集合通信超时，并且探测对端不是存活"),
        ("不判失败", "对端活着但没响应：只打警告并重新计时，任务一直等下去"),
        ("失败之后", "本次任务里跳过这个对端；任务照常完成，不返回错误"),
    ], 170)
    f.text(x, y + 14, "写入位置：对端接收缓冲区 + 我的组内 rank × 本片字节数（广播和 scatter 不加偏移）。每个 rank 写自己那一格。", size=14)
    f.save()


def fig_group_meta():
    f = Fig("pgc_group_meta", 1480, 950, "TransferGroupMeta：控制面和数据面的交汇点",
            "每个组 1 个，由 Communicator 创建。成员变化对数据面的全部影响都经过这个结构。")
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    y = filemap(f, 160, "include/mooncake_worker.cuh（结构定义）", 365, [
        (182, 189, "身份和大小", MUTED),
        (190, 222, "数据面计数", RED),
        (227, 242, "peerReads[]：对端读到哪了", RED),
        (244, 246, "组 ID、epoch、模式", ORANGE),
        (249, 254, "成员表、rank 状态", GREEN),
        (255, 257, "引擎、对端地址", BLUE),
        (258, 260, "回指和配置", MUTED),
    ], 3.0)
    y = filemap(f, y, "src/mooncake_communicator.cpp（写它的代码）", 2045, [
        (661, 729, "建组时填初值", MUTED),
        (1774, 2006, "applyGroupState()", GREEN),
        (2008, 2021, "applyRankStateUpdate()", GREEN),
        (2023, 2037, "onPeerLinkReset()、refreshSegmentID()", BLUE),
    ], 0.42)
    f.text(MAP_X, y, "读它的代码：mooncake_worker_thread.cpp、p2p_proxy.cpp、", size=14, fill=MUTED)
    f.text(MAP_X, y + 22, "归约 kernel、Communicator 的各个接口。", size=14, fill=MUTED)

    x = RIGHT_X
    cols = (x, x + 250, x + 560)
    f.text(cols[0], 126, "谁写", size=18, bold=True)
    f.text(cols[1], 126, "字段", size=18, bold=True)
    f.text(cols[2], 126, "谁读", size=18, bold=True)
    rows = [
        (GREEN, "成员表", "按组内 rank 下标",
         ["activeRanks", "maybeActivatable", "rank_order、activeSize"],
         ["applyGroupState", "（Agent 执行线程）"],
         ["Worker 线程每一步都重读", "归约时决定算哪些 rank", "checkOpState、getActiveRanks"]),
        (GREEN, "rank 状态", "按 global rank 下标",
         ["rankStates", "rankEpochs"],
         ["applyGroupState", "applyRankStateUpdate"],
         ["checkOpState：Offline 就拒绝", "同步标志里的 tag", "链路事件里带的 epoch"]),
        (BLUE, "对端地址", "按组内 rank 下标",
         ["segmentIDs", "segmentInfos"],
         ["refreshSegmentID", "onPeerLinkReset：置 -1", "applyGroupState：缓冲区地址"],
         ["Worker、P2P 发起传输的目标", "探测对端是否存活"]),
        (ORANGE, "版本和模式", "",
         ["epoch", "extensionMode", "group_id"],
         ["applyGroupState：最后才写", "joinGroup：改成 Quiescing"],
         ["checkOpState", "P2P：credit 里带 epoch", "getCurrentEpoch"]),
        (RED, "数据面计数", "",
         ["taskCount、bufferHalfRuns", "halfReads、peerReads[]", "admissionTag"],
         ["putTask、Worker 线程", "applyGroupState：成员表变了", "就把 taskCount 清零"],
         ["Worker 线程：选哪半缓冲区、", "哪组标志、等谁读完"]),
        (MUTED, "回指和配置", "",
         ["communicator", "autoSyncOnFailure", "collectiveTimeoutUs、engine"],
         ["建组时填", "销毁时把 communicator 置空"],
         ["Worker、P2P：上报失败、", "调 syncAfterFailure"]),
    ]
    y = 146
    for c, head, sub, fields, writers, readers in rows:
        h = 96
        f.rect(cols[1], y, 270, h, stroke=c, fill=SOFT[c])
        f.text(cols[1] + 14, y + 24, head, size=15, fill=c, bold=True)
        if sub:
            f.text(cols[1] + 256, y + 24, sub, size=12, fill=MUTED, anchor="end")
        for i, t in enumerate(fields):
            f.text(cols[1] + 14, y + 46 + i * 20, t, size=13)
        for i, t in enumerate(writers):
            f.text(cols[0], y + 30 + i * 22, t, size=14)
        for i, t in enumerate(readers):
            f.text(cols[2], y + 30 + i * 22, t, size=14)
        f.arrow([(cols[1] - 28, y + h / 2), (cols[1], y + h / 2)], c)
        f.arrow([(cols[1] + 270, y + h / 2), (cols[2] - 12, y + h / 2)], c)
        y += h + 12
    panel_title(f, x, y + 26, "三件容易错的事")
    table(f, x, y + 56, [
        ("没有锁", "这些数组在 Agent 执行线程上写，在应用线程和 Worker 线程上读，都不是原子量"),
        ("靠写入顺序", "applyGroupState 先写成员表和地址，再写 activeSize，epoch 和模式放在最后"),
        ("两套下标", "rankStates、rankEpochs 按 global rank；其余数组按组内 rank。失败提示数组也按组内 rank"),
    ], 110)
    f.save()


def fig_p2p_worker():
    f = Fig("pgc_p2p_worker", 1480, 880, "P2PDeviceWorkerManager 和 P2PDeviceWorker：点对点的线程和内存池",
            "Manager 是“设备号 → Worker”的表。Worker 有收发 2 个线程和 2 个内存池，同一设备上所有组共用。")
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    sc = 0.75
    y = filemap(f, 160, "include/p2p_proxy.h", 675, [
        (165, 171, "常量：环 64 格，池 128 MiB，块 16 MiB", MUTED),
        (250, 269, "P2PChunkPool", ORANGE),
        (598, 657, "P2PDeviceWorker", GREEN),
        (659, 671, "P2PDeviceWorkerManager", BLUE),
    ], sc)
    y = filemap(f, y, "src/p2p_proxy.cpp", 1652, [
        (38, 59, "P2PChunkPool：init、acquire、release", ORANGE),
        (1325, 1372, "start、stop、构造、析构", GREEN),
        (1374, 1401, "registerProxy、removeProxy", GREEN),
        (1403, 1482, "initPools、releasePools", ORANGE),
        (1484, 1587, "workerThreadLoop：两个线程共用的循环", RED),
        (1589, 1619, "两个线程入口、唤醒", RED),
        (1621, 1650, "Manager：查找或创建 Worker", BLUE),
    ], sc)
    f.text(MAP_X, y, "这两个文件其余的行属于 P2PProxy，见下一张图。", size=14, fill=MUTED)

    x = RIGHT_X
    panel_title(f, x, 126, "Manager：设备号 → Worker（p2p_proxy.cpp:1621–1650）")
    for i, (k, v) in enumerate((("-1", "CPU Worker"), ("0", "cuda:0 Worker"), ("1", "cuda:1 Worker"))):
        xx = x + i * 270
        f.rect(xx, 146, 60, 48, stroke=BLUE, fill=SOFT[BLUE], rx=8)
        f.text(xx + 30, 177, k, size=18, fill=BLUE, anchor="middle", bold=True)
        f.arrow([(xx + 60, 170), (xx + 90, 170)], BLUE, dash=True)
        f.box(xx + 90, 146, 150, 48, v, color=GREEN, fill=SOFT[GREEN], head_size=15)
    f.text(x, 222, "表里存的是弱引用（虚线）。真正持有 Worker 的是各个 Communicator。", size=14)
    f.text(x, 246, "该设备上最后一个 Communicator 销毁，Worker 就销毁；下次再要时重新创建。", size=14)
    f.text(x, 270, "和 MooncakeWorkerManager 相反：那边是强引用，只增不删。", size=14, fill=MUTED)

    panel_title(f, x, 320, "一个 Worker 里有什么（p2p_proxy.h:598–657）")
    f.rect(x, 340, 830, 230, stroke=GREEN, fill="#ffffff")
    f.box(x + 20, 360, 250, 70, "发送线程", ["对每个 Proxy 调 stepSend()"], color=RED, fill=SOFT[RED], head_size=15,
          line_size=13)
    f.box(x + 20, 446, 250, 70, "接收线程", ["对每个 Proxy 调 stepRecv()"], color=RED, fill=SOFT[RED], head_size=15,
          line_size=13)
    f.box(x + 300, 360, 220, 156, "proxies_", ["已登记的 P2PProxy 列表", "每个组一个", "带版本号：列表变了，", "线程重新拷一份"],
          color=INK, head_size=15, line_size=13)
    f.arrow([(x + 270, 395), (x + 300, 395)], RED)
    f.arrow([(x + 270, 481), (x + 300, 481)], RED)
    for i, (name, yy) in enumerate((("SendPool", 360), ("RecvPool", 446))):
        f.text(x + 550, yy + 16, name, size=14, fill=ORANGE, bold=True)
        for k in range(8):
            f.rect(x + 550 + k * 33, yy + 26, 28, 36, stroke=ORANGE, fill=SOFT[ORANGE], rx=4)
        f.text(x + 550, yy + 78 - 0, "", size=12)
    f.text(x + 20, 548, "每个池默认 8 块 × 16 MiB = 128 MiB，建 Worker 时一次分配并注册给引擎（:1403–1457）。", size=14)

    panel_title(f, x, 620, "线程循环的一轮（p2p_proxy.cpp:1484–1587）")
    chain(f, x, 640, [
        ("① 列表变了？", ["重新拷一份"], MUTED),
        ("② 逐个 Proxy", ["有活就 step 一次"], RED),
        ("③ 被移除的 Proxy", ["有活继续 step"], ORANGE),
        ("④ 这轮有进展？", ["有：立刻下一轮"], GREEN),
        ("⑤ 没进展", ["有活：空转；没活：睡"], MUTED),
    ], 154, h=60)
    y = table(f, x, 736, [
        ("内存池归谁用", "发送线程只碰 SendPool，接收线程只碰 RecvPool，所以池本身不加锁"),
        ("内存不够时", "拿不到块不阻塞，下一轮再试。所有组、所有对端抢同一个池"),
        ("被移除的 Proxy", "组销毁时 Proxy 从列表里摘掉，但线程会把它的活干完才放手（③）"),
        ("没活时", "阻塞在条件变量上；新任务、列表变化、停止都会唤醒"),
    ], 150)
    f.text(x, y + 14, "池大小和块大小可用环境变量 MOONCAKE_P2P_POOL_SIZE、MOONCAKE_P2P_CHUNK_SIZE 改（:1408–1409）。", size=14)
    f.save()


def fig_p2p_proxy():
    f = Fig("pgc_p2p_proxy", 1480, 1150, "P2PProxy：一个组的 send / recv",
            "每个组 1 个。它只拥有控制区和队列；线程和内存池是向 P2PDeviceWorker 借的。")
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    sc = 0.42
    y = filemap(f, 160, "include/p2p_proxy.h", 675, [
        (24, 164, "注释：内存布局、协议 5 步", MUTED),
        (173, 248, "CreditSlot、AckSlot", ORANGE),
        (271, 337, "公共接口", GREEN),
        (339, 451, "任务状态、任务和操作的上下文", PURPLE),
        (453, 478, "每个对端的收、发通道", PURPLE),
        (480, 596, "私有方法、成员", MUTED),
    ], sc)
    y = filemap(f, y, "src/p2p_proxy.cpp", 1652, [
        (61, 158, "Slot 的发布和读取（防撕裂）", ORANGE),
        (160, 279, "构造、分配并注册控制区", MUTED),
        (281, 372, "重置对端、失败处理和上报", RED),
        (374, 496, "释放资源", MUTED),
        (498, 516, "enqueueSend、enqueueRecv", GREEN),
        (561, 598, "控制区的地址计算", ORANGE),
        (600, 727, "收方：发 credit、拷出", BLUE),
        (729, 982, "发方：取 credit、拷入、写数据、发 ack", PURPLE),
        (993, 1105, "stepSend()：发方驱动", PURPLE),
        (1107, 1294, "收方读 ack、stepRecv()", BLUE),
        (1296, 1323, "挂到 Worker、drainTasks", MUTED),
    ], sc)
    f.text(MAP_X, y, "头文件 24–44 行的布局图已经过时：内存池不在 Proxy 里，", size=14, fill=RED)
    f.text(MAP_X, y + 22, "而在 P2PDeviceWorker 里，默认是 8 块 × 16 MiB。", size=14, fill=RED)

    x = RIGHT_X
    panel_title(f, x, 126, "一个分片的往返：三次单向 WRITE，没有 READ")
    ax, bx, w = x, x + 560, 270
    f.rect(ax, 146, w, 330, stroke=PURPLE, fill=SOFT[PURPLE])
    f.text(ax + w / 2, 172, "发方 A（发送线程）", size=16, fill=PURPLE, anchor="middle", bold=True)
    f.rect(bx, 146, w, 330, stroke=BLUE, fill=SOFT[BLUE])
    f.text(bx + w / 2, 172, "收方 B（接收线程）", size=16, fill=BLUE, anchor="middle", bold=True)
    f.box(ax + 16, 190, w - 32, 44, "A 的 credit 区[B]", color=ORANGE, head_size=14)
    f.box(bx + 16, 190, w - 32, 44, "从 RecvPool 拿一块", color=BLUE, head_size=14)
    f.arrow([(bx, 212), (ax + w, 212)], ORANGE)
    f.text(x + 415, 202, "① credit：64 字节", size=13, fill=ORANGE, anchor="middle")
    f.text(x + 415, 230, "“这块给你，地址和长度是…”", size=12, fill=MUTED, anchor="middle")
    f.box(ax + 16, 262, w - 32, 56, "用户缓冲区 → SendPool 块", ["本地拷贝"], color=PURPLE, head_size=14, line_size=12)
    f.box(bx + 16, 262, w - 32, 56, "B 的 RecvPool 块", ["就是①里给出的那块"], color=BLUE, head_size=14, line_size=12)
    f.arrow([(ax + w, 290), (bx, 290)], PURPLE)
    f.text(x + 415, 280, "② 数据：一片", size=13, fill=PURPLE, anchor="middle")
    f.box(ax + 16, 346, w - 32, 44, "归还 SendPool 块", color=PURPLE, head_size=14)
    f.box(bx + 16, 346, w - 32, 44, "B 的 ack 区[A]", color=ORANGE, head_size=14)
    f.arrow([(ax + w, 368), (bx, 368)], ORANGE)
    f.text(x + 415, 358, "③ ack：64 字节", size=13, fill=ORANGE, anchor="middle")
    f.text(x + 415, 386, "“数据写完了”", size=12, fill=MUTED, anchor="middle")
    f.box(bx + 16, 412, w - 32, 50, "RecvPool 块 → 用户缓冲区", ["本地拷贝，然后归还这块"], color=BLUE, head_size=14,
          line_size=12)
    f.text(ax + w / 2, 430, "③写完，这一片就算发完，", size=13, anchor="middle")
    f.text(ax + w / 2, 450, "不等 B 拷出", size=13, anchor="middle")
    f.text(x, 504, "B 没有任何通知机制：它靠接收线程反复读自己的 ack 区，才知道数据到了（p2p_proxy.cpp:1107–1185）。", size=14)
    f.text(x, 528, "A 同样靠反复读自己的 credit 区，才知道可以发了（:729–840）。send 和 recv 谁先调都行。", size=14)

    panel_title(f, x, 576, "任务状态（p2p_proxy.h:339–358）")
    f.text(x, 612, "发方每片", size=14, fill=PURPLE, bold=True)
    chain(f, x + 90, 588, [("kCopyIn", [], PURPLE), ("kWriteRemote", [], PURPLE), ("kAck", [], PURPLE),
                           ("kFinished", [], GREEN)], 160, h=36, gap=24)
    f.text(x, 664, "收方每片", size=14, fill=BLUE, bold=True)
    chain(f, x + 90, 640, [("kIssueCredit", [], BLUE), ("kWaitAck", [], BLUE), ("kCopyOut", [], BLUE),
                           ("kFinished", [], GREEN)], 160, h=36, gap=24)
    f.text(x, 706, "任何一步引擎报 FAILED 或超时 → kFailed → 整个操作失败。CPU 上拷贝是同步的，kCopyIn / kCopyOut 一步带过。", size=14)

    panel_title(f, x, 754, "控制区：每个对端 64 格的环（p2p_proxy.h:173–248，p2p_proxy.cpp:561–598）")
    slot = [("头：epoch 和序号", 150, ORANGE), ("内容：地址、长度", 330, MUTED), ("尾：和头相同", 150, ORANGE)]
    xx = x
    for lab, ww, c in slot:
        f.rect(xx, 772, ww, 38, stroke=c, fill=SOFT[c], rx=6)
        f.text(xx + ww / 2, 797, lab, size=13, fill=c if c != MUTED else INK, anchor="middle")
        xx += ww + 6
    f.text(xx + 10, 797, "一格 64 字节", size=13, fill=MUTED)
    y = table(f, x, 842, [
        ("为什么头尾相同", "对端用网卡直接写这格，本地可能读到写了一半的；头尾不等就当没看见"),
        ("格子的位置", "对端控制区地址 +（我的组内 rank × 64 + 序号 mod 64）× 64 字节"),
        ("控制区多大", "credit 区和 ack 区各 64 个对端 × 64 格 × 64 字节 = 256 KiB，建组时发布地址"),
    ], 130)

    panel_title(f, x, y + 30, "流量控制、超时、失败")
    table(f, x, y + 60, [
        ("流量控制", "收方有空闲 RecvPool 块才发 credit；发方有 credit 且有空闲 SendPool 块才发数据"),
        ("排队", "同一个对端、同一个方向，一次只有一个操作在进行，其余先进先出"),
        ("超时", "默认 10 s。每片在等引擎、等 ack 时计时；发方另有一个“太久没进展”的计时"),
        ("没人接时", "send 等不到 credit、recv 等不到 ack，一个超时后失败，并把对端报成链路失败"),
        ("失败之后", "失败提示数组[对端] 置 1 → 重置和这个对端的收发通道 → 推链路事件 →"),
        ("", "可选 syncAfterFailure → 操作照常“完成”，不抛错"),
        ("epoch 的作用", "credit 带着收方当时的组 epoch，发方原样写回 ack；对不上的旧 credit、旧 ack 被丢弃"),
    ], 130)
    f.save()


FIGS = [fig_coordinator_host, fig_agent_host, fig_link_manager, fig_worker, fig_group_meta, fig_p2p_worker,
        fig_p2p_proxy]

if __name__ == "__main__":
    for fn in FIGS:
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgc_*.svg"))))
