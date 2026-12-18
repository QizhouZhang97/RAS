"""Generate the chapter-5 figures (pgc_*.svg) of mooncake_pg_reading.md.

Usage: python3 mooncake_pg_components_figs.py   (no dependencies)

Every component figure has the same layout: the left half says where the code is (line ranges,
bar length = line count); the right half answers a few design questions about the component.
Line numbers refer to Mooncake upstream main 3c1cfbf6, paths relative to mooncake-pg/.
"""

from mooncake_pg_reading_figs import (BLUE, GREEN, INK, LINE, MUTED, ORANGE, OUT, PURPLE, RED, SOFT, Fig)

W = 1480
MAP_X = 40      # left panel: where the code lives
RX = 610        # right panel: why it is built this way
RW = W - RX - 40


# ---------------------------------------------------------------- helpers

def text_px(s, size):
    return sum(size if ord(c) > 0x2E7F else size * 0.56 for c in s)


def wrap(s, width, size):
    """Break a line of mixed CJK / Latin text to a pixel width; Latin words stay whole."""
    tokens, word = [], ""
    for c in s:
        if ord(c) > 0x2E7F or c == " ":
            if word:
                tokens.append(word)
                word = ""
            tokens.append(c)
        else:
            word += c
    if word:
        tokens.append(word)
    lines, cur = [], ""
    for t in tokens:
        if cur and text_px(cur + t, size) > width:
            lines.append(cur.rstrip())
            cur = "" if t == " " else t
        else:
            cur += t
    if cur.strip():
        lines.append(cur.rstrip())
    # A line must not start with closing punctuation: pull it back onto the previous line.
    for i in range(1, len(lines)):
        while lines[i] and lines[i][0] in "，。；：、）”":
            lines[i - 1] += lines[i][0]
            lines[i] = lines[i][1:]
        while lines[i - 1] and lines[i - 1][-1] in "（“" and lines[i]:
            lines[i] = lines[i - 1][-1] + lines[i]
            lines[i - 1] = lines[i - 1][:-1]
    return [ln for ln in lines if ln]


def para(f, x, y, s, width=RW, size=14, fill=INK, gap=22, bold=False):
    for ln in wrap(s, width - size, size):
        f.text(x, y, ln, size=size, fill=fill, bold=bold)
        y += gap
    return y


def labelled(f, x, y, label, s, color, width=RW, indent=76):
    """A coloured label followed by a wrapped paragraph."""
    f.text(x, y, label, size=14, fill=color, bold=True)
    return para(f, x + indent, y, s, width - indent)


def question(f, x, y, n, s):
    f.add(f'<circle cx="{x + 13}" cy="{y - 6}" r="13" fill="{INK}"/>')
    f.text(x + 13, y - 1, str(n), size=15, fill="#ffffff", anchor="middle", bold=True)
    f.text(x + 36, y, s, size=18, bold=True)
    return y + 32


def how(f, x, y, s, **kw):
    return labelled(f, x, y, "怎么做", s, GREEN, **kw)


def why(f, x, y, s, **kw):
    return labelled(f, x, y, "为什么", s, BLUE, **kw)


def otherwise(f, x, y, s, **kw):
    return labelled(f, x, y, "不这样", s, RED, **kw)


def demo(f, x, y, s, **kw):
    return labelled(f, x, y, "实验", s, PURPLE, **kw)


def filemap(f, y, path, total, rows, scale):
    """One file as rows of `start-end | bar proportional to line count | what is there`."""
    f.text(MAP_X, y, path, size=16, bold=True)
    f.text(MAP_X + 520, y, f"{total} 行", size=14, fill=MUTED, anchor="end")
    y += 12
    for start, end, label, color in rows:
        n = end - start + 1
        bar = max(3, n * scale)
        f.text(MAP_X + 88, y + 17, f"{start}–{end}", size=13, fill=MUTED, anchor="end")
        f.rect(MAP_X + 98, y + 5, bar, 14, stroke=None, fill=color, rx=2)
        f.text(MAP_X + 98 + bar + 8, y + 17, label, size=14)
        y += 25
    return y + 24


def chain(f, x, y, items, w, h=60, gap=14, head_size=14, line_size=12):
    """A left-to-right chain of boxes joined by arrows. items: (head, [lines], color)."""
    for i, (head, lines, c) in enumerate(items):
        xx = x + i * (w + gap)
        f.box(xx, y, w, h, head, lines, color=c, fill=SOFT[c], head_size=head_size, line_size=line_size)
        if i:
            f.arrow([(xx - gap, y + h / 2), (xx, y + h / 2)], MUTED)
    return y + h


def cells(f, x, y, values, on, w=38, h=30, label=None):
    """A row of 0/1 membership cells."""
    if label:
        f.text(x - 10, y + 21, label, size=13, anchor="end")
    for i, v in enumerate(values):
        c = on if v else MUTED
        f.rect(x + i * (w + 4), y, w, h, stroke=c if v else LINE, fill=SOFT[c] if v else "#f3f4f6", rx=5)
        f.text(x + i * (w + 4) + w / 2, y + 21, str(v), size=15, fill=c, anchor="middle", bold=True)
    return x + len(values) * (w + 4)


def start(name, title, desc):
    f = Fig(name, W, 100, title, desc)
    f.text(MAP_X, 126, "代码在哪（条形长度 = 行数）", size=18, bold=True)
    f.text(RX, 126, "为什么这样设计", size=18, bold=True)
    f.line([(RX - 30, 108), (RX - 30, 100000)], LINE)
    return f


def finish(f, *ys):
    f.h = int(max(ys)) + 30
    f.save()


# ---------------------------------------------------------------- 5.2 creation

def fig_create():
    f = start("pgc_create", "Context 和 Communicator 是怎么建起来的",
              "Context 每进程一个，装进程级的东西；Communicator 每组一个，建它的时候才真正“进组”。")
    sc = 0.42
    y = filemap(f, 160, "torch/src/pg_py.cpp（PyTorch 入口）", 403, [
        (31, 42, "进程级单例 g_ctx", MUTED),
        (45, 83, "initControlPlane()：下面三步", GREEN),
        (84, 110, "createMooncakeBackend()", GREEN),
    ], sc)
    yl = filemap(f, y, "src/mooncake_communicator.cpp", 2045, [
        (211, 287, "Context::initialize()", GREEN),
        (289, 341, "launchCoordinator、connectCoordinator", GREEN),
        (343, 447, "各种设置项、Communicator 计数", MUTED),
        (449, 483, "Context::shutdown()", RED),
        (488, 518, "Communicator::create()", BLUE),
        (520, 816, "Communicator::initialize()", BLUE),
        (1510, 1609, "Communicator::shutdown()", RED),
    ], sc)

    x = RX
    y = question(f, x, 166, 1, "Context 分三步建，顺序为什么不能换？")
    y = chain(f, x, y, [
        ("① initialize", ["起 Transfer Engine", "起 LinkManager，分配签到表"], GREEN),
        ("② launchCoordinator", ["只有 global rank 0 做", "起 CoordinatorHost，返回地址"], ORANGE),
        ("③ connectCoordinator", ["起 AgentHost", "立刻向 Coordinator 注册"], BLUE),
    ], 264, h=78, gap=19, head_size=15, line_size=13) + 28
    y = why(f, x, y, "Agent 一启动就发注册请求，请求里要带本机的引擎地址和签到表地址，这两样是①产生的；"
                     "要注册就得先有 Coordinator 的地址，这是②产生的。")
    y = otherwise(f, x, y, "注册时带的地址是空的，别的 rank 拿到后无法和这个进程建链路。")
    y = para(f, x, y + 4, "PyTorch 里这三步包在 call_once 里，一个进程只跑一次，所以一个进程只能属于一个 world。"
                          "直接用 C API 没有这个限制（见 mooncake_pg_two_worlds 实验）。", fill=MUTED)

    y = question(f, x, y + 30, 2, "建一个 Communicator 做哪几件事，哪里会阻塞？")
    y = chain(f, x, y, [
        ("分配缓冲区", ["收、发、同步标志", "注册给引擎", "600–637"], MUTED),
        ("接上执行者", ["向两个 Manager 要 Worker", "新建 P2PProxy", "640–659"], GREEN),
        ("填 TransferGroupMeta", ["座位表初值", "自己的缓冲区地址", "661–729"], PURPLE),
        ("控制面握手", ["下面四步", "两处会长时间阻塞", "772–816"], ORANGE),
    ], 196, h=96, gap=15, head_size=15, line_size=13) + 22
    y = chain(f, x, y, [
        ("等 Agent 注册成功", ["最多 30 s"], MUTED),
        ("registerGroup", ["拿到组 ID 和当前视图"], ORANGE),
        ("publishLocalEndpoint", ["公布缓冲区地址"], ORANGE),
        ("等组就绪", ["最多 300 s"], RED),
    ], 196, h=56, gap=15, head_size=14, line_size=13) + 28
    y = why(f, x, y, "缓冲区必须先分配并注册，因为握手的第三步要把它们的地址公布出去，别人才能直接写进来。"
                     "“组就绪”要等所有创始成员都健康、两两互通、都公布了地址。")
    y = demo(f, x, y, "两个 world 的实验里 A 和 X 必须同时建 group_P：建组时两人都算创始成员，"
                      "只来一个的话它会在“等组就绪”卡满 300 秒。")
    y = otherwise(f, x, y, "如果建组不等组就绪就返回，第一次集合通信会写向还没公布地址的对端。")

    y = question(f, x, y + 30, 3, "谁活得比谁久？")
    for a, b in [
        ("Context", "销毁前必须先销毁它的所有 Communicator，否则返回 ResourceBusy"),
        ("MooncakeWorker", "Manager 强引用，活到 Context 销毁"),
        ("P2PDeviceWorker", "Manager 弱引用，该设备上最后一个 Communicator 销毁时它也销毁"),
        ("TransferGroupMeta、P2PProxy", "shared_ptr。Communicator 销毁后，还没排空的任务可能继续用它们"),
        ("Communicator 销毁", "先从 Agent 的回调表里摘掉 → 排空任务（各 5 s）→ 释放缓冲区 → 最后才退组"),
    ]:
        f.text(x, y, a, size=14, bold=True)
        y = para(f, x + 230, y, b, RW - 230)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.3 Communicator

def fig_communicator():
    f = start("pgc_communicator", "Communicator：控制面和数据面之间的桥",
              "每组 1 个。往上接应用的调用，往旁边听 Agent 的成员决定，往下把任务交给 Worker 和 P2PProxy。")
    y = filemap(f, 160, "include/mooncake_communicator.h", 355, [
        (48, 109, "MooncakePGContext", MUTED),
        (111, 131, "建组配置", MUTED),
        (133, 350, "MooncakeCommunicator", BLUE),
    ], 0.42)
    yl = filemap(f, y, "src/mooncake_communicator.cpp", 2045, [
        (211, 483, "Context 的实现（见上一张图）", MUTED),
        (488, 816, "create()、initialize()", BLUE),
        (831, 874, "getSize、checkOpState、失败提示初始化", ORANGE),
        (876, 956, "send、recv 入口", GREEN),
        (958, 1509, "各种集合通信入口", GREEN),
        (1510, 1609, "shutdown()", RED),
        (1611, 1681, "查询：成员表、对端状态", MUTED),
        (1683, 1719, "activateRanks、deactivateRanks", ORANGE),
        (1721, 1762, "joinGroup()", ORANGE),
        (1764, 1772, "getCurrentEpoch、syncAfterFailure", ORANGE),
        (1774, 2006, "applyGroupState()", PURPLE),
        (2008, 2043, "rank 状态、对端地址的回调", PURPLE),
    ], 0.28)

    x = RX
    y = question(f, x, 166, 1, "它夹在谁和谁中间？")
    f.box(x + 270, y, 290, 50, "应用（PyTorch 或 C API）", color=MUTED, head_size=15)
    f.box(x, y + 96, 200, 76, "AgentHost", ["控制面", "带来 Coordinator 的决定"], color=BLUE, fill=SOFT[BLUE],
          head_size=15, line_size=13)
    f.rect(x + 270, y + 86, 290, 96, stroke=INK, fill="#ffffff")
    f.text(x + 415, y + 112, "Communicator", size=16, anchor="middle", bold=True)
    f.box(x + 290, y + 124, 250, 46, "TransferGroupMeta", ["座位表、对端地址、epoch"], color=PURPLE, fill=SOFT[PURPLE],
          head_size=14, line_size=12)
    f.box(x + 630, y + 96, 200, 76, "Worker、P2PProxy", ["数据面", "真正发起传输"], color=GREEN, fill=SOFT[GREEN],
          head_size=15, line_size=13)
    f.arrow([(x + 415, y + 50), (x + 415, y + 86)], MUTED)
    f.text(x + 425, y + 73, "all_reduce、send…：先过 checkOpState", size=12, fill=MUTED)
    f.arrow([(x + 200, y + 118), (x + 270, y + 118)], BLUE)
    f.arrow([(x + 270, y + 150), (x + 200, y + 150)], ORANGE)
    f.text(x + 235, y + 108, "回调", size=12, fill=BLUE, anchor="middle")
    f.text(x + 235, y + 168, "请求", size=12, fill=ORANGE, anchor="middle")
    f.arrow([(x + 560, y + 118), (x + 630, y + 118)], GREEN)
    f.arrow([(x + 630, y + 150), (x + 560, y + 150)], GREEN, dash=True)
    f.text(x + 595, y + 108, "任务", size=12, fill=GREEN, anchor="middle")
    f.text(x + 595, y + 168, "读", size=12, fill=GREEN, anchor="middle")
    y += 210
    y = para(f, x, y, "回调（蓝）：applyGroupState 等，把新成员表写进 TransferGroupMeta。"
                      "请求（橙）：建组、join、提案、syncAfterFailure。"
                      "数据面不认识 Agent 和 Coordinator，它只读 TransferGroupMeta。")
    y = why(f, x, y, "成员怎么变是慢的、要全局一致的事；传数据是快的、每个 rank 自己做的事。"
                     "中间隔一个 Communicator，数据面就不用懂成员协议，控制面也不用懂传输。")

    y = question(f, x, y + 30, 2, "新人已经建了组，为什么只能和自己通信？")
    y = chain(f, x, y, [
        ("Isolated", ["刚建好", "成员表 = 只有自己"], MUTED),
        ("Quiescing", ["调了 joinGroup", "不接新操作，排空旧的"], ORANGE),
        ("Normal", ["收到“自己是 Active”的视图", "成员表 = Coordinator 给的"], GREEN),
    ], 264, h=78, gap=19, head_size=16, line_size=13) + 26
    y = demo(f, x, y, "Isolated：X 建好 group_D 后，B 求和得 100，X 求和得 10，各算各的。"
                      "Quiescing：X 调 join，等待期间什么操作都发不出去。"
                      "Normal：B 的激活提案通过，两边求和都得 110。")
    y = why(f, x, y, "新人建组那一刻，老成员的成员表里还没有它，不会给它写数据，也不会等它的数据。"
                     "所以新人先用“只有自己”的成员表，等所有人在同一个视图里承认它，再一起切换。")
    y = otherwise(f, x, y, "新人一建组就按全组通信：它等老成员的数据永远等不到；它写给老成员的数据也没人算，因为老成员按自己的成员表归约，那张表里新人的座位还是 0（座位早就预留了，只是没激活）。")
    y = para(f, x, y + 4, "被摘除的 rank 不会退回 Isolated：它留在 Normal，成员表里自己那位是 0，"
                          "下一次集合通信立刻报“rank is not active”，而不是悄悄在本地算。", fill=MUTED)

    y = question(f, x, y + 30, 3, "一个操作发出去之前查什么？（checkOpState，:839–864）")
    for a, b in [
        ("正在销毁", "拒绝"),
        ("自己是 Offline", "拒绝"),
        ("Quiescing", "拒绝，集合通信和点对点都不行"),
        ("集合通信", "要求 Isolated，或者成员表里自己是 1"),
        ("点对点", "只要求组注册成功；被摘除的 rank 仍然可以点对点"),
    ]:
        f.text(x, y, a, size=14, bold=True)
        f.text(x + 130, y, b, size=14)
        y += 23
    y = why(f, x, y + 6, "成员表可能在任意时刻被换掉，所以每次发操作都当场查，而不是缓存一个“我在组里”的结论。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.3 applyGroupState

def fig_apply():
    f = start("pgc_apply_group_state", "applyGroupState()：成员变化落到数据面的唯一入口",
              "在 Agent 的执行线程上被调用。输入是 Coordinator 的一份 GroupView，输出是本地的 TransferGroupMeta。")
    yl = filemap(f, 160, "src/mooncake_communicator.cpp:1774–2006", 233, [
        (1780, 1784, "视图比已有的旧：直接丢弃", MUTED),
        (1791, 1807, "决定模式：自己是 Active 就进 Normal", ORANGE),
        (1838, 1848, "算 activeSize", MUTED),
        (1855, 1893, "有人加入：轮次计数归零并交接", RED),
        (1895, 1918, "写成员表 activeRanks", GREEN),
        (1920, 1928, "成员表或模式变了：taskCount 清零", RED),
        (1930, 1954, "rank_order、对端地址、rank 状态", BLUE),
        (1956, 1958, "发布 activeSize", GREEN),
        (1974, 1992, "更新调用方的镜像数组", MUTED),
        (1996, 2001, "发布 epoch", PURPLE),
        (2003, 2005, "发布模式", PURPLE),
    ], 3.0)
    f.text(MAP_X, yl, "中间跳过的行是 GPU 后端选择的分支。", size=14, fill=MUTED)
    yl += 30

    x = RX
    y = question(f, x, 166, 1, "一份 GroupView 怎么变成本地的成员表？")
    f.text(x, y + 4, "两个 world 实验里 X 刚以扩展方式注册 group_D 时，Coordinator 发出的视图：", size=14)
    y += 22
    f.rect(x, y, 380, 96, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 14, y + 26, "GroupView（epoch 3）", size=15, fill=ORANGE, bold=True)
    f.text(x + 14, y + 52, "rank_order = [B, X]        座位 0 是 B，座位 1 是 X", size=13)
    f.text(x + 14, y + 76, "members：B = Active，X = Inactive", size=13)
    f.arrow([(x + 380, y + 28), (x + 470, y + 28)], GREEN)
    f.arrow([(x + 380, y + 70), (x + 470, y + 90)], MUTED)
    f.text(x + 480, y + 14, "B：模式 Normal", size=13, fill=GREEN, bold=True)
    cells(f, x + 480, y + 22, [1, 0], GREEN)
    f.text(x + 580, y + 43, "按视图：Active 的座位是 1", size=13)
    f.text(x + 480, y + 78, "X：模式 Isolated", size=13, bold=True)
    cells(f, x + 480, y + 86, [0, 1], INK)
    f.text(x + 580, y + 107, "不看视图：只有自己是 1", size=13)
    y += 146
    y = how(f, x, y, "先定模式：视图里自己是 Active → Normal，否则模式不变。"
                     "Normal 时成员表逐座位照抄视图；Isolated 和 Quiescing 时成员表固定为“只有自己”。")
    y = demo(f, x, y, "实验输出里这一步 B 的 active 是 [1,0]，X 的是 [0,1]。同一份视图，两边写出的成员表不一样。")

    y = question(f, x, y + 28, 2, "有人加入要把计数归零，有人离开为什么不归零？")
    y = para(f, x, y, "这里说的计数是 bufferHalfRuns：缓冲区每一半各记“用到第几轮”，各 rank 必须数得一样。"
                      "三个计数器各管什么见上一张图。") + 6
    f.text(x, y + 20, "加入", size=14, fill=GREEN, bold=True)
    f.box(x + 50, y, 150, 30, "B [1, 1]", color=MUTED, head_size=13)
    f.box(x + 210, y, 150, 30, "X [1, 0]", color=MUTED, head_size=13)
    f.arrow([(x + 360, y + 15), (x + 420, y + 15)], GREEN)
    f.box(x + 420, y, 150, 30, "B、X 都是 [0, 0]", color=GREEN, fill=SOFT[GREEN], head_size=13)
    f.text(x + 584, y + 20, "实验里激活那一刻的值", size=13, fill=MUTED)
    y += 42
    f.text(x, y + 20, "离开", size=14, fill=RED, bold=True)
    f.box(x + 50, y, 150, 30, "rank 0 [8, 7]", color=MUTED, head_size=13)
    f.box(x + 210, y, 150, 30, "rank 1 [7, 7]", color=MUTED, head_size=13)
    f.arrow([(x + 360, y + 15), (x + 420, y + 15)], MUTED)
    f.box(x + 420, y, 150, 30, "保持不动", color=MUTED, head_size=13)
    f.text(x + 584, y + 20, "两人此刻可以差一轮", size=13, fill=MUTED)
    y += 56
    y = why(f, x, y, "激活前 B 和 X 各算各的，数出来的轮次不一样。不归零就永远对不上，所以加入时所有人一起归零。"
                     "归零前每个老成员把“我已经开始了几轮”写进一块对端可读的内存，"
                     "新人据此等老成员把旧数据读完，再往它的缓冲区里写。")
    y = why(f, x, y, "离开的视图可能落在两片数据之间，留下的 rank 应用它的时候可以相差一轮。"
                     "这时归零，两个 rank 对“下一轮用哪组标志”会选得不一样。")
    y = para(f, x, y + 4, "另一个计数 taskCount（决定用缓冲区的哪一半）不同：只要成员表或模式变了就清零，加入和离开都清。"
                          "只是别人的端点更新、别人进入等待激活这类视图，不动任何计数。", fill=MUTED)

    y = question(f, x, y + 28, 3, "为什么先改数据面，最后才发布 epoch？")
    y = chain(f, x, y, [
        ("成员表", [], GREEN), ("地址、rank 状态", [], BLUE), ("activeSize", [], GREEN),
        ("镜像数组", [], MUTED), ("epoch", [], PURPLE), ("模式", [], PURPLE),
    ], 125, h=38, gap=16, head_size=13) + 26
    y = why(f, x, y, "这个函数不加锁。应用线程通过 getCurrentEpoch() 观察成员有没有变；"
                     "epoch 放在数据之后写，按源码注释的说法，看到新 epoch 的线程读到的是完整的新成员表（这靠的是写入顺序，不是锁，见下一节）。"
                     "模式放最后，是因为它一变成 Normal，checkOpState 就开始放行全组的集合通信。")
    y = otherwise(f, x, y, "先写 epoch：应用线程看到 epoch 变了就发操作，Worker 却可能读到一半新一半旧的成员表。")
    y = para(f, x, y + 4, "配套的另一半保证在 Agent：它等这个函数返回之后才给 Coordinator 发回执，"
                          "所以 Coordinator 认为“变更完成”时，每个 rank 的数据面都已经换好了。", fill=MUTED)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.4 TransferGroupMeta

def fig_group_meta():
    f = start("pgc_group_meta", "TransferGroupMeta：控制面和数据面共享的那块状态",
              "每组 1 个，没有方法，只是一块内存。控制面往里写，数据面从里读。")
    y = filemap(f, 160, "include/mooncake_worker.cuh:181–261", 81, [
        (182, 189, "我是谁、座位表多大、rank_order", MUTED),
        (190, 222, "数据面自己的计数", RED),
        (227, 242, "peerReads[]：对端读到哪了", RED),
        (244, 247, "组 ID、epoch、模式", PURPLE),
        (249, 254, "成员表、rank 状态", GREEN),
        (255, 257, "引擎、对端的地址", BLUE),
        (258, 260, "超时配置、回指 Communicator", MUTED),
    ], 3.0)
    yl = filemap(f, y, "写它的代码：src/mooncake_communicator.cpp", 2045, [
        (661, 729, "建组时填初值", MUTED),
        (1774, 2006, "applyGroupState()", GREEN),
        (2008, 2021, "applyRankStateUpdate()", GREEN),
        (2023, 2043, "onPeerLinkReset()、refreshSegmentID()", BLUE),
    ], 0.42)
    f.text(MAP_X, yl, "读它的代码：mooncake_worker_thread.cpp、p2p_proxy.cpp、", size=14, fill=MUTED)
    f.text(MAP_X, yl + 22, "归约 kernel、Communicator 的 checkOpState。", size=14, fill=MUTED)
    yl += 52

    x = RX
    y = question(f, x, 166, 1, "控制面改了成员，正在跑的数据面为什么立刻就知道？")
    y += 6
    f.box(x, y, 210, 82, "Agent 执行线程", ["applyGroupState()", "写"], color=BLUE, fill=SOFT[BLUE], head_size=15,
          line_size=13)
    f.rect(x + 290, y - 6, 250, 180, stroke=PURPLE, fill=SOFT[PURPLE])
    f.text(x + 415, y + 20, "TransferGroupMeta", size=15, fill=PURPLE, anchor="middle", bold=True)
    for i, t in enumerate(("activeRanks[]   成员表", "segmentIDs[]   对端地址", "rankEpochs[]   对端是第几代进程",
                           "epoch、模式", "数据面计数")):
        f.text(x + 306, y + 48 + i * 24, t, size=13)
    f.arrow([(x + 210, y + 41), (x + 290, y + 41)], BLUE)
    readers = [("Worker 线程", "每一步都重新读成员表"), ("应用线程", "checkOpState：发操作前查"),
               ("P2P 收发线程", "读地址和 epoch")]
    for i, (a, b) in enumerate(readers):
        yy = y - 6 + i * 62
        f.box(x + 620, yy, 210, 54, a, [b], color=GREEN, fill=SOFT[GREEN], head_size=14, line_size=12)
        f.arrow([(x + 620, yy + 27), (x + 540, yy + 27)], GREEN, dash=True)
    f.text(x, y + 112, "只有一份，各方拿指针：", size=13, fill=MUTED)
    f.text(x, y + 134, "Communicator、P2PProxy 用 shared_ptr，", size=13, fill=MUTED)
    f.text(x, y + 156, "Worker 的任务槽里是裸指针。", size=13, fill=MUTED)
    y += 204
    y = how(f, x, y, "不发消息，也不拷贝。控制面改的就是数据面正在读的那块内存；"
                     "GPU 上成员表另有一份映射进设备的锁页内存，kernel 读的也是它。")
    y = demo(f, x, y, "故障摘除实验里，幸存 rank 的 Worker 正卡在一次 all_reduce 上。"
                      "applyGroupState 把成员表里 rank 3 那位清成 0 之后，归约只算剩下三个 rank，得到 6。")
    y = otherwise(f, x, y, "数据面自己存一份成员表：每次变更都要通知每个执行线程并等它确认，"
                           "正在等某个对端的任务也不知道该不该放弃它。")

    y = question(f, x, y + 28, 2, "没有锁，它靠什么？哪些其实没有保证？")
    y = para(f, x, y, "先说结论：这不是线程同步。下面四条是协议层面的约定，它们让“读到新旧混合的状态”不容易造成错误结果，"
                      "但没有让并发读写本身变得安全。") + 4
    for a, b in [
        ("原子量", "activeSize、epoch、模式、bufferHalfRuns、admissionTag 是 std::atomic，单个值的读写是安全的"),
        ("发布顺序", "epoch 和模式最后写。只对“先看 epoch 再读成员表”的读者有用，比如应用线程"),
        ("加入前排空", "新人在 joinGroup 里先排空自己的任务，所以它的成员表从“只有自己”换成“全组”时，本 rank 没有任务在跑"),
        ("离开落在片间", "只摘人的视图不动轮次计数；Worker 每一步重新读成员表里对应的那一位，读到 0 就不再等那个对端"),
    ]:
        f.text(x, y, a, size=14, bold=True)
        y = para(f, x + 110, y, b, RW - 110)
    y = para(f, x, y + 4, "没有保证的部分：activeRanks[]、taskCount、rank_order、segmentInfos、rankStates 是普通变量，"
                          "Agent 线程写它们的同时 Worker 线程和应用线程在读，没有任何同步，按 C++ 标准这是数据竞争。"
                          "加入时代码只排空新人自己；老成员那边我没有找到强制排空的代码，注释只说加入时需要静默（quiescence required at an admission）。"
                          "代码能工作，依赖的是单个 bool 或对齐的字写入在实际硬件上不会被读到一半，以及协议对“晚一步看到新成员表”的容忍。"
                          "这是我读代码的判断，没有用 TSan 之类的工具验证。", fill=RED)
    y = para(f, x, y + 4, "重新实现时不要照搬“无锁”，至少给成员表加一个版本号或读写锁。", fill=MUTED)

    y = question(f, x, y + 28, 3, "为什么有两套下标？")
    cells(f, x + 150, y, [1, 1, 1, 0, 0], GREEN, label="按组内座位")
    f.text(x + 380, y + 21, "activeRanks、segmentIDs、失败提示数组", size=13)
    y += 40
    cells(f, x + 150, y, [2, 2, 2, 1, 0, 0, 0, 0], BLUE, w=20, label="按 global rank")
    f.text(x + 380, y + 21, "rankStates、rankEpochs（图里是示意值）", size=13)
    y += 52
    y = why(f, x, y, "成员表是组的事：座位号在组里固定，哪个座位有人由这个组决定。"
                     "健康状态和进程代数是进程的事：一个进程在所有组里共用一份，所以按 global rank 存。"
                     "rank_order 负责把座位号翻译成 global rank。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.5 Worker

def fig_worker():
    f = start("pgc_worker", "MooncakeWorker：一次集合通信怎么完成",
              "每设备 1 个 Worker（4 个任务槽 + 1 个线程），同一设备上所有组共用。数据直接写进对端的缓冲区。")
    sc = 0.42
    y = filemap(f, 160, "include/mooncake_worker.cuh", 365, [
        (29, 125, "同步标志、已读计数的内存布局", ORANGE),
        (129, 179, "WorkCompletion、三种模式", MUTED),
        (181, 261, "TransferGroupMeta", PURPLE),
        (271, 345, "MooncakeWorker", GREEN),
        (347, 361, "MooncakeWorkerManager", BLUE),
    ], sc)
    y = filemap(f, y, "src/mooncake_worker_host.cpp", 353, [
        (17, 143, "归约：GPU 分发、CPU 实现", MUTED),
        (145, 183, "构造、析构：分配 4 个槽", GREEN),
        (185, 257, "putTaskCpu()", GREEN),
        (259, 351, "putTaskCuda()", GREEN),
    ], sc)
    y = filemap(f, y, "src/mooncake_worker_thread.cpp", 934, [
        (14, 101, "状态枚举、已读计数的辅助", MUTED),
        (103, 169, "Start、drainTasks", GREEN),
        (171, 244, "线程入口、扫描 4 个槽", RED),
        (246, 302, "IDLE：准备", RED),
        (304, 579, "AWAITING_READERS：等读完，写数据", RED),
        (580, 692, "TRANSFERRED_1：等数据写完，写标志", RED),
        (693, 773, "SIGNALED_1：等齐标志", RED),
        (774, 911, "收尾：上报、归约", RED),
        (913, 932, "Manager：设备号 → Worker", BLUE),
    ], sc)
    yl = filemap(f, y, "src/mooncake_worker.cu", 246, [
        (19, 65, "填槽 kernel、已读计数 kernel", GREEN),
        (67, 145, "归约 kernel", MUTED),
    ], sc)

    x = RX
    f.text(x, 166, "以 2 个 rank 的 all_reduce 为例，一片数据走三步：", size=15, bold=True)
    y = 184
    for i, name in enumerate(("rank 0 的接收缓冲区（这一半）", "rank 1 的接收缓冲区（这一半）")):
        xx = x + i * 430
        f.text(xx, y + 16, name, size=14, bold=True)
        f.rect(xx, y + 26, 190, 44, stroke=BLUE, fill=SOFT[BLUE], rx=6)
        f.text(xx + 95, y + 53, "rank 0 的数据", size=13, fill=BLUE, anchor="middle")
        f.rect(xx + 196, y + 26, 190, 44, stroke=GREEN, fill=SOFT[GREEN], rx=6)
        f.text(xx + 291, y + 53, "rank 1 的数据", size=13, fill=GREEN, anchor="middle")
    y += 96
    for a, b in [
        ("① 写数据", "每个 rank 把自己的数据写进每个成员（包括自己）的接收缓冲区里“自己那一格”"),
        ("② 写标志", "数据写完后，再给每个成员写一个 16 字节的同步标志"),
        ("③ 归约", "一个 rank 收齐所有成员的标志后，把各格逐元素归约进用户缓冲区，然后把“已读计数”加 1。"
                   "CPU 路径在 Worker 线程的回调里做，GPU 路径由排在同一个 stream 上的 kernel 做"),
    ]:
        f.text(x, y, a, size=14, fill=ORANGE, bold=True)
        y = para(f, x + 80, y, b, RW - 80)

    y = question(f, x, y + 26, 1, "为什么写完数据还要再写一个标志？")
    y = why(f, x, y, "数据是用引擎的单向 WRITE 写过去的：写的一方知道写完了，被写的一方什么通知都收不到。"
                     "标志就是那个通知，意思是“我这一轮的数据已经落在你那儿了”。")
    y = otherwise(f, x, y, "被写的一方只能猜数据到没到，归约时可能读到别人写了一半的格子。")
    y = para(f, x, y + 4, "标志里还带着轮次编号：晚到的旧标志对不上号，不会被当成这一轮的。", fill=MUTED)

    y = question(f, x, y + 26, 2, "为什么下一轮写之前，还要等对端读完？")
    y = why(f, x, y, "标志只说明“数据到了”，不说明“对方读走了”。"
                     "对方的归约可能还没做，这时再往同一格写，就把它没读的数据盖掉了。")
    y = how(f, x, y, "每个 rank 维护一个“已读计数”，放在对端读得到的内存里。"
                     "要往某个对端的某一半写之前，先用引擎 READ 读它的计数，确认已经超过上一轮标志里带的那个数。"
                     "这就是 AWAITING_READERS 状态。")
    y = otherwise(f, x, y, "快的 rank 连发几次 all_reduce，会把慢的 rank 还没归约的数据覆盖，结果算错而且没有任何报错。")

    y = question(f, x, y + 26, 3, "座位是固定的，为什么还会盖掉别人的数据？")
    y = para(f, x, y, "固定的是 rank 编号，不是数据在缓冲区里的位置。位置 = rank × 这一片的大小，每次通信的片大小可以不同。"
                      "下面是 rank 1 的同一半接收缓冲区，连续两次通信：") + 4
    cw = 46
    for row, (label, spans) in enumerate([
        ("第一次：rank 0、1，每人 6 个元素", [(0, 6, "rank 0", BLUE), (6, 6, "rank 1", GREEN)]),
        ("第二次：rank 2 加入，每人 4 个元素", [(0, 4, "rank 0", BLUE), (4, 4, "rank 1", GREEN), (8, 4, "rank 2", RED)]),
    ]):
        yy = y + row * 62
        f.text(x, yy + 12, label, size=13, bold=True)
        for st, n, name, c in spans:
            f.rect(x + 270 + st * cw, yy - 8, n * cw - 4, 32, stroke=c, fill=SOFT[c], rx=6)
            f.text(x + 270 + st * cw + n * cw / 2 - 2, yy + 13, f"{name}：{st}–{st + n - 1}", size=13, fill=c,
                   anchor="middle", bold=True)
    f.arrow([(x + 270 + 10 * cw, y + 54), (x + 270 + 10 * cw, y + 24)], RED)
    y += 104
    y = para(f, x, y, "第二次 rank 2 写进位置 8–11，那里是第一次 rank 1 的数据的后一半。"
                      "如果 rank 1 还没把第一次的结果读走，就被盖掉了。", fill=RED)
    y = why(f, x, y, "所以“等对端读完”对新人也成立：rank 2 没参加第一次通信，没收到过任何标志，"
                     "不知道 rank 1 读到哪了，但它的写入一样会盖到旧数据。"
                     "这就是加入时老成员要把“我已经开始了几轮”交接给新人的原因（见三个计数器那张图）。")
    y = para(f, x, y + 4, "而且加入本身就会让两次通信落在同一半：成员表一变 taskCount 清零，下一次又从前半块开始。"
                          "上游有专门的测试 tests/test_pg_half_reuse.py，覆盖回放、摘人、加人这几种“同一半连着用两次”的情况。"
                          "图里的 6 和 4 是示意数字。", fill=MUTED)

    y = question(f, x, y + 26, 4, "为什么缓冲区要分两半？")
    f.text(x, y + 20, "分片", size=13, fill=MUTED)
    for i in range(6):
        c = BLUE if i % 2 == 0 else ORANGE
        f.rect(x + 50 + i * 98, y, 90, 30, stroke=c, fill=SOFT[c], rx=6)
        f.text(x + 95 + i * 98, y + 20, f"第 {i} 片 → {'前' if i % 2 == 0 else '后'}半", size=12, fill=c, anchor="middle")
    y += 54
    y = how(f, x, y, "每发一片，就换另一半（taskCount 的奇偶）。大张量按 16 MiB ÷ 座位数 分片。")
    y = why(f, x, y, "写第 N+1 片用的是另一半，不会碰到对端还没读的第 N 片；"
                     "只需要对端已经读完同一半上的第 N−1 片。这样读和写可以错开一片进行。"
                     "（源码没有明说这个意图，这是我从“两半交替 + 只等同一半读完”推出来的。）")
    y = otherwise(f, x, y, "只有一个缓冲区：每一片都得等所有对端把上一片读完才能写，所有人被最慢的那个 rank 一片一片地卡住。")

    y = question(f, x, y + 26, 5, "对端挂了，这次集合通信怎么收场？")
    y = how(f, x, y, "引擎报传输失败，或者等过了集合通信超时并且探测对端已不在：本次任务里标记它失败、跳过它，其余照常做完。"
                     "收尾时把失败的 rank 写进调用方的失败提示数组，再把观察到的链路情况报给 Agent。")
    y = why(f, x, y, "Worker 只看得到自己这一侧的链路，没资格决定谁出局。它只提供证据，决定由 Coordinator 做。")
    y = para(f, x, y + 4, "两个后果：集合通信本身不返回错误，调用方必须看失败提示数组；"
                          "对端活着但卡住时不算失败，任务会一直等。", fill=MUTED)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.6 P2P

def fig_p2p():
    f = start("pgc_p2p", "P2PProxy 和 P2PDeviceWorker：一次点对点通信怎么完成",
              "Proxy 每组 1 个，只有队列和控制区；线程和内存池在每设备 1 个的 P2PDeviceWorker 里，所有组共用。")
    sc = 0.36
    y = filemap(f, 160, "include/p2p_proxy.h", 675, [
        (24, 164, "注释：内存布局、协议 5 步", MUTED),
        (165, 171, "常量：环 64 格，池 128 MiB，块 16 MiB", MUTED),
        (173, 248, "CreditSlot、AckSlot", ORANGE),
        (250, 269, "P2PChunkPool", ORANGE),
        (271, 596, "P2PProxy", PURPLE),
        (598, 657, "P2PDeviceWorker", GREEN),
        (659, 671, "P2PDeviceWorkerManager", BLUE),
    ], sc)
    yl = filemap(f, y, "src/p2p_proxy.cpp", 1652, [
        (38, 158, "内存池、Slot 的发布和读取", ORANGE),
        (160, 279, "Proxy 构造、分配并注册控制区", PURPLE),
        (281, 496, "重置对端、失败处理、释放", RED),
        (498, 516, "enqueueSend、enqueueRecv", PURPLE),
        (561, 598, "控制区的地址计算", ORANGE),
        (600, 727, "收方：发 credit、拷出", BLUE),
        (729, 982, "发方：取 credit、拷入、写数据、发 ack", PURPLE),
        (993, 1105, "stepSend()：发方驱动", PURPLE),
        (1107, 1294, "收方读 ack、stepRecv()", BLUE),
        (1296, 1323, "挂到 Worker、drainTasks", MUTED),
        (1325, 1482, "Worker：启停、登记 Proxy、内存池", GREEN),
        (1484, 1619, "Worker：收发两个线程的循环", GREEN),
        (1621, 1650, "Manager：设备号 → Worker", BLUE),
    ], sc)
    f.text(MAP_X, yl, "头文件 24–44 行的布局图已过时：内存池不在 Proxy 里。", size=14, fill=RED)
    yl += 30

    x = RX
    f.text(x, 166, "A 发一片数据给 B：三次单向 WRITE", size=15, bold=True)
    y = 180
    ax, bx, bw = x, x + 560, 270
    f.rect(ax, y, bw, 250, stroke=PURPLE, fill=SOFT[PURPLE])
    f.text(ax + bw / 2, y + 26, "发方 A", size=16, fill=PURPLE, anchor="middle", bold=True)
    f.rect(bx, y, bw, 250, stroke=BLUE, fill=SOFT[BLUE])
    f.text(bx + bw / 2, y + 26, "收方 B", size=16, fill=BLUE, anchor="middle", bold=True)
    f.box(ax + 16, y + 42, bw - 32, 40, "A 的 credit 区", color=ORANGE, head_size=14)
    f.box(bx + 16, y + 42, bw - 32, 40, "从接收池拿一块", color=BLUE, head_size=14)
    f.arrow([(bx, y + 62), (ax + bw, y + 62)], ORANGE)
    f.text(x + 415, y + 54, "① credit：这块给你，地址是…", size=13, fill=ORANGE, anchor="middle")
    f.box(ax + 16, y + 100, bw - 32, 52, "用户数据 → 发送池的一块", ["本地拷贝"], color=PURPLE, head_size=14,
          line_size=12)
    f.box(bx + 16, y + 100, bw - 32, 52, "接收池的那一块", ["就是①里给出的地址"], color=BLUE, head_size=14, line_size=12)
    f.arrow([(ax + bw, y + 126), (bx, y + 126)], PURPLE)
    f.text(x + 415, y + 118, "② 数据", size=13, fill=PURPLE, anchor="middle")
    f.box(ax + 16, y + 170, bw - 32, 40, "归还发送池的块", color=PURPLE, head_size=14)
    f.box(bx + 16, y + 170, bw - 32, 62, "B 的 ack 区", ["看到后：拷给用户，归还这块"], color=ORANGE, head_size=14,
          line_size=12)
    f.arrow([(ax + bw, y + 190), (bx, y + 190)], ORANGE)
    f.text(x + 415, y + 182, "③ ack：数据写完了", size=13, fill=ORANGE, anchor="middle")
    y += 284

    y = question(f, x, y, 1, "发方为什么不能直接写数据，要先等收方的 credit？")
    y = why(f, x, y, "单向 WRITE 需要一个对端已经注册给引擎的目的地址。"
                     "用户传给 recv 的缓冲区没有注册；而且 A 调 send 的时候，B 可能还没调 recv。"
                     "所以由 B 从自己的接收池里拿出一块，把地址通过 credit 告诉 A。")
    y = why(f, x, y, "credit 同时就是流量控制：B 有空闲的块才发 credit，A 拿到 credit 才能发，A 不可能把 B 写爆。")
    y = otherwise(f, x, y, "发方想写就写：只能写进事先约定的固定区域，要么给每一对 rank 预留一大块内存，要么覆盖收方还没取走的数据。")

    y = question(f, x, y + 26, 2, "数据写完为什么还要写 ack？双方怎么知道对方动了？")
    y = why(f, x, y, "和集合通信的同步标志是同一个原因：被写的一方收不到通知。"
                     "credit 和 ack 都是对方用 WRITE 直接写进本机内存的 64 字节小格，本机线程靠反复读这些格子发现它们。")
    y = how(f, x, y, "每格头尾各放一份相同的“epoch + 序号”。对方写到一半时头尾不相等，读的一方就当没看见，下一轮再读。")
    y = para(f, x, y + 4, "A 写完 ack 就认为这一片发完了，不等 B 把数据拷给用户。", fill=MUTED)

    y = question(f, x, y + 26, 3, "内存池为什么按设备共享，而且收发分成两个？")
    for i, name in enumerate(("发送池", "接收池")):
        xx = x + i * 420
        f.text(xx, y + 21, name, size=14, fill=ORANGE, bold=True)
        for k in range(8):
            f.rect(xx + 62 + k * 34, y, 28, 30, stroke=ORANGE, fill=SOFT[ORANGE], rx=4)
    y += 54
    y = why(f, x, y, "每个池默认 8 块 × 16 MiB，建 Worker 时一次分配并注册。按设备共享，组再多内存也不涨。"
                     "收发分开，是为了不出现“所有块都被接收占住、一块也发不出去”的死锁（源码注释的原话）。")
    y = otherwise(f, x, y, "每个组各有一套：组数一多，光点对点的缓冲区就占满显存。")
    y = para(f, x, y + 4, "代价：所有组抢同一个接收池。一个慢的对端占着块不放，会拖住同设备上其他组的 recv。", fill=MUTED)

    y = question(f, x, y + 26, 4, "对端没反应怎么办？")
    y = how(f, x, y, "默认 10 秒超时：send 等不到 credit、recv 等不到 ack、或引擎报失败，这次操作就失败。"
                     "失败提示数组里对端那位置 1 → 清空和这个对端之间的收发队列 → 把“到它的链路失败”报给 Agent。"
                     "操作照常“完成”，不抛错。")
    y = why(f, x, y, "和 Worker 一样，它只提供证据，不改成员。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.7 LinkManager

def fig_link_manager():
    f = start("pgc_link_manager", "LinkManager：链路怎么建立，断了谁来恢复",
              "每个 Context 1 个，1 个轮询线程。它管“这个进程到每个 global rank 的链路”，所有组共用。")
    sc = 0.9
    y = filemap(f, 160, "src/control_plane/link_manager.cpp", 555, [
        (19, 43, "能否跳过握手（fabric 显存）", MUTED),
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
    yl = filemap(f, y, "include/control_plane/link_manager.h", 161, [
        (82, 110, "每个对端的链路状态", PURPLE),
        (115, 121, "给数据面读的原子量", ORANGE),
    ], sc)

    x = RX
    y = question(f, x, 166, 1, "已经知道对端地址了，为什么还要握手？")
    y = how(f, x, y, "每个进程有一张“签到表”：一个 int32 数组，每个 global rank 一格，注册给引擎。"
                     "握手就是用引擎往对方签到表里“自己那一格”真的写 4 个字节。")
    f.text(x, y + 26, "rank 1 的签到表", size=14, bold=True)
    for i, c in enumerate(("0", "0", "0", "1")):
        hit = i == 3
        f.rect(x + 130 + i * 52, y + 4, 46, 36, stroke=GREEN if hit else LINE, fill=SOFT[GREEN] if hit else "#fff",
               rx=6)
        f.text(x + 153 + i * 52, y + 28, c, size=15, fill=GREEN if hit else MUTED, anchor="middle", bold=hit)
        f.text(x + 153 + i * 52, y + 56, f"[{i}]", size=12, fill=MUTED, anchor="middle")
    f.box(x + 520, y + 2, 170, 40, "rank 3", color=ORANGE, fill=SOFT[ORANGE], head_size=15)
    f.arrow([(x + 520, y + 22), (x + 340, y + 22)], ORANGE)
    f.text(x + 430, y + 14, "WRITE 4 字节", size=13, fill=ORANGE, anchor="middle")
    y += 84
    y = why(f, x, y, "拿到地址、打开对端的 segment，只说明知道它在哪，不说明数据真的写得过去。"
                     "握手是一次和正式通信走同一条路的真实写入，写通了才把链路报成“通”。"
                     "（代码里它叫 warmup；“顺便把连接预先建好”是我从名字推的。）")
    y = otherwise(f, x, y, "只凭“打开成功”就算通：Coordinator 会把一条实际不通的链路算进健康集合，"
                           "建组成功后第一次集合通信才暴露问题。")

    y = question(f, x, y + 26, 2, "为什么 rank 号大的一方写，小的一方等？")
    f.box(x, y, 250, 60, "rank 号大的一方", ["写对方的签到表", "引擎报“写入完成” → 通了"], color=ORANGE, fill=SOFT[ORANGE],
          head_size=14, line_size=12)
    f.box(x + 420, y, 250, 60, "rank 号小的一方", ["什么都不发", "看到自己表里那格非 0 → 通了"], color=BLUE, fill=SOFT[BLUE],
          head_size=14, line_size=12)
    f.arrow([(x + 250, y + 30), (x + 420, y + 30)], ORANGE)
    f.text(x + 335, y + 22, "一次写入", size=13, fill=ORANGE, anchor="middle")
    y += 88
    y = why(f, x, y, "每一对 rank 只需要一次写入，两边就都能确认。按 rank 号定一个固定的先后，"
                     "两边不用商量就知道谁写谁等。源码注释的原话是“避免双方同时发起握手”。")
    y = para(f, x, y + 4, "等的一方没有超时，会一直等到对方写过来。", fill=MUTED)

    y = question(f, x, y + 26, 3, "链路断了，谁发现、谁决定、谁重连？")
    cols = [("数据面发现", ["Worker、P2PProxy", "传输失败 → 报给 Agent"], RED),
            ("Agent 决定", ["对端 Offline：停止重连", "对端换了进程：用新地址重新探测"], BLUE),
            ("LinkManager 重连", ["轮询线程退避重试", "1 s 起，最多 10 s"], GREEN)]
    for i, (h, ls, c) in enumerate(cols):
        f.box(x + i * 283, y, 264, 76, h, ls, color=c, fill=SOFT[c], head_size=15, line_size=13)
        if i:
            f.arrow([(x + i * 283 - 19, y + 38), (x + i * 283, y + 38)], MUTED)
    y += 104
    y = why(f, x, y, "LinkManager 只会“试着连”，它不知道对端是暂时抖动、已经死了、还是换了一个新进程。"
                     "这些只有 Coordinator 知道，由 Agent 转达。所以它只报“通了”，从不报“断了”。")
    y = how(f, x, y, "它对外只有四个命令：开始探测（给地址和进程代数）、拆链路、停止重连、再检查一次。")
    y = otherwise(f, x, y, "让 LinkManager 自己判断断没断：一次瞬时失败就会让它和 Coordinator 对“谁健康”产生分歧。")
    y = para(f, x, y + 4, "拆链路之后它仍会重连，要彻底不连得调“停止重连”。"
                          "数据面查链路时不加锁，只读几个原子量。", fill=MUTED)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.8 Agent

def fig_agent_host():
    f = start("pgc_agent_host", "AgentHost：把远处的决定落实到本地",
              "每个 Context 1 个。它是这个进程在 Coordinator 那里的代表，也是 Coordinator 在这个进程里的执行人。")
    sc = 0.30
    y = filemap(f, 160, "src/control_plane/agent_host.cpp", 844, [
        (24, 58, "辅助：会话号、带检查的 RPC", MUTED),
        (60, 77, "RPC 入口：4 种推送，只转发", BLUE),
        (79, 183, "构造、start()、shutdown()", MUTED),
        (185, 280, "三个等待：注册 / 组就绪 / rank 激活", GREEN),
        (282, 347, "registerGroup、摘回调、退组", GREEN),
        (349, 421, "确认可激活、发布端点、提案", GREEN),
        (423, 469, "pushLinkEvent、syncAfterFailure", GREEN),
        (471, 558, "post*()：推送进执行线程并回执", BLUE),
        (560, 674, "startAgentRegistration()", RED),
        (676, 722, "tick()：重连、心跳", RED),
        (724, 842, "runEffects()：执行 16 种 effect", ORANGE),
    ], sc)
    yl = filemap(f, y, "src/control_plane/agent.cpp（状态机）", 499, [
        (11, 132, "构造、拼 effect、rank 换代时重置", MUTED),
        (134, 214, "处理“对端加入”“rank 状态变化”", PURPLE),
        (216, 311, "处理新视图", PURPLE),
        (313, 413, "心跳、处理注册响应、reset", PURPLE),
        (415, 497, "链路观察：记录、报告、确认", PURPLE),
    ], sc)
    f.text(MAP_X, yl, "头文件：agent_host.h（278 行），agent.h（106 行）", size=14, fill=MUTED)
    yl += 30

    x = RX
    y = question(f, x, 166, 1, "为什么每个进程都要有一个 Agent？")
    f.rect(x, y, 560, 150, stroke=LINE, fill="#f9fafb")
    f.text(x + 14, y + 24, "一个进程", size=13, fill=MUTED)
    f.box(x + 20, y + 36, 520, 50, "AgentHost", ["一份：会话、心跳、各 rank 的健康状态、链路观察"], color=BLUE, fill=SOFT[BLUE],
          head_size=15, line_size=13)
    for i, n in enumerate(("Communicator（组 A）", "Communicator（组 B）", "Communicator（组 C）")):
        f.box(x + 20 + i * 177, y + 100, 166, 36, n, color=INK, head_size=13)
        f.arrow([(x + 103 + i * 177, y + 86), (x + 103 + i * 177, y + 100)], BLUE)
    f.box(x + 650, y + 36, 180, 50, "Coordinator", ["在另一个进程里"], color=ORANGE, fill=SOFT[ORANGE], head_size=15,
          line_size=13)
    f.arrow([(x + 540, y + 61), (x + 650, y + 61)], MUTED, both=True)
    f.text(x + 595, y + 52, "RPC", size=12, fill=MUTED, anchor="middle")
    y += 178
    y = why(f, x, y, "Coordinator 要知道“这个进程还活着吗”，这是进程的事，和它加入了几个组无关。"
                     "所以注册、心跳、健康状态、链路观察在每个进程里只有一份，放在 Agent；"
                     "每个组只留一个 Communicator 接收自己那个组的视图。")
    y = otherwise(f, x, y, "每个 Communicator 各自连 Coordinator：一个进程有几个组就发几份心跳，"
                           "同一条链路的失败被报好几遍，进程死了还得每个组各自超时一次。")
    y = para(f, x, y + 4, "会话号由进程自己生成。Coordinator 靠它区分“同一个进程重发的请求”和“顶替进来的新进程”。", fill=MUTED)

    y = question(f, x, y + 26, 2, "Coordinator 的一份新视图，在本地是怎么落实的？")
    y = chain(f, x, y, [
        ("① 刷新链路", ["地址变了的对端"], MUTED),
        ("② 改数据面", ["applyGroupState"], GREEN),
        ("③ 唤醒 join", ["等“我被激活”的"], PURPLE),
        ("④ 唤醒建组", ["等“组就绪”的"], PURPLE),
        ("⑤ 回执", ["告诉 Coordinator"], ORANGE),
    ], 154, h=56, gap=15, head_size=14, line_size=12) + 26
    y = why(f, x, y, "顺序是写死的。②在③④之前：joinGroup、建组返回给应用时，数据面已经是新成员表，应用可以立刻通信。"
                     "⑤在②之后：Coordinator 收齐回执才认为变更完成，所以“完成”的意思是每个 rank 的数据面都换好了。")
    y = otherwise(f, x, y, "先回执再改数据面：提案者收到 Applied 就开始通信，这时某个 rank 可能还在用旧成员表。")

    y = question(f, x, y + 26, 3, "输入来自好几个线程，为什么不用加锁？")
    ins = [("Coordinator 的推送", BLUE), ("应用线程的调用", GREEN), ("LinkManager 的回调", MUTED), ("Worker、P2P 的上报", RED)]
    for i, (n, c) in enumerate(ins):
        f.box(x, y + i * 34, 210, 28, n, color=c, fill=SOFT[c], head_size=13)
        f.arrow([(x + 210, y + i * 34 + 14), (x + 280, y + 65)], c)
    f.box(x + 280, y + 20, 250, 90, "一个执行线程", ["排队，一个一个处理", "状态机：输入 → 要做的事（effect）", "宿主：执行这些 effect"],
          color=ORANGE, fill=SOFT[ORANGE], head_size=15, line_size=13)
    f.arrow([(x + 530, y + 65), (x + 600, y + 65)], ORANGE)
    f.text(x + 610, y + 48, "发 RPC、回调 Communicator、", size=13)
    f.text(x + 610, y + 70, "指挥 LinkManager、唤醒等待者", size=13)
    y += 152
    y = why(f, x, y, "所有输入先排进同一个线程，状态机一次只处理一件事，自然不需要锁。"
                     "状态机只算“该做什么”，不碰网络和线程，所以可以脱离网络单独测试。")
    y = para(f, x, y + 4, "心跳每秒一次。心跳请求失败被直接忽略（agent_host.cpp:711），Coordinator 挂掉 Agent 不会察觉。", fill=RED)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.9 Coordinator

def fig_coordinator_host():
    f = start("pgc_coordinator_host", "CoordinatorHost：成员由谁说了算",
              "每个 world 1 个，跑在 global rank 0 的进程里。宿主只管收发，判断全在状态机里。")
    sc = 0.30
    y = filemap(f, 160, "src/control_plane/coordinator_host.cpp", 372, [
        (12, 65, "RPC 入口：10 个 handler，只转发", BLUE),
        (67, 151, "构造、start()、shutdown()", MUTED),
        (153, 276, "post*()：请求和回执进执行线程", BLUE),
        (278, 325, "runEffects()：执行 7 种 effect", ORANGE),
        (327, 372, "带回执的两种推送", ORANGE),
    ], sc)
    yl = filemap(f, y, "src/control_plane/coordinator.cpp（状态机）", 2175, [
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
    ], 0.093)
    f.text(MAP_X, yl, "两个文件的条形比例尺不同。", size=13, fill=MUTED)
    yl += 30

    x = RX
    y = question(f, x, 166, 1, "为什么成员要集中裁决，不能各 rank 自己判断？")
    f.text(x, y + 4, "rank 3 挂了，三个幸存者在不同时刻发现。如果各自改自己的成员表：", size=14)
    y += 18
    for i, (who, vals, note) in enumerate([
        ("rank 0 认为", [1, 1, 1, 0], "已发现，不再等 rank 3"),
        ("rank 1 认为", [1, 1, 1, 0], "已发现，不再等 rank 3"),
        ("rank 2 认为", [1, 1, 1, 1], "还没发现，在等 rank 3 的数据"),
    ]):
        cells(f, x + 110, y + i * 36, vals, GREEN if vals[3] == 0 else RED, label=who)
        f.text(x + 300, y + i * 36 + 21, note, size=13, fill=RED if vals[3] else INK)
    y += 128
    y = why(f, x, y, "集合通信要求所有参与者用同一张成员表：每个 rank 往别人的缓冲区里自己那格写，再按成员表归约。"
                     "成员表不一致，有的 rank 算三个数、有的算四个数，有的还在等一个别人已经放弃的对端。")
    y = how(f, x, y, "各 rank 只上报自己看到的链路情况。Coordinator 一个人算出成员表，带着递增的 epoch 发给所有人。")
    y = para(f, x, y + 4, "代价：它是单点。它跑在 global rank 0 的进程里，没有备份。", fill=MUTED)

    y = question(f, x, y + 26, 2, "收到一份链路失败报告，为什么不立刻摘人？")
    bar_y = y + 34
    f.line([(x + 20, bar_y), (x + 800, bar_y)], MUTED, sw=3)
    marks = [(20, "第一份失败报告", "开对账窗口", RED), (230, "rank 1 的报告", "只记下，不决定", MUTED),
             (440, "rank 2 的报告", "只记下，不决定", MUTED), (800, "窗口到期（默认 30 s）", "算一次，发一次", GREEN)]
    for dx, a, b, c in marks:
        f.add(f'<circle cx="{x + dx}" cy="{bar_y}" r="7" fill="{c}"/>')
        anchor = "end" if dx == 800 else "start"
        f.text(x + dx, bar_y - 16, a, size=13, fill=c, anchor=anchor, bold=True)
        f.text(x + dx, bar_y + 26, b, size=13, anchor=anchor)
    y = bar_y + 58
    y = why(f, x, y, "一份“0 到 3 不通”的报告，分不清是 0 坏了、3 坏了，还是它俩之间的线坏了。"
                     "而且同一次故障，各 rank 要等自己的操作超时才会发现，报告是陆续到的。")
    y = how(f, x, y, "第一份失败报告只打开一个窗口。窗口到期时，用所有报告算出“两两互通的一组 rank”，不在里面的降为 Inactive，"
                     "新视图一次发出。窗口必须比集合通信的超时长。")
    y = otherwise(f, x, y, "来一份报告摘一个人：可能摘错人，也可能一次故障连发好几版成员表，每一版都要所有 rank 停下来确认。")
    y = para(f, x, y + 4, "心跳超时（30 s 没收到心跳）不走窗口，直接判 Offline 并摘除。Coordinator 能确定的只是这个 Agent 会话失联：进程死了、它到 Coordinator 的网络断了，看起来一样。", fill=MUTED)

    y = question(f, x, y + 26, 3, "一次成员变更，什么时候才算完成？")
    y = chain(f, x, y, [
        ("① 接受提案", ["改成员状态", "epoch 加 1"], PURPLE),
        ("② 推新视图", ["给新旧视图里", "所有 Active 的 rank"], ORANGE),
        ("③ 等回执", ["每个 rank 改完", "数据面才回"], BLUE),
        ("④ 回复提案者", ["Applied"], GREEN),
    ], 196, h=74, gap=15, head_size=15, line_size=13) + 26
    y = why(f, x, y, "提案者拿到 Applied 时要能立刻通信，所以必须等所有参与者都换好成员表。"
                     "被停用的 rank 也要回执：它得知道自己出局了，才不会继续往别人缓冲区里写。")
    y = how(f, x, y, "同一个组一次只处理一个提案，后面的排队。"
                     "激活还有前提：目标必须已经调过 join、是 Healthy、公布了地址、和现有成员两两互通；不满足就排着，20 秒后拒绝。")
    y = para(f, x, y + 4, "③最多等 20 秒。到点没回执的 rank 被判 Offline，变更照样提交，"
                          "提案者收到 AppliedWithDroppedRanks。不回滚。", fill=RED)

    y = question(f, x, y + 26, 4, "为什么拆成“状态机 + 宿主”？")
    y = why(f, x, y, "和 Agent 一样：请求排进一个执行线程，状态机输入一条消息、输出“要做的事”，宿主去发 RPC。"
                     "状态机没有锁、不碰网络，2175 行的裁决逻辑可以脱离网络单独测试。"
                     "没有独立定时器，所有超时都在定期调用的 tick() 里检查（间隔不超过 50 毫秒）。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.10 demo flows

def flow(f, y, lanes, rows, box_w=400, row_h=74):
    """A sequence figure. lanes: (name, colour). rows: note string, or list of (lane, head, sub, [to lanes])."""
    centers = [150 + box_w / 2 + i * ((W - 300 - box_w) / (len(lanes) - 1)) for i in range(len(lanes))]
    bottom = y + 50 + len(rows) * row_h
    for (name, c), cx in zip(lanes, centers):
        f.box(cx - 150, y, 300, 40, name, color=c, fill=SOFT[c], head_size=16)
        f.line([(cx, y + 40), (cx, bottom)], c, dash=True)
    yy = y + 60
    n = 0
    for row in rows:
        if isinstance(row, str):
            f.rect(40, yy + 6, W - 80, row_h - 26, stroke=PURPLE, fill=SOFT[PURPLE])
            f.text(W / 2, yy + row_h / 2 + 2, row, size=15, fill=PURPLE, anchor="middle", bold=True)
        else:
            for lane, head, sub, to in row:
                n += 1
                c, cx = lanes[lane][1], centers[lane]
                f.rect(cx - box_w / 2, yy, box_w, row_h - 14, stroke=c, fill="#ffffff")
                f.text(cx - box_w / 2 + 12, yy + 24, f"{n}  {head}", size=14, fill=c, bold=True)
                f.text(cx - box_w / 2 + 12, yy + 46, sub, size=13)
                for t in to:
                    tx = centers[t]
                    edge = cx + box_w / 2 if tx > cx else cx - box_w / 2
                    f.arrow([(edge, yy + 30), (tx, yy + 30)], c)
        yy += row_h
    return bottom + 10


def fig_flow_join():
    f = Fig("pgc_flow_join", W, 100, "一次加入，从头到尾（两个 world 实验的第 2、3 步）",
            "X 是新人，B 是 group_D 的老成员。括号里的 epoch 和实验输出一致。")
    lanes = [("X：新人", BLUE), ("Coordinator_D", ORANGE), ("B：老成员", GREEN)]
    y = flow(f, 110, lanes, [
        [(0, "CommCreate（扩展方式）", "registerGroup：rank_order = [B, X]", [1])],
        [(1, "X 记为 Inactive，rank_order 变长（epoch 3）", "组早已 Ready，把视图发给 B 和 X", [0, 2])],
        [(0, "applyGroupState：自己不是 Active", "模式留在 Isolated，成员表 = 只有自己", []),
         (2, "applyGroupState：X 不是 Active", "成员表还是 [1,0]", [])],
        [(0, "公布缓冲区地址（epoch 4），CommCreate 返回", "不用等 B：组就绪是组的状态，早就满足", [1])],
        "此时 B 求和 = 100，X 求和 = 10。X 已在组里登记，但两边各算各的。",
        [(0, "CommJoin：模式改成 Quiescing，排空旧任务", "confirmReadyForActivation，然后阻塞等待", [1])],
        [(1, "X：Inactive → AwaitingActivation（epoch 5）", "只是“X 准备好了”，还没人批准", [])],
        [(2, "CommActivateRanks([1])", "发提案：激活座位 1", [1])],
        [(1, "检查 X：Healthy、公布了地址、和 B 互通", "X → Active（epoch 6），发视图给 B 和 X，等回执", [0, 2])],
        [(0, "applyGroupState：自己是 Active → Normal", "成员表 [1,1]；唤醒 CommJoin；回执", [1]),
         (2, "applyGroupState：成员表 [1,0] → [1,1]", "回执", [1])],
        [(1, "回执到齐，变更完成", "回复 B：Applied，epoch = 6", [2])],
        "此时 B 和 X 求和都 = 110。",
    ])
    y = para(f, 40, y + 20, "要点：加入是两段式。新人说“我准备好了”（join），老成员说“让它进来”（activate），"
                            "Coordinator 检查条件后改成员表，等两边数据面都换好才算完成。"
                            "只有一方动作，另一方会一直等：新人不 join，老成员的激活提案 20 秒后被拒；老成员不 activate，新人的 join 最多等 300 秒。",
             width=W - 80)
    finish(f, y)


def fig_flow_fault():
    f = Fig("pgc_flow_fault", W, 100, "一次故障摘除，从头到尾（mooncake_pg_demo 的第 3 步）",
            "4 个 rank，每个贡献 rank + 1。rank 3 的进程直接退出后，rank 0、1、2 各发起一次 all_reduce。画的是其中一个幸存者。")
    lanes = [("幸存 rank 的 Worker 线程", GREEN), ("同一进程的 Agent", BLUE), ("Coordinator", ORANGE)]
    y = flow(f, 110, lanes, [
        [(0, "发给 rank 3 的传输失败", "本次任务里标记 rank 3 失败、跳过它，其余照常做完", [])],
        [(0, "收尾：失败提示数组[3] = 1", "pushLinkEvent：我到 rank 3 不通", [1])],
        [(1, "记下这条观察", "reportLinkEvent 上报", [2])],
        [(2, "只记下“这条链路不通”，打开对账窗口", "此刻不摘人", [])],
        [(0, "syncAfterFailure（默认自动调）", "Worker 线程阻塞在这里，all_reduce 还没返回", [2])],
        [(2, "窗口期内：其他幸存者的报告和 sync 陆续到", "sync 请求先存着，不回复", [])],
        [(2, "窗口到期：两两互通的一组是 {0, 1, 2}", "rank 3 → Inactive（epoch 3）；发视图，回复 sync", [1])],
        [(1, "applyGroupState", "成员表 [1,1,1,1,0] → [1,1,1,0,0]", [0])],
        [(0, "syncAfterFailure 返回，放开任务槽", "随后的归约 kernel 按此刻的成员表只算 rank 0、1、2 → 6", [])],
        "第一次 all_reduce 返回：约 30.7 秒，结果 6，local_success = False，失败提示指向 rank 3。",
        [(0, "第二次 all_reduce", "成员表一致，传输全部成功 → 6（正确）", [])],
    ])
    y += 20
    f.text(40, y, "为什么两次都是 6，第一次要丢弃，第二次却是对的？", size=18, bold=True)
    y += 30
    y = labelled(f, 40, y, "第一次", "local_success = False 的意思是：这次操作里有传输没成功。"
                                   "各 rank 是在不同时刻发现故障的，这次操作在每个 rank 上并不是按同一张成员表做完的，"
                                   "所以没有人能保证每个 rank 都得到同一个结果。"
                                   "这里得到 6，是因为默认配置下 Worker 先等成员表更新、再放开任务槽（第 8、9 步），归约在这之后才做，那时 rank 3 已经不算了。"
                                   "这是时序带来的，不是协议保证的。", RED, width=W - 80)
    y = labelled(f, 40, y, "第二次", "三个幸存者的成员表来自同一份视图（epoch 3），每个 rank 都只往三个人那里写、只等三个人、只算三格，"
                                   "所有传输成功。这个 6 是有保证的。", GREEN, width=W - 80)
    y = labelled(f, 40, y, "三个组件", "Worker 只负责说“我这次失败了，疑似 rank 3”；Coordinator 负责决定摘谁；Agent 负责把决定写进本地成员表。"
                                    "30 秒主要花在等对账窗口（从耗时推断，没有逐段计时）。", BLUE, width=W - 80)
    finish(f, y)


# ---------------------------------------------------------------- chapter opening: the two experiments

def fig_demos():
    f = Fig("pgc_demos", W, 100, "第五章用来举例的两个实验",
            "后面每个组件都拿这两个实验里的进程和数字举例。两个实验都实际跑过，输出在各自目录的 sample_output.txt。")
    half = (W - 100) / 2
    for i, (title, sub) in enumerate([
        ("实验一：两个 world（mooncake_pg_two_worlds）", "C API，CPU 张量。3 个进程 A、B、X，每次 all_reduce 各贡献 1、100、10。"),
        ("实验二：故障摘除（mooncake_pg_demo）", "Python，GPU 张量。1 个 world，4 个 rank，每次 all_reduce 贡献 rank + 1。"),
    ]):
        x = 40 + i * (half + 20)
        f.rect(x, 110, half, 560, stroke=LINE, fill="#ffffff")
        f.text(x + 20, 142, title, size=18, bold=True)
        f.text(x + 20, 168, sub, size=14, fill=MUTED)

    # experiment 1
    x = 60
    f.rect(x, 190, 310, 104, stroke=BLUE, fill=SOFT[BLUE])
    f.text(x + 14, 214, "world P：group_P，2 个座位", size=14, fill=BLUE, bold=True)
    f.box(x + 14, 228, 130, 52, "座位 0：A", ["Coordinator_P 在这"], color=BLUE, head_size=14, line_size=12)
    f.box(x + 164, 228, 130, 52, "座位 1：X", [], color=PURPLE, head_size=14)
    f.rect(x + 340, 190, 310, 104, stroke=GREEN, fill=SOFT[GREEN])
    f.text(x + 354, 214, "world D：group_D，2 个座位", size=14, fill=GREEN, bold=True)
    f.box(x + 354, 228, 130, 52, "座位 0：B", ["Coordinator_D 在这"], color=GREEN, head_size=14, line_size=12)
    f.box(x + 504, 228, 130, 52, "座位 1：空", ["后来给 X"], color=MUTED, dash=True, head_size=14, line_size=12)
    f.text(x, 318, "X 在两个 world 里各有一个 Context。它从 P 的成员变成 D 的成员，再变回来。", size=14)
    rows = [("① 起步", "A、X 建 group_P；B 独自建 group_D", "P = 11，D = 100"),
            ("② X 登记", "X 以扩展方式建 group_D（Isolated）", "B = 100，X 本地 = 10"),
            ("③ X 加入 D", "X 调 join，B 调 activate", "D = 110，P 仍是 11"),
            ("④ X 离开 P", "A 调 deactivate，X 销毁 group_P 的 Communicator", "P = 1"),
            ("⑤ X 回到 P", "X 重新建 group_P、join，A activate", "P = 11"),
            ("⑥ X 离开 D", "B 调 deactivate，X 销毁 group_D 的 Communicator", "D = 100")]
    y = 352
    f.text(x, y, "步骤", size=13, fill=MUTED)
    f.text(x + 110, y, "谁做了什么", size=13, fill=MUTED)
    f.text(x + 480, y, "all_reduce 的结果", size=13, fill=MUTED)
    for a, b, c in rows:
        y += 30
        f.text(x, y, a, size=14, fill=ORANGE, bold=True)
        f.text(x + 110, y, b, size=14)
        f.text(x + 480, y, c, size=14, bold=True)
    f.text(x, y + 50, "后文用到的：“B 求和 100、X 求和 10 → 都是 110”是第②③步；", size=14, fill=MUTED)
    f.text(x, y + 72, "group_D 的 epoch 从 3 到 6 也是这两步。", size=14, fill=MUTED)

    # experiment 2
    x = 60 + half + 20
    f.text(x, 214, "一个组，5 个座位，开始时 4 个有人：", size=14)
    for i in range(5):
        on = i < 4
        f.box(x + i * 96, 228, 86, 52, f"rank {i}", [f"贡献 {i + 1}"] if on else ["空位"], color=GREEN if on else MUTED,
              fill=SOFT[GREEN] if on else "#f3f4f6", dash=not on, head_size=14, line_size=12)
    f.text(x, 318, "Coordinator 在 rank 0 的进程里。成员表就是这 5 个座位上的 0/1。", size=14)
    rows = [("① 正常", "4 个 rank 做 all_reduce", "[1,1,1,1,0]", "2", "10"),
            ("② 故障", "rank 3 的进程直接退出，其余三个做 all_reduce", "", "", "6，要丢弃"),
            ("", "这次调用约 30.7 秒才返回，local_success = False", "[1,1,1,0,0]", "3", ""),
            ("", "再做一次 all_reduce", "", "", "6，正确"),
            ("③ 接回", "新进程顶替 rank 3：join，老成员 recover", "[1,1,1,1,0]", "7", "10"),
            ("④ 扩容", "新进程坐进 rank 4 的空位", "[1,1,1,1,1]", "11", "15"),
            ("⑤ 缩容", "deactivate rank 4", "[1,1,1,1,0]", "12", "10")]
    y = 352
    for dx, h in ((0, "步骤"), (80, "发生了什么"), (410, "成员表"), (520, "epoch"), (580, "结果")):
        f.text(x + dx, y, h, size=13, fill=MUTED)
    for a, b, c, d, e in rows:
        y += 30
        f.text(x, y, a, size=14, fill=ORANGE, bold=True)
        f.text(x + 80, y, b, size=14)
        f.text(x + 410, y, c, size=13)
        f.text(x + 520, y, d, size=14)
        f.text(x + 580, y, e, size=14, bold=True, fill=RED if "丢弃" in e else INK)
    f.text(x, y + 50, "后文用到的：第②步。“两次都是 6，第一次为什么要丢弃”", size=14, fill=MUTED)
    f.text(x, y + 72, "在 5.11 回答。", size=14, fill=MUTED)
    finish(f, 670)


# ---------------------------------------------------------------- 5.3 the three counters

def where(f, y, title, rows):
    """Left panel for figures that point at single lines: (location, what happens there, colour)."""
    f.text(MAP_X, y, title, size=16, bold=True)
    y += 12
    for loc, label, c in rows:
        f.rect(MAP_X, y + 5, 6, 14, stroke=None, fill=c, rx=2)
        f.text(MAP_X + 16, y + 17, loc, size=13, fill=MUTED)
        f.text(MAP_X + 120, y + 17, label, size=14)
        y += 25
    return y + 24


def fig_counters():
    f = start("pgc_counters", "三个计数器：集合通信靠什么对齐",
              "都在 TransferGroupMeta 里，每个组、每个 rank 各有一份。前两个要求全组数得一样，第三个是各 rank 自己的事实。")
    y = where(f, 160, "include/mooncake_worker.cuh", [
        ("29–125", "同步标志和已读计数的内存布局", ORANGE),
        ("190", "taskCount", BLUE),
        ("191–202", "bufferHalfRuns[2]，带注释", ORANGE),
        ("203–215", "halfReads，带注释", GREEN),
        ("216–242", "admissionTag、peerReads[]", MUTED),
    ])
    y = where(f, y, "src/mooncake_worker_host.cpp", [
        ("221、306", "taskCount % 2：选哪半块", BLUE),
        ("251、329", "++taskCount", BLUE),
        ("241", "CPU：拷出后 halfReads 加 1", GREEN),
        ("326", "GPU：排一个 kernel 给 halfReads 加 1", GREEN),
    ])
    y = where(f, y, "src/mooncake_worker_thread.cpp", [
        ("258–262", "bufferHalfRuns 加 1，奇偶选标志组", ORANGE),
        ("304–579", "写之前读对端的 halfReads", GREEN),
        ("652–662", "标志里写入轮次编号和 halfReads", ORANGE),
    ])
    yl = where(f, y, "src/mooncake_communicator.cpp", [
        ("1855–1893", "有人加入：bufferHalfRuns 归零并交接", ORANGE),
        ("1920–1928", "成员表或模式变了：taskCount 清零", BLUE),
    ])

    x = RX
    y = question(f, x, 166, 1, "三个计数器各回答什么问题？")
    f.text(x, y + 4, "一个 rank 的接收缓冲区分成两半，每一半配两组同步标志：", size=14)
    y += 18
    for i, name in enumerate(("前半块", "后半块")):
        xx = x + i * 420
        f.rect(xx, y, 400, 62, stroke=LINE, fill="#f9fafb", rx=8)
        f.text(xx + 12, y + 24, name, size=14, bold=True)
        f.text(xx + 12, y + 46, "数据：每个座位一格", size=12, fill=MUTED)
        f.box(xx + 190, y + 10, 95, 42, "标志组 0", color=ORANGE, fill=SOFT[ORANGE], head_size=13)
        f.box(xx + 295, y + 10, 95, 42, "标志组 1", color=ORANGE, fill=SOFT[ORANGE], head_size=13)
    y += 88
    cols = [(0, "计数器"), (150, "它回答的问题"), (430, "什么时候加 1"), (640, "谁需要它")]
    for dx, h in cols:
        f.text(x + dx, y, h, size=13, fill=MUTED)
    y += 26
    for name, c, q, inc, who in [
        ("taskCount", BLUE, "这一片数据用哪半块？看它的奇偶", "应用线程每提交一片", "只有自己读。但全组必须选同一半"),
        ("bufferHalfRuns[2]", ORANGE, "这半块用到第几轮？本轮用哪组标志、标志上写几号",
         "Worker 线程开始处理一片", "编号写进发给别人的标志。接收方只认自己这一轮的编号"),
        ("halfReads[2]", GREEN, "这半块我已经读完几轮？别人现在能不能覆盖", "归约拷出完成后",
         "放在注册内存里，对端写之前用 READ 来读"),
    ]:
        f.text(x, y, name, size=14, fill=c, bold=True)
        y1 = para(f, x + 150, y, q, 270)
        y2 = para(f, x + 430, y, inc, 200)
        y3 = para(f, x + 640, y, who, 200)
        y = max(y1, y2, y3) + 6
    y = why(f, x, y + 2, "数据是单向 WRITE 写过去的，双方没有“这是第几次通信”的握手。"
                         "发送方凭自己的 taskCount 决定写进对方的哪半块，凭自己的 bufferHalfRuns 给标志编号；"
                         "接收方凭自己的计数决定去哪半块等、等几号标志。两边各数各的，数得一样才对得上。")

    y = question(f, x, y + 26, 2, "用两个 world 实验数一遍")
    f.text(x, y, "group_D 上的操作，按实验的调用顺序。方括号是 [前半块, 后半块]。", size=14)
    y += 28
    hx = (0, 330, 590)
    f.text(x + hx[0], y, "操作", size=13, fill=MUTED)
    f.text(x + hx[1], y, "B：taskCount / 轮次 / 已读", size=13, fill=GREEN, bold=True)
    f.text(x + hx[2], y, "X：taskCount / 轮次 / 已读", size=13, fill=PURPLE, bold=True)
    for op, b, xv, hl in [
        ("B 建 group_D", "0 / [0,0] / [0,0]", "", False),
        ("B 做 all_reduce（用前半块）= 100", "1 / [1,0] / [1,0]", "", False),
        ("X 以扩展方式建 group_D，Isolated", "", "0 / [0,0] / [0,0]", False),
        ("X 做本地 all_reduce（用前半块）= 10", "", "1 / [1,0] / [1,0]", False),
        ("B 做 all_reduce（用后半块）= 100", "2 / [1,1] / [1,1]", "", False),
        ("X join，B activate：激活视图到达之前", "2 / [1,1] / [1,1]", "1 / [1,0] / [1,0]", True),
    ]:
        y += 26
        if hl:
            f.rect(x - 8, y - 18, RW + 8, 26, stroke=None, fill=SOFT[RED], rx=4)
        f.text(x + hx[0], y, op, size=14, bold=hl)
        f.text(x + hx[1], y, b, size=14, bold=hl)
        f.text(x + hx[2], y, xv, size=14, bold=hl)
    y += 30
    y = para(f, x, y, "激活之前两人各算各的，计数自然不同。激活之后的第一次 all_reduce 要两人对得上。", fill=MUTED)

    y = question(f, x, y + 26, 3, "激活时清不清零，后果分别是什么？")
    for label, c, state, text in [
        ("都不清", RED, "B：2 / [1,1]；X：1 / [1,0]",
         "下一次 B 用前半块（2 是偶数），X 用后半块（1 是奇数）。B 把数据写进 X 的前半块，然后在自己的前半块等 X；"
         "X 写的却是 B 的后半块。两边都等不到，对端又活着，不会被判失败，于是一直卡住。"),
        ("只清 taskCount", RED, "B：0 / [1,1]；X：0 / [1,0]",
         "第 1 次都用前半块，两人这半块的轮次都是 1，碰巧对上。第 2 次都用后半块：B 的标志编号是 1，X 等的是 0 号。"
         "X 不认 B 的标志，卡住。"),
        ("两个都清", GREEN, "B：0 / [0,0]；X：0 / [0,0]",
         "源码的做法。之后每一次两人选的半块、标志编号都一样。实验里激活后两边都得到 110。"),
    ]:
        f.rect(x, y - 16, 150, 26, stroke=c, fill=SOFT[c], rx=6)
        f.text(x + 75, y + 2, label, size=14, fill=c, anchor="middle", bold=True)
        f.text(x + 170, y + 2, state, size=14, bold=True)
        y = para(f, x + 170, y + 26, text, RW - 170) + 14
    y = para(f, x, y, "halfReads 不清零。它记的是“我读完了几轮”这个事实，对端靠它判断能不能覆盖旧数据。"
                      "B 归零 bufferHalfRuns 之前，先把旧值 [1,1] 连同这次视图的 epoch 写进一块 X 读得到的内存；"
                      "X 第一次往 B 写之前读回 B 的 halfReads = [1,1]，不小于 [1,1]，说明 B 激活前的数据都读完了，可以写。")
    y = para(f, x, y + 4, "离开时为什么只清 taskCount、不清 bufferHalfRuns，见下一张图。"
                          "上表的数值是按上游源码和实验的调用顺序推算的，没有在运行时打印出来核对。", fill=MUTED)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.9 the arbitration rule

def fig_healthy_set():
    f = start("pgc_healthy_set", "裁决算法：对账窗口到期时，到底摘谁",
              "extendHealthySet() 算出一组两两互通的 rank。不在里面的降为 Synced，并从开了自动摘除的组里移出。")
    yl = filemap(f, 160, "src/control_plane/coordinator.cpp", 2175, [
        (601, 608, "打开对账窗口", MUTED),
        (610, 625, "窗口到期：依次调下面几步", RED),
        (627, 688, "收链路报告：只改矩阵的一格", GREEN),
        (1090, 1113, "isMutuallyConnected()：什么叫互通", BLUE),
        (1115, 1124, "① 从现在的 Healthy 集合出发", PURPLE),
        (1126, 1152, "② 反复摘掉连接数最少的", PURPLE),
        (1154, 1169, "③ 只剩一个且谁也连不上：清空", PURPLE),
        (1171, 1192, "④ 把和所有人都互通的补进来", PURPLE),
        (1194, 1215, "updateRankStates()：改 rank 状态", ORANGE),
        (1217, 1249, "applyAutoDeactivate()：改组成员", ORANGE),
    ], 2.2)

    x = RX
    y = question(f, x, 166, 1, "Coordinator 手里有什么？")
    f.text(x, y + 2, "一张链路矩阵：每个 rank 报告自己这一行。例子：4 个 rank，只有 1 和 3 之间不通，rank 1 报了上来。", size=14)
    y += 22
    cw = 40
    f.text(x + 96 + 2 * cw, y + 14, "到谁", size=12, fill=MUTED, anchor="middle")
    for j in range(4):
        f.text(x + 96 + j * cw + cw / 2, y + 34, str(j), size=13, fill=MUTED, anchor="middle")
    for i in range(4):
        f.text(x + 86, y + 62 + i * 34, f"rank {i} 报告", size=13, anchor="end")
        for j in range(4):
            bad = (i, j) == (1, 3)
            c = RED if bad else GREEN
            f.rect(x + 96 + j * cw, y + 42 + i * 34, cw - 4, 30, stroke=c, fill=SOFT[c], rx=5)
            f.text(x + 96 + j * cw + cw / 2 - 2, y + 62 + i * 34, "0" if bad else "1", size=14, fill=c, anchor="middle",
                   bold=True)
    gx, gy = x + 430, y + 40
    pos = {0: (gx, gy), 1: (gx + 150, gy), 2: (gx, gy + 110), 3: (gx + 150, gy + 110)}
    for a in range(4):
        for b in range(a + 1, 4):
            bad = (a, b) == (1, 3)
            f.line([pos[a], pos[b]], RED if bad else GREEN, dash=bad, sw=2.4)
    for r, (px, py) in pos.items():
        f.add(f'<circle cx="{px}" cy="{py}" r="19" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
        f.text(px, py + 5, str(r), size=15, anchor="middle", bold=True)
    f.text(gx + 190, gy + 10, "连接数", size=13, fill=MUTED)
    for i, d in enumerate((3, 2, 3, 2)):
        f.text(gx + 190, gy + 36 + i * 24, f"rank {i}：{d}", size=14, fill=RED if d == 2 else INK, bold=d == 2)
    y += 196
    y = how(f, x, y, "a 和 b “互通”要求：两个都不是 Offline，而且矩阵里 a 到 b、b 到 a 两格都是 1。"
                     "所以只要一方报告不通，这条边就断了，不需要另一方也报。")

    y = question(f, x, y + 26, 2, "怎么算出摘谁？")
    y = chain(f, x, y, [
        ("① 起点", ["现在的 Healthy 集合", "{0, 1, 2, 3}"], MUTED),
        ("② 数连接数", ["0:3  1:2  2:3  3:2", "都该是 3"], BLUE),
        ("③ 摘最少的", ["1 和 3 并列最少", "编号大的走：摘 3"], RED),
        ("④ 再数", ["{0, 1, 2} 每人 2", "都够了，停"], GREEN),
        ("⑤ 补人", ["3 和 1 不通", "补不进来"], MUTED),
    ], 154, h=78, gap=15, head_size=14, line_size=12) + 26
    y = para(f, x, y, "结果 {0, 1, 2}。rank 3：Healthy → Synced（不是 Offline）。"
                      "在已经 Ready 且开了 auto_deactivate 的组里，它从 Active 变成 Inactive，端点被清掉，组 epoch 加 1，新视图推给大家。")
    y = why(f, x, y, "集合通信里每个 rank 都要直接写每个成员的缓冲区，所以留下的人必须两两互通，少一条边都不行。"
                     "算法每轮摘掉一个连接最少的，直到剩下的人两两互通。")

    y = question(f, x, y + 26, 3, "为什么摘的是 rank 3，不是 rank 1？")
    y = para(f, x, y, "只因为 3 的编号大。两人连接数一样，算法手里没有任何信息能说明是谁的问题，平局时固定摘编号大的。") + 6
    for dx, h in ((0, "场景"), (300, "连接数"), (520, "摘谁，为什么")):
        f.text(x + dx, y, h, size=13, fill=MUTED)
    for a, b, c in [
        ("rank 3 进程死了，0、1、2 都报了", "3 是 0，其余是 2", "摘 3：证据一致"),
        ("只有 1–3 不通", "1 和 3 是 2", "摘 3：平局，编号大"),
        ("只有 0–1 不通", "0 和 1 是 2", "摘 1：rank 0 在平局里永远留下"),
        ("0–3、1–3 都不通", "3 是 1", "摘 3：它连接最少"),
        ("0–1、2–3 都不通", "四人都是 2", "先摘 3，再摘 1，剩 {0, 2}"),
    ]:
        y += 25
        f.text(x, y, a, size=14)
        f.text(x + 300, y, b, size=14)
        f.text(x + 520, y, c, size=14, bold=True)
    y += 30
    y = why(f, x, y, "规则是确定的：同一张矩阵永远得出同一个结果，不依赖报告到达的先后。"
                     "偏向小编号还有一个效果：Coordinator 所在的 rank 0 不会因为平局被摘。"
                     "（这两条是我从代码读出来的效果，源码注释只说“只看连接密度”。）")
    y = para(f, x, y + 4, "它是贪心，不保证留下的是人数最多的那一组。最后一行就是例子：一次摘一个，结果只剩两人。", fill=MUTED)

    y = question(f, x, y + 26, 4, "如果 rank 3 没坏，只是 1–3 这条链路坏了？")
    y = para(f, x, y, "照样被摘。算法保证的是“留下的人能互相通信”，不是“被摘的人有错”。一条链路的故障，代价是一个完整的 rank。")
    y = how(f, x, y, "但 rank 3 没有被判死：它的 Agent 还连着，状态是 Synced，LinkManager 继续重试那条链路。"
                     "握手重新成功后会上报一条“通了”，这种正面报告不开窗口，立刻重算，rank 3 回到 Healthy。")
    y = otherwise(f, x, y, "组成员不会自动回来。applyAutoDeactivate 只摘不加，rank 3 要重新 join，再由组里的人 activate。")
    y = para(f, x, y + 4, "对自己实现的参考：这个规则简单、确定，但不区分“节点坏”和“链路坏”，也不看谁被多少人投诉。"
                          "如果要更准，可以在平局时参考报告数量或心跳延迟，或者先只隔离那条链路。这是我的建议，源码里没有。", fill=MUTED)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.9 world-level health vs group-level membership

def fig_world_vs_group():
    f = start("pgc_world_vs_group", "一个组出故障，会不会影响另一个组",
              "会。健康状态是整个 world 一份，成员状态是每个组一份。前者变了，所有组都跟着变。")
    y = filemap(f, 160, "include/control_plane/coordinator.h", 374, [
        (137, 158, "world 层：RankInfo、ranks_", ORANGE),
        (188, 188, "group 层：group_views_", BLUE),
    ], 1.0)
    yl = filemap(f, y, "src/control_plane/coordinator.cpp", 2175, [
        (610, 625, "窗口到期：先改 rank，再扫所有组", RED),
        (1115, 1192, "extendHealthySet()：只看 world", PURPLE),
        (1194, 1215, "updateRankStates()：改 world 层", ORANGE),
        (1217, 1249, "applyAutoDeactivate()：遍历每个组", GREEN),
        (1251, 1483, "提案：只改提案所在的那个组", BLUE),
    ], 0.5)

    x = RX
    y = question(f, x, 166, 1, "Coordinator 的状态分哪两层？")
    f.rect(x, y, RW, 96, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 14, y + 24, "world 层：每个 global rank 一份", size=14, fill=ORANGE, bold=True)
    f.text(x + 14, y + 48, "会话、心跳时间、rank 状态（Offline / Synced / Healthy）、rank_epoch、链路矩阵的一行", size=13)
    for i, st in enumerate(("Healthy", "Healthy", "Healthy", "Healthy")):
        f.box(x + 14 + i * 120, y + 58, 110, 28, f"rank {i}：{st}", color=GREEN, head_size=12)
    y += 110
    for i, (name, seats, c) in enumerate((("组 A", (0, 1, 2), BLUE), ("组 B", (1, 2, 3), PURPLE))):
        xx = x + i * 420
        f.rect(xx, y, 410, 92, stroke=c, fill=SOFT[c])
        f.text(xx + 14, y + 24, f"group 层：{name}，成员 {list(seats)}", size=14, fill=c, bold=True)
        f.text(xx + 14, y + 46, "每个成员：成员状态、端点；整组：epoch、rank_order", size=12)
        for k, r in enumerate(seats):
            f.box(xx + 14 + k * 130, y + 56, 120, 28, f"rank {r}：Active", color=c, head_size=12)
    y += 140

    y = question(f, x, y, 2, "组 A 里发现 1–2 不通，组 B 会怎样？")
    y = chain(f, x, y, [
        ("组 A 的 all_reduce", ["rank 1 到 rank 2 传输失败", "报告里只有 rank 号"], RED),
        ("链路矩阵", ["1→2 那格变 0", "报告不带组 ID"], ORANGE),
        ("健康集合", ["1 和 2 平局，摘 2", "rank 2：Synced"], ORANGE),
        ("扫所有组", ["组 A：rank 2 → Inactive", "组 B：rank 2 → Inactive"], PURPLE),
    ], 196, h=78, gap=15, head_size=14, line_size=12) + 28
    y = para(f, x, y, "组 B 一次通信都没失败，2–3、1–3 的链路也都好，但它的 rank 2 一样被摘，组 B 的 epoch 也加 1。"
                      "条件是组 B 已经 Ready 且开了 auto_deactivate；没开的组不动，但它的 rank 2 在 world 层已经不是 Healthy 了。",
             fill=RED)
    y = why(f, x, y, "链路是进程和进程之间的，不是组和组之间的。LinkManager 每个进程一个，组 A 和组 B 走的是同一条 1–2 连接。"
                     "组 A 撞上的故障，组 B 下一次通信也会撞上，所以证据记在 world 层，结论对所有组生效。")
    y = otherwise(f, x, y, "每个组各自判断：组 B 要等自己的通信也失败、再等一个窗口才摘人；"
                           "同一个 rank 在组 A 里算坏、在组 B 里算好，上层很难推理。")

    y = question(f, x, y + 26, 3, "反过来，组 A 主动 deactivate rank 2 呢？")
    for i, (h, ls, c) in enumerate([
        ("world 层", ["rank 2 仍是 Healthy", "链路矩阵不变"], GREEN),
        ("组 A", ["rank 2：Active → Inactive", "epoch 加 1"], BLUE),
        ("组 B", ["不变", "不会收到任何视图"], GREEN),
    ]):
        f.box(x + i * 283, y, 264, 70, h, ls, color=c, fill=SOFT[c], head_size=15, line_size=13)
    y += 96
    y = why(f, x, y, "提案说的是“这个组不要这个成员了”，是组自己的安排，和这个进程健不健康无关。"
                     "所以提案只改一个组的成员状态，不碰 world 层。")

    y = question(f, x, y + 26, 4, "这个设计的边界在哪？")
    for a, b in [
        ("故障会扩散", "一个组里的一次链路失败，可以让同一 world 里所有开了自动摘除的组各少一个 rank"),
        ("恢复不对称", "链路好了，rank 2 在 world 层自动回到 Healthy；但每个组都要各自 join + activate 才能把它加回来"),
        ("隔离靠 world", "想让两个业务互不影响，要放进两个 world（各有 Coordinator），放在同一 world 的两个组里不够"),
    ]:
        f.text(x, y, a, size=14, bold=True)
        y = para(f, x + 110, y, b, RW - 110)
    y = para(f, x, y + 4, "这张图里的例子没有跑过，是按 applyAutoDeactivate 遍历所有组的代码推的。"
                          "第三条是我的推论：两个 world 实验里 group_P 和 group_D 互不影响，正是因为它们在不同的 world。", fill=MUTED)
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.10 the four kinds of epoch

def fig_epochs():
    f = start("pgc_epochs", "四种编号：怎么认出“这是旧的”",
              "每种编号挡一类过期的东西：换掉的进程、旧的组视图、旧的缓冲区地址、上一次操作的标志。")
    y = where(f, 160, "rank_epoch", [
        ("coordinator.cpp:198", "", ORANGE),
        ("", "Agent 新会话注册时加 1", ORANGE),
        ("coordinator.cpp:634、660", "", ORANGE),
        ("", "链路报告：报告人和目标都要对得上", ORANGE),
        ("link_manager.cpp:177–180", "", ORANGE),
        ("", "探测命令：旧的丢，新的先拆旧链路", ORANGE),
        ("agent.cpp:144、188", "", ORANGE),
        ("", "rank 状态推送：旧的丢", ORANGE),
    ])
    y = where(f, y, "组 epoch", [
        ("agent.cpp:234", "", BLUE),
        ("", "Agent：比已有的旧就丢", BLUE),
        ("mooncake_communicator.cpp:1780", "", BLUE),
        ("", "applyGroupState：再挡一次", BLUE),
        ("p2p_proxy.cpp:300、771", "", BLUE),
        ("", "点对点：重置前发的 credit 丢掉", BLUE),
    ])
    y = where(f, y, "endpoint_epoch", [
        ("coordinator.cpp:563", "", GREEN),
        ("", "每次公布地址时由 Coordinator 加 1", GREEN),
        ("agent.cpp:39–60", "", GREEN),
        ("", "新旧视图里不同：刷新到这个对端的地址", GREEN),
    ])
    yl = where(f, y, "通信轮次", [
        ("mooncake_worker.cuh:60–75", "", PURPLE),
        ("", "标志里的 tag：轮次 23 位 + rank_epoch 低 8 位", PURPLE),
        ("mooncake_worker_thread.cpp:258、656", "", PURPLE),
        ("", "取号、写进标志", PURPLE),
    ])

    x = RX
    y = question(f, x, 166, 1, "四种编号各回答什么问题？")
    cols = [(0, "编号"), (140, "它回答的问题"), (390, "范围，谁加 1"), (640, "谁用它挡旧东西")]
    for dx, h in cols:
        f.text(x + dx, y, h, size=13, fill=MUTED)
    y += 26
    for name, c, q, scope, who in [
        ("rank_epoch", ORANGE, "这个 rank 还是原来那个进程吗？", "每个 global rank 一个。新进程注册时 Coordinator 加 1",
         "Coordinator 收报告、LinkManager 建链路、Worker 记对端读到哪"),
        ("组 epoch", BLUE, "这份组视图是不是旧的？", "每个组一个。组里任何变化 Coordinator 都加 1",
         "Agent 和 Communicator 收视图、P2PProxy 收 credit"),
        ("endpoint_epoch", GREEN, "对端的缓冲区地址换过没有？", "每次公布地址时 Coordinator 加 1",
         "Agent 对比新旧视图，变了才去刷新地址"),
        ("通信轮次", PURPLE, "这个同步标志是不是这一次操作的？", "每个组、每个 rank、每半块一个。Worker 每跑一片加 1",
         "Worker 等标志时只认自己这一轮的号"),
    ]:
        f.text(x, y, name, size=14, fill=c, bold=True)
        y1 = para(f, x + 140, y, q, 240)
        y2 = para(f, x + 390, y, scope, 240)
        y3 = para(f, x + 640, y, who, 200)
        y = max(y1, y2, y3) + 6

    y = question(f, x, y + 22, 2, "一个进程重启，旧消息陆续迟到")
    y = para(f, x, y, "故障实验的第③步：rank 3 的旧进程死了，新进程坐回 rank 3 的座位。"
                      "此后可能还有五样旧东西出现，每一样被一种编号挡住：") + 8
    for late, c, name, blocked in [
        ("幸存者上报“我到 rank 3 不通”，说的是旧进程", ORANGE, "rank_epoch",
         "报告里带着目标的 rank_epoch，和现在的不等，这一条被跳过。否则新进程一来就被旧证据摘掉"),
        ("幸存者的 LinkManager 还连着旧进程的地址", ORANGE, "rank_epoch",
         "Agent 带着新的 rank_epoch 下命令，LinkManager 发现变大了：拆掉旧链路，按新地址重新握手"),
        ("一份更早的组视图晚到（比如摘除 rank 3 的那一版）", BLUE, "组 epoch",
         "比本地已有的 epoch 小，Agent 直接丢。否则刚接回来的 rank 3 又被摘一次"),
        ("幸存者手里还是旧进程的缓冲区地址", GREEN, "endpoint_epoch",
         "新进程公布地址，endpoint_epoch 变大，幸存者的 Agent 发现不同，刷新地址。否则数据写进一块已经不存在的内存"),
        ("上一轮操作的同步标志晚到", PURPLE, "通信轮次",
         "标志里的轮次号和 Worker 正在等的不一样，当它不存在。否则会把没写完的数据当成写完了去归约"),
    ]:
        f.rect(x, y - 16, 6, 44, stroke=None, fill=c, rx=2)
        f.text(x + 16, y, late, size=14, bold=True)
        f.text(x + 16, y + 22, name, size=13, fill=c, bold=True)
        y = para(f, x + 140, y + 22, blocked, RW - 140) + 12

    y = question(f, x, y + 14, 3, "为什么不用一个全局编号？")
    y = why(f, x, y, "四样东西的变化范围和快慢都不同。进程一次故障才换一次，通信轮次每次 all_reduce 都变。"
                     "如果只有一个全局编号，任何一个组做一次通信，所有组、所有进程手里的状态都算“旧”了。"
                     "分开之后，每种变化只惊动真正受影响的那部分。（这是我的归纳，源码和设计文档没有这样对比过。）")
    y = para(f, x, y + 4, "一个容易看错的地方：标志的 tag 里有轮次（23 位）和 rank_epoch 的低 8 位，"
                          "但 Worker 等标志时只核对轮次（syncFlagTagIsRun，注释写的是 by any process），不核对是哪个进程发的；"
                          "rank_epoch 那 8 位只在读对端已读计数时核对（mooncake_worker_thread.cpp:720、792）。"
                          "所以旧进程的标志如果轮次号恰好相同，是会被认的。"
                          "轮次在每次有人加入时归零，这种巧合靠“加入前排空”来排除。", fill=RED)
    finish(f, yl, y)


FIGS = [fig_demos, fig_create, fig_communicator, fig_counters, fig_apply, fig_group_meta, fig_worker, fig_p2p, fig_link_manager,
        fig_agent_host, fig_coordinator_host, fig_healthy_set, fig_world_vs_group, fig_epochs, fig_flow_join, fig_flow_fault]

if __name__ == "__main__":
    for old in OUT.glob("pgc_*.svg"):
        old.unlink()
    for fn in FIGS:
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgc_*.svg"))))
