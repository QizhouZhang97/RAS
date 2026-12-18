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
    y = otherwise(f, x, y, "新人一建组就按全组通信：它等老成员的数据永远等不到，老成员的缓冲区里也没留它的位置。")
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
    y = para(f, x, y, "每个 rank 给缓冲区的每一半记“已经跑了几轮”，轮次的奇偶决定这一轮用哪一组同步标志，"
                      "所以各 rank 必须数得一样。") + 6
    f.text(x, y + 20, "加入", size=14, fill=GREEN, bold=True)
    f.box(x + 50, y, 150, 30, "老成员 [7, 6]", color=MUTED, head_size=13)
    f.box(x + 210, y, 150, 30, "新人 [0, 0]", color=MUTED, head_size=13)
    f.arrow([(x + 360, y + 15), (x + 420, y + 15)], GREEN)
    f.box(x + 420, y, 150, 30, "所有人 [0, 0]", color=GREEN, fill=SOFT[GREEN], head_size=13)
    f.text(x + 584, y + 20, "归零前的数留给新人查", size=13, fill=MUTED)
    y += 42
    f.text(x, y + 20, "离开", size=14, fill=RED, bold=True)
    f.box(x + 50, y, 150, 30, "rank 0 [8, 7]", color=MUTED, head_size=13)
    f.box(x + 210, y, 150, 30, "rank 1 [7, 7]", color=MUTED, head_size=13)
    f.arrow([(x + 360, y + 15), (x + 420, y + 15)], MUTED)
    f.box(x + 420, y, 150, 30, "保持不动", color=MUTED, head_size=13)
    f.text(x + 584, y + 20, "两人此刻可以差一轮", size=13, fill=MUTED)
    y += 56
    y = why(f, x, y, "新人从 0 数起，老成员不归零就永远对不上，所以加入时所有人一起归零。"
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
                     "epoch 放在数据之后写，看到新 epoch 的线程读到的一定是完整的新成员表。"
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

    y = question(f, x, y + 28, 2, "没有锁，凭什么不出错？")
    for a, b in [
        ("写的顺序", "成员表和地址先写，epoch 和模式最后写。看到新 epoch 的线程读到的是完整的新状态"),
        ("读的方式", "Worker 不缓存成员表，状态机每前进一步都重新读一次对应的那一位"),
        ("加入前排空", "新人在 joinGroup 里先把自己的任务排空，成员表从“只有自己”换成“全组”时没有任务在跑"),
        ("离开落在片间", "只摘人的视图不重置轮次计数，所以它可以落在两片数据之间"),
    ]:
        f.text(x, y, a, size=14, bold=True)
        y = para(f, x + 110, y, b, RW - 110)
    y = para(f, x, y + 4, "代价是这些约束都靠约定维持，编译器和运行时都不检查。重新实现时要么原样保留这些顺序，要么自己加同步。",
             fill=MUTED)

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
        ("③ 归约", "一个 rank 收齐所有成员的标志后，把各格逐元素归约进用户缓冲区，然后把“已读计数”加 1"),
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

    y = question(f, x, y + 26, 3, "为什么缓冲区要分两半？")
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

    y = question(f, x, y + 26, 4, "对端挂了，这次集合通信怎么收场？")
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
    y = para(f, x, y + 4, "心跳超时（30 s 没心跳）不走窗口：进程没了是确定的事，直接判 Offline 并摘除。", fill=MUTED)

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
        [(0, "syncAfterFailure 返回，归约", "按此刻的成员表只算 rank 0、1、2 → 6", [])],
        "第一次 all_reduce 返回：约 30.7 秒，结果 6，local_success = False，失败提示指向 rank 3。",
        [(0, "第二次 all_reduce", "成员表一致，传输全部成功 → 6（正确）", [])],
    ])
    y += 20
    f.text(40, y, "为什么两次都是 6，第一次要丢弃，第二次却是对的？", size=18, bold=True)
    y += 30
    y = labelled(f, 40, y, "第一次", "local_success = False 的意思是：这次操作里有传输没成功。"
                                   "各 rank 是在不同时刻发现故障的，这次操作在每个 rank 上并不是按同一张成员表做完的，"
                                   "所以没有人能保证每个 rank 都得到同一个结果。"
                                   "这里得到 6，是因为默认配置下 Worker 先等成员表更新、再做归约（第 8、9 步），归约时 rank 3 已经不算了。"
                                   "这是时序带来的，不是协议保证的。", RED, width=W - 80)
    y = labelled(f, 40, y, "第二次", "三个幸存者的成员表来自同一份视图（epoch 3），每个 rank 都只往三个人那里写、只等三个人、只算三格，"
                                   "所有传输成功。这个 6 是有保证的。", GREEN, width=W - 80)
    y = labelled(f, 40, y, "三个组件", "Worker 只负责说“我这次失败了，疑似 rank 3”；Coordinator 负责决定摘谁；Agent 负责把决定写进本地成员表。"
                                    "30 秒主要花在等对账窗口（从耗时推断，没有逐段计时）。", BLUE, width=W - 80)
    finish(f, y)


FIGS = [fig_create, fig_communicator, fig_apply, fig_group_meta, fig_worker, fig_p2p, fig_link_manager,
        fig_agent_host, fig_coordinator_host, fig_flow_join, fig_flow_fault]

if __name__ == "__main__":
    for old in OUT.glob("pgc_*.svg"):
        old.unlink()
    for fn in FIGS:
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgc_*.svg"))))
