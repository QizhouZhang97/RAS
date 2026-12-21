"""Generate the chapter-5 figures (pgc_*.svg) of mooncake_pg_reading.md.

Usage: python3 mooncake_pg_components_figs.py   (no dependencies)

Every component figure has the same layout: the left half says where the code is (line ranges,
bar length = line count); the right half shows the mechanism as state machines, data flow,
memory layout and real numbers, with at most one sentence per block.
Line numbers refer to Mooncake upstream main 3c1cfbf6, paths relative to mooncake-pg/.
"""

from mooncake_pg_reading_figs import (BLUE, GREEN, INK, LINE, MUTED, ORANGE, OUT, PURPLE, RED, SOFT, Fig)

W = 1480
MAP_X = 40      # left panel: where the code lives
RX = 610        # right panel: how it works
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


def note(f, x, y, s, **kw):
    """The one sentence a block is allowed."""
    return para(f, x, y, s, **kw)


def warn(f, x, y, s, **kw):
    """Red is for anomalies, conflicts and hard limits only."""
    return para(f, x, y, s, fill=RED, **kw)


def head(f, x, y, n, s):
    f.add(f'<circle cx="{x + 13}" cy="{y - 6}" r="13" fill="{INK}"/>')
    f.text(x + 13, y - 1, str(n), size=15, fill="#ffffff", anchor="middle", bold=True)
    f.text(x + 36, y, s, size=18, bold=True)
    return y + 32


def sub(f, x, y, s, color=INK):
    f.text(x, y, s, size=15, fill=color, bold=True)
    return y + 26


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


def where(f, y, title, rows):
    """Left panel for figures that point at single lines: (location, what happens there, colour)."""
    f.text(MAP_X, y, title, size=16, bold=True)
    y += 12
    for loc, label, c in rows:
        f.rect(MAP_X, y + 5, 6, 14, stroke=None, fill=c, rx=2)
        f.text(MAP_X + 16, y + 17, loc, size=13, fill=MUTED)
        f.text(MAP_X + 16 + text_px(loc, 13) + 12, y + 17, label, size=14)
        y += 25
    return y + 24


def chain(f, x, y, items, w, h=60, gap=14, head_size=14, line_size=12):
    """A left-to-right chain of boxes joined by arrows. items: (head, [lines], color)."""
    for i, (hd, lines, c) in enumerate(items):
        xx = x + i * (w + gap)
        f.box(xx, y, w, h, hd, lines, color=c, fill=SOFT[c], head_size=head_size, line_size=line_size)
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
    f.text(RX, 126, "怎么工作", size=18, bold=True)
    f.line([(RX - 30, 108), (RX - 30, 100000)], LINE)
    return f


def finish(f, *ys):
    f.h = int(max(ys)) + 24
    f.save()


# ---------------------------------------------------------------- 5.12 experiments

def fig_demos():
    f = Fig("pgc_demos", W, 100, "两个可以实跑的实验",
            "左边用两个 world 演示加入；右边对照主例的两次 6。耗时来自样例输出。")
    half = (W - 100) / 2
    for i, (title, desc) in enumerate([
        ("实验一：两个 world（mooncake_pg_two_worlds）", "C API，CPU 张量。进程 A、B、X 每次 all_reduce 各贡献 1、100、10。"),
        ("实验二：故障摘除（mooncake_pg_demo）", "Python，GPU 张量。1 个 world，每个 rank 贡献 rank + 1。"),
    ]):
        x = 40 + i * (half + 20)
        f.rect(x, 110, half, 330, stroke=LINE, fill="#ffffff")
        f.text(x + 20, 142, title, size=18, bold=True)
        f.text(x + 20, 168, desc, size=14, fill=MUTED)

    x = 60
    f.rect(x, 190, 310, 104, stroke=BLUE, fill=SOFT[BLUE])
    f.text(x + 14, 214, "world P：group_P", size=14, fill=BLUE, bold=True)
    f.box(x + 14, 228, 130, 52, "座位 0：A", ["Coordinator_P"], color=BLUE, head_size=14, line_size=12)
    f.box(x + 164, 228, 130, 52, "座位 1：X", [], color=PURPLE, head_size=14)
    f.rect(x + 340, 190, 310, 104, stroke=GREEN, fill=SOFT[GREEN])
    f.text(x + 354, 214, "world D：group_D", size=14, fill=GREEN, bold=True)
    f.box(x + 354, 228, 130, 52, "座位 0：B", ["Coordinator_D"], color=GREEN, head_size=14, line_size=12)
    f.box(x + 504, 228, 130, 52, "座位 1：空", ["后来给 X"], color=MUTED, dash=True, head_size=14, line_size=12)
    f.text(x, 326, "X 在两个 world 里各有一个 Context，先后加入 group_D、退出 group_P。", size=14)
    f.box(x, 346, 310, 70, "X 在 group_D 登记、未激活", ["B = 100，X = 10"], color=MUTED, head_size=14, line_size=15)
    f.arrow([(x + 310, 381), (x + 340, 381)], MUTED)
    f.box(x + 340, 346, 310, 70, "X join，B activate 之后", ["100 + 10 = 110"], color=GREEN, fill=SOFT[GREEN],
          head_size=14, line_size=15)

    x = 60 + half + 20
    for i in range(5):
        on = i < 4
        f.box(x + i * 96, 200, 86, 52, f"rank {i}", [f"贡献 {i + 1}"] if on else ["空位"], color=GREEN if on else MUTED,
              fill=SOFT[GREEN] if on else "#f3f4f6", dash=not on, head_size=14, line_size=12)
    f.text(x + 500, 222, "Coordinator 在 rank 0", size=13, fill=MUTED)
    f.text(x + 500, 244, "正常：1+2+3+4 = 10", size=13, fill=MUTED)
    f.text(x, 326, "rank 3 的进程直接退出，其余三个各做两次 all_reduce：", size=14)
    f.box(x, 346, 310, 70, "② 故障任务：6 作废", ["30.7–30.8 s，local_success = False"], color=RED, fill=SOFT[RED], head_size=14,
          line_size=13)
    f.arrow([(x + 310, 381), (x + 340, 381)], MUTED)
    f.box(x + 340, 346, 310, 70, "③ 三人重算：6 有效", ["成员表 [1,1,1,0,0]，epoch 3"], color=GREEN, fill=SOFT[GREEN], head_size=14,
          line_size=13)
    finish(f, 440)


# ---------------------------------------------------------------- 5.2 creation

def fig_create():
    f = start("pgc_create", "Context 和 Communicator 是怎么建起来的",
              "同一进程内，同一 world 的组共用一个 Context，各有一个 Communicator。登记到组里不等于已激活。")
    sc = 0.42
    y = filemap(f, 160, "torch/src/pg_py.cpp（PyTorch 入口）", 403, [
        (31, 42, "进程级单例 g_ctx", MUTED),
        (45, 83, "initControlPlane()：下面三步", GREEN),
        (84, 127, "创建 CPU / GPU 后端、注册入口", GREEN),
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
    y = head(f, x, 166, 1, "Context：三步，后一步依赖前两步的产物")
    f.box(x, y, 300, 62, "① initialize", ["初始化 Transfer Engine、LinkManager"], color=GREEN, fill=SOFT[GREEN], head_size=15,
          line_size=13)
    f.box(x, y + 80, 300, 62, "② launchCoordinator", ["只有 global rank 0 做"], color=ORANGE, fill=SOFT[ORANGE],
          head_size=15, line_size=13)
    f.box(x + 560, y + 36, 270, 70, "③ connectCoordinator", ["起 AgentHost，立刻注册"], color=BLUE, fill=SOFT[BLUE],
          head_size=15, line_size=13)
    f.arrow([(x + 300, y + 31), (x + 560, y + 60)], GREEN)
    f.arrow([(x + 300, y + 111), (x + 560, y + 84)], ORANGE)
    f.text(x + 430, y + 28, "引擎地址、签到表地址", size=13, fill=GREEN, anchor="middle")
    f.text(x + 430, y + 122, "Coordinator 地址", size=13, fill=ORANGE, anchor="middle")
    y += 168
    y = note(f, x, y, "Mooncake 的 PyTorch 入口用 call_once 初始化一个 Context；C API 允许一个进程连接多个 world。")

    y = head(f, x, y + 26, 2, "Communicator：注册成功时，最后等的是组 Ready")
    y = chain(f, x, y, [
        ("分配缓冲区", ["收、发、同步标志", "注册给引擎", "600–637"], MUTED),
        ("接上执行者", ["向两个 Manager 要 Worker", "新建 P2PProxy", "640–659"], GREEN),
        ("填 TransferGroupMeta", ["座位表初值", "自己的缓冲区地址", "661–729"], PURPLE),
        ("控制面握手", ["下面四步", "772–816"], ORANGE),
    ], 196, h=96, gap=15, head_size=15, line_size=13) + 22
    y = chain(f, x, y, [
        ("等 Agent 注册成功", ["阻塞，最多 30 s"], RED),
        ("registerGroup", ["拿到组 ID 和当前视图"], ORANGE),
        ("publishLocalEndpoint", ["公布缓冲区地址"], ORANGE),
        ("等组就绪", ["阻塞，最多 300 s"], RED),
    ], 196, h=56, gap=15, head_size=14, line_size=13) + 28
    f.text(x, y, "“组就绪”要所有创始成员同时满足四条（Coordinator 判断）：", size=14)
    y += 16
    y = chain(f, x, y, [
        ("都健康", ["都已是 Healthy"], GREEN),
        ("两两互通", ["组内链路双向可用"], GREEN),
        ("都公布了地址", ["publishLocalEndpoint"], GREEN),
        ("都回执了一轮视图", ["数据面已按视图改好"], GREEN),
    ], 196, h=56, gap=15, head_size=14, line_size=12) + 28
    y = note(f, x, y, "建组等 rank 0–3 就绪，不等预留的 rank 4。扩容时，rank 4 另调 join 等激活。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.3 Communicator

def fig_communicator():
    f = start("pgc_communicator", "Communicator：控制面和数据面之间的桥",
              "每组 1 个。接收 Agent 转交的成员视图，把应用的通信任务交给 Worker 和 P2PProxy。")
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
    y = head(f, x, 166, 1, "数据面从 TransferGroupMeta 读成员和地址")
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
    f.text(x + 235, y + 108, "视图", size=12, fill=BLUE, anchor="middle")
    f.text(x + 235, y + 168, "请求", size=12, fill=ORANGE, anchor="middle")
    f.arrow([(x + 560, y + 118), (x + 630, y + 118)], GREEN)
    f.arrow([(x + 630, y + 150), (x + 560, y + 150)], GREEN, dash=True)
    f.text(x + 595, y + 108, "任务", size=12, fill=GREEN, anchor="middle")
    f.text(x + 595, y + 168, "读", size=12, fill=GREEN, anchor="middle")
    y += 228

    y = head(f, x, y, 2, "⑤ 新人 rank 4：三个模式下，能和谁求和？")
    y += 26
    bw3, g3 = 264, 19
    f.arrow([(x + 2 * (bw3 + g3) + 60, y), (x + 2 * (bw3 + g3) + 60, y - 18), (x + bw3 + g3 + 200, y - 18),
             (x + bw3 + g3 + 200, y)], ORANGE)
    f.text(x + bw3 + g3 + 300, y - 24, "被摘后原位接回：再调 joinGroup", size=12, fill=ORANGE, anchor="middle")
    y0 = y
    y = chain(f, x, y, [
        ("Isolated", ["已登记，成员表只有自己", "本地预热，和为 5"], MUTED),
        ("Quiescing", ["joinGroup：拒绝新操作，排空", "等待激活，不能发起求和"], ORANGE),
        ("Normal", ["收到自己为 Active 的视图", "五人求和，得到 15"], GREEN),
    ], bw3, h=84, gap=g3, head_size=16, line_size=13)
    f.arrow([(x + 80, y0 + 84), (x + 80, y0 + 106), (x + 2 * (bw3 + g3) + 80, y0 + 106),
             (x + 2 * (bw3 + g3) + 80, y0 + 84)], GREEN)
    f.text(x + bw3 + g3 + 132, y0 + 124, "创始成员：建组完成就直接进 Normal，不经过 Quiescing", size=12, fill=GREEN,
           anchor="middle")
    y += 62
    y = note(f, x, y, "被摘除的 rank 不退回 Isolated：留在 Normal，成员表里自己那位是 0，下一次集合通信直接报错。")

    y = head(f, x, y + 26, 3, "每次操作前的检查（checkOpState，:839–864）")
    for a, b, c in [
        ("正在销毁", "拒绝", RED), ("自己是 Offline", "拒绝", RED), ("Quiescing", "拒绝，集合通信和点对点都不行", RED),
        ("集合通信", "要求 Isolated，或成员表里自己是 1", INK),
        ("点对点", "组有效、对端编号已分配；不要求双方都是 Active", INK),
    ]:
        f.text(x, y, a, size=14, bold=True)
        f.text(x + 130, y, b, size=14, fill=c)
        y += 24
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.6 applyGroupState

def fig_apply():
    f = start("pgc_apply_group_state", "applyGroupState()：成员变化怎么落到正在运行的数据面",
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
    f.text(MAP_X, yl, "中间跳过的行主要是 GPU 后端选择的分支。", size=14, fill=MUTED)
    yl += 30

    x = RX
    y = head(f, x, 166, 1, "每次求和一片：taskCount / bufferHalfRuns [前半块, 后半块]")
    f.text(x, y + 34, "rank 0", size=15, bold=True)
    chain(f, x + 80, y, [
        ("① 正常、② 故障", ["2 / [1,1]"], BLUE),
        ("③ 摘除 rank 3", ["0 / [1,1]"], ORANGE),
        ("三人求和两次", ["2 / [2,2]"], BLUE),
    ], 162, h=58, gap=16, line_size=15)
    f.text(x + 420, y + 104, "新 rank 3", size=15, anchor="end", bold=True)
    f.box(x + 436, y + 70, 162, 58, "本地预热一次", ["1 / [1,0]"], color=BLUE, fill=SOFT[BLUE], head_size=14)
    f.box(x + 650, y + 28, 180, 72, "④ 接回后全组", ["0 / [0,0]"], color=GREEN, fill=SOFT[GREEN], head_size=15)
    f.arrow([(x + 598, y + 29), (x + 650, y + 48)], GREEN)
    f.arrow([(x + 598, y + 99), (x + 650, y + 80)], GREEN)
    y += 156
    y = note(f, x, y, "成员表或模式变化时清 taskCount。只摘人不清半块轮次，避免各端在不同片之间归零。")
    y = note(f, x, y, "接回时交接旧轮次，不清 halfReads。本例新 rank 3 要等 rank 0 前半块的已读数达到 2 才能写入。")

    y = head(f, x, y + 26, 2, "成员表：同一份视图，不同模式写出不同结果")
    f.rect(x, y, 380, 96, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 14, y + 26, "上游 GroupView：rank 3 重新登记，尚未激活", size=15, fill=ORANGE, bold=True)
    f.text(x + 14, y + 52, "rank_order = [0, 1, 2, 3]，容量 5", size=13)
    f.text(x + 14, y + 76, "members：rank 0–2 = Active，rank 3 = Inactive", size=13)
    f.arrow([(x + 380, y + 28), (x + 470, y + 28)], GREEN)
    f.arrow([(x + 380, y + 70), (x + 470, y + 90)], MUTED)
    f.text(x + 480, y + 14, "rank 0：Normal", size=13, fill=GREEN, bold=True)
    cells(f, x + 480, y + 22, [1, 1, 1, 0, 0], GREEN)
    f.text(x + 700, y + 43, "照抄视图", size=13)
    f.text(x + 480, y + 78, "rank 3：Isolated", size=13, bold=True)
    cells(f, x + 480, y + 86, [0, 0, 0, 1, 0], INK)
    f.text(x + 700, y + 107, "只有自己", size=13)
    y += 146
    y = note(f, x, y, "视图里自己是 Active 才进 Normal；否则模式不变，Isolated 和 Quiescing 的成员表固定为“只有自己”。")

    y = head(f, x, y + 26, 3, "发布顺序：数据在前，epoch 和模式在后")
    y = chain(f, x, y, [
        ("成员表", [], GREEN), ("地址、rank 状态", [], BLUE), ("activeSize", [], GREEN),
        ("安排镜像更新", [], MUTED), ("epoch", [], PURPLE), ("模式", [], PURPLE),
    ], 125, h=38, gap=16, head_size=13) + 28
    y = note(f, x, y, "先换成员表，再发布版本和模式。这个顺序不等于给普通字段加锁（见 5.13）。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.4 TransferGroupMeta

def fig_group_meta():
    f = start("pgc_group_meta", "TransferGroupMeta：控制面和数据面共享的那块状态",
              "每组在本进程有一份。控制面改成员，数据面据此通信。失败提示数组由每次操作另传，不是这里的字段。")
    y = filemap(f, 160, "include/mooncake_worker.cuh:181–261", 81, [
        (182, 189, "我是谁、座位表多大、rank_order", MUTED),
        (190, 222, "任务数、半块轮次、已读计数和交接标记", RED),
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

    x = RX
    y = head(f, x, 166, 1, "一份内存：控制面写成员，数据面维护计数")
    y += 6
    f.box(x, y, 210, 82, "Agent 执行线程", ["applyGroupState()", "写"], color=BLUE, fill=SOFT[BLUE], head_size=15,
          line_size=13)
    f.rect(x + 290, y - 6, 250, 198, stroke=PURPLE, fill=SOFT[PURPLE])
    f.text(x + 415, y + 20, "TransferGroupMeta", size=15, fill=PURPLE, anchor="middle", bold=True)
    for i, t in enumerate(("activeRanks[]   成员表", "segmentInfos[]   对端地址", "rankEpochs[]   对端会话版本",
                           "epoch、模式", "taskCount、bufferHalfRuns[2]", "halfReads   指向已读计数")):
        f.text(x + 306, y + 48 + i * 24, t, size=13)
    f.arrow([(x + 210, y + 41), (x + 290, y + 41)], BLUE)
    readers = [("Worker 线程", "读成员表，记录半块轮次"), ("应用线程", "checkOpState：发操作前查"),
               ("P2P 收发线程", "读地址和 epoch")]
    for i, (a, b) in enumerate(readers):
        yy = y - 6 + i * 62
        f.box(x + 620, yy, 210, 54, a, [b], color=GREEN, fill=SOFT[GREEN], head_size=14, line_size=12)
        f.arrow([(x + 620, yy + 27), (x + 540, yy + 27)], GREEN, dash=True)
    f.text(x, y + 112, "Communicator、P2PProxy：", size=13, fill=MUTED)
    f.text(x, y + 134, "shared_ptr", size=13, fill=MUTED)
    f.text(x, y + 156, "Worker 任务槽：裸指针", size=13, fill=MUTED)
    y += 222
    y = note(f, x, y, "三个计数中，摘除 rank 3 只清 taskCount；接回时还清 bufferHalfRuns。两次都保留 halfReads。")
    y = warn(f, x, y + 2, "部分字段非原子；发布顺序不等于线程同步（见 5.13）。")

    y = head(f, x, y + 26, 2, "数组有两种下标：组内 rank 和 global rank")
    f.text(x, y - 4, "④ 接回后，global rank 3 换了进程，会话版本从 1 变成 2。", size=14, fill=MUTED)
    y += 20
    f.text(x, y, "在同一 world 另建子组 [1,2,3]，容量 4。这里的组内 rank 2 是哪个进程？", size=14)
    y += 30
    cw, gap, x0 = 46, 4, x + 200

    def row(yy, label, sub_label, vals, color, hot=()):
        f.text(x, yy + 20, label, size=14, fill=color, bold=True)
        f.text(x, yy + 38, sub_label, size=12, fill=MUTED)
        for i, v in enumerate(vals):
            on = i in hot
            f.rect(x0 + i * (cw + gap), yy, cw, 30, stroke=color if on else LINE,
                   fill=SOFT[color] if on else "#f3f4f6", rx=5)
            f.text(x0 + i * (cw + gap) + cw / 2, yy + 21, str(v), size=14, fill=color if on else MUTED,
                   anchor="middle", bold=on)

    def index(yy, n, name):
        f.text(x0 - 10, yy, name, size=12, fill=MUTED, anchor="end")
        for i in range(n):
            f.text(x0 + i * (cw + gap) + cw / 2, yy, str(i), size=12, fill=MUTED, anchor="middle")

    index(y, 4, "下标 = 组内 rank")
    y += 8
    row(y, "rank_order[]", "组内 rank → global rank", [1, 2, 3, "空"], PURPLE, hot=(2,))
    y += 48
    row(y, "activeRanks[]", "这个座位在不在组里", [1, 1, 1, 0], GREEN, hot=(0, 1, 2))
    f.text(x0 + 4 * (cw + gap) + 16, y + 20, "同样按组内 rank：segmentIDs[]、segmentInfos[]", size=13)
    y += 62
    index(y, 4, "下标 = global rank")
    y += 8
    row(y, "rankEpochs[]", "当前是第几次会话", [1, 1, 1, 2], BLUE, hot=(3,))
    f.text(x0 + 4 * (cw + gap) + 16, y + 20, "同样按 global rank：rankStates[]", size=13)
    y += 60
    y = note(f, x, y, "查组内 rank 2 的会话：先看 rank_order[2] = 3，再查 rankEpochs[3] = 2。")
    y = note(f, x, y, "组内座位只在本组有效；同一 global rank 的健康状态和会话版本由各组共用。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.5 Worker

def fig_worker():
    f = start("pgc_worker", "MooncakeWorker：一次集合通信怎么完成",
              "同一 Context、同一设备的组共用一个 Worker。它有 1 个线程、4 个任务槽（CPU 和 GPU 各 2 个）。")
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
        (304, 579, "AWAITING_READERS：等同一半块读完", RED),
        (580, 692, "TRANSFERRED_1：等数据写完，写标志", RED),
        (693, 773, "SIGNALED_1：等标志收齐且写完", RED),
        (774, 911, "收尾：上报、放开任务槽", RED),
        (913, 932, "Manager：设备号 → Worker", BLUE),
    ], sc)
    yl = filemap(f, y, "src/mooncake_worker.cu", 246, [
        (19, 65, "填槽 kernel、已读计数 kernel", GREEN),
        (67, 145, "归约 kernel", MUTED),
    ], sc)

    x = RX
    y = head(f, x, 166, 1, "① 正常求和：看一片数据，只画 rank 0、1 的接收格")
    for i, name in enumerate(("rank 0 的接收缓冲区（一半）", "rank 1 的接收缓冲区（一半）")):
        xx = x + i * 430
        f.text(xx, y + 12, name, size=14, bold=True)
        f.rect(xx, y + 22, 190, 40, stroke=BLUE, fill=SOFT[BLUE], rx=6)
        f.text(xx + 95, y + 47, "rank 0 的数据", size=13, fill=BLUE, anchor="middle")
        f.rect(xx + 196, y + 22, 190, 40, stroke=GREEN, fill=SOFT[GREEN], rx=6)
        f.text(xx + 291, y + 47, "rank 1 的数据", size=13, fill=GREEN, anchor="middle")
    y += 84
    y = chain(f, x, y, [
        ("写数据", ["等对端读完同一半块的上轮数据", "再写各端缓冲区中自己的格子"], BLUE),
        ("写同步标志", ["数据写完后，给各端写 16 字节", "带轮次号和已读计数"], ORANGE),
        ("归约", ["结果写回用户缓冲区", "已读计数加 1"], GREEN),
    ], 264, h=78, gap=19, head_size=15, line_size=13) + 28
    y = note(f, x, y, "正常进入归约要同时满足两点：收齐各端本轮标志，本端发出的 flag WRITE 也全部完成。")
    f.text(x, y + 10, "一个任务槽一次处理一片。Worker 扫描这 4 个槽，推进其中的任务：", size=14)
    y += 24
    states = [("IDLE", "取任务，取轮次号", MUTED), ("AWAITING_READERS", "等同一半块读完，再写", BLUE),
              ("TRANSFERRED_1", "数据写完，写标志", ORANGE), ("SIGNALED_1", "等标志收齐且写完", ORANGE),
              ("收尾", "上报，放行归约", GREEN)]
    sw_, sg = 152, 17
    for k, (nm, ds, c) in enumerate(states):
        sx = x + k * (sw_ + sg)
        f.box(sx, y, sw_, 50, nm, [ds], color=c, fill="#ffffff", head_size=12, line_size=11)
        if k:
            f.arrow([(sx - sg, y + 25), (sx, y + 25)], MUTED)
    y += 74
    y = note(f, x, y, "CPU 每片轮换任务槽；GPU 每次集合通信换槽，内部各片沿用同一个槽。选槽和选缓冲区半块是两件事。")
    y = sub(f, x, y + 8, "② 传给 rank 3 失败")
    y = note(f, x, y, "跳过 rank 3，写失败提示，经 Agent 上报。默认等本地同步完视图再放行归约。")
    y = warn(f, x, y, "任务完成不等于传输成功：本例算出的 6 作废。对端卡住但探测仍显示存活时，任务可能一直等。")

    finish(f, yl, y)


# ----------------------------------------------------------------  P2P

def fig_p2p():
    f = start("pgc_p2p", "P2PProxy 和 P2PDeviceWorker：一次点对点通信怎么完成",
              "每个组的 Proxy 管理队列和控制区。同一 Context、同一设备的组共用 P2PDeviceWorker 的线程和内存池。")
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
    y = head(f, x, 166, 1, "rank 0 发一片数据给 rank 1：三次单向 WRITE")
    ax, bx, bw = x, x + 560, 270
    f.rect(ax, y, bw, 250, stroke=PURPLE, fill=SOFT[PURPLE])
    f.text(ax + bw / 2, y + 26, "发方 rank 0", size=16, fill=PURPLE, anchor="middle", bold=True)
    f.rect(bx, y, bw, 250, stroke=BLUE, fill=SOFT[BLUE])
    f.text(bx + bw / 2, y + 26, "收方 rank 1", size=16, fill=BLUE, anchor="middle", bold=True)
    f.box(ax + 16, y + 42, bw - 32, 40, "rank 0 的 credit 区", color=ORANGE, head_size=14)
    f.box(bx + 16, y + 42, bw - 32, 40, "从接收池拿一块", color=BLUE, head_size=14)
    f.arrow([(bx, y + 62), (ax + bw, y + 62)], ORANGE)
    f.text(x + 415, y + 54, "① credit：提供地址、限制流量", size=13, fill=ORANGE, anchor="middle")
    f.box(ax + 16, y + 100, bw - 32, 52, "用户数据 → 发送池的一块", ["本地拷贝"], color=PURPLE, head_size=14,
          line_size=12)
    f.box(bx + 16, y + 100, bw - 32, 52, "接收池的那一块", ["就是①里给出的地址"], color=BLUE, head_size=14, line_size=12)
    f.arrow([(ax + bw, y + 126), (bx, y + 126)], PURPLE)
    f.text(x + 415, y + 118, "② 数据", size=13, fill=PURPLE, anchor="middle")
    f.box(ax + 16, y + 170, bw - 32, 62, "ack 写完，归还发送池的块", ["不等 rank 1 拷出"], color=PURPLE, head_size=14, line_size=12)
    f.box(bx + 16, y + 170, bw - 32, 62, "rank 1 的 ack 区", ["看到后：拷给用户，归还这块"], color=ORANGE, head_size=14,
          line_size=12)
    f.arrow([(ax + bw, y + 190), (bx, y + 190)], ORANGE)
    f.text(x + 415, y + 182, "③ ack：数据已到", size=13, fill=ORANGE, anchor="middle")
    y += 276
    f.text(x, y + 4, "一个 credit 格（64 字节，rank 1 直接写进 rank 0 的内存，rank 0 的线程轮询着读）：", size=14)
    y += 18
    parts = [("头编号", "8 字节", "epoch | 序号", 150, ORANGE), ("接收地址", "8 字节", "rank 1 那一块的地址", 170, BLUE),
             ("长度", "4 字节", "", 90, BLUE), ("留空", "36 字节", "", 270, MUTED),
             ("尾编号", "8 字节", "和头编号相同", 150, ORANGE)]
    cx = x
    for nm, sz, ds, w_, c in parts:
        f.rect(cx, y, w_, 50, stroke=c, fill=SOFT[c], rx=4)
        f.text(cx + w_ / 2, y + 21, nm + " · " + sz, size=13, fill=c, anchor="middle", bold=True)
        if ds:
            f.text(cx + w_ / 2, y + 40, ds, size=11, fill=INK, anchor="middle")
        cx += w_
    y += 74
    y = note(f, x, y, "rank 1 在本地先填内容和尾，最后写头。rank 0 只接受头尾一致的有效编号。ack 格同理，但没有地址。")

    y = head(f, x, y + 26, 2, "内存池：每设备共享，收发分开")

    def pool(px, py, label, occ):
        f.text(px, py + 21, label, size=14, bold=True)
        for k, (t, c) in enumerate(occ):
            f.rect(px + 150 + k * 60, py, 54, 30, stroke=c, fill=SOFT[c] if t else "#ffffff", rx=4)
            if t:
                f.text(px + 177 + k * 60, py + 20, t, size=11, fill=c, anchor="middle")
    f.text(x, y + 4, "假如只有一个池（8 块）：", size=14, fill=MUTED)
    y += 16
    pool(x, y, "收发共用", [("收", BLUE)] * 8)
    f.text(x + 150 + 8 * 60 + 8, y + 20, "要发的数据没块可拿", size=12, fill=RED)
    y += 38
    y = warn(f, x, y + 8, "两边都这样：都在等对方发数据来腾块，又都没块发 → 互相卡死。")
    f.text(x, y + 4, "同一 Context、同一设备共用两个池，各 8 块 × 16 MiB；每组另有控制区。", size=14, fill=MUTED)
    y += 16
    pool(x, y, "发送池", [("组1 发", PURPLE), ("组2 发", PURPLE)] + [("", MUTED)] * 6)
    f.text(x + 150 + 8 * 60 + 8, y + 20, "收再满也能发", size=12, fill=GREEN)
    y += 40
    pool(x, y, "接收池", [("组1 收", RED)] * 8)
    f.text(x + 150 + 8 * 60 + 8, y + 20, "组 2 的 recv 没块可拿", size=12, fill=RED)
    y += 38
    y = warn(f, x, y + 8, "池是所有组共用的：组 1 的数据迟迟不来（对端慢），占着的块不还，同设备上组 2 的 recv 也跟着等。")

    y = head(f, x, y + 26, 3, "超时：默认 10 秒，看的是等待或传输阶段，不是整个操作")
    y += 8
    f.arrow([(x, y + 20), (x + 800, y + 20)], MUTED)
    marks = [(0, "0 s", "例如：开始等 ack", INK), (520, "10 s", "还没等到 → 报告链路失败", RED)]
    for mx, t, d, c in marks:
        f.line([(x + mx, y + 12), (x + mx, y + 28)], color=c)
        f.text(x + mx, y + 4, t, size=13, fill=c, bold=True)
        f.text(x + mx, y + 46, d, size=12, fill=c)
    y += 66
    y = chain(f, x, y, [
        ("① 置失败提示", ["失败提示数组里对端那位 = 1"], RED),
        ("② 异步请求 reset", ["收发线程分别清该对端的队列"], ORANGE),
        ("③ 报给 Agent", ["默认还要等本地 sync 完成"], BLUE),
    ], 264, h=62, gap=19, head_size=14, line_size=12)
    y += 22
    y = warn(f, x, y, "失败的操作也会标记为“完成”，要检查失败提示。")
    finish(f, yl, y)


# ----------------------------------------------------------------  LinkManager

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
    y = head(f, x, 166, 1, "首次握手：global rank 大的一方写，小的一方等")
    f.rect(x, y, 380, 150, stroke=BLUE, fill=SOFT[BLUE])
    f.text(x + 14, y + 26, "rank 1（号小）", size=15, fill=BLUE, bold=True)
    f.text(x + 14, y + 52, "签到表：每人一格 int32，只画 rank 0–3", size=13)
    for i, c in enumerate(("0", "0", "0", "1")):
        hit = i == 3
        f.rect(x + 14 + i * 52, y + 64, 46, 36, stroke=GREEN if hit else LINE, fill=SOFT[GREEN] if hit else "#fff",
               rx=6)
        f.text(x + 37 + i * 52, y + 88, c, size=15, fill=GREEN if hit else MUTED, anchor="middle", bold=hit)
        f.text(x + 37 + i * 52, y + 116, f"[{i}]", size=12, fill=MUTED, anchor="middle")
    f.text(x + 14, y + 138, "只等 [3] 变非 0，无超时 → 通", size=13)
    f.rect(x + 560, y, 270, 150, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 574, y + 26, "rank 3（号大）", size=15, fill=ORANGE, bold=True)
    f.text(x + 574, y + 52, "用引擎往对方的签到表", size=13)
    f.text(x + 574, y + 74, "自己那格写 4 字节", size=13)
    f.text(x + 574, y + 138, "引擎报写入完成 → 通", size=13)
    f.arrow([(x + 560, y + 82), (x + 228, y + 82)], ORANGE)
    f.text(x + 470, y + 74, "WRITE", size=13, fill=ORANGE, anchor="middle")
    y += 176
    y = note(f, x, y, "这里画的是需要握手的路径。支持 Fabric 内存时，LinkManager 可跳过这次预热写入。")
    y += 46
    f.box(x, y + 36, 150, 56, "Idle", ["还没连 / 等重试"], color=MUTED, fill="#ffffff", head_size=14, line_size=12)
    f.box(x + 250, y, 330, 56, "WaitingWarmupTransfer", ["我号大：WRITE 已发出，等写完"], color=ORANGE,
          fill=SOFT[ORANGE], head_size=14, line_size=12)
    f.box(x + 250, y + 72, 330, 56, "WaitingPeerWarmup", ["我号小：等签到表里对方那格变 1"], color=BLUE,
          fill=SOFT[BLUE], head_size=14, line_size=12)
    f.box(x + 680, y + 36, 150, 56, "Connected", ["通知 Agent：通了"], color=GREEN, fill=SOFT[GREEN], head_size=14,
          line_size=12)
    f.arrow([(x + 150, y + 54), (x + 250, y + 28)], MUTED)
    f.arrow([(x + 150, y + 74), (x + 250, y + 100)], MUTED)
    f.arrow([(x + 580, y + 28), (x + 680, y + 54)], GREEN)
    f.arrow([(x + 580, y + 100), (x + 680, y + 74)], GREEN)
    f.arrow([(x + 415, y), (x + 415, y - 20), (x + 75, y - 20), (x + 75, y + 36)], RED, dash=True)
    f.text(x + 245, y - 30, "首次握手 WRITE 失败：回 Idle，退避重试", size=13, fill=RED, anchor="middle")
    f.arrow([(x + 755, y + 92), (x + 755, y + 150), (x + 75, y + 150), (x + 75, y + 92)], RED, dash=True)
    f.text(x + 415, y + 170, "Agent 下令拆链路，或对端换了会话 → 回 Idle", size=13, fill=RED, anchor="middle")
    y += 196

    y = head(f, x, y + 26, 2, "已是 Connected：传输失败后，先检查现有链路")
    cols = [("数据面发现", ["Worker 或 P2PProxy", "传输失败 → 报给 Agent"], RED),
            ("Agent 分两路处理", ["向 Coordinator 报告", "请求 LinkManager 检查链路"], BLUE),
            ("LinkManager 健康检查", ["成功：通知 Agent 已连通", "失败：退避重试，不拆链路"], GREEN)]
    for i, (h, ls, c) in enumerate(cols):
        f.box(x + i * 283, y, 264, 76, h, ls, color=c, fill=SOFT[c], head_size=15, line_size=13)
        if i:
            f.arrow([(x + i * 283 - 19, y + 38), (x + i * 283, y + 38)], MUTED)
    y += 104
    y = note(f, x, y, "重试间隔从 1 s 起，逐次翻倍，最多 10 s。对端被判 Offline 时，Agent 会要求拆链并停止重连。")
    finish(f, yl, y)


# ----------------------------------------------------------------  Agent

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
    y = head(f, x, 166, 1, "一个 Context 一个 Agent，所有组共用")
    f.rect(x, y, 560, 150, stroke=LINE, fill="#f9fafb")
    f.text(x + 14, y + 24, "一个进程在这个 world 的本地 Context", size=13, fill=MUTED)
    f.box(x + 20, y + 36, 520, 50, "AgentHost", ["一份：会话、心跳、各 rank 的健康状态、链路观察"], color=BLUE, fill=SOFT[BLUE],
          head_size=15, line_size=13)
    for i, n in enumerate(("Communicator（组 A）", "Communicator（组 B）", "Communicator（组 C）")):
        f.box(x + 20 + i * 177, y + 100, 166, 36, n, color=INK, head_size=13)
        f.arrow([(x + 103 + i * 177, y + 86), (x + 103 + i * 177, y + 100)], BLUE)
    f.box(x + 650, y + 36, 180, 50, "Coordinator", ["在 global rank 0"], color=ORANGE, fill=SOFT[ORANGE], head_size=15,
          line_size=13)
    f.arrow([(x + 540, y + 61), (x + 650, y + 61)], MUTED, both=True)
    f.text(x + 595, y + 52, "RPC", size=12, fill=MUTED, anchor="middle")
    y += 178
    y = note(f, x, y, "Agent 维护进程级的健康和链路信息，按组把视图交给对应的 Communicator。")

    y = head(f, x, y + 26, 2, "收到新视图：先更新数据面，再唤醒等待者，最后回执")
    y = chain(f, x, y, [
        ("① 刷新链路", ["端点版本变了"], MUTED),
        ("② 改数据面", ["applyGroupState"], GREEN),
        ("③ 唤醒 join", ["等“我被激活”的"], PURPLE),
        ("④ 唤醒建组", ["等“组就绪”的"], PURPLE),
        ("⑤ 换地址句柄", ["① 里对端的 segment ID"], MUTED),
        ("⑥ 回执", ["告诉 Coordinator"], ORANGE),
    ], 127, h=56, gap=13, head_size=13, line_size=11) + 28
    y = note(f, x, y, "扩容时，新人被唤醒即可从 join 返回；提案者收到 Applied，才知道五人都已换表。")

    y = head(f, x, y + 26, 3, "状态机串行执行：输入排进一个队列")
    ins = [("Coordinator 的推送", BLUE), ("应用线程的调用", GREEN), ("LinkManager 的回调", MUTED), ("Worker、P2P 的上报", RED)]
    for i, (n, c) in enumerate(ins):
        f.box(x, y + i * 34, 210, 28, n, color=c, fill=SOFT[c], head_size=13)
        f.arrow([(x + 210, y + i * 34 + 14), (x + 280, y + 65)], c)
    f.box(x + 280, y + 20, 250, 90, "一个执行线程", ["状态机：输入 → 要做的事", "宿主：去执行"],
          color=ORANGE, fill=SOFT[ORANGE], head_size=15, line_size=13)
    f.arrow([(x + 530, y + 65), (x + 600, y + 65)], ORANGE)
    f.text(x + 610, y + 48, "发 RPC、回调 Communicator、", size=13)
    f.text(x + 610, y + 70, "指挥 LinkManager、唤醒等待者", size=13)
    y += 152
    y = note(f, x, y, "提案、声明就绪和 sync 在调用方线程等 RPC。注册组、发布端点与退组的 RPC 会占用执行线程。")
    y = warn(f, x, y, "心跳每秒一次。心跳 RPC 失败会被忽略（agent_host.cpp:711），不会触发 Coordinator 切换。")
    finish(f, yl, y)


# ----------------------------------------------------------------  Coordinator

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
    y = head(f, x, 166, 1, "集中裁决：各 rank 自己判断会分叉")
    f.text(x, y + 4, "rank 3 挂了，三个幸存者在不同时刻发现。如果各自改成员表：", size=14)
    y += 18
    for i, (who, vals, txt) in enumerate([
        ("rank 0", [1, 1, 1, 0, 0], "已发现"),
        ("rank 1", [1, 1, 1, 0, 0], "已发现"),
        ("rank 2", [1, 1, 1, 1, 0], "还没发现，仍在等 rank 3"),
    ]):
        cells(f, x + 70, y + i * 36, vals, GREEN if vals[3] == 0 else RED, label=who)
        f.text(x + 300, y + i * 36 + 21, txt, size=13, fill=RED if vals[3] else INK)
    y += 128
    y = note(f, x, y, "各 rank 只上报链路情况。Coordinator 统一决定成员，按组视图版本（epoch）下发。")

    y = head(f, x, y + 26, 2, "对账窗口：第一份失败报告不摘人")
    bar_y = y + 34
    f.line([(x + 20, bar_y), (x + 800, bar_y)], MUTED, sw=3)
    marks = [(20, "第一份失败报告", "开窗口", RED), (230, "rank 1 的报告", "只记下", MUTED),
             (440, "rank 2 的报告", "只记下", MUTED), (800, "窗口到期（默认 30 s）", "重新裁决，回复 sync", GREEN)]
    for dx, a, b, c in marks:
        f.add(f'<circle cx="{x + dx}" cy="{bar_y}" r="7" fill="{c}"/>')
        anchor = "end" if dx == 800 else "start"
        f.text(x + dx, bar_y - 16, a, size=13, fill=c, anchor=anchor, bold=True)
        f.text(x + dx, bar_y + 26, b, size=13, anchor=anchor)
    y = bar_y + 58
    y = note(f, x, y, "一份“0 到 3 不通”分不清谁坏。对账窗口应长于集合通信的探活阈值，让其他人也来得及报告。")
    y = note(f, x, y, "心跳 30 s 超时不走窗口，直接判 Offline（能确定的只是 Agent 会话失联）。")

    y = head(f, x, y + 26, 3, "⑥ 停用 rank 4：准入和等回执分开计时")
    f.box(x, y, 250, 84, "提案", ["rank 4 提议停用自己", "deactivateRanks([4])"], color=PURPLE, fill=SOFT[PURPLE],
          head_size=14, line_size=13)
    f.text(x, y + 104, "排队等准入，一组一次处理一个", size=12, fill=MUTED)
    f.text(x, y + 122, "超过 20 s 还不能准入：拒绝，什么都不改", size=12, fill=RED, bold=True)
    f.arrow([(x + 250, y + 42), (x + 290, y + 42)], MUTED)
    vx = x + 290
    f.rect(vx, y, 250, 84, stroke=ORANGE, fill="#ffffff")
    f.text(vx + 12, y + 20, "新视图，组 epoch 加 1", size=14, fill=ORANGE, bold=True)
    f.text(vx + 12, y + 46, "旧", size=12, fill=MUTED)
    cells(f, vx + 34, y + 27, [1, 1, 1, 1, 1], GREEN, w=26, h=25)
    f.text(vx + 12, y + 72, "新", size=12, fill=MUTED)
    cells(f, vx + 34, y + 55, [1, 1, 1, 1, 0], GREEN, w=26, h=25)
    f.text(vx, y + 104, "推给在线且未退组的成员，含 Inactive", size=12, fill=MUTED)
    f.text(vx + 290, y + 28, "需回执：新旧 Active 并集中的在线成员", size=13)
    f.text(vx + 290, y + 50, "= rank 0–4，五个都要", size=13, bold=True)
    f.text(vx + 290, y + 72, "被停用的 rank 4 也在内", size=13, fill=MUTED)
    y += 164
    f.text(x, y, "等回执（每个 rank 改完数据面才回）", size=14, fill=BLUE, bold=True)
    y += 12
    for marks, res, rc in [
        ((True,) * 5, "回复提案者 Applied", GREEN),
        ((True, True, False, True, True), "rank 2 判 Offline，照样提交、不回滚", RED),
    ]:
        for k, ok in enumerate(marks):
            c = GREEN if ok else RED
            f.rect(x + k * 98, y, 92, 28, stroke=c, fill=SOFT[c], rx=5)
            f.text(x + k * 98 + 46, y + 19, f"rank {k}：" + ("已回" if ok else "没回"), size=12, fill=c,
                   anchor="middle", bold=True)
        f.arrow([(x + 492, y + 14), (x + 522, y + 14)], rc)
        f.text(x + 530, y + 19, res, size=13, fill=rc, bold=True)
        y += 38
    f.text(x + 530, y + 2, "回复 AppliedWithDroppedRanks（20 s 没回）", size=13, fill=RED, bold=True)
    y += 28
    y = note(f, x, y, "被停用的 rank 4 也要确认已换表。正常完成后，求和从五人的 15 回到四人的 10。")
    finish(f, yl, y)


# ----------------------------------------------------------------  the arbitration rule

def fig_healthy_set():
    f = start("pgc_healthy_set", "裁决算法：对账窗口到期时，到底摘谁",
              "这里看 rank 3 仍在线、只有一条链路不通的变体。extendHealthySet() 挑出两两互通的成员。")
    yl = filemap(f, 160, "src/control_plane/coordinator.cpp", 2175, [
        (601, 608, "打开对账窗口", MUTED),
        (610, 625, "窗口到期：依次调下面几步", RED),
        (627, 688, "收链路报告：只改报告者那一行", GREEN),
        (1100, 1113, "isMutuallyConnected()：什么叫互通", BLUE),
        (1115, 1124, "① 从现在的 Healthy 集合出发", PURPLE),
        (1126, 1152, "② 反复摘掉连接数最少的", PURPLE),
        (1154, 1169, "③ 只剩一个且谁也连不上：清空", PURPLE),
        (1171, 1192, "④ 把和所有人都互通的补进来", PURPLE),
        (1194, 1215, "updateRankStates()：改 rank 状态", ORANGE),
        (1217, 1249, "applyAutoDeactivate()：改组成员", ORANGE),
    ], 2.2)

    x = RX
    y = head(f, x, 166, 1, "输入：只有 rank 1 报告到 rank 3 不通")
    cw = 40
    f.text(x + 96 + 2 * cw, y + 10, "到谁", size=12, fill=MUTED, anchor="middle")
    for j in range(4):
        f.text(x + 96 + j * cw + cw / 2, y + 30, str(j), size=13, fill=MUTED, anchor="middle")
    for i in range(4):
        f.text(x + 86, y + 58 + i * 34, f"rank {i} 报告", size=13, anchor="end")
        for j in range(4):
            bad = (i, j) == (1, 3)
            c = RED if bad else GREEN
            f.rect(x + 96 + j * cw, y + 38 + i * 34, cw - 4, 30, stroke=c, fill=SOFT[c], rx=5)
            f.text(x + 96 + j * cw + cw / 2 - 2, y + 58 + i * 34, "0" if bad else "1", size=14, fill=c, anchor="middle",
                   bold=True)
    gx, gy = x + 400, y + 44
    pos = {0: (gx, gy), 1: (gx + 150, gy), 2: (gx, gy + 110), 3: (gx + 150, gy + 110)}
    deg = {0: 3, 1: 2, 2: 3, 3: 2}
    for a in range(4):
        for b in range(a + 1, 4):
            bad = (a, b) == (1, 3)
            f.line([pos[a], pos[b]], RED if bad else GREEN, dash=bad, sw=2.4)
    for r, (px, py) in pos.items():
        out = r == 3
        f.add(f'<circle cx="{px}" cy="{py}" r="19" fill="{SOFT[RED] if out else "#ffffff"}" '
              f'stroke="{RED if out else INK}" stroke-width="2"/>')
        f.text(px, py + 5, str(r), size=15, anchor="middle", bold=True, fill=RED if out else INK)
        left = r in (0, 2)
        f.text(px - 28 if left else px + 28, py + 5, f"连接数 {deg[r]}", size=13, anchor="end" if left else "start",
               fill=RED if deg[r] == 2 else MUTED)
    f.text(gx + 178, gy + 133, "平局，编号大的被摘", size=13, fill=RED, bold=True)
    y += 196
    y = note(f, x, y, "每个 rank 只更新自己那一行。握手、健康检查或传输成功可报 1；本例 1 → 3 传输失败，报 0。")
    y = note(f, x, y, "互通要求双方在线且双向两格都是 1。有设备传输端点时，还要安装好当前会话的端点。")

    y = head(f, x, y + 26, 2, "五步裁决")
    y = chain(f, x, y, [
        ("① 起点", ["现在的 Healthy 集合", "{0, 1, 2, 3}"], MUTED),
        ("② 数连接数", ["0:3  1:2  2:3  3:2", "都该是 3"], BLUE),
        ("③ 摘最少的", ["1 和 3 并列", "摘编号大的 3"], RED),
        ("④ 再数", ["{0, 1, 2} 每人 2", "两两互通，停"], GREEN),
        ("⑤ 补人", ["3 和 1 不通", "补不进来"], MUTED),
    ], 154, h=78, gap=15, head_size=14, line_size=12) + 28
    y = note(f, x, y, "集合通信里每个 rank 都要直接写每个成员，所以留下的人必须两两互通。")

    y = head(f, x, y + 26, 3, "结果")
    for i, (h, ls, c) in enumerate([
        ("world 层", ["rank 3：Healthy → Synced", "不是 Offline，Agent 还连着"], ORANGE),
        ("已 Ready 且 auto_deactivate 的组", ["rank 3：Active → Inactive", "端点清掉，组 epoch 加 1"], PURPLE),
        ("链路恢复后", ["rank 3 可重回 Healthy", "各组仍需 join + activate"], GREEN),
    ]):
        f.box(x + i * 283, y, 264, 76, h, ls, color=c, fill=SOFT[c], head_size=14, line_size=13)
    y += 104
    y = warn(f, x, y, "算法不区分节点坏还是链路坏：rank 3 没坏、只是 1–3 这条链路坏了，也照样被摘。")
    finish(f, yl, y)


# ----------------------------------------------------------------  world-level health vs group-level membership

def fig_world_vs_group():
    f = start("pgc_world_vs_group", "一个组出故障，会不会影响另一个组",
              "沿用 1 到 3 不通的例子。两组共用健康状态，各有自己的成员表。图中编号均为 global rank。")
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
    y = head(f, x, 166, 1, "两层状态")
    f.rect(x, y, RW, 96, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 14, y + 24, "world 层：每个 global rank 一份", size=14, fill=ORANGE, bold=True)
    f.text(x + 14, y + 48, "会话、心跳、rank 状态、rank_epoch、链路矩阵的一行", size=13)
    for i in range(4):
        f.box(x + 14 + i * 120, y + 58, 110, 28, f"rank {i}：Healthy", color=GREEN, head_size=12)
    y += 110
    for name, seats, c, xx, bw_ in (("组 A（例子里的组）", (0, 1, 2, 3), BLUE, x, 470),
                                    ("组 B（另一个组）", (1, 2, 3), PURPLE, x + 480, 350)):
        f.rect(xx, y, bw_, 92, stroke=c, fill=SOFT[c])
        f.text(xx + 14, y + 24, f"group 层：{name}，成员 {list(seats)}", size=14, fill=c, bold=True)
        f.text(xx + 14, y + 46, "成员状态、端点、epoch、rank_order", size=12)
        for k, r in enumerate(seats):
            f.box(xx + 12 + k * 112, y + 56, 104, 28, f"rank {r}：Active", color=c, head_size=12)
    y += 136

    y = head(f, x, y, 2, "同样是组 A 少了 rank 3，两种原因的波及范围")
    colx = (x + 150, x + 380, x + 610)
    for cx, h in zip(colx, ("world 层", "组 A", "组 B")):
        f.text(cx + 110, y, h, size=14, anchor="middle", bold=True)
    y += 14
    rows = [
        ("故障摘除", "对账后 3 不再健康", RED,
         [("rank 3 → Synced", ORANGE), ("rank 3 → Inactive", RED), ("rank 3 → Inactive", RED)]),
        ("主动停用", "组 A 调 deactivate", BLUE,
         [("不变", GREEN), ("rank 3 → Inactive", BLUE), ("不变，收不到视图", GREEN)]),
    ]
    for i, (name, cause, c, vals) in enumerate(rows):
        yy = y + i * 78
        f.text(x, yy + 28, name, size=15, fill=c, bold=True)
        f.text(x, yy + 50, cause, size=12, fill=MUTED)
        for cx, (t, cc) in zip(colx, vals):
            f.box(cx, yy, 220, 62, t, color=cc, fill=SOFT[cc], head_size=14)
    y += 2 * 78 + 16
    y = note(f, x, y, "链路报告带双方的 global rank 和 rank_epoch，记在 world 层；停用提案只改指定组。")
    y = warn(f, x, y, "关窗时，只在已 Ready、开启 auto_deactivate 且 rank 3 为 Active 的组里摘除它。")
    y = note(f, x, y, "rank 3 恢复健康后，两个组仍需分别 join + activate。")
    y = para(f, x, y, "此例按 applyAutoDeactivate 推演，未实跑。", fill=MUTED)
    finish(f, yl, y)


# ----------------------------------------------------------------  the four kinds of epoch

def fig_epochs():
    f = start("pgc_epochs", "四种编号：该丢弃、刷新还是继续等？",
              "rank_epoch 区分会话，组 epoch 区分视图，endpoint_epoch 区分端点，通信轮次区分同一半块上的标志。")
    y = where(f, 160, "rank_epoch", [
        ("coordinator.cpp:198", "新会话注册时加 1", ORANGE),
        ("coordinator.cpp:634、660", "核对链路报告", ORANGE),
        ("link_manager.cpp:177–180", "旧命令丢，新的先拆旧链路", ORANGE),
        ("agent.cpp:144、188", "旧的对端加入、rank 状态推送丢", ORANGE),
    ])
    y = where(f, y, "组 epoch", [
        ("agent.cpp:234", "比已有的旧就丢", BLUE),
        ("mooncake_communicator.cpp:1780", "（本地再次核对版本）", BLUE),
        ("coordinator.cpp:1960", "重复注册未改变视图：沿用版本", BLUE),
        ("p2p_proxy.cpp:300、771", "丢弃低于重置时组版本的 credit", BLUE),
    ])
    y = where(f, y, "endpoint_epoch", [
        ("coordinator.cpp:563", "公布地址时加 1", GREEN),
        ("agent.cpp:39–60", "端点版本非零且变化时刷新地址", GREEN),
    ])
    yl = where(f, y, "通信轮次", [
        ("mooncake_worker.cuh:60–75", "标志里的 tag", PURPLE),
        ("mooncake_worker_thread.cpp:258", "取号", PURPLE),
        ("mooncake_worker_thread.cpp:720", "等标志时核对轮次", PURPLE),
    ])

    x = RX
    y = head(f, x, 166, 1, "④ 替换 rank 3：看四种编号各自怎么比较（数值示例）")
    bx0, bw_, bg = x + 214, 190, 18
    for k, h in enumerate(("本地记录", "收到或读到的内容", "比较后怎么处理")):
        f.text(bx0 + k * (bw_ + bg), y, h, size=13, fill=MUTED)
    y += 14
    for name, c, q, scope, mine, late, act in [
        ("rank_epoch", ORANGE, "还是同一次会话吗？", "按 global rank；新会话注册成功才加 1",
         ("rank 3 的会话版本 2", ["新进程已注册"]),
         ("链路报告：到 rank 3 不通", ["目标会话版本 1"]),
         ("1 < 2：忽略该项", ["旧会话的报告", "不能用来摘新进程"])),
        ("组 epoch", BLUE, "这份组视图是不是旧的？", "每组一个版本；重发同一版不加 1",
         ("组视图 epoch 7", ["HIP 样例：rank 3 已接回"]),
         ("组视图 epoch 3", ["内容：摘除 rank 3"]),
         ("3 < 7：丢弃", ["否则刚接回的 rank 3", "又被摘一次"])),
        ("endpoint_epoch", GREEN, "对端的内存注册换过没有？", "每个 global rank 一个；每次公布地址加 1",
         ("rank 3 的缓冲区：第 1 版", ["本地缓存着怎么访问它"]),
         ("新视图：rank 3 第 2 版", ["地址可能一样"]),
         ("1 ≠ 2：重新打开", ["否则拿旧的访问凭证", "（rkey）去写新内存"])),
        ("通信轮次", PURPLE, "这个标志是不是这一次操作的？", "每组、每 rank、每半块一个；每跑一片加 1",
         ("在等：标志组 1，轮次 7", ["这一片的标志"]),
         ("格子里是轮次 5 的标志", ["同一组上更早一轮，晚到"]),
         ("5 ≠ 7：不算数", ["继续等；否则没写完的", "数据被当成写完去归约"])),
    ]:
        f.rect(x, y, 6, 92, stroke=None, fill=c, rx=2)
        f.text(x + 16, y + 18, name, size=15, fill=c, bold=True)
        yq = para(f, x + 16, y + 40, q, 200, size=12, gap=18)
        para(f, x + 16, yq, scope, 200, size=12, fill=MUTED, gap=18)
        for k, (hd, ls) in enumerate((mine, late, act)):
            bx = bx0 + k * (bw_ + bg)
            last = k == 2
            f.box(bx, y, bw_, 92, hd, ls, color=c if not last else INK, fill=SOFT[c] if k == 1 else "#ffffff",
                  head_size=13, line_size=12)
            if k:
                f.arrow([(bx - bg, y + 46), (bx, y + 46)], MUTED)
        y += 112
    y += 6
    y = warn(f, x, y, "等标志时核对有效位和轮次低 23 位；取已读计数还要核对 rank_epoch 低 8 位。")
    finish(f, yl, y)


# ----------------------------------------------------------------  5.12 end-to-end flows

def _snapshot(f, x, y, w, items):
    """One local mask, or two side by side. Bit positions always mean ranks 0–4."""
    f.rect(x, y, w, 58, stroke=LINE, fill=SOFT[INK])
    iw = w / len(items)
    for k, (label, vals, changed, c, result, *bad) in enumerate(items):
        ix = x + k * iw
        if k:
            f.line([(ix, y + 10), (ix, y + 48)], LINE)
        f.text(ix + 16, y + 36, label, size=19, bold=True)
        for j, v in enumerate(vals):
            color = RED if bad and j in bad[0] else c if v else MUTED
            bx = ix + 150 + j * 36
            f.rect(bx, y + 13, 32, 32, stroke=c if j in changed else color if v else LINE,
                   fill=SOFT[color] if v else "#f3f4f6", rx=5, sw=3 if j in changed else 1.6)
            f.text(bx + 16, y + 36, str(v), size=19, fill=color, anchor="middle", bold=True)
        f.text(ix + 346, y + 36, result, size=19, bold=True)


def flow(f, y, lanes, rows, *, blocks, highlights, box_w=272, row_h=80):
    """Blocks and highlighted (row, lane) pairs count rows from 1, including snapshots."""
    width = box_w * len(lanes) + 70 * (len(lanes) - 1)
    x = (f.w - width) / 2
    centers = [x + box_w / 2 + i * (box_w + 70) for i in range(len(lanes))]
    top, h = y + 60, row_h - 14
    bottom = top + len(rows) * row_h - 14
    for (name, c), cx in zip(lanes, centers):
        f.box(cx - box_w / 2, y, box_w, 46, name, color=c, fill=SOFT[c], head_size=20)
        f.line([(cx, y + 46), (cx, bottom)], LINE, dash=True)
    for i, row in enumerate(rows):
        yy = top + i * row_h
        if isinstance(row, dict):
            _snapshot(f, x, yy + (h - 58) / 2, width, row["snap"])
            continue
        for lane, action, detail, messages in row:
            c, cx = lanes[lane][1], centers[lane]
            highlight = (i + 1, lane) in highlights
            f.rect(cx - box_w / 2, yy, box_w, h, stroke=c,
                   fill=SOFT[c] if highlight else "#ffffff", sw=2.8 if highlight else 1.8)
            f.text(cx, yy + h / 2 - 4, action, size=20, fill=c if highlight else INK, anchor="middle", bold=True)
            f.text(cx, yy + h / 2 + 20, detail, size=16, fill=MUTED, anchor="middle")
            for dest, label in messages:
                offset = box_w / 2 if dest > lane else -box_w / 2
                src_x, dst_x = cx + offset, centers[dest] - offset
                f.arrow([(src_x, yy + h / 2 + 6), (dst_x, yy + h / 2 + 6)], c)
                f.text((src_x + dst_x) / 2, yy + h / 2 - 4, label, size=16, fill=c, anchor="middle", bold=True)
    for lane, first, last, label, c, level in blocks:
        side = -1 if lane == 0 else 1
        bx = centers[lane] + side * (box_w / 2 + 13 + level * 32)
        y1, y2 = top + (first - 1) * row_h, top + (last - 1) * row_h + h
        f.rect(bx - 4, y1, 8, y2 - y1, stroke=None, fill=c, rx=4)
        f.add(f'<g transform="translate({bx + side * 17} {(y1 + y2) / 2}) rotate(-90)">')
        f.text(0, 6, label, size=17, fill=c, anchor="middle", bold=True)
        f.add('</g>')
    return bottom


def fig_flow_fault():
    f = Fig("pgc_flow_fault", 1120, 100, "② 故障 → ③ 摘除：两次都是 6，为什么要重算？",
            "容量 5，rank 0–3 各出 1、2、3、4。rank 3 突然退出，rank 0–2 按旧表发起 all_reduce。这是默认模式的一种可能时序。")
    lanes = [("rank 0 · Worker", GREEN), ("rank 0 · Agent", BLUE), ("全局裁决 · Coordinator", INK)]
    y = flow(f, 110, lanes, [
        {"snap": [("① 四人正常", [1, 1, 1, 1, 0], (), GREEN, "SUM = 10"),
                  ("② rank 3 退出", [1, 1, 1, 1, 0], (), GREEN, "仍在旧表", (3,))]},
        [(0, "到 rank 3 的传输失败", "跳过它，记下失败提示", [(1, "失败")]),
         (1, "上报链路 0 → 3 不通", "reportLinkEvent", [(2, "报告")]),
         (2, "开启对账窗口", "收集其他成员的报告", [])],
        [(0, "停下来等裁决", "syncAfterFailure", [(1, "sync")]),
         (1, "转发同步请求", "可捎带未确认的链路报告", [(2, "请求")]),
         (2, "暂存请求，先不回复", "handleSyncAfterFailure", [])],
        [(2, "心跳超时，摘除 rank 3", "已离线 Offline，组内 Inactive", [(1, "新视图")]),
         (1, "本地换成三人表", "applyGroupState", [])],
        {"snap": [("rank 0 本地", [1, 1, 1, 0, 0], (3,), BLUE, "表已换好，故障任务还在等 sync 回复")]},
        [(2, "窗口到期，回复视图", "resolvePendingSyncs", [(1, "回复")]),
         (1, "确认本地已换表", "同一版本不重复应用", [(0, "返回")]),
         (0, "释放任务槽，放行求和", "按三人表算，恰好得到 6", [])],
    ], highlights={(4, 1), (6, 0)},
       blocks=[(0, 2, 6, "故障任务未完成", GREEN, 1), (0, 3, 6, "Worker 阻塞在 sync", BLUE, 0)])
    f.text(82, y + 32, "默认 sync 成功只保证本地已应用裁决视图或更新版本，不等其他成员换表。", size=18, bold=True)
    f.box(82, y + 50, 468, 82, "② 首次得到的 6 作废", ["传输失败 · local_success = False"],
          color=RED, fill=SOFT[RED], head_size=23, line_size=17)
    f.box(570, y + 50, 468, 82, "③ 三人重新求和，6 有效", ["1 + 2 + 3 = 6 · local_success = True"],
          color=GREEN, fill=SOFT[GREEN], head_size=23, line_size=17)

    y += 176
    f.text(82, y, "两个 30 s 独立计时，先后不固定（本例最后心跳更早）", size=20, bold=True)
    for bx, start_label, timer, end_label, c in [
        (300, "rank 3 最后一次心跳", "心跳超时 · 30 s", "判离线，摘除 rank 3", GREEN),
        (426, "首次负面链路报告到达", "对账窗口 · 默认 30 s", "关窗，回复 sync", BLUE),
    ]:
        y += 46
        f.text(bx - 14, y, start_label, size=17, anchor="end")
        f.rect(bx, y - 23, 404, 34, stroke=c, fill=SOFT[c], rx=6)
        f.text(bx + 202, y, timer, size=17, fill=c, anchor="middle", bold=True)
        f.text(bx + 418, y, end_label, size=17)
    finish(f, y + 12)


def fig_flow_join():
    f = Fig("pgc_flow_join", 1120, 100, "⑤ 扩容：rank 4 什么时候能和老成员一起算出 15？",
            "④ 新进程替换 rank 3 后，四人求和回到 10。现在 rank 4 占最后一个预留位，容量仍是 5。")
    lanes = [("rank 4 · 新人", BLUE), ("全局裁决 · Coordinator", INK), ("rank 0–3 · 老成员", GREEN)]
    y = flow(f, 110, lanes, [
        [(0, "在预留位登记", "registerGroup", [(1, "登记")]),
         (1, "记为未激活", "rank 4 · Inactive", [(2, "视图")]),
         (2, "仍按四人求和", "登记后，提案可与 join 并发", [])],
        [(0, "发布缓冲区地址", "publishLocalEndpoint", [(1, "端点")]),
         (1, "保存新人的端点", "handlePublishEndpoint", [])],
        {"snap": [("rank 4", [0, 0, 0, 0, 1], (4,), BLUE, "预热 = 5"),
                  ("rank 0–3", [1, 1, 1, 1, 0], (), GREEN, "老组 = 10")]},
        [(0, "排空任务，声明就绪", "joinGroup · Quiescing", [(1, "就绪")]),
         (1, "提案先到就排队", "准入超时 20 s", []),
         (2, "rank 0 提议激活 rank 4", "activateRanks([4])", [(1, "提案")])],
        [(0, "等待激活，最多 300 s", "waitUntilRankActive", []),
         (1, "核对五人的入组条件", "已就绪、端点齐、健康且互通", [])],
        [(0, "启用五人表", "applyGroupState", []),
         (1, "批准 rank 4 加入", "rank 4 · Active", [(0, "新视图"), (2, "新视图")]),
         (2, "各自启用五人表", "applyGroupState", [])],
        [(0, "join 可以返回", "本地已换表，不等其他人", [(1, "ACK")]),
         (1, "等待五份回执", "ACK 超时 20 s（准入起算）", []),
         (2, "唤醒本地等待者", "再各回一份 ACK", [(1, "ACK")])],
        [(1, "五份回执已收齐", "commitBarrier", [(2, "Applied")]),
         (2, "激活调用返回", "rank 0 确认五人都已换表", [])],
        {"snap": [("⑤ 五人求和", [1, 1, 1, 1, 1], (4,), GREEN, "10 + 5 = 15"),
                  ("⑥ 停用 rank 4", [1, 1, 1, 1, 0], (4,), BLUE, "回到 10")]},
    ], highlights={(7, 0), (8, 2)},
       blocks=[(0, 4, 7, "join 阻塞", BLUE, 0), (2, 4, 8, "rank 0 等提案结果", GREEN, 0)])
    finish(f, y)


FIGS = [fig_create, fig_communicator, fig_apply, fig_group_meta, fig_worker, fig_p2p,
        fig_link_manager, fig_agent_host, fig_coordinator_host, fig_healthy_set, fig_world_vs_group, fig_epochs,
        fig_flow_fault, fig_flow_join, fig_demos]

if __name__ == "__main__":
    for fn in FIGS:
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgc_*.svg"))))
