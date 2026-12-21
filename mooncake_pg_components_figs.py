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


# ---------------------------------------------------------------- chapter opening: the two experiments

def fig_demos():
    f = Fig("pgc_demos", W, 100, "两个可以实跑的实验",
            "前面的图都不依赖它们；这里是实跑结果，用来对照。")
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
    f.box(x, 346, 310, 70, "第一次：6", ["约 30.7 s，local_success = False"], color=RED, fill=SOFT[RED], head_size=14,
          line_size=13)
    f.arrow([(x + 310, 381), (x + 340, 381)], MUTED)
    f.box(x + 340, 346, 310, 70, "第二次：6", ["成员表 [1,1,1,0,0]，epoch 3"], color=GREEN, fill=SOFT[GREEN], head_size=14,
          line_size=13)
    finish(f, 440)


# ---------------------------------------------------------------- 5.2 creation

def fig_create():
    f = start("pgc_create", "Context 和 Communicator 是怎么建起来的",
              "Context 每个 world 一个（PyTorch 下每进程一个），装所有组共用的东西；Communicator 每组一个，建它的时候才真正“进组”。")
    sc = 0.42
    y = filemap(f, 160, "torch/src/pg_py.cpp（PyTorch 入口）", 403, [
        (31, 42, "进程级单例 g_ctx", MUTED),
        (45, 83, "initControlPlane()：下面三步", GREEN),
        (84, 110, "createMooncakeBackend()、注册后端", GREEN),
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
    f.box(x, y, 300, 62, "① initialize", ["起 Transfer Engine、LinkManager"], color=GREEN, fill=SOFT[GREEN], head_size=15,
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
    y = note(f, x, y, "PyTorch 把这三步包在 call_once 里，所以一个进程只属于一个 world；C API 没有这个限制。")

    y = head(f, x, y + 26, 2, "Communicator：四个阶段，最后一段会阻塞")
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
        ("都健康", ["已注册，心跳没超时"], GREEN),
        ("两两互通", ["链路矩阵全是 1"], GREEN),
        ("都公布了地址", ["publishLocalEndpoint"], GREEN),
        ("都回执了一轮视图", ["数据面已按视图改好"], GREEN),
    ], 196, h=56, gap=15, head_size=14, line_size=12) + 28
    y = warn(f, x, y, "创始成员缺一个，先到的就卡在“等组就绪”，最多 300 s。")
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
    y = head(f, x, 166, 1, "位置：数据面只认 TransferGroupMeta")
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

    y = head(f, x, y, 2, "三个模式（第三行：此时 all_reduce 的范围）")
    y += 26
    bw3, g3 = 264, 19
    f.arrow([(x + 2 * (bw3 + g3) + 60, y), (x + 2 * (bw3 + g3) + 60, y - 18), (x + bw3 + g3 + 200, y - 18),
             (x + bw3 + g3 + 200, y)], ORANGE)
    f.text(x + bw3 + g3 + 300, y - 24, "被摘后原位接回：再调 joinGroup", size=12, fill=ORANGE, anchor="middle")
    y0 = y
    y = chain(f, x, y, [
        ("Isolated", ["刚建好，成员表 = 只有自己", "all_reduce 只算自己"], MUTED),
        ("Quiescing", ["调了 joinGroup：拒绝新操作，排空", "调用方阻塞在 join"], ORANGE),
        ("Normal", ["视图里自己是 Active，成员表照抄", "all_reduce 算全组"], GREEN),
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
        ("点对点", "只要求组注册成功；被摘除的 rank 仍可点对点", INK),
    ]:
        f.text(x, y, a, size=14, bold=True)
        f.text(x + 130, y, b, size=14, fill=c)
        y += 24
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.5 the three counters

def fig_counters():
    f = start("pgc_counters", "三个计数器：双缓冲和同步标志靠什么对齐",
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
    yl = y

    x = RX
    y = head(f, x, 166, 1, "一半缓冲区里有什么：数据区 + 两组标志")
    f.rect(x, y - 6, RW, 150, stroke=LINE, fill="#f9fafb", rx=8)
    f.text(x + 12, y + 16, "前半块（rank 1 的接收侧，4 个座位）", size=14, bold=True)
    lab_w, cw_, cg = 120, 168, 6
    rows_ = [
        ("数据区", BLUE, ["rank 0 的数据", "rank 1 的数据", "rank 2 的数据", "空座位"]),
        ("标志组 0", ORANGE, ["rank 0 的 flag", "rank 1 的 flag", "rank 2 的 flag", "空"]),
        ("标志组 1", ORANGE, ["rank 0 的 flag", "rank 1 的 flag", "rank 2 的 flag", "空"]),
    ]
    for r, (name, c, vals) in enumerate(rows_):
        yy = y + 30 + r * 36
        f.text(x + 12, yy + 20, name, size=13, fill=c, bold=True)
        for k, v in enumerate(vals):
            empty = k == 3
            f.rect(x + lab_w + k * (cw_ + cg), yy, cw_, 30, stroke=LINE if empty else c,
                   fill="#f3f4f6" if empty else SOFT[c], rx=5)
            f.text(x + lab_w + k * (cw_ + cg) + cw_ / 2, yy + 20, v, size=13, fill=MUTED if empty else c,
                   anchor="middle")
    y += 162
    f.text(x, y, "后半块结构相同。每个座位在每组里有一个 flag，只由那个座位的 rank 来写。", size=14)
    y += 30
    f.text(x, y + 20, "一个 flag", size=14, fill=ORANGE, bold=True)
    f.text(x, y + 38, "16 字节，两个字", size=12, fill=MUTED)
    for k, half in enumerate(("前半块", "后半块")):
        wx = x + lab_w + k * 356
        f.rect(wx, y, 150, 30, stroke=ORANGE, fill=SOFT[ORANGE], rx=5)
        f.text(wx + 75, y + 20, "tag（32 位）", size=13, fill=ORANGE, anchor="middle", bold=True)
        f.rect(wx + 154, y, 190, 30, stroke=GREEN, fill=SOFT[GREEN], rx=5)
        f.text(wx + 249, y + 20, f"发送方{half}的已读计数", size=13, fill=GREEN, anchor="middle")
        f.text(wx, y + 48, f"字 {k}", size=12, fill=MUTED)
    y += 72
    f.text(x, y + 20, "tag", size=14, fill=ORANGE, bold=True)
    for k, (t, wd) in enumerate((("发送方进程代数的低 8 位", 250), ("轮次号（23 位）", 300), ("有效位 = 1", 140))):
        tx = x + lab_w + sum((250, 300, 140)[:k]) + k * 6
        f.rect(tx, y, wd, 30, stroke=ORANGE, fill="#ffffff", rx=5)
        f.text(tx + wd / 2, y + 20, t, size=13, fill=ORANGE, anchor="middle")
    y += 52
    y = note(f, x, y, "轮次号从 0 数起：这半块的偶数轮用标志组 0，奇数轮用标志组 1。等标志 = 等本轮那一组里每个活跃 rank 的 flag 都带上本轮的轮次号。")

    y = head(f, x, y + 26, 2, "三个计数器")
    for dx, h in ((0, "计数器"), (170, "回答的问题"), (500, "什么时候加 1")):
        f.text(x + dx, y, h, size=13, fill=MUTED)
    for name, c, q, inc in [
        ("taskCount", BLUE, "这一片用哪半块（看奇偶）", "每提交一片"),
        ("bufferHalfRuns[2]", ORANGE, "这半块第几轮：用哪组标志、标志编几号", "Worker 线程开始处理一片"),
        ("halfReads[2]", GREEN, "这半块我读完了几轮：别人能否覆盖", "归约拷出完成后"),
    ]:
        y += 26
        f.text(x, y, name, size=14, fill=c, bold=True)
        f.text(x + 170, y, q, size=14)
        f.text(x + 500, y, inc, size=14)
    y = note(f, x, y + 32, "收发双方没有握手，各数各的：taskCount 和 bufferHalfRuns 必须全组一致，halfReads 放在注册内存里供对端读。")

    y = head(f, x, y + 26, 3, "例子：rank 0 是老成员，rank 1 是登记了但还没激活的新人")
    hx = (0, 330, 590)
    f.text(x + hx[0], y, "操作（方括号 = [前半块, 后半块]）", size=13, fill=MUTED)
    f.text(x + hx[1], y, "rank 0：taskCount / 轮次 / 已读", size=13, fill=GREEN, bold=True)
    f.text(x + hx[2], y, "rank 1：taskCount / 轮次 / 已读", size=13, fill=PURPLE, bold=True)
    for op, b, xv, hl in [
        ("rank 0 建组", "0 / [0,0] / [0,0]", "", False),
        ("rank 0 all_reduce（前半块）", "1 / [1,0] / [1,0]", "", False),
        ("rank 1 登记进组，未激活", "", "0 / [0,0] / [0,0]", False),
        ("rank 1 all_reduce（前半块，只算自己）", "", "1 / [1,0] / [1,0]", False),
        ("rank 0 all_reduce（后半块）", "2 / [1,1] / [1,1]", "", False),
        ("rank 1 被激活之前", "2 / [1,1] / [1,1]", "1 / [1,0] / [1,0]", True),
    ]:
        y += 26
        if hl:
            f.rect(x - 8, y - 18, RW + 8, 26, stroke=None, fill=SOFT[RED], rx=4)
        f.text(x + hx[0], y, op, size=14, bold=hl)
        f.text(x + hx[1], y, b, size=14, bold=hl)
        f.text(x + hx[2], y, xv, size=14, bold=hl)

    y = note(f, x, y + 34, "两个 rank 各数各的，数出来不一样。rank 1 被激活后会怎样、源码怎么处理，见 5.6。")
    y = para(f, x, y, "数值按上游源码推算，没有在运行时打印核对。", fill=MUTED)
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
    y = head(f, x, 166, 1, "只改成员表不够：两个 rank 的计数器对不上")
    f.text(x, y, "rank 1 被批准加入 rank 0 的组。激活视图到达之前（数值来自 5.5）：", size=14)
    y += 14
    f.text(x, y + 22, "成员表", size=13, fill=MUTED)
    f.text(x + 52, y + 22, "rank 0", size=13, fill=GREEN, bold=True)
    cells(f, x + 98, y, [1, 0], GREEN)
    f.text(x + 186, y + 22, "rank 1", size=13, bold=True)
    cells(f, x + 232, y, [0, 1], INK)
    f.text(x + 330, y + 22, "计数器", size=13, fill=MUTED)
    f.text(x + 384, y + 14, "rank 0：taskCount 2，轮次 前 1 · 后 1", size=13, fill=GREEN, bold=True)
    f.text(x + 384, y + 34, "rank 1：taskCount 1，轮次 前 1 · 后 0", size=13, bold=True)
    y += 66
    f.text(x, y, "激活之后两个 rank 各自往哪半块写、标志带几号（taskCount 的奇偶选半块，那半块的轮次就是标志编号）：", size=14)
    y += 26
    c1, c2 = x + 160, x + 500
    for cx_, t in ((c1, "激活后第 1 次 all_reduce"), (c2, "第 2 次")):
        f.text(cx_, y, t, size=13, fill=MUTED)
        f.text(cx_ + 59, y + 18, "rank 0", size=12, fill=MUTED, anchor="middle")
        f.text(cx_ + 183, y + 18, "rank 1", size=12, fill=MUTED, anchor="middle")
    y += 28

    def chip(cx_, yy, half, run):
        c = BLUE if half == "前半" else ORANGE
        f.rect(cx_, yy, 118, 28, stroke=c, fill=SOFT[c], rx=6)
        f.text(cx_ + 59, yy + 19, f"{half} · {run} 号", size=12, fill=c, anchor="middle", bold=True)

    def pair(cx_, yy, a_, b_):
        chip(cx_, yy, *a_)
        chip(cx_ + 124, yy, *b_)
        ok = a_ == b_
        f.text(cx_ + 250, yy + 19, "一致" if ok else "对不上", size=13, fill=GREEN if ok else RED, bold=True)

    for label, c, first, second in [
        ("都不清", RED, (("前半", 1), ("后半", 0)), None),
        ("只清 taskCount", RED, (("前半", 1), ("前半", 1)), (("后半", 1), ("后半", 0))),
        ("两个都清（源码）", GREEN, (("前半", 0), ("前半", 0)), (("后半", 0), ("后半", 0))),
    ]:
        f.rect(x, y, 146, 28, stroke=c, fill=SOFT[c], rx=6)
        f.text(x + 73, y + 19, label, size=13, fill=c, anchor="middle", bold=True)
        pair(c1, y, *first)
        if second:
            pair(c2, y, *second)
        else:
            f.text(c2, y + 19, "第 1 次就互相等不到，卡死", size=13, fill=RED)
        y += 38
    y += 22
    y = note(f, x, y, "对不上 = 我写的半块或编号不是对方在等的，对方又活着，所以不会判失败，一直等下去。")
    y = note(f, x, y, "已读计数不清零：rank 0 归零前把旧轮次（前 1 · 后 1）交接给 rank 1，rank 1 读到 rank 0 的已读计数不小于它才开始写。")

    y = head(f, x, y + 26, 2, "轮次计数的规则：加入归零，离开不归零")
    f.text(x, y + 20, "加入", size=14, fill=GREEN, bold=True)
    f.box(x + 50, y, 170, 30, "rank 0：前 1 · 后 1", color=MUTED, head_size=13)
    f.box(x + 230, y, 170, 30, "rank 1：前 1 · 后 0", color=MUTED, head_size=13)
    f.arrow([(x + 400, y + 15), (x + 450, y + 15)], GREEN)
    f.box(x + 450, y, 150, 30, "都是 前 0 · 后 0", color=GREEN, fill=SOFT[GREEN], head_size=13)
    f.text(x + 612, y + 20, "全组在同一版视图上一起归零", size=13)
    y += 42
    f.text(x, y + 20, "离开", size=14, fill=RED, bold=True)
    f.box(x + 50, y, 170, 30, "rank 0：前 8 · 后 7", color=MUTED, head_size=13)
    f.box(x + 230, y, 170, 30, "rank 1：前 7 · 后 7", color=MUTED, head_size=13)
    f.arrow([(x + 400, y + 15), (x + 450, y + 15)], MUTED)
    f.box(x + 450, y, 150, 30, "保持不动", color=MUTED, head_size=13)
    f.text(x + 612, y + 20, "rank 3 被摘，幸存者不归零", size=13)
    y += 58
    y = note(f, x, y, "摘除 rank 3 的视图到达时，rank 0 已经开始了下一片，rank 1 还没有（差的这一轮马上会补上）。这时各自归零，反而一个从 0 数、一个从 1 数。")
    y = note(f, x, y, "taskCount 不同：成员表或模式一变就清零，加入和离开都清。")

    y = head(f, x, y + 26, 3, "成员表：同一份视图，不同模式写出不同结果")
    f.rect(x, y, 380, 96, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(x + 14, y + 26, "GroupView（rank 1 登记后、激活前）", size=15, fill=ORANGE, bold=True)
    f.text(x + 14, y + 52, "rank_order = [0, 1]", size=13)
    f.text(x + 14, y + 76, "members：rank 0 = Active，rank 1 = Inactive", size=13)
    f.arrow([(x + 380, y + 28), (x + 470, y + 28)], GREEN)
    f.arrow([(x + 380, y + 70), (x + 470, y + 90)], MUTED)
    f.text(x + 480, y + 14, "rank 0：Normal", size=13, fill=GREEN, bold=True)
    cells(f, x + 480, y + 22, [1, 0], GREEN)
    f.text(x + 580, y + 43, "照抄视图", size=13)
    f.text(x + 480, y + 78, "rank 1：Isolated", size=13, bold=True)
    cells(f, x + 480, y + 86, [0, 1], INK)
    f.text(x + 580, y + 107, "不看视图，只有自己", size=13)
    y += 146
    y = note(f, x, y, "视图里自己是 Active 才进 Normal；否则模式不变，Isolated 和 Quiescing 的成员表固定为“只有自己”。")

    y = head(f, x, y + 26, 4, "发布顺序：数据在前，epoch 和模式在后")
    y = chain(f, x, y, [
        ("成员表", [], GREEN), ("地址、rank 状态", [], BLUE), ("activeSize", [], GREEN),
        ("镜像数组", [], MUTED), ("epoch", [], PURPLE), ("模式", [], PURPLE),
    ], 125, h=38, gap=16, head_size=13) + 28
    y = note(f, x, y, "函数不加锁。看到新 epoch 的线程应当读到完整的新成员表；模式一变成 Normal，checkOpState 就放行全组通信。")
    finish(f, yl, y)


# ---------------------------------------------------------------- 5.4 TransferGroupMeta

def fig_group_meta():
    f = start("pgc_group_meta", "TransferGroupMeta：控制面和数据面共享的那块状态",
              "每组 1 个，没有方法，只是一块内存。控制面写成员，数据面读成员、给计数加 1；计数归零由控制面做。")
    y = filemap(f, 160, "include/mooncake_worker.cuh:181–261", 81, [
        (182, 189, "我是谁、座位表多大、rank_order", MUTED),
        (190, 222, "三个计数器：数据面加 1，控制面归零", RED),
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
    for i, t in enumerate(("activeRanks[]   成员表", "segmentIDs[]   对端地址", "rankEpochs[]   对端是第几代进程",
                           "epoch、模式", "taskCount、bufferHalfRuns[2]", "halfReads[2]、失败提示数组")):
        f.text(x + 306, y + 48 + i * 24, t, size=13)
    f.arrow([(x + 210, y + 41), (x + 290, y + 41)], BLUE)
    readers = [("Worker 线程", "读成员表，写轮次和已读计数"), ("应用线程", "checkOpState：发操作前查"),
               ("P2P 收发线程", "读地址和 epoch")]
    for i, (a, b) in enumerate(readers):
        yy = y - 6 + i * 62
        f.box(x + 620, yy, 210, 54, a, [b], color=GREEN, fill=SOFT[GREEN], head_size=14, line_size=12)
        f.arrow([(x + 620, yy + 27), (x + 540, yy + 27)], GREEN, dash=True)
    f.text(x, y + 112, "Communicator、P2PProxy：", size=13, fill=MUTED)
    f.text(x, y + 134, "shared_ptr", size=13, fill=MUTED)
    f.text(x, y + 156, "Worker 任务槽：裸指针", size=13, fill=MUTED)
    y += 204
    y = note(f, x, y, "不发消息、不拷贝：控制面改的就是数据面正在读的内存。例：rank 3 被摘，成员表里它那位一清零，卡住的 all_reduce 就只算剩下的 rank。")
    y = warn(f, x, y + 2, "部分字段非原子；发布顺序不等于线程同步（见 5.13）。")

    y = head(f, x, y + 26, 2, "数组有两种下标：组内 rank 和 global rank")
    f.text(x, y, "例：world 里有 global rank 0–7；这个组容量 4，成员是 global rank 2、5、7，它们在组里是 rank 0、1、2。", size=14)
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
    row(y, "rank_order[]", "组内 rank → global rank", [2, 5, 7, "空"], PURPLE, hot=(0, 1, 2))
    y += 48
    row(y, "activeRanks[]", "这个座位在不在组里", [1, 1, 1, 0], GREEN, hot=(0, 1, 2))
    f.text(x0 + 4 * (cw + gap) + 16, y + 20, "同样按组内 rank：segmentIDs[]、segmentInfos[]、失败提示数组", size=13)
    y += 62
    index(y, 8, "下标 = global rank")
    y += 8
    row(y, "rankEpochs[]", "这个进程是第几代", [1, 1, 1, 1, 1, 2, 1, 1], BLUE, hot=(2, 5, 7))
    f.text(x0 + 8 * (cw + gap) + 16, y + 20, "同样按 global rank：rankStates[]", size=13)
    y += 60
    y = note(f, x, y, "查“组内 rank 1 的进程换过没有”：先查 rank_order[1] = 5，再查 rankEpochs[5] = 2（换过一次）。")
    y = note(f, x, y, "成员是组的事，所以按组内 rank 存；健康状态和进程代数是进程的事，和它在哪个组、坐第几个座位无关，所以按 global rank 存。")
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
    y = head(f, x, 166, 1, "数据怎么传（2 个 rank 的 all_reduce；大张量切成片，这里看一片）")
    for i, name in enumerate(("rank 0 的接收缓冲区（一半）", "rank 1 的接收缓冲区（一半）")):
        xx = x + i * 430
        f.text(xx, y + 12, name, size=14, bold=True)
        f.rect(xx, y + 22, 190, 40, stroke=BLUE, fill=SOFT[BLUE], rx=6)
        f.text(xx + 95, y + 47, "rank 0 的数据", size=13, fill=BLUE, anchor="middle")
        f.rect(xx + 196, y + 22, 190, 40, stroke=GREEN, fill=SOFT[GREEN], rx=6)
        f.text(xx + 291, y + 47, "rank 1 的数据", size=13, fill=GREEN, anchor="middle")
    y += 84
    y = chain(f, x, y, [
        ("① 写数据", ["写进每个成员（含自己）", "缓冲区里自己那格"], BLUE),
        ("② 写标志 = 写入完成通知", ["16 字节，带轮次号", "发给每个成员"], ORANGE),
        ("③ 归约", ["收齐标志后算进用户缓冲区", "已读计数加 1"], GREEN),
    ], 264, h=78, gap=19, head_size=15, line_size=13) + 28
    y = note(f, x, y, "单向 WRITE，被写的一方收不到任何通知，所以数据之后要再写一个标志。")
    f.text(x, y + 10, "一个任务槽装一片；Worker 线程轮流推进 4 个槽，每个槽走这几个状态：", size=14)
    y += 24
    states = [("IDLE", "空闲，取任务", MUTED), ("AWAITING_READERS", "等对端读完上一片，然后 ①", BLUE),
              ("TRANSFERRED_1", "数据写完，做 ②", ORANGE), ("SIGNALED_1", "等齐所有人的标志", ORANGE),
              ("收尾", "做 ③，上报失败", GREEN)]
    sw_, sg = 152, 17
    for k, (nm, ds, c) in enumerate(states):
        sx = x + k * (sw_ + sg)
        f.box(sx, y, sw_, 50, nm, [ds], color=c, fill="#ffffff", head_size=12, line_size=11)
        if k:
            f.arrow([(sx - sg, y + 25), (sx, y + 25)], MUTED)
    y += 74
    y = sub(f, x, y + 8, "传输失败处理")
    y = note(f, x, y, "标记该 rank、跳过、其余照常；失败的 rank 写进失败提示数组并上报 Agent，由 Coordinator 决定摘谁。")
    y = warn(f, x, y, "传输失败不会让集合通信返回错误；对端活着但卡住不算失败，会一直等。")

    y = head(f, x, y + 26, 2, "缓冲区反复用：怎么不盖掉对端还没读的数据")
    f.text(x, y, "看 rank 1 的接收缓冲区。它分前后两半，rank 0 一片接一片往里写，rank 1 一片接一片往外读。", size=14)
    y += 18
    fw, fg, fh = 195, 16, 214
    frames = [
        ("① 写第 0 片", INK, 0, ("片 0", BLUE), ("空", MUTED), None,
         ["数据写进前半"], INK),
        ("② 写第 1 片", INK, 1, ("片 0", GREEN), ("片 1", BLUE), 0,
         ["前半还在读，新数据写后半，", "读和写不冲突"], INK),
        ("③ 写第 2 片：直接写", RED, 0, ("片 2 盖住片 0", RED), ("片 1", GREEN), 1,
         ["片 0 没读完就被盖掉：", "结果算错，而且不报错"], RED),
        ("④ 写第 2 片：实际做法", GREEN, 0, ("片 0 已读完", MUTED), ("片 1", GREEN), 1,
         ["先等 rank 1 前半的已读计数", "涨到 1，再写"], INK),
    ]
    for i, (title, tc, wr, front, back, rd, cap, cc) in enumerate(frames):
        fx = x + i * (fw + fg)
        f.rect(fx, y, fw, fh, stroke=tc if tc != INK else LINE, fill="#ffffff", rx=10)
        f.text(fx + 10, y + 22, title, size=14, fill=tc, bold=True)
        for k, (name, (t, c)) in enumerate((("前半", front), ("后半", back))):
            hx = fx + 8 + k * 91
            cxm = hx + 44
            f.rect(hx, y + 76, 88, 50, stroke=c if c != MUTED else LINE, fill=SOFT[c] if c != MUTED else "#f3f4f6", rx=6)
            f.text(cxm, y + 94, name, size=11, fill=MUTED, anchor="middle")
            f.text(cxm, y + 115, t, size=12 if len(t) > 4 else 14, fill=c, anchor="middle", bold=c != MUTED)
            if wr == k:
                wc = RED if tc == RED else BLUE
                wait = tc == GREEN
                f.text(cxm, y + 46, "rank 0 先等，再写" if wait else "rank 0 写", size=12, fill=wc, anchor="middle")
                f.arrow([(cxm, y + 52), (cxm, y + 74)], wc, dash=wait)
            if rd == k:
                f.arrow([(cxm, y + 128), (cxm, y + 150)], GREEN)
                f.text(cxm, y + 166, "rank 1 读", size=12, fill=GREEN, anchor="middle")
        for j, t in enumerate(cap):
            f.text(fx + 10, y + 188 + j * 18, t, size=12, fill=cc)
    y += fh + 26
    y = note(f, x, y, "已读计数：rank 1 每读完一片，把那一半的计数加 1。rank 0 先看 rank 1 的标志里顺带带回的计数，不够新才专门 READ；等的时候任务槽处在 AWAITING_READERS 状态。")

    y = sub(f, x, y + 8, "上一片没参加的 rank 2，也要等")
    f.text(x, y, "格子起点 = 组内 rank × 这一片的大小，片的大小会变。同一半缓冲区里（数字是示意）：", size=14)
    y += 22
    cw = 46
    for row, (label, spans) in enumerate([
        ("上一片：每人 6 个元素", [(0, 6, "rank 0", BLUE), (6, 6, "rank 1", GREEN)]),
        ("这一片：每人 4 个元素", [(0, 4, "rank 0", BLUE), (4, 4, "rank 1", GREEN), (8, 4, "rank 2", RED)]),
    ]):
        yy = y + row * 58
        f.text(x, yy + 22, label, size=13, bold=True)
        for st, n, name, c in spans:
            f.rect(x + 270 + st * cw, yy, n * cw - 4, 32, stroke=c, fill=SOFT[c], rx=6)
            f.text(x + 270 + st * cw + n * cw / 2 - 2, yy + 21, f"{name}：{st}–{st + n - 1}", size=13, fill=c,
                   anchor="middle", bold=True)
    f.arrow([(x + 270 + 10 * cw, y + 58), (x + 270 + 10 * cw, y + 34)], RED)
    y += 114
    y = warn(f, x, y, "rank 2 的格子 8–11 压在 rank 1 上一片的数据上，所以 rank 2 也得等对端读完上一片。")
    finish(f, yl, y)


# ----------------------------------------------------------------  P2P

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
    y = head(f, x, 166, 1, "A 发一片数据给 B：三次单向 WRITE")
    ax, bx, bw = x, x + 560, 270
    f.rect(ax, y, bw, 250, stroke=PURPLE, fill=SOFT[PURPLE])
    f.text(ax + bw / 2, y + 26, "发方 A", size=16, fill=PURPLE, anchor="middle", bold=True)
    f.rect(bx, y, bw, 250, stroke=BLUE, fill=SOFT[BLUE])
    f.text(bx + bw / 2, y + 26, "收方 B", size=16, fill=BLUE, anchor="middle", bold=True)
    f.box(ax + 16, y + 42, bw - 32, 40, "A 的 credit 区", color=ORANGE, head_size=14)
    f.box(bx + 16, y + 42, bw - 32, 40, "从接收池拿一块", color=BLUE, head_size=14)
    f.arrow([(bx, y + 62), (ax + bw, y + 62)], ORANGE)
    f.text(x + 415, y + 54, "① credit：提供地址、限制流量", size=13, fill=ORANGE, anchor="middle")
    f.box(ax + 16, y + 100, bw - 32, 52, "用户数据 → 发送池的一块", ["本地拷贝"], color=PURPLE, head_size=14,
          line_size=12)
    f.box(bx + 16, y + 100, bw - 32, 52, "接收池的那一块", ["就是①里给出的地址"], color=BLUE, head_size=14, line_size=12)
    f.arrow([(ax + bw, y + 126), (bx, y + 126)], PURPLE)
    f.text(x + 415, y + 118, "② 数据", size=13, fill=PURPLE, anchor="middle")
    f.box(ax + 16, y + 170, bw - 32, 62, "ack 写完，归还发送池的块", ["不等 B 拷出"], color=PURPLE, head_size=14, line_size=12)
    f.box(bx + 16, y + 170, bw - 32, 62, "B 的 ack 区", ["看到后：拷给用户，归还这块"], color=ORANGE, head_size=14,
          line_size=12)
    f.arrow([(ax + bw, y + 190), (bx, y + 190)], ORANGE)
    f.text(x + 415, y + 182, "③ ack：数据已到", size=13, fill=ORANGE, anchor="middle")
    y += 276
    f.text(x, y + 4, "一个 credit 格（64 字节，B 直接写进 A 的内存，A 的线程轮询着读）：", size=14)
    y += 18
    parts = [("头编号", "8 字节", "epoch | 序号", 150, ORANGE), ("接收地址", "8 字节", "B 那一块的地址", 170, BLUE),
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
    y = note(f, x, y, "B 先写中间和尾，最后写头。A 读到“头 = 尾”才用；网卡只写了一半时头尾不等，下一轮再读。ack 格同理，只是没有地址。")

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
    f.text(x, y + 4, "实际做法：两个池，各 8 块 × 16 MiB（组再多也不涨）", size=14, fill=MUTED)
    y += 16
    pool(x, y, "发送池", [("组1 发", PURPLE), ("组2 发", PURPLE)] + [("", MUTED)] * 6)
    f.text(x + 150 + 8 * 60 + 8, y + 20, "收再满也能发", size=12, fill=GREEN)
    y += 40
    pool(x, y, "接收池", [("组1 收", RED)] * 8)
    f.text(x + 150 + 8 * 60 + 8, y + 20, "组 2 的 recv 没块可拿", size=12, fill=RED)
    y += 38
    y = warn(f, x, y + 8, "池是所有组共用的：组 1 的数据迟迟不来（对端慢），占着的块不还，同设备上组 2 的 recv 也跟着等。")

    y = head(f, x, y + 26, 3, "超时：默认 10 秒")
    y += 8
    f.arrow([(x, y + 20), (x + 800, y + 20)], MUTED)
    marks = [(0, "0 s", "开始等 credit 或 ack", INK), (520, "10 s", "还没等到 → 判定这条链路失败", RED)]
    for mx, t, d, c in marks:
        f.line([(x + mx, y + 12), (x + mx, y + 28)], color=c)
        f.text(x + mx, y + 4, t, size=13, fill=c, bold=True)
        f.text(x + mx, y + 46, d, size=12, fill=c)
    y += 66
    y = chain(f, x, y, [
        ("① 置失败提示", ["失败提示数组里对端那位 = 1"], RED),
        ("② 清队列", ["与该对端的收发任务全部结束"], ORANGE),
        ("③ 报给 Agent", ["链路失败 → Coordinator 决定摘谁"], BLUE),
    ], 264, h=62, gap=19, head_size=14, line_size=12)
    y += 22
    y = warn(f, x, y, "被清掉的操作照常“完成”，不抛错。")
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
    y = head(f, x, 166, 1, "握手：rank 号大的一方写，小的一方等")
    f.rect(x, y, 380, 150, stroke=BLUE, fill=SOFT[BLUE])
    f.text(x + 14, y + 26, "rank 1（号小）", size=15, fill=BLUE, bold=True)
    f.text(x + 14, y + 52, "签到表：每个 global rank 一格 int32", size=13)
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
    y = note(f, x, y, "一次真实写入证明链路可用，两边都能确认；方向按 rank 号固定，避免双方同时发起（源码注释）。")
    f.text(x, y + 6, "每个对端一条链路，各有一个状态（轮询线程推进）：", size=14)
    y += 22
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
    f.arrow([(x + 755, y + 92), (x + 755, y + 150), (x + 75, y + 150), (x + 75, y + 92)], RED, dash=True)
    f.text(x + 415, y + 168, "写失败、超时、或 Agent 下令拆链路 → 回 Idle，等 1 s 再试，每次翻倍，最多 10 s", size=12, fill=RED,
           anchor="middle")
    y += 196

    y = head(f, x, y + 26, 2, "断链之后：发现、决定、重连分属三方")
    cols = [("数据面发现", ["Worker、P2PProxy", "传输失败 → 报给 Agent"], RED),
            ("Agent 决定", ["对端 Offline：停止重连", "对端换了进程：按新地址重连"], BLUE),
            ("LinkManager 重连", ["轮询线程退避重试", "1 s 起，最多 10 s"], GREEN)]
    for i, (h, ls, c) in enumerate(cols):
        f.box(x + i * 283, y, 264, 76, h, ls, color=c, fill=SOFT[c], head_size=15, line_size=13)
        if i:
            f.arrow([(x + i * 283 - 19, y + 38), (x + i * 283, y + 38)], MUTED)
    y += 104
    y = note(f, x, y, "LinkManager 只报“通了”，从不报“断了”：摘不摘由 Coordinator 裁决，它也不判断死因。")
    y = warn(f, x, y, "拆链路之后仍会自动重连，要彻底不连得另下“停止重连”。")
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
    f.text(x + 14, y + 24, "一个 Context（一个 world）", size=13, fill=MUTED)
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
    y = note(f, x, y, "“进程是否活着、链路是否通”是进程的事，只存一份；每个组只留一个 Communicator 接收自己那个组的视图。")

    y = head(f, x, y + 26, 2, "收到新视图：先更新数据面，再唤醒等待者，最后回执")
    y = chain(f, x, y, [
        ("① 刷新链路", ["地址变了的对端"], MUTED),
        ("② 改数据面", ["applyGroupState"], GREEN),
        ("③ 唤醒 join", ["等“我被激活”的"], PURPLE),
        ("④ 唤醒建组", ["等“组就绪”的"], PURPLE),
        ("⑤ 换地址句柄", ["① 里对端的 segment ID"], MUTED),
        ("⑥ 回执", ["告诉 Coordinator"], ORANGE),
    ], 127, h=56, gap=13, head_size=13, line_size=11) + 28
    y = note(f, x, y, "所以 Coordinator 收齐回执时，每个 rank 的数据面都已经换好。")

    y = head(f, x, y + 26, 3, "单线程执行：状态机的输入排进一个队列")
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
    y = note(f, x, y, "状态机不碰网络和线程，所以不需要锁。提案、join、sync 的同步 RPC 在调用方线程上发，不占执行线程。")
    y = warn(f, x, y, "心跳每秒一次，失败被直接忽略（agent_host.cpp:711）：Coordinator 挂掉，Agent 不会察觉。")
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
        ("rank 0", [1, 1, 1, 0], "已发现"),
        ("rank 1", [1, 1, 1, 0], "已发现"),
        ("rank 2", [1, 1, 1, 1], "还没发现，仍在等 rank 3"),
    ]):
        cells(f, x + 70, y + i * 36, vals, GREEN if vals[3] == 0 else RED, label=who)
        f.text(x + 260, y + i * 36 + 21, txt, size=13, fill=RED if vals[3] else INK)
    y += 128
    y = note(f, x, y, "所以各 rank 只上报链路情况，成员表由 Coordinator 一个人算，带递增的 epoch 发给所有人。")

    y = head(f, x, y + 26, 2, "对账窗口：第一份失败报告不摘人")
    bar_y = y + 34
    f.line([(x + 20, bar_y), (x + 800, bar_y)], MUTED, sw=3)
    marks = [(20, "第一份失败报告", "开窗口", RED), (230, "rank 1 的报告", "只记下", MUTED),
             (440, "rank 2 的报告", "只记下", MUTED), (800, "窗口到期（默认 30 s）", "算一次，发一次", GREEN)]
    for dx, a, b, c in marks:
        f.add(f'<circle cx="{x + dx}" cy="{bar_y}" r="7" fill="{c}"/>')
        anchor = "end" if dx == 800 else "start"
        f.text(x + dx, bar_y - 16, a, size=13, fill=c, anchor=anchor, bold=True)
        f.text(x + dx, bar_y + 26, b, size=13, anchor=anchor)
    y = bar_y + 58
    y = note(f, x, y, "一份“0 到 3 不通”分不清谁坏，报告又是陆续到的；窗口必须比集合通信的超时长。")
    y = note(f, x, y, "心跳 30 s 超时不走窗口，直接判 Offline（能确定的只是 Agent 会话失联）。")

    y = head(f, x, y + 26, 3, "提案：要等的回执到齐才算完成（例：组里有 rank 0、1、2，rank 0 提议停用 rank 2）")
    f.box(x, y, 250, 84, "① 提案", ["动作：停用    目标：rank 2", "提案者：rank 0"], color=PURPLE, fill=SOFT[PURPLE],
          head_size=14, line_size=13)
    f.text(x, y + 104, "排队等准入，一组一次处理一个", size=12, fill=MUTED)
    f.text(x, y + 122, "超过 20 s 还不能准入：拒绝，什么都不改", size=12, fill=RED, bold=True)
    f.arrow([(x + 250, y + 42), (x + 290, y + 42)], MUTED)
    vx = x + 290
    f.rect(vx, y, 250, 84, stroke=ORANGE, fill="#ffffff")
    f.text(vx + 12, y + 20, "② 新视图，组 epoch 加 1", size=14, fill=ORANGE, bold=True)
    f.text(vx + 12, y + 46, "旧", size=12, fill=MUTED)
    cells(f, vx + 34, y + 30, [1, 1, 1], GREEN, w=26, h=24)
    f.text(vx + 138, y + 46, "新", size=12, fill=MUTED)
    cells(f, vx + 160, y + 30, [1, 1, 0], GREEN, w=26, h=24)
    f.text(vx + 12, y + 76, "推给所有在线的组内成员", size=12)
    f.text(vx + 290, y + 28, "要等回执的 = 新旧视图里 Active 的并集", size=13)
    f.text(vx + 290, y + 50, "= rank 0、1、2", size=13, bold=True)
    f.text(vx + 290, y + 72, "被停用的 rank 2 也在内", size=13, fill=MUTED)
    y += 164
    f.text(x, y, "③ 等回执（每个 rank 改完数据面才回）", size=14, fill=BLUE, bold=True)
    y += 12
    for title, marks, res, rc in [
        ("都回了", (True, True, True), "回复提案者 Applied", GREEN),
        ("rank 1 没回", (True, False, True), "rank 1 判 Offline，照样提交、不回滚，回复 AppliedWithDroppedRanks", RED),
    ]:
        for k, ok in enumerate(marks):
            c = GREEN if ok else RED
            f.rect(x + k * 128, y, 120, 28, stroke=c, fill=SOFT[c], rx=5)
            f.text(x + k * 128 + 60, y + 19, f"rank {k}：" + ("已回" if ok else "20 s 没回"), size=12, fill=c,
                   anchor="middle", bold=True)
        f.arrow([(x + 380, y + 14), (x + 410, y + 14)], rc)
        f.text(x + 420, y + 19, res, size=13, fill=rc, bold=True)
        y += 38
    y += 14
    y = note(f, x, y, "被停用的 rank 也要回执：它知道自己出局，才不会继续往别人的缓冲区里写。激活要求目标已声明就绪；join 和 activate 可以并发发起，activate 先到就排队。")
    finish(f, yl, y)


# ----------------------------------------------------------------  the arbitration rule

def fig_healthy_set():
    f = start("pgc_healthy_set", "裁决算法：对账窗口到期时，到底摘谁",
              "extendHealthySet() 算出一组两两互通的 rank。不在里面的降为 Synced，并从开了自动摘除的组里移出。")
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
    y = head(f, x, 166, 1, "输入：链路矩阵（例：只有 1–3 不通，rank 1 报了上来）")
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
    y = note(f, x, y, "矩阵谁来填：1 是 LinkManager 握手成功后经 Agent 报上来的“通了”；0 是 Worker 或 P2P 传输失败后经 Agent 报上来的。每个 rank 只填自己那一行。")
    y = note(f, x, y, "互通 = 两个都不是 Offline，且矩阵里双向两格都是 1（有设备端点的 rank 还要设备链路已通）。一方报告不通，这条边就断了。")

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
        ("链路恢复后", ["rank 3 自动回到 Healthy", "组成员要重新 join + activate"], GREEN),
    ]):
        f.box(x + i * 283, y, 264, 76, h, ls, color=c, fill=SOFT[c], head_size=14, line_size=13)
    y += 104
    y = warn(f, x, y, "算法不区分节点坏还是链路坏：rank 3 没坏、只是 1–3 这条链路坏了，也照样被摘。")
    finish(f, yl, y)


# ----------------------------------------------------------------  world-level health vs group-level membership

def fig_world_vs_group():
    f = start("pgc_world_vs_group", "一个组出故障，会不会影响另一个组",
              "会。健康状态是整个 world 一份，成员状态是每个组一份。前者变了，可能影响包含该 rank 的其他自动摘除组。")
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
    for i, (name, seats, c) in enumerate((("组 A", (0, 1, 2), BLUE), ("组 B", (1, 2, 3), PURPLE))):
        xx = x + i * 420
        f.rect(xx, y, 410, 92, stroke=c, fill=SOFT[c])
        f.text(xx + 14, y + 24, f"group 层：{name}，成员 {list(seats)}", size=14, fill=c, bold=True)
        f.text(xx + 14, y + 46, "成员状态、端点、epoch、rank_order", size=12)
        for k, r in enumerate(seats):
            f.box(xx + 14 + k * 130, y + 56, 120, 28, f"rank {r}：Active", color=c, head_size=12)
    y += 136

    y = head(f, x, y, 2, "同样是组 A 少了 rank 2，两种原因的波及范围")
    colx = (x + 150, x + 380, x + 610)
    for cx, h in zip(colx, ("world 层", "组 A", "组 B")):
        f.text(cx + 110, y, h, size=14, anchor="middle", bold=True)
    y += 14
    rows = [
        ("故障摘除", "组 A 里 1–2 传输失败", RED,
         [("rank 2 → Synced", ORANGE), ("rank 2 → Inactive", RED), ("rank 2 → Inactive", RED)]),
        ("主动停用", "组 A 调 deactivate", BLUE,
         [("不变", GREEN), ("rank 2 → Inactive", BLUE), ("不变，收不到视图", GREEN)]),
    ]
    for i, (name, cause, c, vals) in enumerate(rows):
        yy = y + i * 78
        f.text(x, yy + 28, name, size=15, fill=c, bold=True)
        f.text(x, yy + 50, cause, size=12, fill=MUTED)
        for cx, (t, cc) in zip(colx, vals):
            f.box(cx, yy, 220, 62, t, color=cc, fill=SOFT[cc], head_size=14)
    y += 2 * 78 + 16
    y = note(f, x, y, "链路在进程之间，不在组之间：故障报告只带 rank 号，记在 world 层；提案只改它所在的组。")
    y = warn(f, x, y, "组 B 被波及的条件：已经 Ready 且开了 auto_deactivate。它自己一次通信都没失败。")
    y = warn(f, x, y, "健康恢复不等于自动入组：rank 2 回到 Healthy 后，每个组都要各自 join + activate。")
    y = para(f, x, y, "这个例子没有跑过，是按 applyAutoDeactivate 遍历所有组的代码推的。", fill=MUTED)
    finish(f, yl, y)


# ----------------------------------------------------------------  the four kinds of epoch

def fig_epochs():
    f = start("pgc_epochs", "四种编号：怎么认出“这是旧的”",
              "每种编号挡一类过期的东西：换掉的进程、旧的组视图、旧的缓冲区地址、上一次操作的标志。")
    y = where(f, 160, "rank_epoch", [
        ("coordinator.cpp:198", "新会话注册时加 1", ORANGE),
        ("coordinator.cpp:634、660", "核对链路报告", ORANGE),
        ("link_manager.cpp:177–180", "旧命令丢，新的先拆旧链路", ORANGE),
        ("agent.cpp:144、188", "旧的对端加入、rank 状态推送丢", ORANGE),
    ])
    y = where(f, y, "组 epoch", [
        ("agent.cpp:234", "比已有的旧就丢", BLUE),
        ("mooncake_communicator.cpp:1780", "再挡一次", BLUE),
        ("p2p_proxy.cpp:300、771", "重置前发的 credit 丢掉", BLUE),
    ])
    y = where(f, y, "endpoint_epoch", [
        ("coordinator.cpp:563", "公布地址时加 1", GREEN),
        ("agent.cpp:39–60", "新旧视图不同就刷新地址", GREEN),
    ])
    yl = where(f, y, "通信轮次", [
        ("mooncake_worker.cuh:60–75", "标志里的 tag", PURPLE),
        ("mooncake_worker_thread.cpp:258", "取号", PURPLE),
        ("mooncake_worker_thread.cpp:720", "等标志时核对轮次", PURPLE),
    ])

    x = RX
    y = head(f, x, 166, 1, "每种编号挡住一种旧东西（例：rank 3 的进程挂了，新进程顶替 rank 3）")
    bx0, bw_, bg = x + 214, 190, 18
    for k, h in enumerate(("我手里记的", "这时来了一个旧的", "比一比，怎么处理")):
        f.text(bx0 + k * (bw_ + bg), y, h, size=13, fill=MUTED)
    y += 14
    for name, c, q, scope, mine, late, act in [
        ("rank_epoch", ORANGE, "这个 rank 还是原来那个进程吗？", "每个 global rank 一个；新进程注册时加 1",
         ("rank 3 是第 2 代", ["新进程已经注册"]),
         ("链路报告：到 rank 3 不通", ["报告里写的是第 1 代"]),
         ("1 < 2：丢弃", ["说的是旧进程，", "不能拿来摘新进程"])),
        ("组 epoch", BLUE, "这份组视图是不是旧的？", "每个组一个；每推一版视图加 1",
         ("组视图 epoch 7", ["rank 3 已经接回"]),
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
    y = warn(f, x, y, "等待同步标志只检查轮次，不检查发送进程代数（mooncake_worker_thread.cpp:720）；核对已读计数时才比较完整的 tag。")
    finish(f, yl, y)


# ----------------------------------------------------------------  demo flows

def flow(f, y, lanes, rows, box_w=400, row_h=74):
    """A sequence figure. lanes: (name, colour). rows: note string, or list of (lane, head, sub, [to lanes], red)."""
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
            for lane, hd, body, to, *red in row:
                n += 1
                c, cx = lanes[lane][1], centers[lane]
                f.rect(cx - box_w / 2, yy, box_w, row_h - 14, stroke=c, fill="#ffffff")
                f.text(cx - box_w / 2 + 12, yy + 24, f"{n}  {hd}", size=14, fill=c, bold=True)
                f.text(cx - box_w / 2 + 12, yy + 46, body, size=13)
                if red:
                    f.text(cx + box_w / 2 - 12, yy + 46, red[0], size=13, fill=RED, anchor="end", bold=True)
                for t in to:
                    t, lab = t if isinstance(t, tuple) else (t, None)
                    tx = centers[t]
                    edge = cx + box_w / 2 if tx > cx else cx - box_w / 2
                    f.arrow([(edge, yy + 30), (tx, yy + 30)], c)
                    if lab:
                        f.text((edge + tx) / 2, yy + 22, lab, size=12, fill=c, anchor="middle", bold=True)
        yy += row_h
    return bottom + 10


def fig_flow_join():
    f = Fig("pgc_flow_join", W, 100, "一次加入，从头到尾",
            "rank 0 一个人建的组（就绪时组 epoch = 2），rank 1 是新人。箭头上的字是发出去的东西。")
    lanes = [("rank 1：新人", BLUE), ("Coordinator", ORANGE), ("rank 0：老成员", GREEN)]
    y = flow(f, 110, lanes, [
        [(0, "CommCreate（扩展方式）", "登记入组：registerGroup", [(1, "注册")])],
        [(1, "processGroupRegistration（组 epoch 3）", "rank 1：None → Inactive", [(0, "视图 3"), (2, "视图 3")])],
        [(0, "applyGroupState", "模式 Isolated；成员表里只有自己", []),
         (2, "applyGroupState", "成员表不变：只有 rank 0", [])],
        [(0, "publishLocalEndpoint（组 epoch 4）", "公布缓冲区地址；CommCreate 返回", [(1, "缓冲区地址")])],
        "这时两边的 all_reduce 都只算自己",
        [(0, "CommJoin", "声明就绪；Isolated → Quiescing", [(1, "我准备好了")], "阻塞，最多 300 s")],
        [(1, "handleConfirmReadyForActivation（组 epoch 5）", "rank 1：Inactive → AwaitingActivation", [])],
        [(2, "CommActivateRanks([1])", "提案激活；可与 CommJoin 并发，先到就排队", [(1, "提案：激活 rank 1")], "准入最多等 20 s")],
        [(1, "tryAdmitPendingProposals（组 epoch 6）", "批准激活；rank 1：AwaitingActivation → Active", [(0, "视图 6"), (2, "视图 6")], "回执最多等 20 s")],
        [(0, "applyGroupState", "Quiescing → Normal；成员表：rank 0、1；CommJoin 返回", [(1, "回执")]),
         (2, "applyGroupState", "成员表：rank 0 → rank 0、1", [(1, "回执")])],
        [(1, "commitBarrier", "两份回执都到了；回复提案者", [(2, "Applied")])],
        "此后两边的 all_reduce 都算 rank 0 + rank 1",
    ])
    finish(f, y)


def fig_flow_fault():
    f = Fig("pgc_flow_fault", W, 100, "一次故障摘除，从头到尾",
            "组里有 rank 0–3，每个 rank 贡献 rank + 1。rank 3 的进程直接退出后，其余三个各发起一次 all_reduce。画的是其中一个幸存者。")
    lanes = [("幸存 rank 的 Worker 线程", GREEN), ("同一进程的 Agent", BLUE), ("Coordinator", ORANGE)]
    y = flow(f, 110, lanes, [
        [(0, "到 rank 3 的传输失败", "标记、跳过，其余照常", [])],
        [(0, "pushLinkEvent", "失败提示数组 = [0,0,0,1]（应用事后可读）", [(1, "到 rank 3 失败")])],
        [(1, "reportLinkEvent", "上报给 Coordinator", [(2, "链路报告")])],
        [(2, "processLinkEventReport", "矩阵一格变 0，开对账窗口", [])],
        [(0, "syncAfterFailure", "请求裁决，经 Agent 发出；可捎带未确认的链路报告", [(1, "sync 请求")])],
        [(1, "AgentHost::syncAfterFailure", "同步 RPC，在执行线程之外发；Worker 线程阻塞到返回", [(2, "sync 请求")])],
        [(2, "窗口期内", "其他幸存者的报告陆续到；sync 先存着", [], "默认 30 s")],
        [(2, "tick：rank 3 心跳超时（组 epoch 加 1）", "rank 3 → Offline，组里 → Inactive", [(1, "新视图")], "30 s 无心跳")],
        [(1, "applyGroupState", "应用新视图；成员表去掉 rank 3", [])],
        [(2, "tryCloseReconciliationWindow", "窗口到期：已无可摘；回复存着的 sync", [(1, "sync 回复 + 视图")])],
        [(1, "sync 回复到达", "再应用一次视图（幂等）", [(0, "返回")])],
        [(0, "syncAfterFailure 返回，放开任务槽", "归约按新成员表：1+2+3 = 6", [])],
        "第一次返回：等了约一个对账窗口，结果 6，local_success = False，失败提示指向 rank 3",
        [(0, "第二次 all_reduce", "新成员表下全部传输成功：6", [])],
    ])
    y += 20
    f.text(40, y, "第一次 6", size=15, fill=RED, bold=True)
    f.text(130, y, "传输失败，结果作废。数值碰巧对，是因为归约排在成员表更新之后。", size=15)
    f.text(40, y + 28, "第二次 6", size=15, fill=GREEN, bold=True)
    f.text(130, y + 28, "新成员表下通信成功，结果有效。", size=15)
    f.text(40, y + 56, "注意", size=15, fill=RED, bold=True)
    f.text(130, y + 56, "syncAfterFailure 成功只保证本 rank 已应用裁决后的视图，不保证其他幸存者此刻也已经换好。", size=15, fill=RED)
    y += 96
    f.text(40, y, "两个 30 s 计时器，谁先到", size=17, bold=True)
    y += 20
    x0, L = 330, 760
    marks = [(x0, "rank 3 最后一次心跳"), (x0 + 150, "第一份失败报告到 Coordinator")]
    for mx, t in marks:
        f.line([(mx, y), (mx, y + 150)], LINE, dash=True)
        f.text(mx + 6, y + 12, t, size=12, fill=MUTED)
    bars = [
        ("心跳超时（步骤 8）", ORANGE, x0, L, "到点：rank 3 判 Offline，摘除，推新视图"),
        ("对账窗口（步骤 4–10）", PURPLE, x0 + 150, L, "到点：回复 sync"),
        ("Worker 阻塞（步骤 5–12）", GREEN, x0 + 170, L - 20, "返回"),
    ]
    for i, (lab, c, bx, bl, end) in enumerate(bars):
        yy = y + 30 + i * 40
        f.text(40, yy + 19, lab, size=14, fill=c, bold=True)
        f.rect(bx, yy, bl, 26, stroke=c, fill=SOFT[c], rx=5)
        f.text(bx + bl / 2, yy + 18, "30 s" if i < 2 else "约 30 s", size=13, fill=c, anchor="middle", bold=True)
        f.text(bx + bl + 10, yy + 18, end, size=13, fill=c)
    y += 166
    f.text(40, y, "心跳那根条起点更早，所以先到，由它摘人。如果 rank 3 进程还活着、只是链路断，就没有第一根条：窗口到期时由健康集合摘（5.10）。", size=14)
    f.text(40, y + 24, "先后顺序是按两个 30 s 常量和 tick() 里的代码顺序推出的，没有实测。", size=14, fill=MUTED)
    y += 24 - 118
    finish(f, y + 118)


FIGS = [fig_create, fig_communicator, fig_counters, fig_apply, fig_group_meta, fig_worker, fig_p2p,
        fig_link_manager, fig_agent_host, fig_coordinator_host, fig_healthy_set, fig_world_vs_group, fig_epochs,
        fig_flow_join, fig_flow_fault, fig_demos]

if __name__ == "__main__":
    for old in OUT.glob("pgc_*.svg"):
        old.unlink()
    for fn in FIGS:
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgc_*.svg"))))
