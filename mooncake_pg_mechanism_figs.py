"""Generate the mechanism figures for mooncake_pg_reading.md.

Run: python3 -B mooncake_pg_mechanism_figs.py
Source references are relative to mooncake-pg/ at upstream main 3c1cfbf6.
"""

from mooncake_pg_reading_figs import BLUE, GREEN, INK, LINE, MUTED, ORANGE, OUT, PURPLE, RED, SOFT, Fig

# At 960 px in Markdown, an 18 px label is still 16 px.
W, X = 1080, 40
FW = W - 2 * X
HALVES = ("前半块", "后半块")


def center(f, x, y, text, color=INK, size=18, bold=False):
    f.text(x, y, text, size=size, fill=color, anchor="middle", bold=bold)


def cell(f, x, y, w, h, text, color, *, size=18, bold=True, dash=False, sw=1.8):
    border = LINE if color == MUTED and not dash else color
    f.rect(x, y, w, h, stroke=border, fill=SOFT[color], rx=8, dash=dash, sw=sw)
    center(f, x + w / 2, y + h / 2 + round(size * 0.35), text, color, size, bold)


def fig_rank3_life():
    # coordinator.cpp:1376–1409 changes membership before pushing the view.
    # mooncake_communicator.cpp:1721–1760,1791–1807 changes local mode separately.
    f = Fig("pgm_rank3_life", W, 556, "rank 3 的三套状态：链路已通，为什么预热只算出 4？",
            "默认配置下的一种时序。rank 0–3 分别贡献 1–4，rank 4 预留。虚线表示 Coordinator 还记着旧状态。")
    # Width, event, effect on all_reduce, result, accent. Allow space for AwaitingActivation.
    events = [
        (92, "正常", "四人求和", "10", GREEN),
        (95, "进程退出", "旧表发起", "等裁决", RED),
        (95, "摘除后", "三人重算", "6 有效", GREEN),
        (96, "替换进程", "重新注册", "建链中", MUTED),
        (110, "链路互通", "本地预热", "只算 4", ORANGE),
        (188, "join_group", "排空旧操作", "等激活", ORANGE),
        (98, "批准激活", "本地仍在", "等视图", ORANGE),
        (94, "接回后", "四人求和", "10", GREEN),
    ]
    edges = [X + 132]
    for width, *_ in events:
        edges.append(edges[-1] + width)
    focus = 4
    f.rect(edges[focus], 103, events[focus][0], 341, stroke=ORANGE, fill=SOFT[ORANGE], sw=2.5)
    f.text(X, 130, "时间", size=18, bold=True)
    f.arrow([(edges[0], 146), (edges[-1], 146)])
    f.text(X, 409, "此时在做什么", size=18, bold=True)
    for i, (width, event, action, result, color) in enumerate(events):
        cx = edges[i] + width / 2
        center(f, cx, 130, event, ORANGE if i == focus else INK, 17, True)
        center(f, cx, 397, action, size=17)
        center(f, cx, 426, result, color, 20, True)

    # Each span ends at the given column boundary. Split at the highlighted column
    # even when the state is unchanged, to keep all three values aligned there.
    tracks = [
        ("进程状态", "Coordinator", [
            (1, "Healthy", GREEN), (2, "Healthy", MUTED), (3, "Offline", RED),
            (4, "Synced", ORANGE), (5, "Healthy", GREEN), (8, "Healthy", GREEN)]),
        ("组内身份", "Coordinator", [
            (1, "Active", BLUE), (2, "Active", MUTED), (4, "Inactive", MUTED),
            (5, "Inactive", MUTED), (6, "AwaitingActivation", ORANGE), (8, "Active", BLUE)]),
        ("执行模式", "rank 3 本地", [
            (1, "Normal", GREEN), (3, "进程已退出", RED), (4, "Isolated", PURPLE),
            (5, "Isolated", PURPLE), (7, "Quiescing", ORANGE), (8, "Normal", GREEN)]),
    ]
    for row, (label, owner, spans) in enumerate(tracks):
        y = 164 + row * 74
        f.text(X, y + 20, label, size=19, bold=True)
        f.text(X, y + 46, owner, size=17, fill=MUTED)
        start = 0
        for end, state, color in spans:
            cell(f, edges[start] + 5, y, edges[end] - edges[start] - 10, 52, state, color,
                 size=17, bold=(start == focus), dash=(start == 1 and color == MUTED))
            start = end

    cell(f, X, 461, FW, 44, "Healthy + Inactive + Isolated：链路已通，组内还没激活。预热只算 rank 3 自己的 4。", ORANGE)
    f.text(X, 532, "再看右侧：Coordinator 已将 rank 3 记为 Active，它本地还在等视图。应用视图后才能参加四人求和。",
           size=18)
    f.save()


def fig_double_buffer():
    # tests/test_pg_half_reuse.py:616–645, overlap=True. Count relative to the
    # end of the two connection warm-ups. See mooncake_worker_thread.cpp:304–409.
    f = Fig("pgm_double_buffer", W, 634, "双缓冲：rank 0 做完了片 0，就能覆盖它吗？",
            "CPU 上的三次异步 all_reduce 各一片。片 0（A）和片 1（B）可同时在途，片 2（C）要复用前半块。")
    # The fork has a single starting snapshot, including the outstanding read.
    f.rect(X, 108, FW, 184)
    f.text(64, 167, "rank 1 的接收区", size=21, bold=True)
    f.text(64, 199, "只画 rank 0 写入的数据", size=18)
    f.text(64, 231, "片 0 前的已读数记作 0", size=17, fill=MUTED)
    center(f, 490, 138, "rank 0 已完成片 0，准备写片 2", BLUE, bold=True)
    f.arrow([(490, 146), (490, 170)], BLUE, dash=True)
    cell(f, 322, 172, 336, 52, "前半块 · 片 0", BLUE, size=20)
    cell(f, 678, 172, 336, 52, "后半块 · 片 1", BLUE, size=20)
    f.arrow([(490, 226), (490, 248)], GREEN)
    center(f, 490, 272, "rank 1 正在读片 0，halfReads[前] = 0", GREEN, bold=True)

    f.line([(W / 2, 292), (W / 2, 308)])
    branches = [
        (RED, RED, "假如直接覆盖", "rank 1 仍在读片 0，halfReads[前] = 0",
         "rank 0 写片 2", "片 0 被中途覆盖，求和可能出错"),
        (GREEN, BLUE, "Mooncake 等到对端读完", "rank 1 读完片 0，halfReads[前]：0 → 1",
         "rank 0 看到 1 再写片 2", "前半块可以安全复用"),
    ]
    for i, (color, write_color, title, progress, write, verdict) in enumerate(branches):
        x = X + i * 512
        cx, front = x + 244, x + 128
        f.arrow([(W / 2, 308), (cx, 308), (cx, 328)], color)
        f.rect(x, 330, 488, 244, stroke=color)
        center(f, cx, 364, title, color, 21, True)
        center(f, cx, 398, progress, bold=True)
        center(f, front, 437, write, write_color, bold=True)
        f.arrow([(front, 444), (front, 466)], write_color)
        cell(f, x + 20, 468, 216, 48, "前半块 · 片 2", write_color)
        cell(f, x + 252, 468, 216, 48, "后半块 · 片 1", MUTED, bold=False)
        center(f, cx, 552, verdict, color, 19, True)
    f.text(X, 610, "rank 1 通常在同步标志里捎带已读计数。计数不够新，rank 0 再发 READ 查询。", size=18)
    f.save()


def target(task_count, runs):
    """Both decisions use the value *before* the corresponding increment."""
    half = task_count % 2
    return half, runs[half]


def fig_counters():
    # mooncake_worker_host.cpp:221,241–242,251; mooncake_worker_thread.cpp:258–262.
    f = Fig("pgm_counters", W, 598, "三个计数器：已经开始，不等于已经读完",
            "看 rank 1 连续做四次单片 all_reduce，每次四人求和都是 10。数组顺序是 [前半, 后半]。")
    left, cw = 280, 152
    focus_x = left + 2 * cw
    f.rect(focus_x, 106, 2 * cw, 404, stroke=ORANGE, fill=SOFT[ORANGE], sw=2.5)
    f.text(X, 138, "递增前的选择", size=19, bold=True)
    f.text(X, 174, "选块：偶数前，奇数后", size=18, fill=BLUE)
    f.text(X, 211, "标志编号：本半块旧轮次", size=18, fill=ORANGE)
    f.line([(X, 232), (W - X, 232)])
    f.text(X, 267, "本地计数", size=19, bold=True)
    rows = [
        ("已提交几片", "taskCount", BLUE),
        ("已开始几轮", "bufferHalfRuns", ORANGE),
        ("已读完几轮", "halfReads", GREEN),
    ]
    for j, (label, field, color) in enumerate(rows):
        y = 289 + j * 72
        f.text(X, y + 20, label, size=19, fill=color, bold=True)
        f.text(X, y + 46, field, size=18, fill=color)

    def snapshot(cx, phase, focus):
        center(f, cx, 267, phase, bold=focus)
        for j, val in enumerate((task, runs, reads)):
            y = 289 + j * 72
            if focus:
                cell(f, cx - 53, y, 106, 52, str(val), rows[j][2], size=24)
            else:
                center(f, cx, y + 34, str(val), size=23)

    task, runs, reads = 0, [0, 0], [0, 0]
    x = left
    for step in range(1, 5):
        half, number = target(task, runs)
        focus = step == 3
        width = cw * (2 if focus else 1)
        cx = x + width / 2
        center(f, cx, 138, f"第 {step} 次", ORANGE if focus else INK, 20, True)
        center(f, cx, 174, HALVES[half], BLUE, bold=True)
        center(f, cx, 211, str(number), ORANGE, 22, True)
        task += 1
        runs[half] += 1
        if focus:
            snapshot(x + cw / 2, "处理中", True)
            f.arrow([(cx - 26, 260), (cx + 26, 260)])
            f.arrow([(cx - 19, 459), (cx + 19, 459)], GREEN, sw=2.8)
        reads[half] += 1
        snapshot(x + width - cw / 2, "读完后", focus)
        x += width

    f.text(X, 543, "第 3 次：按 taskCount 的旧值 2 选前半，取旧轮次 1 作编号。拷出完成，前半的已读数才从 1 到 2。",
           size=18, bold=True)
    f.text(X, 574, "编号偶数用标志组 0，奇数用组 1。同一片的半块和编号要对上，各 rank 的进度可以不同。", size=18)
    f.save()


def fig_flag():
    # include/mooncake_worker.cuh:31–124; src/mooncake_worker_thread.cpp:643–812.
    # The two flag sets are indexed by sending rank. Only the five slots of
    # this example are shown; the data and sync regions are separately addressed.
    f = Fig("pgm_flag", W, 669, "16 B 同步标志：确认数据到达，顺带报告已读进度",
            "rank 1 前半块的逻辑布局，不表示连续物理内存。第 3 次求和用标志组 1，放大 rank 0 写的那一格。")
    f.text(X, 124, "发送方", size=18, bold=True)
    for rank in range(5):
        center(f, 257 + rank * 174, 124, f"rank {rank}" if rank < 4 else "rank 4（预留）",
               MUTED if rank == 4 else INK, bold=True)
    regions = [("数据区", 140, BLUE), ("标志组 0", 192, MUTED), ("标志组 1", 238, ORANGE)]
    for row, (label, y, color) in enumerate(regions):
        f.text(X, y + 25, label, size=18, fill=color, bold=True)
        for rank in range(5):
            selected = row == 2 and rank == 0
            text = "数据" if row == 0 else "16 B"
            if selected:
                text = "本轮 · 16 B"
            cell(f, 174 + rank * 174, y, 166, 38, "—" if rank == 4 else text,
                 MUTED if rank == 4 else color, bold=selected, sw=3 if selected else 1.5)

    f.arrow([(257, 278), (257, 315)], ORANGE)
    f.text(280, 311, "rank 0 发出的两个 8 B 字可以先后到达。", size=19, bold=True)
    center(f, 447, 356, "高 32 位 · tag", ORANGE, 19, True)
    center(f, 888, 356, "低 32 位 · rank 0 已读轮数", GREEN, 19, True)
    for i, half in enumerate(("前", "后")):
        y = 370 + i * 56
        f.text(X, y + 29, f"字 {i}（{half}）", size=18, bold=True)
        cell(f, 736, y, 304, 46, f"halfReads[{half}] = 1", GREEN)
    cell(f, 174, 370, 204, 46, "发送方代次低 8 位", ORANGE)
    cell(f, 386, 370, 202, 46, "轮次低 23 位 = 1", ORANGE)
    cell(f, 596, 370, 124, 46, "有效位 = 1", ORANGE)
    cell(f, 174, 426, 546, 46, "同一个 tag（仍用前半块的轮次）", ORANGE, bold=False)

    checks = [
        (ORANGE, "rank 1 何时算等到了 rank 0？", "本半块的字 0 有效位为 1，23 位轮次匹配；",
         "且 rank 1 发给 rank 0 的 flag WRITE 已完成。"),
        (GREEN, "能用捎带的计数吗？", "字 0 的完整 tag（含代次）不符，两个数都不用。",
         "匹配就取前半计数；字 1 也匹配才取后半。"),
    ]
    for i, (color, label, first, second) in enumerate(checks):
        x = X + i * 512
        f.rect(x, 496, 488, 118, stroke=color, fill=SOFT[color])
        f.text(x + 18, 529, label, size=20, fill=color, bold=True)
        f.text(x + 18, 563, first, size=18)
        f.text(x + 18, 592, second, size=18)
    f.text(X, 645, "发送方 rank 0 置位。收尾时，接收方 rank 1 只清当前半块的字（本例清字 0）。", size=18)
    f.save()


def fig_apply_mismatch():
    # mooncake_communicator.cpp:1855–1893,1920–1928. Removing a member resets
    # taskCount but keeps both run counts. Admission restarts both, not halfReads.
    f = Fig("pgm_apply_mismatch", W, 713, "接回 rank 3：为什么只清 taskCount 还不够？",
            "每次求和只有一片。激活前的数值写作 taskCount / bufferHalfRuns，即选块计数 / [前半轮次, 后半轮次]。")
    old = (2, [2, 2])
    new = (1, [1, 0])
    f.text(X, 123, "rank 0 · 老成员", size=19, fill=BLUE, bold=True)
    f.text(788, 123, "rank 3 · 替换进程", size=19, fill=PURPLE, bold=True)
    history = [
        (X, 220, "正常 10，故障 6 作废", (2, [1, 1])),
        (296, 196, "摘除 rank 3", (0, [1, 1])),
        (528, 224, "三人再算两次，各得 6", old),
        (788, 252, "独自预热一次，只算 4", new),
    ]
    for i, (x, width, label, (count, runs)) in enumerate(history):
        color = BLUE if i < 3 else PURPLE
        f.rect(x, 139, width, 80, stroke=color, fill=SOFT[color])
        center(f, x + width / 2, 168, label)
        center(f, x + width / 2, 202, f"{count} / {runs}", color, 22, True)
        if i < 2:
            f.arrow([(x + width + 4, 179), (history[i + 1][0] - 4, 179)], BLUE)

    f.text(X, 257, "下一片：上排是 rank 3 的接收区，下排是 rank 0 的。箭头是写到哪，虚线框是接收方在等哪，数字是标志编号。", size=18)
    reset = (0, [0, 0])
    cases = [
        ("都不清", old, new, "半块不同"),
        ("只清 taskCount", (0, old[1]), (0, new[1]), "编号和标志组不同"),
        ("选块计数和轮次都清零", reset, reset, "半块和编号都对上"),
    ]
    for i, (title, rank0, rank3, reason) in enumerate(cases):
        a, b = target(*rank0), target(*rank3)
        color = GREEN if a == b else RED
        x = X + i * 340
        f.rect(x, 277, 320, 378, stroke=color, sw=2.2)
        center(f, x + 160, 310, title, color, 20, True)
        f.line([(x + 16, 460), (x + 304, 460)])
        for y, writer, wc, sent, reader, rc, expected in (
            (376, 0, BLUE, a, 3, PURPLE, b),
            (512, 3, PURPLE, b, 0, BLUE, a),
        ):
            for half, name in enumerate(HALVES):
                hx = x + 16 + half * 152
                cx = hx + 68
                cell(f, hx, y, 136, 40, name, wc if sent[0] == half else MUTED, bold=False)
                if sent[0] == half:
                    center(f, cx, y - 33, f"rank {writer} 写 {sent[1]} 号", wc, 17, True)
                    f.arrow([(cx, y - 26), (cx, y - 7)], wc)
                if expected[0] == half:
                    f.rect(hx - 5, y - 5, 146, 50, stroke=color, fill="none", dash=True, rx=10, sw=2.2)
                    center(f, cx, y + 68, f"rank {reader} 等 {expected[1]} 号", rc, 17, True)
        choices = " 对 ".join(f"{'前后'[half]} {number}" for half, number in (a, b))
        cell(f, x + 12, 599, 296, 42, f"{choices}：{reason}", color, size=17)

    f.text(X, 689, "各 rank 应用激活视图时分别重置 taskCount 和 bufferHalfRuns。halfReads 记录已读进度，不清零。",
           size=18)
    f.save()


FIGS = [fig_rank3_life, fig_double_buffer, fig_counters, fig_flag, fig_apply_mismatch]

if __name__ == "__main__":
    for fn in FIGS:
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgm_*.svg"))))
