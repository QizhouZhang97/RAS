"""Generate the full-canvas mechanism figures (pgm_*.svg) of mooncake_pg_reading.md.

Usage: python3 mooncake_pg_mechanism_figs.py   (no dependencies)

These figures explain one mechanism each, as "how the problem arises, how Mooncake solves it".
They use the whole canvas (no source map on the left) and the one running case of the notes:
ranks 0-3 in a group of capacity 5, every rank contributes rank + 1.
Line numbers refer to Mooncake upstream main 3c1cfbf6, paths relative to mooncake-pg/.
"""

from mooncake_pg_components_figs import W, head, para
from mooncake_pg_reading_figs import (BLUE, GREEN, INK, LINE, MUTED, ORANGE, OUT, PURPLE, RED, SOFT, Fig)

X0 = 40
FW = W - 80
GREY = "#f3f4f6"


def finish(f, y):
    f.h = int(y) + 24
    f.save()


def half_cell(f, x, y, w, h, name, body, c, dash=False, sw=1.8):
    """One half of a receive buffer: small name on top, content below."""
    plain = c == MUTED
    f.rect(x, y, w, h, stroke=LINE if plain else c, fill=GREY if plain else SOFT[c], rx=6, dash=dash, sw=sw)
    f.text(x + w / 2, y + 17, name, size=12, fill=MUTED, anchor="middle")
    f.text(x + w / 2, y + h - 12, body, size=14, fill=c, anchor="middle", bold=not plain)


# ---------------------------------------------------------------- double buffer

def fig_double_buffer():
    f = Fig("pgm_double_buffer", W, 100, "双缓冲：缓冲区反复用，怎么不盖掉对端还没读的数据",
            "看 rank 1 的接收缓冲区（分前后两半）。rank 0 连发三片，前两片可以同时在途；rank 1 一片一片往外读。")
    fw, fh, cw = 330, 190, 150

    def frame(fx, y, title, tc, front, back, write=None, read=None, wait=False, wtext=None):
        f.rect(fx, y, fw, fh, stroke=LINE if tc == INK else tc, fill="#ffffff", rx=10)
        f.text(fx + 12, y + 24, title, size=15, fill=tc, bold=True)
        for k, (name, (t, c)) in enumerate((("前半块", front), ("后半块", back))):
            hx = fx + 12 + k * (cw + 6)
            mid = hx + cw / 2
            half_cell(f, hx, y + 76, cw, 52, name, t, c)
            if write == k:
                wc = RED if tc == RED else BLUE
                f.text(mid, y + 48, wtext or "rank 0 写", size=13, fill=wc, anchor="middle", bold=True)
                f.arrow([(mid, y + 54), (mid, y + 74)], wc, dash=wait)
            if read == k:
                f.arrow([(mid, y + 130), (mid, y + 152)], GREEN)
                f.text(mid, y + 170, "rank 1 正在读", size=13, fill=GREEN, anchor="middle", bold=True)

    y = 116
    frame(X0 + 150, y, "① rank 0 写第 0 片", INK, ("片 0", BLUE), ("空", MUTED), write=0)
    f.arrow([(X0 + 150 + fw, y + fh / 2), (X0 + 150 + fw + 80, y + fh / 2)], MUTED)
    frame(X0 + 150 + fw + 80, y, "② rank 0 写第 1 片", INK, ("片 0", GREEN), ("片 1", BLUE), write=1, read=0)
    f.text(X0 + 150 + 2 * fw + 110, y + 70, "前半块还在读，", size=15)
    f.text(X0 + 150 + 2 * fw + 110, y + 94, "新数据写后半块：", size=15)
    f.text(X0 + 150 + 2 * fw + 110, y + 118, "读和写不冲突。", size=15)
    y += fh + 40

    f.arrow([(W / 2, y - 40), (W / 2, y)], MUTED)
    f.rect(X0, y, FW, 50, stroke=ORANGE, fill=SOFT[ORANGE])
    f.text(W / 2, y + 32, "③ 第 2 片来了：只能复用前半块，但 rank 1 还没读完片 0", size=18, fill=ORANGE, anchor="middle",
           bold=True)
    y += 50
    bw = (FW - 30) / 2
    lx, rx = X0, X0 + bw + 30
    f.arrow([(lx + bw / 2, y), (lx + bw / 2, y + 34)], RED)
    f.arrow([(rx + bw / 2, y), (rx + bw / 2, y + 34)], GREEN)
    y += 36
    bh = 2 * fh + 190

    # wrong
    f.rect(lx, y, bw, bh, stroke=None, fill=SOFT[RED])
    f.text(lx + 20, y + 34, "错误做法：直接写", size=19, fill=RED, bold=True)
    fx = lx + (bw - fw) / 2
    frame(fx, y + 54, "直接写入片 2", RED, ("片 2 盖住片 0", RED), ("片 1", MUTED), write=0, read=0)
    f.arrow([(lx + bw / 2, y + 54 + fh), (lx + bw / 2, y + 54 + fh + 40)], RED)
    f.box(fx - 40, y + 54 + fh + 42, fw + 80, 84, "片 0 丢了", ["rank 1 读到的是片 2，归约结果错", "而且没有任何报错"], color=RED,
          head_size=17, line_size=14)

    # right
    f.rect(rx, y, bw, bh, stroke=None, fill=SOFT[GREEN])
    f.text(rx + 20, y + 34, "Mooncake 的做法：先等 rank 1 读完，再写", size=19, fill=GREEN, bold=True)
    fx = rx + (bw - fw) / 2
    frame(fx, y + 54, "等：rank 1 读完片 0", GREEN, ("片 0", GREEN), ("片 1", MUTED), write=0, read=0, wait=True,
          wtext="rank 0 先不写，等")
    cy = y + 54 + fh + 10
    f.rect(fx - 40, cy, fw + 80, 44, stroke=GREEN, fill="#ffffff", rx=8)
    f.text(rx + bw / 2, cy + 28, "rank 1 的 halfReads[前半块]：0 → 1", size=15, fill=GREEN, anchor="middle", bold=True)
    f.arrow([(rx + bw / 2, cy + 44), (rx + bw / 2, cy + 74)], GREEN)
    f.text(rx + bw / 2 + 14, cy + 64, "rank 0 看到计数涨了", size=13, fill=GREEN)
    frame(fx, cy + 76, "写入片 2：安全复用", GREEN, ("片 2", BLUE), ("片 1", GREEN), write=0, read=1)
    y += bh + 34

    y = para(f, X0, y, "halfReads = 每个 rank 自己数的“这半块我读完了几轮”，放在对端读得到的内存里。它只为这件事存在：告诉写的人“可以盖了”。",
             width=FW, size=16, gap=26)
    y = para(f, X0, y, "rank 0 怎么拿到这个数：rank 1 发来的同步标志里顺带带着；不够新才专门发一次 READ。"
             "等的时候任务槽停在 AWAITING_READERS（worker_thread.cpp:304–579）。", width=FW, size=14, fill=MUTED)
    finish(f, y - 10)


# ---------------------------------------------------------------- the three counters

def fig_counters():
    f = Fig("pgm_counters", W, 100, "三个计数器：从四次 all_reduce 看它们各管什么",
            "同一个组连续做四次 all_reduce（每次一片）。每个 rank 都这样数，谁也不告诉谁。")
    y = head(f, X0, 140, 1, "每一次：写哪半块、用哪组标志，做完后计数器变成多少")
    cw, cg = 340, 13
    steps = []
    task, runs, reads = 0, [0, 0], [0, 0]
    for _ in range(4):
        h = task % 2
        r = runs[h]
        steps.append((task, h, r, r % 2))
        task += 1
        runs[h] += 1
        reads[h] += 1
        steps[-1] += (task, tuple(runs), tuple(reads))
    names = ("前半块", "后半块")
    for i, (t0, h, r, fs, t1, runs1, reads1) in enumerate(steps):
        cx = X0 + i * (cw + cg)
        f.rect(cx, y, cw, 378, stroke=LINE, fill="#ffffff", rx=10)
        f.text(cx + 14, y + 28, f"第 {i + 1} 次 all_reduce", size=17, bold=True)
        f.text(cx + 14, y + 56, f"taskCount = {t0}（{'偶' if t0 % 2 == 0 else '奇'}数）→ {names[h]}", size=13, fill=BLUE)
        f.text(cx + 14, y + 76, f"{names[h]}的轮次 = {r}（{'偶' if r % 2 == 0 else '奇'}数）→ 标志组 {fs}，编号 {r}",
               size=13, fill=ORANGE)
        hw = 152
        for k in range(2):
            hx = cx + 14 + k * (hw + 8)
            used = k == h
            half_cell(f, hx, y + 92, hw, 50, names[k], f"写第 {r} 轮" if used else "不动", BLUE if used else MUTED)
            for s in range(2):
                on = used and s == fs
                sx = hx + s * (hw / 2 + 2)
                f.rect(sx, y + 148, hw / 2 - 2, 30, stroke=ORANGE if on else LINE, fill=SOFT[ORANGE] if on else GREY,
                       rx=5)
                f.text(sx + hw / 4 - 1, y + 168, f"标志组 {s}", size=12, fill=ORANGE if on else MUTED, anchor="middle",
                       bold=on)
        f.text(cx + 14, y + 212, "做完之后", size=13, fill=MUTED)
        rows = [("taskCount", BLUE, [t1], [True]),
                ("bufferHalfRuns", ORANGE, list(runs1), [k == h for k in range(2)]),
                ("halfReads", GREEN, list(reads1), [k == h for k in range(2)])]
        for j, (nm, c, vals, changed) in enumerate(rows):
            yy = y + 226 + j * 46
            f.text(cx + 14, yy + 24, nm, size=14, fill=c, bold=True)
            for k, v in enumerate(vals):
                vx = cx + 180 + k * 74
                ch = changed[k]
                f.rect(vx, yy, 66, 34, stroke=c if ch else LINE, fill=SOFT[c] if ch else "#ffffff", rx=6,
                       sw=2.6 if ch else 1.8)
                f.text(vx + 33, yy + 24, str(v), size=17, fill=c if ch else MUTED, anchor="middle", bold=ch)
            if len(vals) == 2:
                f.text(cx + 180 + 33, yy + 50 if j == 2 else yy - 100000, "前半块", size=11, fill=MUTED, anchor="middle")
                f.text(cx + 254 + 33, yy + 50 if j == 2 else yy - 100000, "后半块", size=11, fill=MUTED, anchor="middle")
        if i:
            f.arrow([(cx - cg, y + 189), (cx, y + 189)], MUTED)
    y += 402
    for nm, c, t in [
        ("taskCount", BLUE, "提交了几片。奇偶决定这一片写哪半块。"),
        ("bufferHalfRuns[2]", ORANGE, "每半块各用了几轮。它就是标志的编号，奇偶决定用哪组标志。"),
        ("halfReads[2]", GREEN, "每半块我读完了几轮。给写的人看：能不能盖（见上一张图）。"),
    ]:
        f.text(X0, y, nm, size=15, fill=c, bold=True)
        f.text(X0 + 190, y, t, size=15)
        y += 28

    y = head(f, X0, y + 30, 2, "一片数据从 rank 0 到 rank 1：谁读谁的计数器")
    bw, bh = 330, 250
    lx, rx = X0, W - 40 - bw
    for bx, name, c in ((lx, "rank 0（写的一方）", BLUE), (rx, "rank 1（被写的一方）", GREEN)):
        f.rect(bx, y, bw, bh, stroke=c, fill=SOFT[c])
        f.text(bx + bw / 2, y + 30, name, size=17, fill=c, anchor="middle", bold=True)
    rows = [("taskCount", BLUE, 62), ("bufferHalfRuns", ORANGE, 122), ("halfReads", GREEN, 182)]
    for bx in (lx, rx):
        for nm, c, dy in rows:
            f.rect(bx + 20, y + dy, bw - 40, 44, stroke=c, fill="#ffffff", rx=8)
            f.text(bx + bw / 2, y + dy + 28, nm, size=15, fill=c, anchor="middle", bold=True)
    mx1, mx2 = lx + bw, rx
    mid = (mx1 + mx2) / 2
    f.arrow([(mx2, y + 34), (mx1, y + 34)], GREEN)
    f.text(mid, y + 24, "① 写之前先问：这半块的上一轮你读完了吗？ ← rank 1 的 halfReads", size=14, fill=GREEN,
           anchor="middle", bold=True)
    f.arrow([(mx1, y + 84), (mx2, y + 84)], BLUE)
    f.text(mid, y + 74, "② 写数据 → 进 rank 1 的哪半块，由 rank 0 的 taskCount 决定", size=14, fill=BLUE, anchor="middle",
           bold=True)
    f.arrow([(mx1, y + 144), (mx2, y + 144)], ORANGE)
    f.text(mid, y + 134, "③ 写标志 → 编号 = rank 0 的 bufferHalfRuns（顺带带上 rank 0 的 halfReads）", size=14, fill=ORANGE,
           anchor="middle", bold=True)
    f.text(mid, y + 182, "④ rank 1 在等：它按自己的 taskCount 找半块，", size=14, anchor="middle")
    f.text(mid, y + 204, "按自己的 bufferHalfRuns 认编号。位置和编号都对上才算等到。", size=14, anchor="middle")
    f.text(mid, y + 238, "⑤ rank 1 归约拷出后：自己的 halfReads 加 1", size=14, fill=GREEN, anchor="middle", bold=True)
    y += bh + 30
    f.rect(X0, y, FW, 62, stroke=RED, fill=SOFT[RED])
    f.text(X0 + 20, y + 26, "两边没有握手，各数各的。所以 taskCount 和 bufferHalfRuns 必须全组数得一模一样，差一个就永远等不到。",
           size=15, fill=RED, bold=True)
    f.text(X0 + 20, y + 50, "平时大家一起做同样的操作，自然一样；有人中途加入就不一样了（见 5.6）。halfReads 是各人自己的进度，不要求一样。", size=14)
    y += 62

    y = head(f, X0, y + 50, 3, "放大看：一半缓冲区里有什么，一个标志长什么样")
    f.rect(X0, y - 6, FW, 150, stroke=LINE, fill="#f9fafb", rx=8)
    f.text(X0 + 12, y + 16, "前半块（容量 5 的组，4 个成员）", size=14, bold=True)
    lab_w, cg2 = 120, 6
    cw2 = (FW - lab_w - 12 - 4 * cg2) / 5
    for r, (name, c) in enumerate((("数据区", BLUE), ("标志组 0", ORANGE), ("标志组 1", ORANGE))):
        yy = y + 30 + r * 36
        f.text(X0 + 12, yy + 20, name, size=13, fill=c, bold=True)
        for k in range(5):
            empty = k == 4
            t = "空座位" if empty else (f"rank {k} 的数据" if r == 0 else f"rank {k} 的标志")
            f.rect(X0 + lab_w + k * (cw2 + cg2), yy, cw2, 30, stroke=LINE if empty else c,
                   fill=GREY if empty else SOFT[c], rx=5)
            f.text(X0 + lab_w + k * (cw2 + cg2) + cw2 / 2, yy + 20, t, size=13, fill=MUTED if empty else c,
                   anchor="middle")
    y += 164
    f.text(X0, y, "后半块结构相同。每个座位在每组里有一个标志，只由那个座位的 rank 来写。", size=14)
    y += 30
    f.text(X0, y + 20, "一个标志", size=14, fill=ORANGE, bold=True)
    f.text(X0, y + 38, "16 字节，两个字", size=12, fill=MUTED)
    for k, half in enumerate(("前半块", "后半块")):
        wx = X0 + lab_w + k * 640
        f.rect(wx, y, 260, 30, stroke=ORANGE, fill=SOFT[ORANGE], rx=5)
        f.text(wx + 130, y + 20, "tag（32 位）", size=13, fill=ORANGE, anchor="middle", bold=True)
        f.rect(wx + 264, y, 340, 30, stroke=GREEN, fill=SOFT[GREEN], rx=5)
        f.text(wx + 434, y + 20, f"写的人自己的 halfReads[{half}]（32 位）", size=13, fill=GREEN, anchor="middle")
        f.text(wx, y + 48, f"字 {k}", size=12, fill=MUTED)
    y += 72
    f.text(X0, y + 20, "tag", size=14, fill=ORANGE, bold=True)
    tx = X0 + lab_w
    for t, wd in (("写的人是第几代进程（低 8 位）", 330), ("轮次号 = bufferHalfRuns（23 位）", 420), ("有效位 = 1", 180)):
        f.rect(tx, y, wd, 30, stroke=ORANGE, fill="#ffffff", rx=5)
        f.text(tx + wd / 2, y + 20, t, size=13, fill=ORANGE, anchor="middle")
        tx += wd + 6
    y += 58
    y = para(f, X0, y, "代码：include/mooncake_worker.cuh:29–125（布局）、190–215（三个计数器）；src/mooncake_worker_host.cpp:221、251（taskCount）；"
             "src/mooncake_worker_thread.cpp:259–262（轮次加 1、选标志组）、304–579（写之前读 halfReads）、655–662（填标志）。数值按源码推算，没有在运行时打印核对。",
             width=FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 8)


# ---------------------------------------------------------------- membership change: why both sides wait forever

def fig_apply_mismatch():
    f = Fig("pgm_apply_mismatch", W, 100, "rank 3 接回时：只改成员表，两边会互相等不到",
            "rank 0 是老成员（rank 1、2 和它一样，省略），rank 3 重启后接回。实线箭头 = 实际写到哪；虚线框 = 这个 rank 自己在等哪。")
    y = 120
    f.text(X0, y + 22, "激活 rank 3 的视图到达之前，两边的计数器（数字是示意）：", size=15)
    cards = [("rank 0：已做 4 次 all_reduce", GREEN, "taskCount 4", "轮次：前半 2 · 后半 2"),
             ("rank 3：重启后本地预热过 1 次", PURPLE, "taskCount 1", "轮次：前半 1 · 后半 0")]
    for i, (nm, c, a, b) in enumerate(cards):
        cx = X0 + i * (FW / 2 + 10)
        f.rect(cx, y + 36, FW / 2 - 10, 40, stroke=c, fill=SOFT[c], rx=8)
        f.text(cx + 14, y + 62, nm, size=15, fill=c, bold=True)
        f.text(cx + 330, y + 62, a + "，" + b, size=15)
    y += 100

    pw, pg = (FW - 40) / 3, 20
    hw, hh = 190, 56
    cases = [
        ("什么都不清", RED, (0, 2), (1, 0), "写的位置不是对方等的位置"),
        ("只清 taskCount", RED, (0, 2), (0, 1), "位置对了，编号 2 ≠ 1"),
        ("taskCount 和轮次都清零（源码的做法）", GREEN, (0, 0), (0, 0), "位置、编号都对上"),
    ]
    names = ("前半块", "后半块")
    ph = 548
    for i, (title, tc, a, b, verdict) in enumerate(cases):
        px = X0 + i * (pw + pg)
        ok = a == b
        f.rect(px, y, pw, ph, stroke=tc, fill="#ffffff", rx=12, sw=2.4)
        f.text(px + 16, y + 30, title, size=17, fill=tc, bold=True)
        f.text(px + 16, y + 56, f"rank 0 算出：{names[a[0]]}，编号 {a[1]}", size=13, fill=GREEN, bold=True)
        f.text(px + 236, y + 56, f"rank 3 算出：{names[b[0]]}，编号 {b[1]}", size=13, fill=PURPLE, bold=True)
        bx = px + (pw - 2 * hw - 8) / 2
        # (owner, owner colour, writer, writer colour, where the writer writes, where the owner waits)
        for r, (owner, oc, writer, wc, wr, wt) in enumerate((("rank 3", PURPLE, "rank 0", GREEN, a, b),
                                                              ("rank 0", GREEN, "rank 3", PURPLE, b, a))):
            yy = y + 84 + r * 210
            f.text(px + 16, yy + 14, f"{owner} 的接收缓冲区", size=14, fill=oc, bold=True)
            cy = yy + 74
            lc = GREEN if ok else RED
            for k in range(2):
                hx = bx + k * (hw + 8)
                half_cell(f, hx, cy, hw, hh, names[k], "", MUTED)
                if wt[0] == k:
                    f.rect(hx - 5, cy - 5, hw + 10, hh + 10, stroke=lc, fill="none", rx=9, dash=True, sw=2.6)
                    f.text(hx + hw / 2, cy + hh + 28, f"{owner} 在等编号 {wt[1]}", size=13, fill=lc, anchor="middle",
                           bold=True)
                if wr[0] == k:
                    f.text(hx + hw / 2, cy - 36, f"{writer} 写，编号 {wr[1]}", size=13, fill=wc, anchor="middle", bold=True)
                    f.arrow([(hx + hw / 2, cy - 30), (hx + hw / 2, cy + 6)], wc, sw=2.6)
                    f.text(hx + hw / 2, cy + 42, f"编号 {wr[1]}", size=14, fill=wc, anchor="middle", bold=True)
        f.rect(px + 16, y + ph - 58, pw - 32, 42, stroke=None, fill=SOFT[tc], rx=8)
        f.text(px + pw / 2, y + ph - 31, ("对上了：" if ok else "对不上：") + verdict, size=15, fill=tc, anchor="middle", bold=True)
    y += ph + 34
    y = para(f, X0, y, "前两种：双方写的东西都落在对方不看的地方。对端进程活着，不算失败，所以不会超时退出，而是一直等下去。", width=FW, size=16,
             fill=RED, gap=26, bold=True)
    y = para(f, X0, y, "源码的做法（applyGroupState，mooncake_communicator.cpp:1855–1893、1920–1928）：有人加入的那一版视图里，全组每个 rank 都把 "
             "taskCount 和 bufferHalfRuns 清零，从同一个起点重新数。", width=FW, size=15, gap=24)
    y = para(f, X0, y, "halfReads 不清零：它记的是“我读到哪了”，旧的写入还可能在途。rank 0 清零前把旧的轮次交接给 rank 3，rank 3 读到 rank 0 的已读计数不小于它才开始写。",
             width=FW, size=14, fill=MUTED)
    finish(f, y - 8)


# ---------------------------------------------------------------- one GPU task, from submission to result

def fig_gpu_task():
    f = Fig("pgm_gpu_task", W, 100, "一个 GPU 上的 all_reduce：任务提交到哪，谁接手，谁算",
            "默认的 legacy GPU 路径，一片数据。调用方只是往一条 GPU 流上排 kernel；真正的传输由主机上的 Worker 线程做，两边通过一个任务槽交接。")
    lanes = [("应用线程", "调用 all_reduce 的线程", BLUE, 40, 262),
             ("GPU：这个槽专用的流", "kernel 按排队顺序执行", GREEN, 362, 262),
             ("任务槽 tasks_[0..3]", "主机内存，GPU 也能读写", ORANGE, 684, 172),
             ("Worker 线程", "主机上，每设备 1 个", PURPLE, 916, 262),
             ("对端 rank", "经 Transfer Engine", MUTED, 1238, 202)]
    top, bottom = 110, 1150
    for name, sub, c, lx, lw in lanes:
        f.rect(lx, top, lw, 52, stroke=c, fill=SOFT[c] if c != MUTED else GREY, rx=10)
        f.text(lx + lw / 2, top + 23, name, size=16, fill=c, anchor="middle", bold=True)
        f.text(lx + lw / 2, top + 43, sub, size=12, fill=MUTED, anchor="middle")
        f.line([(lx + lw / 2, top + 52), (lx + lw / 2, bottom)], LINE, dash=True)
    L = {i: (lx, lw, c) for i, (_n, _s, c, lx, lw) in enumerate(lanes)}

    def step(lane, y, hd, lines, h=62, c=None, fill="#ffffff"):
        lx, lw, lc = L[lane]
        f.box(lx, y, lw, h, hd, lines, color=c or lc, fill=fill, head_size=14, line_size=12)
        return y + h / 2

    def link(a, b, y, label=None, c=MUTED, dash=False):
        ax, aw, _ = L[a]
        bx, bw_, _ = L[b]
        p1, p2 = ((ax + aw, y), (bx, y)) if bx > ax else ((ax, y), (bx + bw_, y))
        f.arrow([p1, p2], c, dash=dash)
        if label:
            f.text((p1[0] + p2[0]) / 2, y - 7, label, size=12, fill=c, anchor="middle", bold=True)

    # ---- submission, on the caller's thread
    y = 190
    f.text(40, y, "提交（在调用方线程上，很快返回）", size=15, bold=True)
    y += 14
    step(0, y, "① all_reduce(GPU 张量)", ["Communicator 检查模式和名单", "→ worker_->putTaskCuda()"])
    step(0, y + 74, "② 选槽", ["4 个槽：0、1 给 CPU，2、3 给 GPU", "GPU 的两个轮着用，各配一条专用的流"])
    tx, tw, _ = L[2]
    cw = tw / 4
    for k in range(4):
        gpu = k >= 2
        f.rect(tx + k * cw, y + 96, cw - 4, 40, stroke=ORANGE if gpu else MUTED,
               fill=SOFT[ORANGE] if k == 2 else "#ffffff" if gpu else GREY, rx=5)
        f.text(tx + k * cw + (cw - 4) / 2, y + 121, "[%d]" % k, size=13,
               fill=ORANGE if gpu else MUTED, anchor="middle", bold=True)
    f.text(tx + cw - 2, y + 88, "CPU 用", size=12, fill=MUTED, anchor="middle")
    f.text(tx + 3 * cw - 2, y + 88, "GPU 用", size=12, fill=ORANGE, anchor="middle", bold=True)
    f.text(tx + 2 * cw + (cw - 4) / 2, y + 154, "这次", size=12, fill=ORANGE, anchor="middle", bold=True)
    f.text(tx + 3 * cw + (cw - 4) / 2, y + 154, "下次", size=12, fill=MUTED, anchor="middle")
    ym = step(0, y + 148, "③ 往这条流上排 4 个 kernel", ["只排队，不等它们执行", "大张量切成几片，就排几组"])
    qx, qw, _ = L[1]
    for k, t in enumerate(("a  拷进发送区", "b  enqueueTaskKernel", "c  归约 kernel", "d  readDoneKernel")):
        f.rect(qx + 20, y + 100 + k * 34, qw - 40, 28, stroke=GREEN, fill=SOFT[GREEN], rx=5)
        f.text(qx + 34, y + 119 + k * 34, t, size=13, fill=GREEN, bold=True)
    f.text(qx + qw / 2, y + 88, "排在流上，等着执行", size=12, fill=MUTED, anchor="middle")
    f.arrow([(L[0][0] + L[0][1], ym), (qx + 20, ym)], BLUE)
    step(0, y + 222, "④ 返回", ["先等 Worker 线程接手这一片", "再让调用方的流等这条流排空"])
    y += 300
    f.line([(40, y), (W - 40, y)], LINE)
    f.text(40, y + 26, "执行（在后台：GPU 流和 Worker 线程交替推进）", size=15, bold=True)
    y += 40

    # ---- execution
    step(1, y, "a  拷进发送区", ["用户张量 → 本组发送区的一块", "都在 GPU 显存里"])
    y += 76
    yb = step(1, y, "b  把任务写进槽", ["片的大小、用哪一块、哪个组", "然后 active = 1"])
    step(2, y, "[2] active = 1", ["参数已填好"], c=ORANGE, fill=SOFT[ORANGE])
    link(1, 2, yb, "写", GREEN)
    yw = step(3, y, "⑤ 轮询到 active", ["取这一块的轮次号", "bufferHalfRuns 加 1"])
    link(2, 3, yw, "看到", PURPLE)
    # the kernel spins while the worker thread does the transfer
    sx, sw_, _ = L[1]
    f.rect(sx + 40, y + 74, sw_ - 80, 286, stroke=GREEN, fill="#ffffff", rx=10, dash=True)
    f.text(sx + sw_ / 2, y + 206, "kernel b 在 GPU 上自旋", size=14, fill=GREEN, anchor="middle", bold=True)
    f.text(sx + sw_ / 2, y + 228, "等 active 变回 0", size=13, fill=GREEN, anchor="middle")
    f.text(sx + sw_ / 2, y + 250, "后面的 kernel 都排着", size=12, fill=MUTED, anchor="middle")
    y += 76
    yy = step(3, y, "⑥ 等对端读完上一轮", ["看对端的 halfReads", "不够新就发 READ 去读"])
    step(4, y, "对端的 halfReads", [], h=62, c=MUTED)
    link(3, 4, yy, "READ", PURPLE, dash=True)
    y += 76
    yy = step(3, y, "⑦ 写数据", ["发送区 → 每个成员的接收区", "一次 batch 交给 Transfer Engine"])
    step(4, y, "对端的接收区", ["属于我的那一格"], c=MUTED)
    link(3, 4, yy, "WRITE", PURPLE)
    y += 76
    yy = step(3, y, "⑧ 写标志", ["告诉每个成员：我的数据到了"])
    step(4, y, "对端的接收标志区", ["我的那个座位"], c=MUTED)
    link(3, 4, yy, "WRITE", PURPLE)
    y += 76
    yy = step(3, y, "⑨ 等齐别人的标志", ["别的 rank 也在往我的接收区写", "每个活跃成员的标志都到才往下"])
    step(4, y, "对端各自做 ⑤–⑧", ["数据、标志写进我这边"], c=MUTED)
    link(4, 3, yy, "WRITE", MUTED)
    y += 76
    yy = step(3, y, "⑩ 放开任务槽", ["active = 0"])
    step(2, y, "[2] active = 0", ["槽空了"], c=ORANGE)
    link(3, 2, yy, "清", PURPLE)
    step(1, y, "b  返回", ["kernel 看到 active = 0"])
    link(2, 1, yy, "看到", GREEN)
    y += 76
    step(1, y, "c  归约", ["接收区里各成员的格子相加", "结果写回用户张量"])
    y += 76
    yd = step(1, y, "d  halfReads 加 1", ["告诉对端：这一块我读完了", "别人可以再写它"])
    step(0, y, "⑪ 调用方的流继续", ["这条流排空 → 事件触发", "后面的计算和 work.wait() 往下走"])
    link(1, 0, yd, "流排空", GREEN)
    y += 88
    f.h = 0
    y = para(f, 40, y + 6, "谁在算：拷贝和归约是 GPU kernel（a、c）；网络传输是 Worker 线程调 Transfer Engine（⑦⑧）；两边只通过任务槽里的 active 这一位交接。"
             "Coordinator 和 Agent 全程不参与。", width=FW, size=15, gap=24)
    y = para(f, 40, y, "代码：allReduceGpu（src/mooncake_communicator.cpp:1040–1090）；putTaskCuda（src/mooncake_worker_host.cpp:259–351）；"
             "enqueueTaskKernel、readDoneKernel（src/mooncake_worker.cu:19–65）；Worker 线程的状态机（src/mooncake_worker_thread.cpp:246–911）。上游 3c1cfbf6。",
             width=FW, size=13, fill=MUTED, gap=20)
    finish(f, y - 8)


FIGS = [fig_double_buffer, fig_counters, fig_apply_mismatch, fig_gpu_task]

if __name__ == "__main__":
    for old in OUT.glob("pgm_*.svg"):
        old.unlink()
    for fn in FIGS:
        fn()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("pgm_*.svg"))))
