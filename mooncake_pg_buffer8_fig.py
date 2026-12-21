"""Draw the double-buffer layout of a group of 8 ranks (figures/pgreading/pgx_buffer_8rank.svg).

Usage: python3 mooncake_pg_buffer8_fig.py   (no dependencies)

A standalone figure, not referenced by the reading notes. Sizes come from Mooncake upstream main
3c1cfbf6: kBufferSize = 16 MiB (include/mooncake_worker.cuh:29), chunk size
(src/mooncake_worker_host.cpp:193), slot offsets (src/mooncake_worker_thread.cpp:522-555),
flag layout (include/mooncake_worker.cuh:49-125).
"""

from mooncake_pg_components_figs import W, head, para
from mooncake_pg_reading_figs import BLUE, GREEN, INK, LINE, MUTED, ORANGE, PURPLE, SOFT, Fig

X0, FW, N = 40, W - 80, 8
GREY = "#f3f4f6"


def bar(f, x, y, w, h, t, c, sub=None, size=14):
    plain = c == MUTED
    f.rect(x, y, w, h, stroke=LINE if plain else c, fill=GREY if plain else SOFT[c], rx=6)
    f.text(x + w / 2, y + (h / 2 + 5 if not sub else h / 2 - 3), t, size=size, fill=c, anchor="middle", bold=not plain)
    if sub:
        f.text(x + w / 2, y + h / 2 + 17, sub, size=12, fill=MUTED, anchor="middle")


def main():
    f = Fig("pgx_buffer_8rank", W, 100, "8 个 rank 的组：双缓冲怎么布局",
            "以 rank 2 为例。CPU 路径和默认的 legacy GPU 路径；数字按 kBufferSize = 16 MiB、组容量 8 算。")

    y = head(f, X0, 140, 1, "rank 2 为这个组分配的内存：发送区、接收区各两块")
    bw, bg = 330, 26
    blocks = [("发送区 · 第 0 块", BLUE, "发送标志区 0"), ("发送区 · 第 1 块", BLUE, "发送标志区 1"),
              ("接收区 · 第 0 块", GREEN, "接收标志区 0"), ("接收区 · 第 1 块", GREEN, "接收标志区 1")]
    for i, (t, c, s) in enumerate(blocks):
        bx = X0 + i * (bw + bg)
        bar(f, bx, y, bw, 62, t, c, "16 MiB", size=16)
        bar(f, bx, y + 70, bw, 32, s, ORANGE, size=13)
    y += 128
    y = para(f, X0, y, "4 × 16 MiB = 64 MiB，都注册给 Transfer Engine。接收区和接收标志区是别的 rank 直接写进来的；发送区和发送标志区只有自己用。"
             "8 个 rank 每人都有这样一套。", width=FW, size=14)

    y = head(f, X0, y + 22, 2, "接收区的一块：8 个 rank 各占一格")
    cw = FW / N
    for k in range(N):
        own = k == 2
        bar(f, X0 + k * cw + 2, y, cw - 4, 64, f"rank {k} 写" + ("（自己）" if own else ""), PURPLE if own else GREEN,
            f"{2 * k}–{2 * k + 2} MiB")
    y += 88
    f.text(X0, y, "一片最大 = 16 MiB ÷ 8 = 2 MiB。", size=15, bold=True)
    f.text(X0 + 270, y, "格子起点 = 写的人的组内编号 × 这一片的大小。满片时 8 格正好占满 16 MiB。", size=15)
    y += 22
    f.text(X0, y + 22, "片小一些时（例：这一片 0.5 MiB），格子跟着缩小，后面空着：", size=14)
    y += 34
    sw = cw / 4
    for k in range(N):
        own = k == 2
        f.rect(X0 + k * sw + 1, y, sw - 2, 40, stroke=PURPLE if own else GREEN, fill=SOFT[PURPLE if own else GREEN], rx=4)
        f.text(X0 + k * sw + sw / 2, y + 26, str(k), size=14, fill=PURPLE if own else GREEN, anchor="middle", bold=True)
    bar(f, X0 + N * sw + 2, y, FW - N * sw - 2, 40, "4–16 MiB：这一片没用到", MUTED)
    f.text(X0, y + 60, "rank 2 的格子从 2 × 0.5 = 1 MiB 开始。格子的位置每片都可能不同，所以不能按“上次谁写过哪”来判断会不会覆盖。", size=13, fill=MUTED)
    y += 84

    y = head(f, X0, y + 22, 3, "发送区的一块：all_reduce 只放自己这一片")
    bar(f, X0 + 2, y, cw - 4, 50, "rank 2 的这一片", BLUE, "0–2 MiB")
    bar(f, X0 + cw + 2, y, FW - cw - 2, 50, "没用到（all_to_all、scatter 这类操作才按目标 rank 分成 8 格）", MUTED)
    y += 74

    y = head(f, X0, y + 22, 4, "一片 all_reduce：8 个 rank 互相写，rank k 把自己的数据写进所有人的第 k 格")
    gx, gw, gh = X0 + 190, 126, 30
    for c in range(N):
        f.text(gx + c * gw + gw / 2, y + 4, f"第 {c} 格", size=12, fill=BLUE if c == 2 else MUTED, anchor="middle",
               bold=c == 2)
    y += 12
    for r in range(N):
        ry = y + r * (gh + 4)
        f.text(gx - 12, ry + 21, f"rank {r} 的接收区", size=13, fill=PURPLE if r == 2 else INK, anchor="end", bold=r == 2)
        for c in range(N):
            wrote = c == 2
            f.rect(gx + c * gw + 2, ry, gw - 4, gh, stroke=BLUE if wrote else LINE, fill=SOFT[BLUE] if wrote else "#ffffff",
                   rx=4)
            f.text(gx + c * gw + gw / 2, ry + 21, f"rank {c} 写", size=12, fill=BLUE if wrote else MUTED, anchor="middle",
                   bold=wrote)
    f.rect(gx - 4, y + 2 * (gh + 4) - 4, N * gw + 8, gh + 8, stroke=PURPLE, fill="none", rx=7, sw=2.6, dash=True)
    nx = gx + N * gw + 26
    f.text(nx, y + 24, "蓝色一列", size=14, fill=BLUE, bold=True)
    f.text(nx, y + 46, "rank 2 发出的 8 次 WRITE", size=13)
    f.text(nx, y + 66, "（含写给自己）", size=13)
    f.text(nx, y + 2 * (gh + 4) + 21, "紫色虚线一行", size=14, fill=PURPLE, bold=True)
    f.text(nx, y + 2 * (gh + 4) + 43, "rank 2 归约时读的 8 格", size=13)
    y += N * (gh + 4) + 14

    y = head(f, X0, y + 22, 5, "接收标志区（每块一份）：2 组 × 64 个座位，8 个 rank 只用前 8 个")
    for s in range(2):
        ry = y + s * 40
        f.text(X0, ry + 22, f"标志组 {s}", size=14, fill=ORANGE, bold=True)
        for k in range(N):
            bar(f, X0 + 90 + k * 92, ry, 88, 32, f"rank {k}", ORANGE, size=13)
        bar(f, X0 + 90 + N * 92, ry, FW - 90 - N * 92, 32, "座位 8–63：空着（上限 64 个 rank）", MUTED, size=13)
    y += 98
    y = para(f, X0, y, "每个标志 16 字节，由那个座位的 rank 在写完数据后写进来。同一块的第 0、2、4… 轮用标志组 0，第 1、3、5… 轮用标志组 1。", width=FW, size=14)

    y = head(f, X0, y + 22, 6, "两块轮着用（例：计数从 0 开始，10 MiB 的张量切成 5 片，每片 2 MiB）")
    chips = [("片 1", 0), ("片 2", 1), ("片 3", 0), ("片 4", 1), ("片 5", 0)]
    cw2, cg = 240, 50
    for i, (t, blk) in enumerate(chips):
        cx = X0 + i * (cw2 + cg)
        c = GREEN if blk == 0 else BLUE
        bar(f, cx, y, cw2, 54, f"{t} → 第 {blk} 块", c, f"标志组 {(i // 2) % 2}", size=15)
        if i:
            f.arrow([(cx - cg + 4, y + 27), (cx - 4, y + 27)], MUTED)
    y += 76
    f.text(X0 + 2 * (cw2 + cg), y, "↑ 又轮到第 0 块：写每个对端之前，先确认它已经把片 1 读完（看它的 halfReads）", size=14, fill=ORANGE,
           bold=True)
    y += 30
    y = para(f, X0, y, "代码：kBufferSize（include/mooncake_worker.cuh:29）；片的大小（src/mooncake_worker_host.cpp:193）；"
             "写到哪一格（src/mooncake_worker_thread.cpp:522–555）；标志区（include/mooncake_worker.cuh:105–125）。上游 3c1cfbf6。",
             width=FW, size=13, fill=MUTED, gap=20)
    f.h = int(y) + 10
    f.save()


if __name__ == "__main__":
    main()
