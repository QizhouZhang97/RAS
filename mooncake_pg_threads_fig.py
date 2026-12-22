#!/usr/bin/env python3
"""Thread model of Mooncake PG (figures/pgreading/pgt_threads.svg)."""
from mooncake_pg_reading_figs import (Fig, INK, MUTED, LINE, BLUE, ORANGE, PURPLE, SOFT)


def fig_threads():
    f = Fig("pgt_threads", 1280, 870, "Mooncake PG 的线程模型",
            "每个框是一类线程。控制面的状态机只在执行器线程上跑，数据面每个线程轮询自己的任务。")

    f.box(40, 110, 1200, 56, "调用线程（torch）：dist.* 集合通信和点对点，join_group / activate_ranks",
          color=BLUE, fill=SOFT[BLUE])

    # ---- control plane -------------------------------------------------
    f.rect(40, 220, 580, 580, stroke=PURPLE, fill=SOFT[PURPLE], dash=True)
    f.text(56, 248, "控制面", size=16, fill=PURPLE, bold=True)

    def cp(x, y, w, h, head, lines, dash=False):
        f.box(x, y, w, h, head, lines, color=PURPLE, fill="#ffffff", dash=dash,
              head_size=16, line_size=14)

    cp(60, 270, 250, 90, "coro_rpc 服务线程 × 2", ["只收包，不碰状态机"])
    cp(350, 270, 250, 90, "LinkManager poller", ["每轮探一个 peer", "空闲睡 200 ms，有活睡 10 ms"])
    cp(60, 430, 540, 100, "Agent 执行器",
       ["串行跑 AgentStateMachine，再执行它返回的动作", "最多 50 ms 一次 tick，心跳每 1 s 发一次"])
    cp(60, 620, 250, 90, "TransferEndpointInstaller", ["做会阻塞的端点安装"])
    cp(350, 620, 250, 90, "Coordinator 执行器", ["只在 rank 0", "另有 2 个 RPC 线程"], dash=True)

    f.arrow([(330, 166), (330, 426)], BLUE)
    f.text(338, 200, "提案：同步等回复；建组：post()", size=14, fill=BLUE)
    f.arrow([(185, 360), (185, 426)], PURPLE)
    f.text(193, 400, "post()", size=14, fill=PURPLE)
    f.arrow([(440, 360), (440, 426)], PURPLE)
    f.text(432, 400, "链路事件", size=14, fill=PURPLE, anchor="end")
    f.arrow([(520, 430), (520, 364)], PURPLE)
    f.text(528, 400, "启停探测", size=14, fill=PURPLE)
    f.arrow([(185, 530), (185, 616)], PURPLE)
    f.text(193, 580, "端点安装", size=14, fill=PURPLE)
    f.arrow([(475, 530), (475, 616)], PURPLE, both=True)
    f.text(483, 570, "RPC：心跳、", size=14, fill=PURPLE)
    f.text(483, 590, "提案、视图", size=14, fill=PURPLE)
    f.text(56, 760, "Agent 这一侧每个进程一套：5 个线程。", size=14, fill=PURPLE)
    f.text(56, 782, "状态机不加锁，所有改动排队到执行器线程。", size=14, fill=PURPLE)

    f.arrow([(600, 480), (656, 480)], PURPLE)
    f.text(628, 468, "生效", size=14, fill=PURPLE, anchor="middle")

    # ---- data plane ----------------------------------------------------
    f.rect(660, 220, 580, 580, stroke=ORANGE, fill=SOFT[ORANGE], dash=True)
    f.text(676, 248, "数据面", size=16, fill=ORANGE, bold=True)

    def dp(x, y, w, h, head, lines):
        f.box(x, y, w, h, head, lines, color=ORANGE, fill="#ffffff", head_size=16, line_size=14)

    dp(680, 270, 260, 100, "MooncakeWorker", ["每个设备 1 个", "忙轮询任务槽，做集合通信"])
    dp(960, 270, 260, 100, "P2P send / recv worker", ["每个设备各 1 个", "有任务自旋，没任务睡眠"])
    dp(680, 440, 260, 100, "HostTransferProxy", ["每个传输服务 1 个", "50 µs 轮询，代 GPU 发数据"])
    dp(960, 440, 260, 100, "RecoveryWorker", ["每个进程 1 个", "1 ms 扫一次故障 mailbox"])
    f.box(680, 610, 540, 70, "GPU kernel", ["调用方 stream 上的入队 kernel、设备集合通信 kernel"],
          color=MUTED, fill=SOFT[MUTED], dash=True, head_size=16, line_size=14)
    f.box(680, 720, 540, 60, "TransferEngine：三个传输线程往这里提交批次（自带线程，没读）",
          color=MUTED, fill=SOFT[MUTED], head_size=14)

    f.arrow([(760, 166), (760, 266)], BLUE)
    f.text(768, 200, "CPU 张量：填槽，等 future", size=14, fill=BLUE)
    f.arrow([(1090, 166), (1090, 266)], BLUE)
    f.text(1098, 200, "send / recv 入队", size=14, fill=BLUE)

    f.arrow([(950, 606), (950, 405), (880, 405), (880, 374)], MUTED)
    f.text(958, 410, "CUDA 张量：kernel 置任务槽", size=14, fill=MUTED)
    f.arrow([(810, 606), (810, 544)], MUTED)
    f.text(802, 582, "发送命令", size=14, fill=MUTED, anchor="end")
    f.arrow([(1090, 606), (1090, 544)], MUTED, both=True)
    f.text(1098, 582, "报故障，放行", size=14, fill=MUTED)

    f.text(40, 840, "入口：serialized_executor.h、agent_host.cpp、link_manager.cpp、mooncake_worker_thread.cpp、p2p_proxy.cpp",
           size=14, fill=MUTED)
    f.save()


if __name__ == "__main__":
    fig_threads()
    print("wrote pgt_threads.svg")
