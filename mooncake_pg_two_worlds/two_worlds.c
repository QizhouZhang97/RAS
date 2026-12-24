/*
 * 一个进程同时属于两个 Mooncake PG world 的实验（C API，CPU communicator）。
 *
 * 三个子进程：
 *   A：world P 的 global rank 0，进程内跑 Coordinator_P
 *   B：world D 的 global rank 0，进程内跑 Coordinator_D
 *   X：先在 world P 里做 rank 1，然后不重启，再建一个 Context 接入 world D，
 *      最后退出 world P。之后再反向切回来。
 *
 * 主进程是导演：通过 socketpair 给子进程发一行命令，读一行结果。
 * 每一步之后做 all_reduce 求和（A 贡献 1，B 贡献 100，X 贡献 10），
 * 从结果能看出当时谁在哪个组里。
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "mooncake_pg.h"

#define WORLD_CAP 4  /* 每个 world 的 global rank 容量 */
#define GROUP_CAP 2  /* 每个组的座位数 */
#define LINE 1024

/* ------------------------------------------------------------------ 子进程 */

typedef struct {
    mooncakePgContext_t ctx;
    mooncakePgComm_t comm;
} World;

static World worlds[2]; /* 0 = P，1 = D */
static World* W(char w) { return &worlds[w == 'D']; }

static const char* err(void) {
    const char* e = mooncakePgGetLastError();
    return e && e[0] ? e : "(no detail)";
}

#define TRY(call)                                                            \
    do {                                                                     \
        mooncakePgResult_t r_ = (call);                                      \
        if (r_ != mooncakePgSuccess) {                                       \
            snprintf(out, LINE, "ERR %s: %s: %s", #call,                     \
                     mooncakePgGetErrorString(r_), err());                   \
            return;                                                          \
        }                                                                    \
    } while (0)

static void fmt_active(mooncakePgComm_t comm, char* buf, size_t n) {
    int32_t active[GROUP_CAP] = {0};
    if (mooncakePgCommGetActiveRanks(comm, active, GROUP_CAP) != mooncakePgSuccess) {
        snprintf(buf, n, "?");
        return;
    }
    size_t off = 0;
    for (int i = 0; i < GROUP_CAP; ++i)
        off += snprintf(buf + off, n - off, "%s%d", i ? "," : "", active[i]);
}

static void handle(char* line, char* out) {
    char cmd[32] = {0}, w = 'P';
    char arg[256] = {0};
    int a = 0, b = 0, c = 0, d = 0;
    sscanf(line, "%31s %c", cmd, &w);
    World* wd = W(w);

    if (!strcmp(cmd, "CTX")) { /* CTX <w> <global_rank> <coordinator 地址 | launch> */
        sscanf(line, "%*s %*c %d %255s", &a, arg);
        TRY(mooncakePgContextCreate(&wd->ctx));
        TRY(mooncakePgContextInitialize(wd->ctx, a, WORLD_CAP));
        if (!strcmp(arg, "launch"))
            TRY(mooncakePgContextLaunchCoordinator(wd->ctx, arg, sizeof(arg)));
        TRY(mooncakePgContextConnectCoordinator(wd->ctx, arg));
        snprintf(out, LINE, "OK %s", arg);
    } else if (!strcmp(cmd, "COMM")) { /* COMM <w> <组内 rank> <size> <extend 0/1> */
        sscanf(line, "%*s %*c %d %d %d", &a, &b, &c);
        int32_t ranks[GROUP_CAP];
        for (int i = 0; i < b; ++i) ranks[i] = i;
        mooncakePgCommConfig_t cfg = MOONCAKE_PG_COMM_CONFIG_INITIALIZER;
        cfg.groupId = w == 'P' ? "group_P" : "group_D";
        cfg.rank = a;
        cfg.size = b;
        cfg.maxGroupSize = GROUP_CAP;
        cfg.globalRanks = ranks;
        cfg.globalRankCount = (size_t)b;
        cfg.deviceType = mooncakePgDeviceCpu;
        cfg.idResolvePolicy = c ? mooncakePgIdResolveAttachOrExtend
                                : mooncakePgIdResolveCreateOrAttach;
        TRY(mooncakePgCommCreate(wd->ctx, &cfg, &wd->comm));
        snprintf(out, LINE, "OK");
    } else if (!strcmp(cmd, "AR")) { /* AR <w> <本进程的贡献> */
        sscanf(line, "%*s %*c %d", &a);
        int64_t in = a, sum = 0;
        int32_t hint[GROUP_CAP] = {0};
        mooncakePgCompletion_t done = NULL;
        TRY(mooncakePgAllReduceCpu(&in, &sum, 1, mooncakePgInt64, mooncakePgSum,
                                   wd->comm, hint, GROUP_CAP, &done));
        mooncakePgResult_t r = mooncakePgCompletionWait(done, 60 * 1000000LL);
        mooncakePgCompletionDestroy(done);
        if (r != mooncakePgSuccess) {
            snprintf(out, LINE, "ERR wait: %s: %s", mooncakePgGetErrorString(r), err());
            return;
        }
        char act[64];
        fmt_active(wd->comm, act, sizeof(act));
        snprintf(out, LINE, "OK sum=%lld active=[%s] failed_hint=[%d,%d]",
                 (long long)sum, act, hint[0], hint[1]);
    } else if (!strcmp(cmd, "JOIN")) {
        TRY(mooncakePgCommJoin(wd->comm));
        snprintf(out, LINE, "OK");
    } else if (!strcmp(cmd, "ACT") || !strcmp(cmd, "DEACT")) { /* ACT <w> <组内 rank> */
        sscanf(line, "%*s %*c %d", &a);
        int32_t rank = a;
        mooncakePgProposalResponse_t resp;
        memset(&resp, 0, sizeof(resp));
        if (cmd[0] == 'A')
            TRY(mooncakePgCommActivateRanks(wd->comm, &rank, 1, &resp));
        else
            TRY(mooncakePgCommDeactivateRanks(wd->comm, &rank, 1, &resp));
        snprintf(out, LINE, "%s status=%d epoch=%llu %s",
                 resp.status == mooncakePgProposalRejected ? "ERR" : "OK",
                 (int)resp.status, (unsigned long long)resp.newEpoch, resp.rejectReason);
    } else if (!strcmp(cmd, "DROPCOMM")) {
        TRY(mooncakePgCommDestroy(wd->comm));
        wd->comm = NULL;
        snprintf(out, LINE, "OK");
    } else if (!strcmp(cmd, "DROPCTX")) {
        TRY(mooncakePgContextDestroy(wd->ctx));
        wd->ctx = NULL;
        snprintf(out, LINE, "OK");
    } else {
        snprintf(out, LINE, "ERR unknown command %s", cmd);
    }
    (void)d;
}

static void child_main(const char* name, int fd) {
    char path[64];
    snprintf(path, sizeof(path), "logs/%s.log", name);
    int log = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (log >= 0) dup2(log, 2); /* Mooncake 自己的日志进文件，stdout 保持干净 */

    FILE* in = fdopen(fd, "r");
    char line[LINE], out[LINE];
    while (fgets(line, sizeof(line), in)) {
        line[strcspn(line, "\n")] = 0;
        if (!strcmp(line, "QUIT")) break;
        out[0] = 0;
        handle(line, out);
        for (char* p = out; *p; ++p)
            if (*p == '\n') *p = ' '; /* 一条回复只占一行 */
        dprintf(fd, "%s\n", out);
    }
    /* 尽力清理；失败也直接退出 */
    for (int i = 0; i < 2; ++i) {
        if (worlds[i].comm) mooncakePgCommDestroy(worlds[i].comm);
        if (worlds[i].ctx) mooncakePgContextDestroy(worlds[i].ctx);
    }
    _exit(0);
}

/* -------------------------------------------------------------------- 导演 */

typedef struct {
    const char* name;
    int fd;
    pid_t pid;
} Proc;

static Proc procs[3]; /* A、B、X */
static int failures = 0;

static void ask(Proc* p, const char* fmt, ...) {
    char line[LINE];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    dprintf(p->fd, "%s\n", line);
}

/* 读一行回复；超时或子进程死掉时返回 0 */
static int answer(Proc* p, char* out, int timeout_s) {
    size_t n = 0;
    out[0] = 0;
    while (n < LINE - 1) {
        struct pollfd pf = {p->fd, POLLIN, 0};
        if (poll(&pf, 1, timeout_s * 1000) <= 0) {
            snprintf(out, LINE, "ERR 导演等待 %s 超时（%d 秒）", p->name, timeout_s);
            return 0;
        }
        char ch;
        if (read(p->fd, &ch, 1) <= 0) {
            snprintf(out, LINE, "ERR 进程 %s 已退出", p->name);
            return 0;
        }
        if (ch == '\n') break;
        out[n++] = ch;
    }
    out[n] = 0;
    return strncmp(out, "OK", 2) == 0;
}

static void finish(void) {
    for (int i = 0; i < 3; ++i) ask(&procs[i], "QUIT");
    for (int i = 0; i < 3; ++i) {
        int status = 0, waited = 0;
        for (; waited < 100 && waitpid(procs[i].pid, &status, WNOHANG) == 0; ++waited)
            usleep(100 * 1000);
        if (waited == 100) kill(procs[i].pid, SIGKILL);
    }
    printf("\n%s。Mooncake 的日志在 logs/ 下。\n",
           failures ? "有步骤失败，后面的步骤没有执行" : "全部步骤通过");
    exit(failures ? 1 : 0);
}

static int report(Proc* p, const char* what, char* reply, int ok) {
    printf("    %-2s %-34s %s\n", p->name, what, reply);
    fflush(stdout);
    if (!ok) ++failures;
    return ok;
}

static int one(Proc* p, const char* what, const char* cmd, char* reply) {
    char buf[LINE];
    if (!reply) reply = buf;
    ask(p, "%s", cmd);
    if (!report(p, what, reply, answer(p, reply, 120))) finish();
    return 1;
}

/* 两个进程必须同时发起的操作：先都发出去，再都收回来 */
static int two(Proc* p1, const char* what1, const char* cmd1, Proc* p2,
               const char* what2, const char* cmd2) {
    char r1[LINE], r2[LINE];
    ask(p1, "%s", cmd1);
    ask(p2, "%s", cmd2);
    int ok1 = answer(p1, r1, 120), ok2 = answer(p2, r2, 120);
    report(p1, what1, r1, ok1);
    report(p2, what2, r2, ok2);
    if (!ok1 || !ok2) finish();
    return 1;
}

static void step(const char* title) {
    printf("\n== %s\n", title);
    fflush(stdout);
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    mkdir("logs", 0755);
    static const char* names[3] = {"A", "B", "X"};
    for (int i = 0; i < 3; ++i) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) return perror("socketpair"), 1;
        pid_t pid = fork();
        if (pid == 0) {
            close(sv[0]);
            child_main(names[i], sv[1]);
        }
        close(sv[1]);
        procs[i] = (Proc){names[i], sv[0], pid};
    }
    Proc *A = &procs[0], *B = &procs[1], *X = &procs[2];
    char addrP[LINE], addrD[LINE], cmd[LINE + 16];

    step("1. 建两个互不相干的 world：P = {A, X}，D = {B}");
    one(A, "起 Context_P 和 Coordinator_P", "CTX P 0 launch", addrP);
    one(B, "起 Context_D 和 Coordinator_D", "CTX D 0 launch", addrD);
    snprintf(cmd, sizeof(cmd), "CTX P 1 %s", addrP + 3);
    one(X, "起 Context_P，连 Coordinator_P", cmd, NULL);
    two(A, "建 group_P（创始成员）", "COMM P 0 2 0", X, "建 group_P（创始成员）", "COMM P 1 2 0");
    one(B, "建 group_D（只有自己，留 1 个空位）", "COMM D 0 1 0", NULL);
    two(A, "group_P all_reduce，期望 11", "AR P 1", X, "group_P all_reduce，期望 11", "AR P 10");
    one(B, "group_D all_reduce，期望 100", "AR D 100", NULL);

    step("2. X 不重启，再建一个 Context 接入 world D（此时一个进程里有两个 Context）");
    snprintf(cmd, sizeof(cmd), "CTX D 1 %s", addrD + 3);
    one(X, "起 Context_D，连 Coordinator_D", cmd, NULL);
    one(X, "以扩展方式建 group_D（隔离状态）", "COMM D 1 2 1", NULL);
    one(X, "group_D 本地 all_reduce，期望 10", "AR D 10", NULL);
    two(A, "group_P 照常，期望 11", "AR P 1", X, "group_P 照常，期望 11", "AR P 10");
    one(B, "group_D 照常，期望 100", "AR D 100", NULL);

    step("3. X 在 world D 里被激活：X 调 join，B 调 activate");
    two(X, "join group_D（阻塞到被激活）", "JOIN D", B, "activate 组内 rank 1", "ACT D 1");
    two(B, "group_D all_reduce，期望 110", "AR D 100", X, "group_D all_reduce，期望 110", "AR D 10");
    two(A, "group_P 同时还在，期望 11", "AR P 1", X, "group_P 同时还在，期望 11", "AR P 10");

    step("4. X 退出 world P：先停用，再销毁 Communicator 和 Context_P");
    one(A, "deactivate 组内 rank 1", "DEACT P 1", NULL);
    one(X, "销毁 group_P 的 Communicator", "DROPCOMM P", NULL);
    one(X, "销毁 Context_P", "DROPCTX P", NULL);
    one(A, "group_P 只剩自己，期望 1", "AR P 1", NULL);
    two(B, "group_D 不受影响，期望 110", "AR D 100", X, "group_D 不受影响，期望 110", "AR D 10");

    step("5. 反向：X 再接回 world P（D 变回 P 的前一半）");
    snprintf(cmd, sizeof(cmd), "CTX P 1 %s", addrP + 3);
    one(X, "重新起 Context_P，连 Coordinator_P", cmd, NULL);
    one(X, "以扩展方式建 group_P", "COMM P 1 2 1", NULL);
    two(X, "join group_P", "JOIN P", A, "activate 组内 rank 1", "ACT P 1");
    two(A, "group_P all_reduce，期望 11", "AR P 1", X, "group_P all_reduce，期望 11", "AR P 10");

    step("6. X 退出 world D");
    one(B, "deactivate 组内 rank 1", "DEACT D 1", NULL);
    one(X, "销毁 group_D 的 Communicator", "DROPCOMM D", NULL);
    one(X, "销毁 Context_D", "DROPCTX D", NULL);
    one(B, "group_D 只剩自己，期望 100", "AR D 100", NULL);
    two(A, "group_P 不受影响，期望 11", "AR P 1", X, "group_P 不受影响，期望 11", "AR P 10");

    finish();
    return 0;
}
