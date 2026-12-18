# Mooncake PG 代码阅读笔记

代码版本：上游 Mooncake `main`，`3c1cfbf6`。路径都相对 `mooncake-pg/`。

## 1. PG 是做什么的

Mooncake PG 是一个 `torch.distributed` 后端，位置和 NCCL 后端相同，底下用 Mooncake Transfer Engine（TE）传数据。它提供两类能力：

- **通信**：集合通信（`all_reduce`、`all_gather`、`broadcast`、`reduce_scatter`、`all_to_all`、`barrier` 等）和点对点（`send` / `recv`）。
- **成员可变**：组在运行中可以摘掉故障成员、接回成员、扩容、缩容，不用重建组。NCCL 后端的成员在建组时就固定了，做不到这一点。

成员可变靠一个简单的模型：**座位固定，人可以不在**。

- 建组时按 `max_group_size` 预留好 rank 槽位，之后槽位不增不减，也不重新编号。
- 哪些槽位当前参与通信，由 `active_ranks` 掩码单独记录。
- 摘人、接回、扩容、缩容，都只是改这张掩码。

例如容量 5、初始 4 人的组，rank 3 故障后再有新 rank 4 加入：

```text
初始        active_ranks = [1, 1, 1, 1, 0]
rank 3 故障  active_ranks = [1, 1, 1, 0, 0]
rank 4 加入  active_ranks = [1, 1, 1, 0, 1]
```

## 2. 有哪些角色

每个进程里有一份 PG 上下文（`MooncakePGContext`），里面是下表这些角色。只有 Coordinator 是全局唯一的，其余每个进程各有一份。

| 角色 | 数量 | 职责 | 代码 |
|---|---|---|---|
| **Coordinator** | 全局 1 个，在 global rank 0 | 唯一的裁决者。记录每个进程的状态和每个组的成员状态，决定成员怎么变，把结果发给所有 Agent | `src/control_plane/coordinator.cpp` |
| **Agent** | 每进程 1 个 | 进程在控制面的代表。向 Coordinator 注册、发心跳、上报链路情况；收到新视图后应用到本地各个 Communicator | `src/control_plane/agent.cpp`、`agent_host.cpp` |
| **LinkManager** | 每进程 1 个 | 维护本进程到其他 rank 的 TE 链路，产出链路通 / 断事件给 Agent | `src/control_plane/link_manager.cpp` |
| **Communicator** | 每进程每组 1 个 | 一个组在本进程里的对象。对上接 PyTorch 的调用，对下把任务交给 Worker；保存本地的 `active_ranks` | `src/mooncake_communicator.cpp` |
| **集合通信 Worker** | 每进程每设备 1 个 | 后台线程，真正执行集合通信：把数据写到各 peer 的接收缓冲区，等对方的数据到齐，做归约 | `src/mooncake_worker_thread.cpp` |
| **P2P Proxy** | 每进程每组 1 个，轮询线程按设备共享 | 执行点对点收发 | `src/p2p_proxy.cpp` |
| **Transfer Engine** | 每进程 1 个 | 底层传输（RDMA 等）。PG 只调用它，不属于 PG | `mooncake-transfer-engine/` |

最上面还有一层薄的接入层（`torch/src/mooncake_backend.cpp`），把 `c10d::ProcessGroup` 的接口转给 Communicator，本身没有逻辑。

可以把这些角色分成两面：

- **控制面**：Coordinator、Agent、LinkManager。决定“谁在组里”，走 RPC，慢（秒级）。
- **数据面**：Worker、P2P Proxy、TE。负责“把数据送到”，不做任何成员决定。

Communicator 夹在中间，是两面的交汇点。

## 3. 角色之间怎么配合

### 3.1 两套状态

Coordinator 手里有两套互相独立的状态，后面的流程都是在改它们。

- **进程状态 `RankState`**，和组无关，说的是这个进程能不能通信：
  - `Offline`：没有可用的 Agent 会话。
  - `Synced`：Agent 已连上，但链路还不满足要求。
  - `Healthy`：Agent 已连上，并且和其他健康 rank 双向连通。
- **组成员状态 `GroupMemberState`**，说的是这个 rank 在某个组里的身份：
  - `Inactive` → `AwaitingActivation` → `Active` 是加入的路径。
  - `Active` → `Inactive` 是被摘除或主动离开。

一个 rank 要参与某个组的通信，必须进程是 `Healthy`，同时在这个组里是 `Active`。

Coordinator 每次改完成员，会生成一份新的 `GroupView`（带递增的 epoch）发给各 Agent。Agent 应用到本地 Communicator 后回一个确认。

### 3.2 建组

1. 每个进程启动 PG 上下文。rank 0 额外启动 Coordinator，其他进程通过它的地址连上去。
2. 各进程的 Agent 向 Coordinator 注册，之后每 1 秒发一次心跳。
3. LinkManager 和其他 rank 建立 TE 链路，Agent 把链路情况报给 Coordinator。Coordinator 据此把互相连通的 rank 标成 `Healthy`。
4. 每个进程创建 Communicator：注册收发缓冲区，把缓冲区地址（端点）发布给 Coordinator，再向 Coordinator 登记这个组。
5. 成员到齐后，Coordinator 把创始成员直接标成 `Active`，下发第一份 `GroupView`。各 Communicator 拿到所有 peer 的端点，组可以用了。

### 3.3 正常通信

正常通信只走数据面，不经过 Coordinator。

**集合通信**（以 `all_reduce` 为例）：

1. PyTorch 调用到 Communicator，Communicator 把任务放进 Worker 的队列。
2. Worker 按本地的 `active_ranks`，把自己的数据通过 TE 直接写进每个活跃 peer 预先注册好的接收缓冲区，再写一个同步标志表示“我的数据到了”。
3. Worker 等所有活跃 peer 的标志到齐，然后对收到的数据做归约，写回用户缓冲区。

**点对点**由接收方驱动：

1. 接收方从接收池里留出一块空间，给发送方写一个 credit，说明“往这里写、写多长”。
2. 发送方看到 credit 后把数据写过去，再回一个 ack。
3. 接收方看到 ack，把数据拷进用户缓冲区，归还空间。

### 3.4 故障摘除

1. Worker（或 P2P Proxy）传输失败或超时（默认 10 秒）。它只做两件事：在本次操作的 `failed_ranks_hint` 里记下是哪个 peer，然后把这条观察交给 Agent。**它不改成员。**
2. Agent 把观察上报给 Coordinator。
3. Coordinator 收到负面证据后开一个对账窗口（默认 30 秒），等其他 rank 的报告也到。各 rank 看到的情况可能不一样，所以不能凭一份报告就下结论。
4. 另一条线：如果某个 Agent 的心跳 30 秒没到，Coordinator 直接把它标成 `Offline`。
5. 窗口关闭时，Coordinator 综合所有报告，算出互相连通的健康集合，更新 `RankState`。对开了自动摘除的组，把不健康的活跃成员改成 `Inactive`，下发新 `GroupView`。
6. 各 Agent 应用新视图，Communicator 的 `active_ranks` 更新，之后的通信跳过被摘掉的 rank。

失败的那次操作默认会自动调用 `sync_after_failure`，等对账结束、拿到新视图后才返回。所以调用方看到失败返回时，本地的 `active_ranks` 已经是新的。这个行为可以用两个开关调整：

| `auto_deactivate_on_failure` | `auto_sync_on_failure` | 效果 |
|---|---|---|
| true | true | 默认。PG 摘人，失败的操作等对账完才返回 |
| true | false | PG 摘人，失败的操作立刻返回，框架稍后自己调 `sync_after_failure` |
| false | false | PG 只报告，框架自己决定摘谁，调 `deactivate_ranks` |

### 3.5 加入（扩容、替换、原位接回）

三种情形走同一条流程，分两步，由两方分别发起：

1. **加入方**创建 Communicator。此时它处于隔离状态，有效成员只有自己，可以做本地初始化和预热，不影响现有成员。
2. 加入方准备好后调 `join_group`：排空手上的旧任务，成员状态变成 `AwaitingActivation`，然后阻塞等待。
3. **现有成员**（任意一个在线 rank）调 `activate_ranks`。
4. Coordinator 检查条件：目标 rank 是 `AwaitingActivation`、进程是 `Healthy`、端点已发布，并且激活后的整个活跃集合两两连通。条件不满足就先挂着，直到满足或超时。
5. 条件满足后，Coordinator 下发新 `GroupView`，等相关 rank 都确认应用，`join_group` 和 `activate_ranks` 才一起返回。

三种情形的差别只在第 1 步之前：

- **扩容**：新进程占用一个从没用过的预留槽位。
- **替换**：新进程用原来的 global rank 重新注册 Agent。Coordinator 把这个 rank 的 epoch 加一，旧进程留下的链路记录和端点全部作废。
- **原位接回**：进程没死，只是数据面一度不通而被摘掉。链路恢复后同一个进程直接调 `join_group`，不用重启。

### 3.6 计划缩容

1. 框架先停止在旧成员上发起新操作。
2. 任意在线 rank 调 `deactivate_ranks`。
3. Coordinator 把目标从 `Active` 改成 `Inactive`，下发新视图，等确认后返回。

被缩掉的进程没有被标成不健康，Agent 会话和链路都还在。想回来就再走一遍 3.5。

## 4. 几点值得记住的

- **数据面只报告，控制面才裁决。** Worker 和 P2P Proxy 看到的失败只是证据，成员只由 Coordinator 改。
- **`failed_ranks_hint` 和 `active_ranks` 不是一回事。** 前者是某个 rank 在某次操作里的单方面观察，后者是 Coordinator 对账后的结论。
- **Coordinator 是单点。** 它固定在 global rank 0，没有高可用；rank 0 挂了，成员就没法再变。
- **`size` 不是人数。** 它是最高活跃 rank 加一，中间可以有空位。要知道有几个人参与，得数 `active_ranks`。
