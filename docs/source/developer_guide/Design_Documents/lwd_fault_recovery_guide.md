# LWD 故障恢复场景与代码流程讲解

> 代码基线：vllm、vllm-ascend 的 `main_base_1222_br_fault` 整理后提交。
> 第一章复用 `lwd_fault_scenario_analysis_v3.md` 的“1.1 通信流程”，用于说明修改前的正常消息交互；后续章节说明故障场景及对应修复逻辑。
> 总体目标：**单序号/单 batch 优先恢复，连接级重建只作为最终兜底。故障请求返回明确错误，其他请求和后续请求继续运行。**

## 1. 修改前整体消息交互

### 1.1 通信流程

- **前缀协商、激活及最终 usage**：HTTP/SSE over TCP。
- **业务控制消息**：ZMQ over TCP，包括 Request、Range、C2E、PrefixReady、Refill、Abort、Heartbeat 等。
- **UP embedding / DOWN hidden states**：按部署使用 Host UCX 或 HCCL，复用同一控制流程；Host UCX 加载失败不会静默回退 HCCL。

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant E as 边侧
    participant G as 网关
    participant C as 云侧

    Note over E,C: 连接准备
    E->>C: HELLO（ZMQ：注册边云连接）
    C-->>E: LwdCloudParamsNotify（ZMQ：下发调度与前缀参数）
    C-->>E: LwdCloudHeartbeat（ZMQ：周期保活与重启检测）

    Note over U,C: 前缀协商与网关激活
    U->>E: 推理请求
    E->>G: LwdPrefixManifest（HTTP：查询前缀命中并请求激活）
    G->>C: 转发前缀协商请求
    C-->>G: LwdProbeResult（SSE：返回命中结果与请求代际）
    G-->>E: 返回协商结果并保持 SSE 连接

    Note over E,C: 正式请求注册与前缀预留
    E->>C: LwdRequestNotify（ZMQ：注册正式推理请求）
    Note over C: 创建请求并 pin 命中的 KV 块
    C-->>E: LwdPrefixReadyNotify（ZMQ：返回前缀预留结果）

    Note over E,C: UP prefill，可按多个批次重复
    loop 每个 UP 批次
        E->>C: LwdRangeNotify（ZMQ：预告本批请求范围与数据序号）
        E->>C: UCX UP embedding（数据面：传输本批 embedding）
    end

    opt 需要补传前缀 embedding
        C-->>E: LwdRefillNotify（ZMQ：请求补传指定范围）
        E->>C: LwdRangeNotify + UCX UP refill（控制与数据配对补传）
    end

    Note over E,C: DOWN 推理迭代，每个 cloud step 重复
    loop 每个 DOWN 批次
        par DOWN 数据与输出控制通过独立通道传输，按序号配对
            C->>E: UCX DOWN hidden states（数据面：回传隐藏状态）
        and
            C-->>E: LwdC2eNotify（ZMQ：说明 DOWN 批次及输出控制信息）
        end
        Note over E: 配对后执行 UNEMBED
        E-->>U: 返回增量推理结果
    end

    Note over U,C: 请求结束与资源清理
    alt 正常结束
        C-->>E: LwdC2eNotify（ZMQ：携带结束状态）
        C-->>G: usage（SSE：回传最终计费信息）
        G-->>E: 最终 usage 与 DONE（SSE：结束计费回传）
    else 用户取消或异常中止
        E->>C: LwdAbortNotify（ZMQ：中止请求并释放资源）
    end
```

本文后续使用以下通信阶段进行对照：

| 编号 | 通信阶段 | 对应内容 |
| --- | --- | --- |
| A | 连接准备 | HELLO、CloudParams、Heartbeat、数据链路建立 |
| B | 前缀协商与准入 | PrefixManifest、RequestNotify、PrefixReady、reservation/pin |
| C | UP prefill | RangeNotify、UP embedding、refill |
| D | DOWN 推理迭代 | C2eNotify、DOWN hidden states、UNEMBED |
| E | 请求结束与清理 | 完成通知、AbortNotify、usage 和资源释放 |

## 2. 故障恢复总览

### 2.1 基本原则

恢复按以下顺序逐级扩大影响范围：

```text
单请求/单 batch → 单序号操作 → 单连接及当前 owner epoch → 拆链重建
```

所有恢复动作都校验归属：

```text
连接：(edge_id, cloud_id, dp_idx) + owner_epoch
请求：request_id + prefix_nonce + owner_epoch
```

旧 epoch 的 Range、C2E、op_error、查询响应和迟到数据帧不得修改新会话状态。Cloud/Edge engine 是调度器、请求和输出状态的主要写者，UCX、watchdog 和心跳线程通过 WAKEUP、worker RPC 和 done MQ 协作。

当前实现**不重传 tensor、不保证透明续算**：控制元数据可以查询补齐，但 tensor 内容无法通过元数据还原，因此丢失的数据 batch 会被放弃，而不是只跳过某一次 decode 后继续生成。

### 2.2 主要超时与恢复层次

| 配置 | 当前值 | 用途 |
| --- | ---: | --- |
| `seqno_gap_timeout_s` | 5s | 控制序号缺口及数据 early gap 的乱序宽限 |
| `control_query_timeout_s` | 10s | 控制元数据查询，仅尝试 1 次 |
| `prefix_negotiation_timeout_s` | 60s | Cloud 等待首个有效 Range |
| `recv_pairing_timeout_s` | 60s | posted receive 无数据时的定向取消 |
| `request_progress_idle_timeout_s` | 60s | 无后续序号时 UP/DOWN 请求无进展的最终兜底 |
| `LWD_PEER_PROGRESS_TIMEOUT_S` | 10s | 心跳静默检测 |
| `LWD_PREFIX_READY_TIMEOUT_S` | 60s | Edge 等待 Prefix READY |
| 请求绝对执行期限 | 600s + max_tokens × 1s | 请求最终生命周期回收 |

UP 控制查询失败时，强制丢弃前最长等待约为 `5 + 10 = 15s`；DOWN 查询不通时保留缺口并打印 warning，等待心跳机制进行连接清理，不主动强制丢弃或断链。

```mermaid
flowchart TD
    A[发现异常] --> B{能否按序号或请求恢复}
    B -->|是| C[skip / abort 对应 batch]
    B -->|否| D{能否按单连接恢复}
    C --> E[清理资源并放行后续请求]
    D -->|是| F[退休当前 connection + epoch]
    D -->|否| G[拆链并重新建连]
    F --> E
    G --> E
```

### 2.3 正常接收 ACK 与恢复“补 ACK”的区别

本文的 ACK 指 **UCX 数据面的接收确认**，不是 ZMQ 控制消息的 ACK。RDMA put + doorbell 大帧路径中，正常 ACK 表示接收端已经接收对应数据，发送端可以释放并复用其 slot。

恢复流程中的“补 ACK”含义不同：接收端先为缺失 seqno 安装 tombstone，确保迟到数据不会被当作有效数据处理，再向发送端补发该 seqno 的数据面 ACK。它只表示**该序号已按故障恢复处理，发送端可以安全回收 slot**，不表示 C2E/Range 已补收到、hidden states/embedding 已正常消费或 batch 已成功完成。小 AM/eager 帧没有这套应用层 ACK。

```text
正常 ACK：数据已正常接收 → 释放发送 slot
恢复补 ACK：tombstone 已阻止旧数据交付 → 仅释放发送 slot，不重传、不确认业务成功
```

## 3. Edge → Cloud：UP 控制消息丢失

**对应 1.1 的 C 阶段：UP prefill 中的 `LwdRangeNotify`。**

### 3.1 触发条件

Cloud 期望 seqno=N，却先收到 seqno=M（M>N），说明 N 对应的 RangeNotify 可能丢失。

### 3.2 恢复流程

```text
缓存 M，不执行后续 Range
→ 等待 seqno_gap_timeout_s（5秒）
→ 向 Edge 查询 [N,M) 的 Range 元数据
→ 校验 epoch、区间和 next_seqno
→ discard_range 原子提交缺失区间
→ worker 跳过对应 UP receive
→ 按元数据中止受影响 batch
→ 重放已经就绪的后续 Range
```

元数据只包含请求 ID、nonce、RangeItem 和 prompt 布局，不包含 tensor。查询最多等待 10 秒，仅尝试 1 次；发送失败、响应超时或无效则本地强制丢弃。强制丢弃调度失败最多退避重试 5 次，缺口或 pending 超过 256、持续失败时重置连接。

```mermaid
sequenceDiagram
    participant E as Edge
    participant C as Cloud
    participant W as Cloud Worker
    E->>C: RangeNotify(seqno=M, M>N)
    Note over C: 暂存 M，发现 N 缺失
    C->>E: LwdSeqnoDiscardRequest([N,M))
    E-->>C: 元数据响应
    C->>W: skip UP recv(N)
    W-->>C: tombstone + FIFO 推进
    C->>C: abort N 对应 batch，执行 ready Range(M)
    Note over C: 查询失败1次后强制丢弃；强制丢弃调度连续失败才重置连接
```

UP owner 不完整时，不随意中止无关请求；后续 Range 还会通过 prompt offset 连续性检查识别无法继续的请求。

### 3.3 为什么需要控制元数据查询

序号本身只能说明“哪一条控制消息缺失”，不能说明其中有哪些请求、请求的 nonce 和 prompt 布局。仅按 seqno 直接跳过，可能误中止无关请求，也可能让缺少 embedding 的请求继续 prefill。查询缺口元数据是为了在恢复前确定**受影响请求及其归属**，从而优先做到 batch 级精确收容，而不是直接重置整条连接。

查询具有三个边界：

1. **只查询控制元数据**：请求 ID、nonce、RangeItem 和 prompt 布局可用于清理请求和检查连续性，但不能还原丢失的 tensor，因此不会通过查询重传 embedding/hidden states。
2. **查询是只读的**：响应对端不会因为一次查询就把对应记录标记为 discarded；只有接收端实际提交丢弃后，才退休对应元数据。
3. **查询不是恢复的必要前提**：对端不可达、查询响应丢失或记录已经不存在时，不能无限等待，必须转入本地兜底。

UP 和 DOWN 都查询，但目的略有差别：UP 主要避免 prompt 空洞和误中止；DOWN 还需要 token、finish 状态和资源结算信息，以判断输出完整性。

### 3.4 UP 查询失败后的超时强制丢弃

Cloud 发现 UP 缺口后，先等待 `seqno_gap_timeout_s=5s`，再对整个剩余缺口发起一次查询，最多等待 `control_query_timeout_s=10s`。发送失败、响应超时或无效都会直接进入本地强制丢弃，不再重试查询。因此进入本地强制丢弃前的典型最长等待约为：

```text
5 + 10 = 15s
```

UP 查询失败后，不再依赖对端回答，执行**本地强制丢弃**：

```text
将缺口标记为 owner_unknown / discarded
→ 为缺失 seqno 安装数据面 tombstone
→ 推进控制水位和 worker FIFO
→ 放行已经就绪的后续 Range
→ 按 prompt 连续性收容受损请求
```

跳过对应 receive 后，Cloud 根据后续 Range 的 prompt offset 连续性识别真正受损请求；owner 不完整时不随意中止无关请求。缺少 embedding 的请求不能继续 prefill，但连续且健康的请求可以继续。

DOWN 查询不通不走上述强制丢弃路径，其实际行为见 4.3。

迟到控制帧和数据帧由序号水位与 tombstone 丢弃；迟到查询响应不能撤销已经完成的本地恢复。这里的“丢弃”是放弃无法确认归属的控制序号及其受影响业务，**不是重传，也不表示请求成功**。

如果本地强制丢弃的调度本身失败，会在保持恢复状态的前提下进行有界退避，最多重试 5 次；持续失败、缺口或 pending 超过 256 时才重置当前连接。60 秒 `recv_pairing_timeout_s` 是数据 receive 配对兜底，与本节控制查询失败后的约 15 秒强制丢弃不是同一个计时器。

## 4. Cloud → Edge：DOWN 控制消息丢失

**对应 1.1 的 D 阶段：DOWN 推理迭代中的 `LwdC2eNotify`。**

### 4.1 触发条件

Edge 收到更大的 DOWN seqno，发现 C2E 缺口。

### 4.2 恢复流程

```text
缓存后续 C2E
→ 等待5秒并查询 Cloud 的 DOWN 元数据
→ discard_range 提交缺口
→ engine 调用本地 skip_seqno
→ collective_rpc 调用 worker 的 lwd_skip_down_recv_seqno
→ 推进 worker DOWN FIFO、释放 held future
→ 安装 tombstone，必要时补发数据面 ACK
→ 中止元数据中的请求
→ 将后续 ready C2E 重新入队
```

这里的“补 ACK”不是重发或确认 C2E，也不表示 DOWN batch 正常完成。它只用于释放 Cloud 的 DOWN 发送 slot；必须先安装 tombstone，再允许补 ACK，避免旧数据仍被消费（详见 2.3）。

其中 engine → worker 的 RPC 是关键修复，避免只在 engine 进程的空数据面单例上执行 skip，导致控制面显示已恢复、worker FIFO 却仍卡住。

C2E 同时包含 token、finish 和资源结算语义。查询响应明确返回元数据缺失或未知、形成 `owner_unknown` 时，不能假装该批次不存在，而是退休当前 `connection + epoch`，不继续执行无法确认归属的后续输出。

```mermaid
sequenceDiagram
    participant C as Cloud
    participant E as Edge Engine
    participant W as Edge Worker
    C->>E: C2eNotify(seqno=M, M>N)
    Note over E: 暂存 M，发现 N 缺失
    E->>C: LwdSeqnoDiscardRequest([N,M))
    C-->>E: DOWN 元数据响应
    E->>E: discard_range + abort 对应 batch
    E->>W: lwd_skip_down_recv_seqno RPC(N)
    W->>W: 推进 FIFO + tombstone + 补数据面 ACK
    E->>E: 将 ready C2E(M) 重新入队
```

### 4.3 DOWN 查询不通时保留缺口

DOWN 查询请求发送失败、响应超时或无效时，Edge 只打印 `DOWN metadata query failed ... keeping the gap pending for heartbeat-based recovery` warning：

- 不提交本地强制丢弃，不推进缺口控制水位；
- 不主动退休 `connection + epoch`，等待心跳机制判定并清理故障连接；
- 保留缺口和后续 pending C2E，不执行可能缺少输出的后续消息。

如果只是一次查询丢失而心跳持续正常，现有心跳状态机不会仅因这次查询失败判死连接。请求进度 watchdog 到期后仍会逐个中止无进展请求并释放其资源，但它不推进序号水位、不清除 recovery pending，也不 reset 健康连接。

## 5. Edge → Cloud：UP 数据帧丢失

**对应 1.1 的 C 阶段：UP embedding 数据面。**

### 5.1 有后续数据证据：快速恢复（仅 embedded）

5 秒 early-gap 加速适用于 embedded UCT/UCP：channel 通过 `on_early` 向 host receive watchdog 上报后续数据证据。

```text
Cloud 已 post UP receive(N)
→ 实际收到更大的 early seqno M
→ 记录同 epoch 的缺口证据
→ 再等待 seqno_gap_timeout_s（5秒）
→ N仍未完成则 discard_recv
→ tombstone + 补数据面 ACK + future 错误
→ 按 batch 中止请求并释放 staging
```

如果 N 在宽限期内正常到达，future 完成时会同时清除 receive deadline 和 gap 证据，不会误取消。发生断链或 snapshot epoch 推进时，旧证据也会被清除。

### 5.2 无后续证据：60 秒兜底

```text
posted receive 持续等待
→ recv_pairing_timeout_s（60秒）到期
→ 定向取消 op_id
→ tombstone + 补数据面 ACK + future 错误
→ 中止对应 batch
```

Ascend worker 对普通 UP 操作错误按 seqno 上报 op_error，等待 staged event 完成后释放设备与 host staging；只有确认的 `LwdLinkError` 才升级为连接级恢复。

```mermaid
flowchart TD
    A[post UP receive N] --> B{收到更大的 early seqno M?}
    B -->|是| C[记录同 epoch 缺口证据]
    B -->|否| D[保留60秒 receive deadline]
    C --> E{5秒内 N 完成?}
    E -->|是| F[正常交付并清除证据]
    E -->|否| G[discard_recv N]
    D --> G
    G --> H[tombstone + 补数据面 ACK]
    H --> I[中止 N 对应 batch 并释放 staging]
```

## 6. Cloud → Edge：DOWN 数据帧丢失

**对应 1.1 的 D 阶段：DOWN hidden states 与 UNEMBED。**

### 6.1 基本恢复流程

DOWN 数据恢复在 embedded UCT/UCP 中与 UP 使用同一套 early gap 和 receive timeout：

```text
有更大的 early data seqno → 5秒后定向取消
没有后续数据证据 → 60秒后定向取消
→ 安装 tombstone，必要时补发数据面 ACK（仅释放发送 slot）
→ worker future 返回 LwdSeqnoDiscarded
→ engine 中止该 seqno 对应的 batch
```

### 6.2 防止二次故障扩大

本次修复额外处理两类问题：

1. **发送失败仍公告 C2E**：Cloud `post_step` 先消费当前 step 的 op_error，再发送 pending C2E，避免 Edge 等待实际未发送的数据。
2. **已中止请求仍产生 UNEMBED 等待**：Edge abort 时检查 `unembed_notify_queue`，全量失效的通知被移除并同步执行 worker skip；仍有存活请求的 batch 保留，避免 phantom receive 和连续 60 秒假超时。

```mermaid
sequenceDiagram
    participant C as Cloud
    participant E as Edge Worker
    participant G as Edge Engine
    C->>E: DOWN seqno=M（M>N）
    Note over E: N 未交付，M 进入 early
    E->>E: 5秒后 discard_recv(N)
    E-->>C: 补数据面 ACK(N)，仅释放发送 slot
    E->>G: future error + batch req_ids
    G->>G: abort N 对应请求并清理全量失效 notify
    G->>E: 放行后续 UNEMBED(M)
```

## 7. 发送失败与发送 slot 长期无 ACK

**对应 1.1 的 C、D 阶段：UP/DOWN 数据发送。**

### 7.1 同步和异步发送失败

Cloud DOWN 的同步提交失败或 future 异步失败，通过 `_lwd_contain_down_send` 上报 op_error，并由 `post_step` 优先消费，停止正常 C2E/carrier。Edge UP 的异步 future 错误转为 `LwdTransferFailedError`，由 engine 中止对应 batch。

控制发送在 engine 已观测到失败时按消息类型收容：RequestNotify 失败撤销准入，RangeNotify 失败中止 UP batch，C2E 失败由 Cloud 按请求处理。每 peer 使用独立有界 FIFO，队满不会阻塞其他 peer。

但 `send_async()` 成功只表示共享 outbound 队列已接收消息。如果控制面 IO 线程随后发现目标 peer FIFO 已满，会丢弃该消息并记录计数，不会同步回调 engine。因此这种溢出不会立即触发上述分类收容，只能依靠后续 seqno gap 或请求 watchdog 完成最终恢复。

### 7.2 slot deferred 非阻塞重试

大帧采用 RDMA put + doorbell + ACK。若 seqno=N 没有 ACK，N+4 复用同一 slot 时会被 deferred。这里的 ACK 可以是正常接收确认，也可以是 2.3 的恢复补 ACK；两者对发送 slot 的释放作用相同，但业务含义不同：

```text
将任务重新排队，而不是卡住唯一 IO 线程
→ IO 线程继续接收 ACK、处理其他发送
→ ACK 到达后自动重试原任务
```

slot deferred 不设置独立的最终超时，避免底层接收仍在正常等待或恢复时误丢发送任务。接收恢复会补 ACK 并放行原任务；若发生断链、连接退休或关闭，则由 `_fail_all_pending` 等现有故障路径结算挂起操作、释放 staging/快照并重建连接。不能只清本地 `_slot_last`，否则可能覆盖接收端仍在使用的数据。

```mermaid
flowchart TD
    A[发送任务需要复用 slot] --> B{旧 ACK 已到?}
    B -->|是| C[正常 put + doorbell]
    B -->|否| D[重新排队]
    D --> E{ACK 是否恢复?}
    E -->|是| C
    E -->|否| D
    D -->|断链/退休/关闭| F[_fail_all_pending 结算并清理]
```

## 8. 心跳、断链与 peer restart

**对应 1.1 的 A 阶段：连接准备与保活。**

### 8.1 心跳裁决

```text
Cloud 每1秒发送 heartbeat
→ Edge 结合 heartbeat 和业务帧判断活跃
→ 10秒无活动进入 suspect
→ 停止新准入并发送 PING
→ 连续3次未确认进入 silent
→ 退休连接并触发数据面重建
```

恢复需要至少两帧且相隔 2 秒。`boot_id` 变化直接按对端重启处理。心跳 verdict 带单调 generation，engine 按序应用最新结果，已退休路由去重，避免重复 reset。

### 8.2 UCX 断链与重启清理

```text
_fail_all_pending
→ transport epoch 递增
→ 旧在途操作按 link_broken 完成
→ 清理 early/tombstone/slot/发送快照
→ FIFO reset_peer_baseline
→ 清 early-recv 账本
→ 重新建连
```

旧 epoch 的发送在真正 UCX 提交前还会再次检查，防止旧快照进入新链路。重新注册时先退休旧 epoch 请求，再将新 owner epoch 同步到 worker，同步成功后才允许新请求准入。

```mermaid
sequenceDiagram
    participant C as Cloud
    participant E as Edge
    participant W as Worker
    C-->>E: heartbeat / business frames
    Note over E: 10秒无活动 → suspect
    E->>C: PING × 3
    Note over E: 无响应 → silent
    E->>W: fail pending + reset baseline
    W->>W: epoch++，清理旧在途状态
    E->>C: 重新建连/注册
    E->>W: 同步新 owner epoch
    Note over E,W: 同步成功后才准入新请求
```

## 9. 动态成员移除与同名重建

**对应 1.1 的 A、E 阶段：连接释放和资源清理。**

动态连接释放时，除路由外还清理 heartbeat、UP/DOWN recovery stream、owner epoch、Range/DOWN 元数据、请求 deadline、prompt offset、UP 进度、probe 和协调客户端状态。AbortNotify 的目标连接使用 Cloud 名称构造，不能使用数字 `instance_id`，否则动态成员下无法路由到原 Cloud DP。

这里使用 `forget()` 而不是普通 `reset()`，使同名新会话从 `epoch=0、seqno=0、空缓存` 开始，避免旧会话污染新会话。

```mermaid
flowchart TD
    A[动态连接进入 draining] --> B[中止所属请求并移除 worker IO]
    B --> C[清理 heartbeat/recovery/元数据/progress]
    C --> D[forget 连接状态]
    D --> E[同名新会话 epoch=0、seqno=0]
    E --> F[重新建连并准入]
```

## 10. 请求生命周期恢复

### 10.1 Cloud Prefix 协商

**对应 1.1 的 B、C 阶段：reservation/pin 建立后等待首个 Range。**

```text
Cloud 完成准入并建立 reservation/pin
→ 启动60秒 waiter
→ 首个有效非refill Range到达后取消
```

abort、完成、连接退休和 shutdown 也会取消 waiter。旧 Timer 的 WAKEUP 即使已入队，处理时仍会重新检查 waiter、nonce 和 epoch，不会误取消新请求。到期后只释放对应请求及 reservation，并尝试发送 ERROR C2E。

### 10.2 UP/DOWN 无进展

统一使用 `request_progress_idle_timeout_s=60s`：

- UP 由有效 Range、连续 prompt 水位和 arrival 增长刷新；
- DOWN 由有效 C2E 和实际输出 token 刷新；
- heartbeat/PING/PONG 只表示连接活性，不能给请求无限续期。

到期只中止对应请求，不推进全局 seqno，也不 reset 健康连接。请求绝对执行期限 `600s + max_tokens × 1s` 用于 AbortNotify、最终 C2E 等长期缺失时的最终回收。

```mermaid
flowchart TD
    A[请求建立] --> B{是否持续有有效进度}
    B -->|是| C[刷新请求进度并继续]
    B -->|否| D{达到对应期限?}
    D -->|否| B
    D -->|Prefix 60s / progress 60s / 绝对期限| E[复核 request_id + nonce + epoch]
    E --> F[只中止该请求并释放资源]
```

## 11. 资源与队列保护

| 资源 | 限制与恢复方式 |
| --- | --- |
| Host 快照 | 不设额外 channel/rank 批数或字节配额；保留 epoch 和使用量记账，完成、失败及换代时结算 |
| Host staging | 不设额外单请求或实例字节配额；批次分配原子化，保留使用量记账并按引用计数延迟释放 |
| Early hints | 每连接 256，超限只隔离对应连接 |
| Early 完成报告 | 全局 pending+flushing 共 1024，溢出按积压选择 victim |
| Early/tombstone | 上限 4096，溢出显式重置连接，不静默淘汰制造新空洞 |
| 控制 pending/gap | 最大 256，超限重置连接 |
| DOWN 元数据 | 每连接最多 4096 条，并淘汰超过 300 秒的记录 |
| DOWN discard/deferred error | 各最多 256 条 |
| 完成终态报告 | 每连接去重，写失败保留并按 FIFO 重试 |

Host staging 在最后一个 batch/arrival plan 引用释放后才结算对应记账，防止旧请求和新请求同名混账。快照保留 clone 前的 epoch 与字节数记录，skip、abort、shutdown 和 epoch 推进都会结算对应记账；不再额外设置 channel/rank 或单请求/实例内存配额。

Host staging 的批次规划是原子操作：规划锁内先登记 batch/plan，再逐个分配请求 buffer。任一请求中途分配失败时，立即在锁内回滚 receive slot、batch/plan、新建 host、连接归属和字节记账，再将原异常交给外层 tombstone/skip/future 恢复路径；不会留下半批次状态，也不依赖固定容量预检。

```mermaid
flowchart TD
    A[提交传输或报告] --> B{容量是否充足}
    B -->|是| C[接纳并记账]
    B -->|否| D[只失败当前请求或隔离对应连接]
    C --> E[完成/skip/abort/reset]
    D --> F[其他连接继续]
    E --> G[释放或延迟归还额度]
    G --> F
```

## 12. 关键观测日志

| 日志 | 用途 |
| --- | --- |
| `DOWN metadata query failed ... keeping the gap pending for heartbeat-based recovery` | DOWN 查询发送失败、响应超时或无效；保留缺口和 pending，不主动断链 |
| `UP/DOWN interval discarded ... aborted=N` | 控制序号恢复及受影响请求数 |
| `data gap confirmed` | 数据 early gap 快速恢复 |
| `recv timeout released sender slot` | receive 超时后补数据面 ACK，仅释放发送 slot |
| `put deferred / put resumed` | slot 重试及 ACK 恢复 |
| `FIFO skip advanced` | worker FIFO 实际推进 |
| `recv tombstone installed` | UCX tombstone 实际生效 |
| `discarded fully aborted DOWN notify` | 清理全量失效 UNEMBED 通知 |
| `contained op error ... aborted=N` | 数据操作错误及请求收容 |

## 13. 总结

```text
控制消息丢失：
后续序号发现缺口 → 查询元数据 → 精确放弃对应 batch → 放行后续消息
UP 查询不通 → 本地强制丢弃并按 prompt 连续性收容
DOWN 查询不通 → warning 并保留 pending，等待心跳和请求 watchdog

数据消息丢失：
embedded 有后续数据帧 → 5秒 gap 恢复
无后续数据帧 → 60秒 receive 恢复
仍无有效请求进度 → 60秒请求级最终兜底
发送 slot 等待 ACK → 非阻塞重试，由对应接收恢复或连接故障收口

连接断链/重启：
心跳和 transport 确认 → epoch 隔离旧状态 → 清队列和资源 → 拆链重建
```

最终目标是：**故障 batch 明确失败，健康请求继续，后续新请求不受旧 epoch 污染；连接重置用于归属无法确认、协议状态无法收敛或心跳/传输确认故障的场景。**
