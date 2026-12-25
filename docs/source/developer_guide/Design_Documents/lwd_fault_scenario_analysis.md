# LWD 边云通信故障恢复设计与实现

本文描述 vllm 与 vllm-ascend 当前 LWD 边云通信故障恢复实现。范围包括 Host UCX 数据面及 ZMQ 控制面；HCCL 数据面不在本次改造范围。usage 沿用基线统计与返回路径，不包含本次已移除的对账、ACK 和补查机制。

## 1. 目标与故障域

故障恢复的目标是让丢失的消息、数据帧或操作产生**有界的局部失败**：不把缺失批次当成正常结果继续执行，不重放 tensor，也不承诺透明续算；同时避免单个请求、序号或连接拖住共享线程和其他连接。

| 故障域 | 典型触发 | 恢复边界 |
|---|---|---|
| 序号级 | 单个或连续少量 seqno 丢失、单次元数据查询失败 | 恢复当前缺口，按方向决定继续交付还是收容受影响请求 |
| 请求级 | 单个数据帧/op 失败、prompt 出现空洞、请求长期无进展或超过执行期限 | 只终止对应 `request_id + prefix_nonce`，释放其资源 |
| 连接级 | UCX 明确 broken、持续协议故障、不可调和的布局/epoch 矛盾、DOWN 缺号归属未知 | 只退休当前 `LwdConnectionId + owner_epoch`，不关闭共享 listener/context，不影响其他连接 |

Cloud/edge engine 是 scheduler、请求、KV、路由和用户输出的唯一写者。watchdog、心跳和控制面 IO 线程只维护各自的定时器/队列状态，通过线程安全命令或 engine 事件完成请求收尾。

## 2. 归属与序号保序

- 连接由 `(edge_id, cloud_id, dp_idx) + owner_epoch` 标识；请求由 `request_id + prefix_nonce + owner_epoch` 标识。
- 请求准入时记录所属连接与 epoch。完成通知、Range、op error、seqno 查询响应均校验 epoch；旧代际事件不能修改新请求状态。
- 每连接、方向和 epoch 独立维护控制水位 `next_seqno` 与 pending 重排缓存。序号等于水位时交付；小于水位时按重复/迟到消息忽略；大于水位时暂存并启动 gap 恢复。
- `down_seqno=-1` 的诊断消息不参与水位。pending 上限为 `LWD_MAX_CONTROL_GAP=256`；超限或持续无法收敛时按当前连接协议故障处理。
- 只有有效业务事件推进请求进度：Edge 侧为接收并提交 C2E/输出，Cloud 侧为首个 Range、连续 UP arrival 或明确终态。Heartbeat、PING/PONG 仅表示链路活性，不能刷新请求进度或执行期限。

## 3. 控制序号缺口恢复

观察到后续序号 `M > next_seqno` 时，缺口为 `[next_seqno, M)`。`LwdSeqnoRecovery` 先等待并在窗口内接收已补到的序号，再对**整个剩余缺口**做一次查询和恢复，避免逐序号串行等待。

```mermaid
flowchart TD
    A[收到 M > next_seqno] --> B[暂存 M 并启动 gap 定时器]
    B -->|默认 5 秒到期| C[向原对端查询整段缺口元数据]
    C -->|元数据可用| D[精确终止归属请求并登记 tombstone]
    C -->|查询超时/发送失败| X{方向}
    X -->|UP| E[为未知序号登记 tombstone]
    X -->|DOWN| Y[warning 保留缺口，等待心跳清理]
    C -->|响应缺失/未知| E
    E -->|UP| F[跳过缺口并检查 prompt 连续性]
    E -->|DOWN| G[退休当前 connection+epoch]
    D --> H[推进水位并释放连续 pending 后缀]
    F --> H
```

- **查询只读**：响应方不因一次查询提前把账本标为 discarded；只有接收方实际提交丢弃后才退休对应元数据。迟到或重复响应对已恢复水位无副作用。
- **元数据可用**：按账本中该 seqno 的全部 `request_id + nonce` 幂等终止受影响请求，并释放 KV、reservation、refill 和 staging。同一请求出现在多个缺失批次时只生成一个终态。
- **UP 元数据未知**：为缺号建立数据面 tombstone 后强制跳过，使水位能越过空洞；随后按请求检查连续 prompt offset。若后续 chunk 的 offset 大于该请求的连续提交水位，只 abort 该请求；偏移连续的其他请求继续执行，不能带着缺失的 embedding 做 prefill。
- **DOWN 查询不通**：只打印 warning，保留缺口和后续 pending 消息，不提交强制丢弃、不主动退休连接，等待心跳机制清理故障连接。
- **DOWN 元数据明确缺失或未知**：先为缺号建立 tombstone，再按输出完整性优先退休当前 `connection+epoch`，不释放后续 `M`。因为 C2E 同时携带 token、finish 状态和资源结算语义，不能跳过中间输出后仍返回正常 finish；其他连接不受影响。
- 多个独立缺口按顺序分别恢复，不共享超时。强制丢弃调度失败时保持恢复状态进行有界退避重试；持续失败才退休当前连接。迟到控制帧、数据帧由数据面 tombstone 丢弃。

## 4. 请求进度超时与执行期限

请求 watchdog 覆盖没有后续消息可触发 gap 恢复的情况。超时检查只清理对应请求，不推进全局序号水位，也不 reset 健康连接。

| 阶段 | 默认值 | 计时与动作 |
|---|---:|---|
| Cloud prefix 协商 | `prefix_negotiation_timeout_s=60s` | 从 RequestNotify 准入、reservation pin 建立起计时；首个有效 Range、完成、abort、连接退休或 shutdown 时取消；到期只释放该请求及其 pin |
| Cloud UP 传输无进展 | `request_progress_idle_timeout_s=60s` | 首个有效 Range 后及每次连续 UP 进度后刷新；到期只终止该请求并尝试发送 ERROR C2E |
| Cloud 绝对执行期限 | 复用共享常量 `LWD_REQUEST_EXECUTION_TIMEOUT_S=600s`、`LWD_REQUEST_EXECUTION_PER_TOKEN_S=1s` | 与 gateway 请求预算使用同一定义，准入时计算 `deadline = now + base + max_tokens × per_token`；正常 decode、C2E/DOWN、心跳均不续期；用于 AbortNotify/最终 C2E 丢失后的最终回收 |
| Edge 首个 DOWN 回退 | 与 Cloud 共用上述执行预算 | 首次为该请求建立进度时按当次 Range 时刻计算绝对期限，后续 Range/进度刷新保留原期限；Cloud 先有机会按同一期限回收并返回终态 |
| Edge 持续 DOWN 无进展 | `request_progress_idle_timeout_s=60s` | 已收到有效 DOWN 后，每次有效 C2E/已投递 token 刷新；超时只终止该请求 |

各阶段直接使用表中的专用阈值，不再提供旧式统一 idle 回退；Edge 首个 DOWN 回退不使用独立固定阈值，而使用与 Cloud 共用的执行期限。

Cloud 在 engine 线程每秒巡检 UP 进度和执行期限；Edge 同样在执行循环内巡检。到期后在 engine 单写者上下文重新核对 `request_id + nonce + owner_epoch`，幂等停止调度、生成一个本地终态、释放 KV/reservation/staging/路由，再尽力通知对端；通知失败不阻塞本地清理，也不影响同连接其他健康请求。

## 5. 控制面、心跳与 prefix 协商

### 5.1 控制面隔离

- 每个 peer 使用独立的有界 FIFO。heartbeat、PING、PONG 为 liveness 优先类，C2E、Range 等为普通类；同优先级保序。某个 peer 队列满时只丢弃该 peer 的新 payload 并记录计数，不停止共享 outbound、其他 peer 或 liveness 投递。
- `send_async()` 只向 inproc outbound 投递，网络 socket 仍由控制面 IO 线程独占；云侧心跳注册到控制面 I/O tick，不再依赖 engine step。
- 解码失败或类型不支持的消息只记录并丢弃，不能使整个 EngineCore/监听线程退出。请求相关发送失败按影响范围收尾：RequestNotify 失败撤销准入，Range 失败只收容当前批，C2E/Abort 失败仅影响对应通知。

### 5.2 心跳状态机

- Edge 连续超过静默阈值未收到有效帧时进入 `suspect`：关闭新请求准入但不立即 teardown，由控制面发 PING；只有连续 PING 未确认才转 `silent` 并退休连接。
- 收到有效帧后仍需连续确认并满足最小保持/时间条件才恢复为 `active`。`boot_id` 变化直接按对端重启收容，不等恢复迟滞。
- 每个 verdict 带单调 `generation`；engine 只按序应用最新裁决。心跳监控线程/IO 线程不直接修改 scheduler 状态；失败路由通过 `failed_routes` 去重并只重置一次。

### 5.3 Prefix 协商竞态

首个 Range 被接受时记录 `negotiated_generations[request_id] = (nonce, owner_epoch)` 并取消协商 waiter。随后到达的 ADD 若发现相同 nonce/epoch 已完成协商，不再安装迟到超时；陈旧 Range 也不会取消新代际 waiter。超时事件只投递 engine 队列，在 engine 内重新核对归属后走本地 abort 路径。

## 6. UCX 数据面操作恢复

### 6.1 操作、取消与错误分类

- 数据面操作新增单调 `op_id`、`cancelled`、`link_broken` 和 epoch 语义。`LwdSeqnoError/LwdSeqnoDiscarded` 表示单个操作失败或主动丢弃，只有传输层确认的 `LwdLinkError` 才可触发连接级恢复。
- 接收 watchdog 记录已提交接收的 deadline。到期后在 UCX I/O 线程按 `op_id` 定向取消，已 post 的接收由 IO 线程在正常完成与取消之间裁决；取消/普通操作错误只结束对应 future，并确保目标 buffer 保留到实际拷贝/完成回收。
- 链路异常或关闭时，失败全部未完成操作、归还 staging 租约并唤醒等待者，避免 future 永久 pending。关闭流程幂等，正常关闭与异常退出映射为不同错误。

### 6.2 tombstone、重连与完成顺序

- 已丢弃的 `(connection, epoch, channel, seqno)` 通过 tombstone 下沉到数据面交付路径；迟到/提前到达的数据直接释放，不进入 early store 或触发 H2D。
- 发送侧用独立 retire 控制帧携带 `(seqno, transport_epoch)` 退休发送 tombstone；只有 epoch 精确匹配才生效。early store 达上限时显式失败当前连接，不再淘汰最旧帧制造新的序号空洞。
- UCP 与 UCT 共用 epoch 契约：重连/替换递增 transport epoch，旧 epoch 的排队快照和发送被取消或拒绝；实际 UCX 提交前再次校验 epoch。UCT 跟踪 put/AM 在途发送；完成状态非成功时失败整个通道、把在途操作标为 `link_broken` 并唤醒等待者，失败的 RDMA put 不发送 doorbell。
- 发送完成路径先把 future 写成不可覆盖的终态，再释放快照/退休 tombstone，最后置完成事件；因此 cancel/error 不会被等待者误判为成功。

## 7. 资源上界与清理完成

### 7.1 主要预算和默认值

| 配置/状态 | 默认上限 | 作用 |
|---|---:|---|
| `LWD_PEER_PROGRESS_TIMEOUT_S` | 10 s | 对端无活动进入心跳静默判定，以及已提交数据接收等待配对的共同无进展期限 |
| `LWD_MAX_CONTROL_GAP` | 256 | 单个控制缺口最多跟踪的序号数量 |
| DOWN metadata | 每连接 4096 项、300 s TTL | 供 DOWN 缺号区间查询；正常滚动淘汰不视为恢复失败 |
| deferred DOWN errors / discard history | 256 项 | 暂存早于元数据的上报错误，以及保留有界丢弃历史 |

- 快照和 host staging 不再设置额外的批数、单请求或实例字节配额；请求规模与并发由现有启动配置和系统资源控制。快照仍保留 epoch、批数与字节记账，发送完成、跳过、去重、提前退休、abort、reset、shutdown 等路径恰好结算一次。Host staging 在最后一个 batch/arrival plan 引用释放后才结算对应记账，避免同名新请求代际混账。
- 协议队列溢出拒绝遵循“失败当前请求或批次，不拖累无关连接”。宿主机与设备状态检查均由准入路径统一执行，不在锁内执行 clone、D2H、UCX、日志或 future finalize。

### 7.2 清理顺序与边界

连接退休时先关闭旧 epoch 新请求准入并记录请求归属，再失败旧 future、清队列/接收状态、按旧 epoch 串行终止所属请求，最后才推进 epoch 并通知 worker。已完成 H2D/D2H/UCX 的在途 buffer 等完成回调回收，不能强拆后重复释放。

清理只触及当前 `connection+epoch` 的 future、序号、快照、KV/reservation/staging 和请求账本；不清理其他连接/epoch、全局 KV pool、共享 listener/context。控制发送、C2E flush 与单请求清理均逐项收容，单个错误不能阻塞后续健康通知。

## 8. Ascend Worker 早到接收与发送收容

- worker 为每条连接维护 owner epoch 和操作 epoch。owner epoch 变化时 DOWN seqno 归零，旧 DOWN future 转独立 retiring 队列，旧 UP 完成水位只重置当前连接；recv hint、arrival、refill_done 和 link/op error 都携带 epoch，旧代际 hint 在入 pending 前即被丢弃。
- Cloud 侧新代请求先按旧 epoch 结算旧请求和资源，再推进 epoch 并通过 `lwd_set_connection_owner_epoch` RPC 同步 worker；同步失败只关闭该连接新请求准入。
- UP 普通接收错误只按 seqno 上报 `op_error`、跳过当前批并等待 staged-done 后释放；仅真实链路 broken 才升级为连接级。DOWN 发送原子登记 future、seqno 与 owner epoch，在采样时收割并按错误类型只收尾对应批次。
- early-recv 完成报告全局上限 1024（含 pending 与 flushing）。积压时暂停新收割形成背压；溢出时按连接积压量驱逐并迭代重试，不能因一个坏连接停掉全部接收。每连接未处理 hint 上限 256，超限只失败该连接。
- 终态报告按连接去重，重复 MQ 错误或溢出重试不会重复入队或驱逐健康连接。错误入队失败时保留原报告并按连接 FIFO 重试，不递归生成终态。owner epoch 变更、动态移除和 peer reset 时清除失败/终态标记并重新布防，同时隔离旧会话迟到报告。
- Host stager 在分配前预检整批 prompt、tail 的真实字节和实例余量，超限不留半批 buffer。退役请求的 host 预算按对象引用计数保留，直到 batch/arrival plan 最后一份在途引用释放才归还，避免同名新请求代际混账。

## 9. 动态成员会话清理

动态连接移除与普通断链重连不同：新会话可能用相同 `(edge_name, cloud_name, dp_idx)` 从 seqno 0 开始。移除时：

- vllm 调用 `LwdSeqnoRecovery.forget()` 丢弃旧恢复流且不推进 epoch；清理连接 epoch、Range/DOWN 元数据、丢弃历史、deferred errors，以及归属该连接的期限、prompt 偏移、UP/协商进度和 ledger 状态。
- Edge 同步清除 heartbeat、DOWN recovery 和 Range 元数据等状态。Ascend worker 清 owner/操作 epoch、UP 水位、失败/终态去重记录，并屏蔽已退休会话的旧报告。

因此同名替换会话重新以全新流启动，旧报告、旧 hint、旧元数据不会污染新会话。

## 10. 当前边界

- `recent_batches` 元数据冗余属于未实现的可选优化；当前依赖区间查询、方向性收容、tombstone 和请求 watchdog。
- 不重放原始 tensor，不承诺故障请求透明续算；允许故障请求有界失败并生成明确错误终态。
- Python watchdog 不能取消已经进入 UCX/NPU 的异步拷贝，只能通过 epoch、op 状态和完成事件保证未来者收敛及 buffer 生命周期正确。
- HCCL 的同步等待和通信域重建不在本改造范围；Cloud/Edge engine 永久死锁由外层进程监督负责。
- 本文按最终代码路径整理，未新增 runtime 验证；真实 NPU、UCX、daemon 多进程竞态和故障注入仍需集成及真机回归。
