# API 端点参考

## 会话管理 (`/api/sessions`)

### GET /api/sessions

列出所有会话。

**响应** `200 OK`:

```json
{
  "sessions": [
    { "id": "a1b2c3d4", "message_count": 15 },
    { "id": "e5f6g7h8", "message_count": 3 }
  ]
}
```

**curl 示例**:

```bash
curl http://localhost:8000/api/sessions
```

---

### POST /api/sessions

创建新会话，返回会话 ID。

**请求体**: 无

**响应** `200 OK`:

```json
{
  "id": "k9l0m1n2",
  "message_count": 0
}
```

**curl 示例**:

```bash
curl -X POST http://localhost:8000/api/sessions
```

---

### GET /api/sessions/{session_id}

获取会话的所有消息。

**路径参数**:
- `session_id` (string): 会话 ID

**响应** `200 OK`:

```json
{
  "session_id": "a1b2c3d4",
  "messages": [
    {
      "type": "user",
      "content": "hello",
      "uuid": "xxx",
      "timestamp": "2025-01-01T00:00:00"
    },
    {
      "type": "assistant",
      "content": [...],
      "uuid": "yyy",
      "timestamp": "2025-01-01T00:00:01",
      "stop_reason": "end_turn",
      "usage": { "input_tokens": 100, "output_tokens": 50 }
    }
  ]
}
```

**错误** `404`:

```json
{ "detail": "Session a1b2c3d4 not found" }
```

**curl 示例**:

```bash
curl http://localhost:8000/api/sessions/a1b2c3d4
```

---

### DELETE /api/sessions/{session_id}

删除会话。

**路径参数**:
- `session_id` (string): 会话 ID

**响应** `200 OK`:

```json
{ "status": "deleted", "session_id": "a1b2c3d4" }
```

**错误** `404`:

```json
{ "detail": "Session a1b2c3d4 not found" }
```

**curl 示例**:

```bash
curl -X DELETE http://localhost:8000/api/sessions/a1b2c3d4
```

---

## 查询流式 (`/api/query`)

### POST /api/query/stream

启动 Agent 查询流。返回 SSE 流。

**请求体**:

```json
{
  "session_id": "a1b2c3d4",
  "message": "帮我写一个 Python 快速排序"
}
```

**字段说明**:
- `session_id` (string, 必填): 目标会话 ID。如会话已有历史消息，Agent 会在上下文中继续
- `message` (string, 必填): 用户输入内容

**响应**: `200 OK`，Content-Type: `text/event-stream`

SSE 流会持续发送 `text_delta`、`tool_use_start`、`tool_result_ready` 等事件，直到 `turn_complete` 事件标志回合结束。

**curl 示例**:

```bash
curl -N -X POST http://localhost:8000/api/query/stream \
  -H "Content-Type: application/json" \
  -d '{"session_id":"test","message":"hello"}'
```

---

### POST /api/query/resume

恢复被中断的图（人机交互）。返回 SSE 流。

**请求体**:

```json
{
  "session_id": "a1b2c3d4",
  "answer": "是的，继续"
}
```

**字段说明**:
- `session_id` (string, 必填): 被中断的会话 ID
- `answer` (string, 必填): 用户对 Agent 提问的回答

**响应**: `200 OK`，Content-Type: `text/event-stream`

SSE 流从图中断处继续执行，直到 `turn_complete`。

**curl 示例**:

```bash
curl -N -X POST http://localhost:8000/api/query/resume \
  -H "Content-Type: application/json" \
  -d '{"session_id":"test","answer":"yes"}'
```

---

### GET /api/query/status/{session_id}

检查会话是否有待处理的中断（等待用户输入）。

**路径参数**:
- `session_id` (string): 会话 ID

**响应** `200 OK`:

未中断时：

```json
{ "interrupted": false, "question": null }
```

被中断时：

```json
{ "interrupted": true, "question": "你确定要删除这个文件吗？" }
```

**curl 示例**:

```bash
curl http://localhost:8000/api/query/status/test
```

---

## 历史记录 (`/api/history`)

### GET /api/history

列出命令历史。

**响应** `200 OK`:

```json
{
  "entries": [
    {
      "display": "帮我写一个快速排序",
      "timestamp": 1704067200.0,
      "project": "/home/user/project",
      "session_id": "a1b2c3d4"
    }
  ]
}
```

**curl 示例**:

```bash
curl http://localhost:8000/api/history
```
