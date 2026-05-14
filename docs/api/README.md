# ClaudeCode-LangGraph Web API

## 概述

ClaudeCode-LangGraph 提供 REST + SSE Web API，使前端（或任何 HTTP 客户端）能够与 LangGraph Agent 运行时交互。

- **Base URL**: `http://localhost:8000`
- **交互式文档**: 启动服务器后访问 `/docs`（Swagger UI）
- **OpenAPI JSON**: `/openapi.json`

## 路径格式

所有 API 路径**不带尾部斜杠**。例如：`/api/sessions` 而非 `/api/sessions/`。

## 认证

当前版本不使用 HTTP 层认证。API Key 通过环境变量 `ANTHROPIC_API_KEY` 或项目根目录 `.env` 文件在服务器启动时加载。

**生产部署时**，建议在反向代理层（如 Nginx）添加 API Key 或 JWT 认证。

## SSE 协议

Agent 的响应通过 Server-Sent Events (SSE) 流式传输。SSE 是单向（服务器→客户端）的文本流协议，基于标准 HTTP，兼容所有代理和防火墙。

### SSE 帧格式

```
event: <事件类型>
data: <JSON 负载>

```

每个帧由两行组成：`event:` 行指定事件类型，`data:` 行携带 JSON 负载。帧以空行结束。

### 事件类型

| 事件类型 | 说明 | 详细文档 |
|---------|------|---------|
| `text_delta` | 模型文本输出片段 | [events.md](events.md) |
| `thinking_delta` | 思考文本片段 | [events.md](events.md) |
| `tool_use_start` | 工具调用开始 | [events.md](events.md) |
| `tool_result_ready` | 工具执行结果 | [events.md](events.md) |
| `compact_occurred` | 上下文压缩通知 | [events.md](events.md) |
| `turn_complete` | 回合结束 + Token 统计 | [events.md](events.md) |
| `error_event` | 错误事件 | [events.md](events.md) |

### 前端消费方式

由于 `EventSource` 不支持 POST 请求，推荐使用 `fetch` + `ReadableStream` 解析 SSE：

```typescript
const response = await fetch('/api/query/stream', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ session_id: 'abc', message: 'hello' }),
});

const reader = response.body!.getReader();
const decoder = new TextDecoder();
let buffer = '';

while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  buffer += decoder.decode(value, { stream: true });
  // 解析 SSE 帧...
}
```

## 错误格式

REST 端点返回标准 HTTP 状态码 + JSON 错误体：

```json
{
  "detail": "Session abc123 not found"
}
```

SSE 流中的错误通过 `error_event` 事件类型传递：

```
event: error_event
data: {"message": "API rate limit exceeded", "is_recoverable": true}
```

## 会话存储

会话数据以 JSONL 格式存储在 `~/.claude/sessions/{session_id}.jsonl`。Web API 和 CLI 共享同一存储，通过 CLI 创建的会话在 Web 端可见，反之亦然。
