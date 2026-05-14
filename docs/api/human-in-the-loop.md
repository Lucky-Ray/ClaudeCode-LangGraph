# 人机交互 (Human-in-the-Loop) 流程

## 概述

当 Agent 调用 `AskUserQuestionTool` 时，LangGraph 图执行 `interrupt()` 暂停，等待用户输入后才能继续。这是 Agent 主动向用户提问的机制（与用户主动发起对话不同）。

## 交互流程

```
前端                        服务器                      LangGraph
 │                           │                           │
 │  POST /api/query/stream   │                           │
 │──────────────────────────>│                           │
 │                           │  stream_graph_events()    │
 │                           │──────────────────────────>│
 │                           │                           │  agent_node
 │                           │                           │  调用 AskUser
 │                           │                           │  interrupt()
 │                           │                           │  图暂停 ◉
 │                           │  SSE 流结束               │
 │  (未收到 turn_complete)   │<──────────────────────────│
 │                           │                           │
 │  GET /api/query/status    │                           │
 │──────────────────────────>│                           │
 │                           │  graph.get_state()        │
 │                           │──────────────────────────>│
 │  {interrupted:true,       │<──────────────────────────│
 │   question:"确认删除?"}    │                           │
 │<──────────────────────────│                           │
 │                           │                           │
 │  展示 InterruptPrompt     │                           │
 │  用户输入 "是"             │                           │
 │                           │                           │
 │  POST /api/query/resume   │                           │
 │  {answer:"是"}            │                           │
 │──────────────────────────>│                           │
 │                           │  Command(resume="是")     │
 │                           │──────────────────────────>│
 │                           │                           │  图恢复执行
 │                           │                           │  继续工具/回复
 │                           │  SSE 流继续               │
 │  text_delta ...           │<──────────────────────────│
 │  turn_complete            │<──────────────────────────│
 │                           │                           │  图结束 ✓
 │                           │                           │
```

## 前端实现要点

### 1. 检测中断

SSE 流结束时，如果没有收到 `turn_complete` 事件，说明图可能被中断了。前端应在流结束后调用 `GET /api/query/status/{session_id}` 确认。

```typescript
// 流结束后
if (!receivedTurnComplete) {
  const status = await fetch(`/api/query/status/${sessionId}`);
  const { interrupted, question } = await status.json();
  if (interrupted) {
    // 显示 InterruptPrompt 组件
    setInterruptQuestion(question);
  }
}
```

### 2. InterruptPrompt 组件

组件应显示：
- Agent 的问题文本（`question` 字段）
- 输入框（可以是简短文本或选择按钮）
- "提交"按钮

提交后调用 `POST /api/query/resume`，消费返回的 SSE 流。

### 3. AskUserQuestionTool 的 interrupt 参数

`AskUserQuestionTool._arun()` 调用 `interrupt()` 时传递的参数格式：

```python
interrupt({
    "type": "ask_user",
    "question": "你确定要删除这个文件吗？",
    "options": [...]  # 可选的选择列表
})
```

`/api/query/status` 端点会提取 `question` 字段返回。

## 与普通对话的区别

| 特征 | 普通对话 | 人机交互 |
|------|---------|---------|
| 触发方式 | 用户主动输入 | Agent 主动提问 |
| API 端点 | `POST /api/query/stream` | `POST /api/query/resume` |
| SSE 流结束 | 有 `turn_complete` | 无 `turn_complete` |
| 前端输入框 | ChatInput | InterruptPrompt |
| 请求体 | `{session_id, message}` | `{session_id, answer}` |
