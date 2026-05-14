# SSE 事件类型参考

以下是 Agent 查询流中可能出现的 7 种 SSE 事件类型。每个事件对应 `cc/core/events.py` 中的一个 QueryEvent 子类型。

---

## text_delta

模型文本输出片段。前端应将 `text` 追加到当前助手消息的文本缓冲区中，并增量渲染 Markdown。

```
event: text_delta
data: {"text": "你好"}
```

**负载字段**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `text` | string | 文本片段 |

**前端渲染**: 追加到当前助手消息文本缓冲区 → 使用 MarkdownRenderer 重新渲染

---

## thinking_delta

模型思考文本片段。Claude 的 "Extended Thinking" 功能产生的内部推理文本。

```
event: thinking_delta
data: {"text": "让我分析一下这个问题..."}
```

**负载字段**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `text` | string | 思考文本片段 |

**前端渲染**: 追加到思考缓冲区 → 在 `<details>` 折叠元素中以斜体灰色显示

---

## tool_use_start

工具调用开始。Agent 决定调用一个工具。

```
event: tool_use_start
data: {"tool_name": "Bash", "tool_id": "toolu_01ABC", "input": {"command": "ls -la"}}
```

**负载字段**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `tool_name` | string | 工具名称（如 Bash, FileRead, Glob 等） |
| `tool_id` | string | 工具调用 ID（用于匹配 tool_result_ready） |
| `input` | object | 工具输入参数 |

**前端渲染**: 创建新的折叠工具块，显示工具名称和输入预览。块处于"加载中"状态，直到收到对应 `tool_id` 的 `tool_result_ready` 事件。

**工具名称一览**:
| 工具名 | 说明 | 输入预览建议 |
|--------|------|-------------|
| `Bash` | 执行 Shell 命令 | 显示 `command` 字段，等宽字体 |
| `FileRead` | 读取文件 | 显示 `file_path` 字段 |
| `FileEdit` | 编辑文件 | 显示 `file_path` 字段 |
| `FileWrite` | 写入文件 | 显示 `file_path` 字段 |
| `Glob` | 搜索文件 | 显示 `pattern` 字段 |
| `Grep` | 搜索内容 | 显示 `pattern` 字段 |
| `WebFetch` | 抓取网页 | 显示 `url` 字段 |
| `TaskCreate` | 创建任务 | 显示 `subject` 字段 |
| `AskUser` | 向用户提问 | 触发中断流程 |

---

## tool_result_ready

工具执行完成，返回结果。

```
event: tool_result_ready
data: {"tool_id": "toolu_01ABC", "content": "file1.txt\nfile2.txt", "is_error": false}
```

**负载字段**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `tool_id` | string | 工具调用 ID（与 tool_use_start 匹配） |
| `content` | string | 工具执行结果文本（截断至 500 字符） |
| `is_error` | boolean | 是否为错误结果 |

**前端渲染**: 更新对应工具块的状态——展开显示结果内容。`is_error=true` 时用红色左边框标记。

---

## compact_occurred

上下文压缩通知。当对话消息超过 Token 阈值时，Agent 自动压缩历史消息。

```
event: compact_occurred
data: {"summary_preview": "用户请求帮助编写快速排序算法..."}
```

**负载字段**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `summary_preview` | string | 压缩摘要预览 |

**前端渲染**: 在消息列表中插入黄色横幅："上下文已压缩: {summary_preview}"

---

## turn_complete

回合结束。包含停止原因和 Token 使用统计。

```
event: turn_complete
data: {"stop_reason": "end_turn", "usage": {"input_tokens": 1234, "output_tokens": 567, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 890}}
```

**负载字段**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `stop_reason` | string | 停止原因（见下表） |
| `usage` | object | Token 使用统计 |
| `usage.input_tokens` | integer | 输入 Token 数 |
| `usage.output_tokens` | integer | 输出 Token 数 |
| `usage.cache_creation_input_tokens` | integer | 缓存创建 Token 数 |
| `usage.cache_read_input_tokens` | integer | 缓存读取 Token 数 |

**stop_reason 取值**:
| 值 | 说明 |
|----|------|
| `end_turn` | Agent 正常结束回复 |
| `tool_use` | Agent 请求调用工具（会在同一 SSE 流中继续） |
| `max_turns` | 达到最大回合数限制 |
| `aborted` | 被中断 |

**前端渲染**: 显示 Token 使用徽章，如果是 `end_turn` 则完成当前助手消息。

---

## error_event

错误事件。

```
event: error_event
data: {"message": "API rate limit exceeded", "is_recoverable": true}
```

**负载字段**:
| 字段 | 类型 | 说明 |
|------|------|------|
| `message` | string | 错误消息 |
| `is_recoverable` | boolean | 是否可恢复（如 429 限流是可恢复的） |

**前端渲染**: 红色横幅显示错误消息。`is_recoverable=true` 时可显示"重试"按钮。

---

## 事件流时序示例

一个典型的工具调用回合：

```
event: text_delta
data: {"text": "让我帮你查看"}

event: text_delta
data: {"text": "当前目录的文件"}

event: tool_use_start
data: {"tool_name": "Bash", "tool_id": "toolu_01", "input": {"command": "ls"}}

event: tool_result_ready
data: {"tool_id": "toolu_01", "content": "file1.py\nfile2.md", "is_error": false}

event: text_delta
data: {"text": "当前目录包含 file1.py 和 file2.md 两个文件。"}

event: turn_complete
data: {"stop_reason": "end_turn", "usage": {"input_tokens": 500, "output_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 300}}
```
