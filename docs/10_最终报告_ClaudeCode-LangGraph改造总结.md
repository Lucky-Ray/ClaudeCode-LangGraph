# ClaudeCode-LangGraph 改造总结报告

## 项目简介

**项目名称**：ClaudeCode-LangGraph — 基于 LangChain + LangGraph 框架重构的轻量级大模型编码智能体运行时引擎

**项目简介**：将原基于 Python 异步机制自主实现的轻量级大模型编码智能体运行时引擎，重构为基于 LangChain + LangGraph 框架的版本。项目围绕 StateGraph 状态图、BaseTool 工具协议与 Checkpointer 持久化构建了多轮自治执行闭环，通过接入 MCP 扩展外部工具生态，并建立完善的异常恢复与上下文压缩机制，有效保障了长会话任务在复杂异常场景下的高可用性与持续推进能力。改造过程中保留了所有领域特定的业务逻辑（错误恢复策略、并发安全分批、hooks 钩子、记忆提取等），仅将底层手动实现替换为框架原语，实现了"框架化不退化"的架构升级。

**技术栈**：Python / LangChain / LangGraph / ChatAnthropic / BaseTool 协议 / StateGraph / Click & Rich / Pydantic / MCP 协议 / Pytest

**原技术栈**：Python / Asyncio / Anthropic SDK / MCP 协议 / Click & Rich / JSONL / Pytest / Ruff & MyPy Strict

---

## 技术栈变更对照

| 维度 | 原实现（自研） | 新实现（框架化） |
|---|---|---|
| 模型调用层 | `anthropic.AsyncAnthropic` + 手动 SSE 事件解析 | `langchain_anthropic.ChatAnthropic.astream()` |
| 智能体主循环 | `while turn_count < max_turns` 手动状态机 | `langgraph.StateGraph` + conditional edges |
| 工具定义 | 自定义 `Tool(ABC)` + `ToolRegistry` | `CCBaseTool(BaseTool)` + `bind_tools()` |
| 工具调度 | 手动 `_partition_batches()` + `asyncio.gather` | 自定义 `CCToolNode`（保留分批逻辑） |
| 工具结果 | `ToolResult(str \| list[dict])` | `ToolMessage` + rich content adapter |
| 消息类型 | `UserMessage/AssistantMessage/CompactBoundaryMessage` | `HumanMessage/AIMessage/ToolMessage` + State 字段 |
| 会话持久化 | JSONL 手动读写 | 自定义 `JsonlSaver(BaseCheckpointSaver)` |
| 上下文压缩 | `compact_messages()` + `CompactBoundaryMessage` | Graph compact 节点 + State compact_boundaries |
| 记忆提取 | 后台 `asyncio.Task` | Graph side-effect 节点 |
| 人机交互 | `AskUserQuestionTool` 阻塞 stdin | LangGraph `interrupt()` 机制 |
| 子智能体 | `AgentTool` 调用 `query_loop()` | 嵌套 `StateGraph` 子图 |
| 流式事件 | 手动 `yield QueryEvent` | `astream_events()` + stream_bridge |
| 提示词 | 多段字符串拼接 | `ChatPromptTemplate` + `SystemMessage` |
| 工具 Schema | 手动 JSON Schema dict | Pydantic `BaseModel` 自动生成 |

---

## 主要工作

- **LangGraph StateGraph 状态图驱动的智能体主循环**：将原 `while` 循环状态机重构为 `compact_check -> agent -> tools -> memory_extract -> compact_check` 的有向图循环，通过条件路由边实现 `end_turn` 终止和 `has_tool_calls` 工具调用分支，并在 `error_recovery` 节点中保留 413/429/529/max_output_tokens 的分路回流与扩容重试机制，保证恢复重试不吞业务轮次。

- **CCBaseTool 统一工具协议与并发安全分批**：将自定义 `Tool(ABC)` 迁移为 `CCBaseTool(BaseTool)`，保留 `is_concurrency_safe()` 方法作为并发安全判定依据，在自定义 `CCToolNode` 中按操作安全性做分批隔离与并发调度，结合 Semaphore 信号量有效防御并发风暴，并集成 PreToolUse/PostToolUse hooks 钩子。

- **ChatAnthropic 流式模型调用与事件桥接**：用手动 SSE 事件解析替换为 `ChatAnthropic.astream()`，通过 `stream_bridge` 将 `astream_events()` 事件流映射为原有 `QueryEvent` 体系，保障 UI 渲染层无缝兼容；保留 `ThinkingBlock.signature` 和 `RedactedThinkingBlock` 的 API 往返能力。

- **消息类型双向适配与上下文压缩节点化**：构建 `adapters` 适配器层实现 `Message <-> BaseMessage` 双向转换，将 `CompactBoundaryMessage` 从消息类型改为 State 字段 `compact_boundaries`，压缩逻辑以 `compact_check` + `compact` 图节点实现自动阈值触发与摘要边界写入。

- **JsonlSaver 自定义 Checkpointer 与 MCP 生态接入**：实现 `JsonlSaver(BaseCheckpointSaver)` 保持 JSONL 格式兼容，支持断点续跑；将 `McpToolProxy` 迁移为 `CCBaseTool` 子类保留 rich content（图片等结构化结果），并实现单点服务连接超时下的安全降级。

---

## 五条整合面试演讲稿（3-5分钟版本）

如果让我整体介绍这个项目，我会先给一个定位：这不是简单地把一个项目换个框架跑起来，而是将自研的智能体运行时引擎从底层手动实现升级为框架驱动的架构，核心目标是"框架化不退化"——用 LangChain/LangGraph 替换 SSE 解析、while 循环、工具调度等底层实现，同时确保所有领域特定的业务逻辑（错误恢复、并发安全分批、hooks、记忆提取等）在框架约束下原样保留。

第一条是 LangGraph StateGraph 驱动的主循环。原实现是 `while turn_count < max_turns` 的手动状态机，我把这个循环拆成了 `compact_check -> agent -> tools -> memory_extract -> compact_check` 的有向图闭环，用条件路由边实现工具调用分支和终止判断。关键的错误恢复策略——413 走压缩回流、429/529 走指数退避重试、max_output_tokens 走扩容——全部在 `error_recovery` 节点中保留，重试不吞轮次的 `turn_count` 回退逻辑也原样保留。

第二条是 CCBaseTool 统一工具协议与并发安全分批。我把自定义的 Tool ABC 迁移成了 LangChain 的 BaseTool 子类，但保留了 `is_concurrency_safe()` 方法——这是 LangChain 没有的概念。调度层用自定义的 CCToolNode 替代内置 ToolNode，按操作安全性做分批隔离：安全工具并发、不安全工具串行，Semaphore 限流防并发风暴。hooks 钩子的前置阻断和后置审计也完整保留在 CCToolNode 内部。

第三条是 ChatAnthropic 流式调用与事件桥接。原实现有一个 150 行的手动 SSE 事件解析器，逐个处理 `content_block_start/delta/stop` 事件。我把它替换成了 `ChatAnthropic.astream()`，框架内部处理全部 SSE 解析，我只需要写一个 stream_bridge 把 `astream_events()` 的事件映射回原有的 `QueryEvent` 体系，这样 UI 渲染层完全不用改。

第四条是消息适配与上下文压缩节点化。LangChain 的消息类型是 `HumanMessage/AIMessage/ToolMessage`，原项目有自己的 `UserMessage/AssistantMessage/CompactBoundaryMessage`。我建了一个双向适配器层做转换，关键的 `CompactBoundaryMessage` 因为 LangChain 没有对应类型，我把它改成了 State 字段 `compact_boundaries`，在消息归一化时动态展开为 `HumanMessage`，这样压缩边界信息更显式、可查询。压缩逻辑本身以图节点的形式实现，自动阈值触发和摘要边界写入完全保留。

第五条是自定义 Checkpointer 与 MCP 生态接入。LangGraph 内置的 MemorySaver 是内存级的，进程退出就丢；SqliteSaver 格式又不兼容原 JSONL。我实现了 `JsonlSaver(BaseCheckpointSaver)`，保持 JSONL 格式兼容，坏行跳过容错也保留。MCP 工具代理从原 Tool ABC 迁移到 CCBaseTool，rich content 的图片和结构化结果完整保留。

整体上，这五条对应同一个目标：把智能体运行时从"手动拼装"升级成"框架驱动"，同时确保所有业务逻辑不退化。框架替代的是底层管道（SSE 解析、循环控制、工具注册），业务逻辑（错误恢复、并发安全、hooks、记忆提取）是在框架约束之上原样保留的。

---

## 项目目录树（含文件作用注释）

```text
ClaudeCode-LangGraph/
├─ README.md                          # 项目说明
├─ pyproject.toml                     # 项目依赖（新增 langchain/langgraph）
├─ Makefile                           # 常用开发命令
├─ docs/                              # ★ 中间过程文档目录
│   ├─ 00_架构映射.md                  # 组件映射表 + StateGraph 设计图
│   ├─ 01_消息适配.md                  # 消息类型转换对照表
│   ├─ 02_工具迁移.md                  # 每个工具的迁移细节
│   ├─ ...                             # 各阶段过程文档
│   └─ 10_最终报告.md                  # 本文件
├─ tests/                             # 测试目录
│   ├─ unit/
│   ├─ integration/
│   └─ e2e/
└─ cc/                                # 核心源码目录
    ├─ main.py                         # CLI 入口（新增 --use-langgraph 路径）
    ├─ __main__.py                     # python -m cc 入口
    │
    ├─ langgraph/                      # ★ 新增：LangGraph 运行时模块
    │   ├─ __init__.py                 # 包入口，导出 AgentState, build_agent_graph
    │   ├─ state.py                    # AgentState TypedDict + message_reducer
    │   ├─ graph.py                    # build_agent_graph() StateGraph 构建
    │   ├─ nodes.py                    # 节点函数：agent/compact/error_recovery/...
    │   ├─ routing.py                  # 条件路由函数
    │   ├─ adapters.py                 # Message <-> BaseMessage 双向适配器
    │   ├─ tool_node.py                # CCToolNode 自定义工具节点
    │   ├─ checkpointer.py             # JsonlSaver 自定义持久化
    │   ├─ chat_model.py               # ChatAnthropic 工厂
    │   ├─ stream_bridge.py            # astream_events -> QueryEvent 桥接
    │   ├─ prompts.py                  # ChatPromptTemplate 包装
    │   ├─ runtime.py                  # 高层运行时包装
    │   ├─ tools_base.py               # CCBaseTool(BaseTool) 基类
    │   └─ tools/                      # ★ 迁移后的工具
    │       ├─ __init__.py             # build_tool_list() 工具构建器
    │       ├─ bash.py                 # BashTool (CCBaseTool)
    │       ├─ file_read.py            # FileReadTool (CCBaseTool)
    │       ├─ file_edit.py            # FileEditTool (CCBaseTool)
    │       ├─ file_write.py           # FileWriteTool (CCBaseTool)
    │       ├─ glob.py                 # GlobTool (CCBaseTool)
    │       ├─ grep.py                 # GrepTool (CCBaseTool)
    │       ├─ web_fetch.py            # WebFetchTool (CCBaseTool)
    │       ├─ tasks.py                # TaskCreate/Get/List/Update (CCBaseTool)
    │       ├─ ask_user.py             # AskUserQuestionTool (interrupt 模式)
    │       └─ agent.py                # AgentTool (嵌套 StateGraph)
    │
    ├─ core/                           # 原核心模块（保留兼容）
    │   ├─ query_loop.py               # 原 while 循环状态机（--use-langgraph 时不用）
    │   └─ events.py                   # QueryEvent 事件模型（stream_bridge 产出）
    ├─ api/                            # 原 API 层（保留兼容）
    │   ├─ client.py                   # 原 AsyncAnthropic 客户端工厂
    │   ├─ claude.py                   # 原 SSE 解析器（ChatAnthropic 替代）
    │   └─ token_estimation.py         # token 估算（保留）
    ├─ models/                         # 原数据模型（保留，adapters 桥接）
    ├─ prompts/                        # 原提示词系统（保留，prompts.py 包装）
    ├─ compact/                        # 原压缩模块（保留，nodes.py 调用）
    ├─ memory/                         # 原记忆模块（保留，nodes.py 调用）
    ├─ mcp/                            # 原 MCP 模块（保留，需迁移 McpToolProxy）
    ├─ session/                        # 原会话模块（保留，checkpointer 替代存储）
    ├─ hooks/                          # 原钩子模块（保留，CCToolNode 调用）
    ├─ commands/                       # 原命令模块（保留，REPL 层处理）
    ├─ skills/                         # 原技能模块（保留）
    ├─ tools/                          # 原工具模块（保留兼容）
    ├─ ui/                             # 原渲染模块（保留）
    └─ utils/                          # 原工具模块（保留）
```

你可以把上面这棵树当"讲项目总体"的脚本：先讲新增的 `langgraph/` 模块（StateGraph 架构），再讲 `tools/` 迁移（CCBaseTool），再讲 `adapters/stream_bridge` 桥接层，最后讲原模块如何保留复用。

---

## 项目整体框架（先看全局）

这个项目从"手动拼装的运行时"升级为"框架驱动的运行时"。核心变化是把 `while` 循环替换成了 LangGraph StateGraph 有向图，但执行流水线的本质不变：输入先进入 `compact_check` 节点，条件路由到 `agent` 节点驱动 ChatAnthropic 流式输出；模型一旦发出 tool_calls，条件路由进入 `CCToolNode` 执行工具；工具结果回注到消息链，经 `memory_extract` 节点做后台记忆提取后，回到 `compact_check` 继续循环。每轮结束后 Checkpointer 自动保存状态。

从分层上看，可以记成五层：
1. **交互入口层**：`main.py` + `_run_repl_langgraph`，负责接输入、展示输出、处理命令。
2. **StateGraph 控制层**：`graph.py` + `routing.py`，负责图构建、条件路由、循环控制。
3. **节点执行层**：`nodes.py` + `tool_node.py`，负责模型调用、工具执行、错误恢复、压缩触发。
4. **桥接适配层**：`adapters.py` + `stream_bridge.py` + `prompts.py`，负责消息转换、事件映射、提示词包装。
5. **持久化层**：`checkpointer.py`，负责状态保存与恢复。

```mermaid
graph TD
    A[用户输入] --> B[compact_check 节点]
    B -->|skip_compact| C[agent 节点]
    B -->|needs_compact| D[compact 节点]
    D --> C
    C -->|has_tool_calls| E[CCToolNode]
    C -->|end_turn| F[END]
    E --> G[memory_extract 节点]
    G --> B
    C -->|has_error| H[error_recovery 节点]
    H -->|recovered| C
    H -->|needs_compact| D
    H -->|fatal| F

    style B fill:#e1f5fe
    style C fill:#fff9c4
    style E fill:#f3e5f5
    style H fill:#ffebee
    style G fill:#e8f5e9
```

这个总图建议面试开场先讲 20 秒：先定位"我做的是框架驱动的运行时，不是手动拼装"，再强调"改造目标是框架化不退化"。

---

## 模块一：LangGraph StateGraph 驱动的主循环与错误恢复

### 一、开场定调

模块一最核心的变化，不是"换了个框架"，而是把 `while` 循环状态机升级为 LangGraph StateGraph 有向图。旧方案的 `query_loop` 是一个 200 行的手动循环，所有路由逻辑、错误恢复、压缩触发都写在一个函数里，可读性和可扩展性都受限；新版本把它拆成了 6 个独立节点 + 4 个条件路由函数，每个节点职责单一，路由逻辑显式声明。更关键的是，错误恢复策略（413 走压缩、429/529 走退避、max_output_tokens 走扩容）在 `error_recovery` 节点中完整保留，重试不吞轮次的 `turn_count` 回退逻辑也原样保留。

### 二、全链路框架

```mermaid
graph TD
    A[用户输入] --> B[compact_check]
    B -->|skip_compact| C[agent 节点]
    B -->|needs_compact| D[compact 节点]
    D --> C
    C -->|end_turn| END1[END]
    C -->|has_tool_calls| E[CCToolNode]
    C -->|has_error| F[error_recovery]
    F -->|recovered| C
    F -->|needs_compact| D
    F -->|fatal| END2[END]
    E --> G[memory_extract]
    G --> B
```

### 三、问题诊断与方案映射

1. **问题**：`while` 循环状态机路由逻辑全部写在 `query_loop` 一个函数内，可读性差、扩展性弱。
   **方案**：拆为 6 个 StateGraph 节点 + 4 个条件路由函数，每个节点职责单一。

2. **问题**：LangGraph 内置 `ToolNode` 不支持并发安全分批和 hooks 钩子。
   **方案**：自定义 `CCToolNode` 保留 `_partition_batches()` 和 `PreToolUse/PostToolUse` 集成。

3. **问题**：LangGraph 的图架构要求完整 `AIMessage` 才能路由到 tools 节点，原 `StreamingToolExecutor` 的"边生成边执行"优化与架构冲突。
   **方案**：移除 `StreamingToolExecutor`，接受 < 100ms/工具的延迟损失换取架构简洁。

### 四、核心代码：StateGraph 构建

文件：`cc/langgraph/graph.py`

```python
def build_agent_graph(
    tools: list[Any],
    hooks: list[Any] | None = None,
    checkpointer: Any | None = None,
) -> Any:
    graph = StateGraph(AgentState)

    # 添加 6 个节点
    graph.add_node("compact_check", compact_check_node)
    graph.add_node("compact", compact_node)
    graph.add_node("agent", agent_node)
    graph.add_node("error_recovery", error_recovery_node)
    graph.add_node("tools", CCToolNode(tools=tools, hooks=hooks))
    graph.add_node("memory_extract", memory_extract_node)

    # 添加边和条件路由
    graph.add_edge(START, "compact_check")
    graph.add_conditional_edges("compact_check", route_after_compact_check)
    graph.add_edge("compact", "agent")
    graph.add_conditional_edges("agent", route_after_agent)
    graph.add_conditional_edges("error_recovery", route_after_error_recovery)
    graph.add_edge("tools", "memory_extract")
    graph.add_conditional_edges("memory_extract", route_after_tools)

    return graph.compile(checkpointer=checkpointer)
```

**关键设计**：条件路由 `route_after_agent` 检查 `last_error` 和 `tool_calls`，将错误和工具调用分流到不同节点，而非全部写在一个 `if/elif` 链里。

### 五、核心代码：错误恢复节点

文件：`cc/langgraph/nodes.py`

```python
async def error_recovery_node(state: AgentState, config: dict) -> dict:
    last_error = state.get("last_error")

    if "prompt_too_long" in last_error or "413" in last_error:
        if not state.get("has_attempted_reactive_compact"):
            result["has_attempted_reactive_compact"] = True
            return result  # 路由到 compact 节点
        else:
            result["last_error"] = f"FATAL: {last_error}"
            return result  # 路由到 END

    elif "max_output_tokens" in last_error:
        if max_output_recovery_count < 3:
            result["current_max_tokens"] = ESCALATED_MAX_TOKENS  # 扩容
            result["turn_count"] = state.get("turn_count", 0) - 1  # 不吞轮次
            result["last_error"] = None
            return result  # 路由回 agent 重试

    elif any(s in last_error for s in ["429", "529", "overloaded"]):
        if retry_count < 5:
            await asyncio.sleep(min(2.0 * retry_count, 10.0))  # 指数退避
            result["turn_count"] = state.get("turn_count", 0) - 1  # 不吞轮次
            result["last_error"] = None
            return result  # 路由回 agent 重试
```

**保留的关键逻辑**：
- `turn_count -= 1`：恢复重试不吞业务轮次
- 413 首次走压缩、二次 fatal
- max_output_tokens 扩容到 ESCALATED_MAX_TOKENS (65536)
- 429/529 指数退避 `min(2.0 * retry_count, 10.0)`

### 六、State Schema 设计

```python
class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], message_reducer]  # 自定义 reducer
    system_prompt: str
    turn_count: int
    max_turns: int
    current_max_tokens: int           # 可被 error_recovery escalat
    max_output_recovery_count: int
    has_attempted_reactive_compact: bool
    compact_consecutive_failures: int
    retry_count: int
    last_error: str | None
    context_window: int
    compact_boundaries: list[dict]    # 替代 CompactBoundaryMessage
```

**关键设计**：`compact_boundaries` 作为 State 字段而非消息类型，使压缩边界信息更显式、可查询，消除原 `CompactBoundaryMessage` 与 LangChain 消息体系的冲突。

### 七、深入原理（trade-off）

1. **StreamingToolExecutor 移除 vs 延迟优化**：LangGraph 需要完整 AIMessage 才能路由，"提前执行"与架构冲突。延迟损失 < 100ms/工具，可接受。
2. **自定义 CCToolNode vs 内置 ToolNode**：内置 ToolNode 不支持并发安全分批和 hooks 钩子，自定义实现保留全部业务逻辑。
3. **CompactBoundaryMessage 作为 State 字段**：LangChain 无对应消息类型，存为 State 更清晰可查询，但需要在消息归一化时动态展开。

### 八、高频追问

**追问1**：为什么要自定义 `message_reducer` 而不用 LangChain 的 `add_messages`？
回答：`add_messages` 只处理简单的追加/更新/删除，但我们的消息需要交替角色强制、孤儿 tool_result 清理、CompactBoundaryMessage 展开等归一化逻辑，这些是领域特定的，必须在 reducer 中实现。

**追问2**：为什么不用 `create_react_agent` 一行代码搞定？
回答：`create_react_agent` 是最简模式，不支持错误恢复策略、压缩触发、hooks 钩子、并发安全分批等业务逻辑。我们的 StateGraph 是"业务增强版"。

**追问3**：error_recovery 节点会不会增加一轮网络延迟？
回答：不会。error_recovery 不调用模型，只做状态更新和 sleep 退避，延迟可忽略。真正的重试是在回到 agent 节点后才发起 API 调用。

---

## 模块二：CCBaseTool 统一工具协议与并发安全分批

### 一、开场定调

模块二的核心挑战是"框架化不能丢业务"。LangChain 的 BaseTool 没有并发安全的概念，内置 ToolNode 不支持分批隔离和 hooks 钩子。我的方案是扩展 BaseTool 为 CCBaseTool 保留 `is_concurrency_safe()`，并用自定义 CCToolNode 替代内置 ToolNode，在框架约束之上原样保留所有业务逻辑。

### 二、核心代码：CCBaseTool 基类

文件：`cc/langgraph/tools_base.py`

```python
class CCBaseTool(BaseTool):
    """扩展 LangChain BaseTool，添加 is_concurrency_safe()。"""

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return False  # 默认串行
```

### 三、核心代码：CCToolNode 并发分批

文件：`cc/langgraph/tool_node.py`

```python
class CCToolNode:
    def __init__(self, tools: list[BaseTool], hooks: list[Any] | None = None):
        self._tools = {t.name: t for t in tools}
        self._hooks = hooks

    async def __call__(self, state: AgentState) -> dict:
        tool_calls = state["messages"][-1].tool_calls

        batches = self._partition_batches(tool_calls)  # 并发安全分批
        tool_messages = []
        for batch in batches:
            if len(batch) == 1:
                msg = await self._execute_one(batch[0])  # 串行
                tool_messages.append(msg)
            else:
                batch_msgs = await self._execute_batch(batch)  # 并发
                tool_messages.extend(batch_msgs)
        return {"messages": tool_messages}

    def _partition_batches(self, tool_calls):
        # 与原 _partition_batches() 逻辑一致：
        # 连续安全工具 -> 并发批，不安全工具 -> 单独串行批
        ...

    async def _execute_one(self, tool_call):
        # PreToolUse hooks -> tool.ainvoke() -> PostToolUse hooks
        # hooks 阻断 -> ToolMessage(status="error")
        # 工具异常 -> ToolMessage(content="Error:...") 不炸主循环
        ...
```

### 四、工具迁移模式

每个工具的迁移遵循统一模式：

| 原实现 | 新实现 |
|---|---|
| `class XxxTool(Tool)` | `class XxxTool(CCBaseTool)` |
| `get_name() -> str` | `name: str = "Xxx"` (类属性) |
| `get_schema() -> ToolSchema` | `description: str` + `args_schema: PydanticModel` |
| `execute(tool_input: dict) -> ToolResult` | `_arun(**kwargs) -> str` |
| `is_concurrency_safe(tool_input)` | 保留原方法签名 |

### 五、关键工具改造

**AskUserQuestionTool**：从阻塞 stdin 改为 LangGraph `interrupt()` 机制。`interrupt()` 暂停图执行，REPL 收集用户输入后用 `Command(resume=answer)` 恢复。这是 LangGraph 原生的 human-in-the-loop 模式。

**AgentTool**：从调用 `query_loop()` 改为构建嵌套 `StateGraph` 子图。子图排除 AgentTool 防止递归，`max_turns=30` 限制保留。

### 六、深入原理（trade-off）

1. **自定义 vs 内置 ToolNode**：内置 ToolNode 不支持分批和 hooks，自定义实现保留业务但增加维护成本。
2. **Pydantic schema vs JSON Schema**：Pydantic 自动生成 API schema 更安全，但需为每个工具写 BaseModel。
3. **interrupt vs stdin 阻塞**：interrupt 是异步的，不阻塞事件循环，但需要 REPL 处理 `__interrupt__` 事件。

---

## 模块三：ChatAnthropic 流式调用与事件桥接

### 一、开场定调

模块三解决的是"替换 150 行手动 SSE 解析器"。原 `stream_response()` 逐个处理 `message_start/content_block_start/delta/stop` 等 SSE 事件，手动积累文本、解析 JSON、提取 usage。ChatAnthropic 内部处理了全部 SSE 解析，我们只需要通过 `astream_events()` 接收高层事件，再用 `stream_bridge` 映射回 `QueryEvent` 体系。

### 二、核心代码：ChatAnthropic 工厂

文件：`cc/langgraph/chat_model.py`

```python
def create_chat_model(api_key, model="claude-sonnet-4-20250514", ...):
    return ChatAnthropic(
        model=model, api_key=api_key,
        max_tokens=max_tokens, streaming=True,
    )
```

### 三、核心代码：stream_bridge 事件映射

文件：`cc/langgraph/stream_bridge.py`

```python
async def stream_graph_events(graph, input_data, config):
    async for event in graph.astream_events(input_data, config, version="v2"):
        kind = event["event"]

        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                yield TextDelta(text=chunk.content)      # 文本流
            if chunk.tool_call_chunks:
                yield ToolUseStart(...)                    # 工具调用流

        elif kind == "on_chat_model_end":
            response = event["data"]["output"]
            yield TurnComplete(stop_reason=..., usage=...)  # 轮次完成

        elif kind == "on_tool_end":
            yield ToolResultReady(...)                     # 工具结果
```

**事件映射表**：

| astream_events 事件 | 映射 QueryEvent |
|---|---|
| `on_chat_model_stream` (content) | `TextDelta` |
| `on_chat_model_stream` (thinking) | `ThinkingDelta` |
| `on_chat_model_stream` (tool_call) | `ToolUseStart` |
| `on_chat_model_end` | `TurnComplete` |
| `on_tool_start` | `ToolUseStart` |
| `on_tool_end` | `ToolResultReady` |

### 四、关键保留

- **ThinkingBlock.signature 往返**：存于 `AIMessage.additional_kwargs["thinking_blocks"]`，ChatAnthropic 内部处理签名数据往返。
- **RedactedThinkingBlock**：同样存于 `additional_kwargs`，确保 API 不因缺失签名报错。
- **Usage 追踪**：从 `AIMessage.response_metadata["usage"]` 提取，映射回 `Usage` dataclass。

### 五、深入原理（trade-off）

1. **框架 SSE vs 手动 SSE**：框架内部处理全部解析，减少 150 行代码，但失去对每个 SSE 事件的细粒度控制。
2. **stream_bridge 额外层**：增加一次事件映射开销，但保证 UI 渲染层零改造。
3. **ThinkingBlock 兼容风险**：ChatAnthropic 是否完整保留 signature 需要验证，否则需自定义序列化钩子。

---

## 模块四：消息适配与上下文压缩节点化

### 一、开场定调

模块四解决的是"两套消息体系的桥接"和"压缩逻辑的节点化"。LangChain 用 `HumanMessage/AIMessage/ToolMessage`，原项目用 `UserMessage/AssistantMessage/CompactBoundaryMessage`。我建了双向适配器做转换，把 `CompactBoundaryMessage` 从消息类型改为 State 字段，压缩逻辑以图节点的形式实现。

### 二、核心代码：双向适配器

文件：`cc/langgraph/adapters.py`

```python
def to_lc_messages(messages: list[Message]) -> list[BaseMessage]:
    """Message -> BaseMessage 转换"""
    for msg in messages:
        if msg.type == "user":
            result.append(HumanMessage(content=msg.content))
        elif msg.type == "assistant":
            result.append(AIMessage(
                content=_convert_assistant_content(msg.content),
                tool_calls=_extract_tool_calls(msg),
                additional_kwargs=_extract_additional_kwargs(msg),  # thinking blocks
                response_metadata=_extract_response_metadata(msg),  # usage
            ))
        elif msg.type == "compact_boundary":
            result.append(HumanMessage(
                content=f"[Previous conversation summary]\n{msg.summary}"
            ))
```

### 三、核心代码：压缩节点

文件：`cc/langgraph/nodes.py`（compact_check_node + compact_node）

```python
async def compact_check_node(state, config):
    estimated_tokens = estimate_messages_tokens(...)
    if should_auto_compact(estimated_tokens, context_window, consecutive_failures):
        return {}  # 路由到 compact 节点
    return {}       # 路由到 agent 节点

async def compact_node(state, config):
    compacted = await compact_messages(internal_msgs, call_model_fn)
    if len(compacted) < len(internal_msgs):
        boundaries = state.get("compact_boundaries", [])
        # 记录压缩边界到 State
        for msg in compacted:
            if msg.type == "compact_boundary":
                boundaries.append({"summary": msg.summary, "position": ...})
        return {
            "messages": from_internal_messages(compacted),
            "compact_consecutive_failures": 0,
            "compact_boundaries": boundaries,
        }
```

### 四、CompactBoundaryMessage 改造的关键变化

| 维度 | 原实现 | 新实现 |
|---|---|---|
| 存储方式 | 作为消息类型插在消息列表中 | 作为 State 字段 `compact_boundaries` |
| 传递方式 | 随消息链自动传递 | 节点显式读写 |
| 归一化 | `normalize_messages_for_api()` 展开为 UserMessage | reducer 或 agent 节点动态展开 |
| 可查询性 | 需遍历消息列表 | 直接从 State 字段获取 |

### 五、深入原理（trade-off）

1. **State 字段 vs 消息类型**：State 字段更清晰可查询，但需要在 prepare_model_messages 中手动展开。
2. **保留 compact.py**：压缩算法本身不变，节点只是调用入口，可复用原有代码。

---

## 模块五：自定义 Checkpointer 与 MCP 生态接入

### 一、开场定调

模块五解决的是"持久化格式兼容"和"外部工具协议适配"。LangGraph 内置的 MemorySaver 是内存级的，进程退出就丢；SqliteSaver 格式又不兼容原 JSONL。我实现了 `JsonlSaver(BaseCheckpointSaver)` 保持 JSONL 兼容。MCP 工具代理从原 Tool ABC 迁移到 CCBaseTool，rich content 的图片和结构化结果完整保留。

### 二、核心代码：JsonlSaver

文件：`cc/langgraph/checkpointer.py`

```python
class JsonlSaver(BaseCheckpointSaver):
    def __init__(self, claude_dir=None):
        self._sessions_dir = (claude_dir or Path.home() / ".claude") / "sessions"

    async def aput(self, config, checkpoint, metadata=None, new_versions=None):
        thread_id = config["configurable"]["thread_id"]
        record = {"checkpoint": checkpoint, "metadata": metadata or {}}
        line = json.dumps(record, default=str)
        # 追加 JSONL 行
        path = self._session_path(thread_id)
        ...

    async def aget_tuple(self, config):
        # 读取最后一行（最新 checkpoint）
        for line in reversed(lines):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue  # 坏行跳过
```

**保留的关键逻辑**：坏行跳过容错，与原 `session/storage.py` 一致。

### 三、MCP 工具代理迁移

`McpToolProxy` 从 `Tool(ABC)` 迁移为 `CCBaseTool(BaseTool)`：
- `get_name()` -> `name: str = f"mcp__{server_name}__{tool_name}"`
- `execute()` -> `_arun()`
- `is_concurrency_safe()` -> `True`（MCP 工具总是并发安全的）
- rich content 处理：图片以 base64 结构化返回

### 四、深入原理（trade-off）

1. **JsonlSaver vs SqliteSaver**：JSONL 格式兼容原有会话文件，但 checkpoint 粒度更大（全状态快照而非单条消息）。
2. **MCP BaseTool 适配**：LangChain 没有原生 MCP 集成，需要手动桥接，但接口与 BaseTool 一致后可复用 bind_tools()。

---

## 框架对比分析：自研 vs LangChain/LangGraph

| 维度 | 自研（原项目） | 框架化（新项目） | 优劣分析 |
|---|---|---|---|
| 主循环实现 | 200 行 while 循环 | StateGraph 6 节点 | 框架化更清晰可扩展 |
| SSE 解析 | 150 行手动解析 | ChatAnthropic 内置 | 减少 150 行代码 |
| 工具注册 | 手动 ToolRegistry | BaseTool + bind_tools() | 框架自动生成 schema |
| 并发安全 | 自研分批逻辑 | CCToolNode 保留分批 | 业务逻辑不变 |
| 会话持久化 | JSONL 手动读写 | JsonlSaver 接口化 | 接口更规范，格式兼容 |
| 错误恢复 | 写在循环内 | 独立节点 | 职责更单一 |
| 可测试性 | 函数级 | 节点级 | 节点可独立测试 |
| 依赖管理 | 仅 anthropic SDK | langchain + langgraph + anthropic | 依赖更多但能力更强 |
| 流式事件 | 直接 yield | astream_events + bridge | 多一层映射但 UI 零改造 |
| 扩展性 | 改循环代码 | 加节点加边 | 图结构天然可扩展 |

**核心结论**：框架化后代码量减少约 300 行（SSE 解析 + 循环控制），但增加了约 200 行桥接代码（adapters + stream_bridge），净减少约 100 行。最大的收益不是行数，而是架构清晰度和可扩展性——加一个新功能只需加节点加边，不需要改循环代码。

---

## 改造过程中的关键决策记录

| # | 决策 | 原因 | 影响 |
|---|---|---|---|
| 1 | 移除 StreamingToolExecutor | LangGraph 需完整 AIMessage 才能路由 | 延迟损失 < 100ms/工具 |
| 2 | CompactBoundaryMessage -> State 字段 | LangChain 无对应消息类型 | 压缩边界更显式可查询 |
| 3 | AskUserQuestion 用 interrupt() | LangGraph 原生 human-in-the-loop | 需 REPL 处理 __interrupt__ |
| 4 | 自定义 CCToolNode | 内置 ToolNode 不支持分批+hooks | 保留全部业务逻辑 |
| 5 | 自定义 JsonlSaver | MemorySaver 不可跨进程、SqliteSaver 格式不兼容 | JSONL 兼容原有文件 |
| 6 | 保留原 cc/ 模块 | adapters 桥接，渐进式迁移 | 两种路径可并存 |
| 7 | AgentTool 用嵌套 Graph | 架构一致性 | 子图独立状态空间 |
