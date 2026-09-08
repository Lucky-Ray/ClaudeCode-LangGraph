# AgentGuard

安全可审计的自进化 Coding Agent Runtime。

这是一个基于 Python 与 LangGraph 的 Coding Agent 运行时实验项目。它保留模型对具体编码步骤的动态决策，同时把工具执行、安全边界、经验复用和可观测性组织成可检查的运行链路。

## 核心能力

- **工具并发与分层沙箱**：工具按本次参数声明并发安全；连续只读调用并发执行，写调用形成顺序屏障。Bash 支持 `local`、`restricted`、`docker` 三种后端，Docker 模式默认断网、根文件系统只读、去除 capabilities、禁止提权，探测失败不会静默降级。
- **自进化闭环**：从纠错和成功模式中提取经验，按用户与项目作用域写入 Markdown；后续任务通过关键词、向量或混合检索以 advisory context 方式注入。经验晋升 Skill 前需要内容扫描、隔离和显式审批。
- **审计与链路追踪**：Audit Recorder 记录节点状态增量、工具调用、Guard 和沙箱判决；Trace Span 映射到 OTel `gen_ai.*` 语义字段，支持本地导出和 OTLP。

## 架构概览

```text
请求入口
  -> compact_check
  -> rag_retrieval（可按配置跳过）
  -> agent
       -> tools -> memory_extract -> experience_review -> 下一轮
       -> error_recovery -> 重试/压缩/结束
  -> 结果

旁路：Audit Recorder 记录决策证据；Trace Span 记录阶段耗时。
```

Graph 描述的是稳定的运行时生命周期，不是预先规定“先读哪个文件、再改哪个函数”。具体编码计划仍由模型动态决定。

## 快速开始

环境要求：Python 3.12+。依赖安装方式沿用仓库中的 `pyproject.toml`：

```bash
uv sync --extra all
export ANTHROPIC_API_KEY=你的密钥
uv run python -m cc --use-langgraph
```

也可以使用原有 CLI、打印模式或 Web 入口，具体参数以 `cc/main.py` 和 `docs/` 为准。

### Bash 后端

默认后端是 `local`，它不是隔离边界。需要更强执行隔离时显式配置：

```bash
export CC_BASH_BACKEND=docker
export CC_BASH_DOCKER_NETWORK=none
```

Docker 后端不可用时会拒绝执行，不会自动回退到宿主机。项目目录会以可写 `/workspace` 挂载，这是 Coding Agent 修改代码的必要能力，也应被视为安全边界的一部分。

## 自进化机制评测

仓库提供离线机制基准：

```bash
uv run python -m cc.bench.self_evolution_bench
```

它覆盖经验捕获、瞬时故障过滤、Recall@1、作用域隔离、`off/all/subset` 注入契约、恶意提案隔离、审批阻断、干净提案放行和生命周期完整性。该基准调用真实存储、检索、提案和 Skill loader，但不调用真实模型，因此只能证明机制闭环，不能直接证明编码任务成功率提升。结果见 [`self_evolution_eval_report.md`](self_evolution_eval_report.md)。

## 重要边界

- CLI 默认仍兼容旧循环，使用 `--use-langgraph` 才进入新的 LangGraph REPL；Web 入口使用图运行时。
- 当前复盘是规则信号提取与确定性经验生成，不是模型训练或 LLM 自主修改核心代码。
- Restricted 后端仍运行在宿主机，不是硬隔离；Docker 根文件系统只读，但 `/workspace` 挂载可写。
- 普通 LangGraph REPL/Web 的逐请求 Audit finalize/save 和 RAG 独立 Span 仍是后续完善点。

## 项目资料

- [架构映射文档](docs/00_架构映射.md)
- [测试目录](tests/)
- [自进化评测报告](self_evolution_eval_report.md)

本项目是个人学习与工程验证项目，不代表 Anthropic Claude Code 或其他商业 Coding Agent 的官方实现。
