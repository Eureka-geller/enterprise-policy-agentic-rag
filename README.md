# 企业政策 Agentic RAG

一个面向企业制度问答的学习型简历项目。系统目标是构建可引用制度依据的
Agentic Hybrid RAG，并逐步完成 LoRA 领域适配和 Agentic RL 决策优化。

## 当前架构

```text
企业制度 Markdown
  -> LlamaIndex MarkdownNodeParser
  -> PolicyNodeBuilder / TableSemanticTransformer
  -> PolicyChunk
  -> Embedding + Milvus / BM25
  -> RRF + Reranker
  -> LangGraph Agent
  -> Milvus / PostgreSQL / API Tools
  -> Evidence + LLM Answer + Citation
```

在线 Agent 使用 LangGraph 编排状态、节点和工具调用。LoRA 与强化学习属于
离线训练层：LoRA 适配企业政策回答规范；Agentic RL 根据工具选择、证据质量、
引用正确性、无依据回答和无效调用等 reward 优化 Agent 的决策过程。

## 目录职责

```text
app/
  models/       领域对象，例如 PolicyChunk、TableRow
  parser/       文档和表格结构化
  chunking/     后续的长规则、表格行 Chunk 策略
  embedding/    Embedding 模型适配
  storage/      Milvus、PostgreSQL 访问
  retrieval/    向量检索、BM25、RRF、Reranker
  agent/        LangGraph State、Graph、规划与执行节点
  tools/        政策检索、员工数据库和外部 API 工具适配
  generation/   Context、Prompt、引用和回答生成
  api/          FastAPI 接口

training/
  lora/         SFT / LoRA 训练和推理适配
  rl/           Reward、可复现实验环境和 Agent 策略训练

evaluation/     检索、引用、回答和 Agent 轨迹评估
examples/       学习对照实现，不进入正式主链路
scripts/        inspect、smoke、batch 等人工执行命令
tests/          自动化单元和集成测试
```

目录会随对应功能的实现逐步创建；不会提前用空目录伪造功能完成度。

## 当前进度

- 使用 LlamaIndex 解析企业政策 Markdown。
- 定义 `PolicyChunk` 作为统一业务对象。
- 将章节路径、章节编号、制度版本等信息写入 Chunk metadata。
- 将 HTML 表格展开为结构化行，并处理 `rowspan`、`colspan`。
- 将每条表格行生成可独立检索的 `table_row` Chunk，同时保留表格外的
  制度说明文字。
- 已实现超长普通规则的按段落、句子和有限 overlap 的语义切分策略。
- 已建立模型无关的 Embedding 与 Milvus 数据契约，并用临时 collection 验证
  61 条 Chunk 的写入、检索与清理流程。
- 下一步：选择并接入生产 Embedding 模型，完成真实语义向量入库。

## 本地运行

使用 Conda 环境 `policy-agent`，在项目根目录执行：

```powershell
python -m unittest tests.test_policy_node_builder tests.test_table_semantic_transformer
python -m scripts.inspect.inspect_llamaindex_nodes
python -m scripts.inspect.inspect_policy_chunks
python -m scripts.inspect.inspect_semantic_chunks
python -m scripts.smoke.smoke_policy_milvus_contract
```

Milvus 连通性冒烟测试会创建并删除临时 collection `policy_test`：

```powershell
python -m scripts.smoke.smoke_milvus
```

## 数据说明

项目可使用公开、脱敏或合成的企业政策与员工场景数据。
