# 企业政策 RAG：Chunk 长度与 Embedding 模型调研报告

> 调研日期：2026-08-21  
> 适用范围：本项目的中文企业制度 Markdown、章节规则、HTML 表格与后续 Milvus Hybrid RAG。

## 结论先行

不存在一个与所有模型、所有语料都匹配的“行业标准最佳 Chunk 长度”。应当严格区分：

1. **Embedding 模型的最大输入长度**：超过会报错或被截断；它是技术上限。
2. **检索 Chunk 的实际长度**：影响召回粒度、上下文完整性、索引规模和 Rerank 成本；它是需要通过评估选出的业务参数。

最新的跨数据集研究发现，简短、事实型答案通常偏好 **64–128 tokens** 的细粒度片段；需要更完整上下文的问题则常从 **512–1024 tokens** 中获益，而且不同 Embedding 模型对长度的敏感性不同。[《Rethinking Chunk Size For Long-Document Retrieval》](https://arxiv.org/abs/2505.21700)

因此，本项目不采用“所有文本固定切 500 字”的方案，而采用：

```text
制度章节/表格行优先
    ↓
长度阈值只用于保护过长规则
    ↓
按段落、条目、中文句子切分
    ↓
保留章节路径与有限 overlap
    ↓
用标注题集选择最终长度
```

## 1. 最大输入长度不等于推荐 Chunk 长度

以 OpenAI Embeddings 为例，官方 API 说明所有 Embedding 模型的单个输入上限为 **8192 tokens**；这不代表每段制度都应该做成 8192 tokens。[OpenAI Embeddings API](https://developers.openai.com/api/reference/ruby/resources/embeddings/methods/create)

单向量必须把整段文字压缩为一个表示。Chunk 越长，越容易将多个不同规则、实体或条件混在一起，造成“语义稀释”；Chunk 越短，定位更准，但可能失去条件、例外条款或上下文。Cohere 的官方 Chunking 指南也明确指出：小 Chunk 有利于准确检索但可能缺上下文，大 Chunk 上下文更完整但会降低检索效果，最佳平衡需要实验确定。[Cohere Chunking Strategies](https://docs.cohere.com/page/chunking-strategies)

长上下文 Embedding 模型的价值主要在于：模型能够在更长的输入中保留上下文，或支持“先编码长文、后按边界池化”的 contextual/late chunking。它并没有取消细粒度证据检索的需求。[Late Chunking 论文](https://arxiv.org/abs/2409.04701)

## 2. 常见 Embedding 模型与长度边界

下表中的“建议起点”是结合官方模型能力、检索研究和本项目制度场景做出的工程建议，**不是模型厂商承诺的最优值**。

| 模型/类别 | 官方最大输入长度 | 适合的起始 Chunk 配置 | 适用说明 |
|---|---:|---|---|
| `BAAI/bge-m3` | 8192 tokens，1024 维 | 目标 256–512；硬上限 800；overlap 48–80 | 多语言模型，且支持 dense、sparse 与多向量检索能力；适合中文政策 Hybrid RAG 的本地实验基线。[模型卡](https://huggingface.co/BAAI/bge-m3) |
| OpenAI `text-embedding-3-small` / `large` | 8192 tokens | 目标 256–512；硬上限 800；overlap 48–80 | 两者都不应因为 8K 上限而直接使用超长 Chunk。`large` 默认最高 3072 维，并支持缩短维度；向量维度影响存储成本，不替代 Chunk 实验。[OpenAI 公告](https://openai.com/index/new-embedding-models-and-api-updates/) |
| 传统 512-token encoder（如 BGE v1.5 系列） | 512 tokens | 目标 128–256；硬上限 384；overlap 32–48 | 必须给标题、模型指令和 tokenizer 差异留余量；不适合把完整超长制度章节直接送入模型。[BGE-M3 模型卡中的 v1.5 规格](https://huggingface.co/BAAI/bge-m3) |
| `voyage-4` / `voyage-3` 系列 | 32000 tokens | 目标 384–768；硬上限 1200；overlap 64–128 | 有较长输入窗口，但普通 ANN 单向量检索仍建议维持证据粒度；适合上下文较重的制度条款。[Voyage Embeddings 文档](https://docs.voyageai.com/docs/embeddings) |
| Voyage Contextualized Chunk Embeddings | 单 Chunk 32000；文档上下文最高 120000 | 先测 512 或 768，再测 1024 | 适用于需要让小 Chunk 继承长文上下文的方案；官方 API 的默认 `chunk_size` 为 512。[Voyage Contextualized Chunk Embeddings](https://docs.voyageai.com/docs/contextualized-chunk-embeddings) |
| Cohere Embed v4 | 128000 tokens | 目标 512–1024；硬上限 1500 | 超长输入适合文档级上下文或特殊检索方案；对常规政策 ANN 仍不建议一条制度一个向量。[Cohere Embed v4](https://docs.cohere.com/changelog/embed-multimodal-v4) |
| `nomic-embed-text-v1.5` | 8192 tokens，768 维 | 目标 256–512；硬上限 800 | 长上下文开源模型，但官方定位为英文模型，需要任务前缀；不作为本项目中文制度的首选基线。[模型卡](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) |

### 对表中建议的解释

- **目标长度**：优先把一条 Chunk 装到这个范围。它不是强制长度，完整短条款不需要凑满。
- **硬上限**：超过后才启动段落/句子切分，避免单条“病假”或“年休假”规则过大。
- **overlap**：只在被迫切开同一规则时使用；章节本来就独立或表格行本来就完整时，overlap 应为 0。
- 所有长度都必须用**目标模型的 tokenizer**计数，而不是字符数。中文“500 字”不等于“500 tokens”，不同模型的分词结果也不相同。

## 3. 本项目的推荐基线

项目尚未锁定最终 Embedding 模型，因此先定义模型无关、可配置的政策 Chunk 策略。若后续本地部署优先，可先以 `bge-m3` 为基线；若使用 API，可用 `text-embedding-3-small` 做成本基线、`text-embedding-3-large` 做质量对照。两类模型都有足够输入窗口，真正的差异应由本项目评估集决定。

### 3.1 建议默认参数

```yaml
policy_chunking:
  target_tokens: 400
  hard_max_tokens: 800
  min_tokens: 80
  overlap_tokens: 64
  overlap_only_when_split: true
  preserve_section_boundary: true
  preserve_list_boundary: true
  preserve_table_row: true
```

选择 **400 / 800 / 64** 的原因：

- 400 tokens 能容纳“定义 + 条件 + 数值 + 例外”的常见企业规则；
- 800 tokens 足以保留“病假”“年休假”等较复杂章节的大部分上下文，但不会把多个相邻主题无限合并；
- 64 tokens 约为 1–3 个中文句子的缓冲区，只在强制切开时降低断句风险；
- 它明显低于 8K/32K 模型上限，给标题路径、模型前缀和后续重排留出空间。

这些数值是**第一轮实验起点**，不是最终结论。

### 3.2 按内容类型分流

| 内容类型 | 切分规则 | 目标长度/overlap | 例子 |
|---|---|---|---|
| 表格数据行 | 一行一个 `table_row`，不再按长度切 | 不设固定目标；overlap 0 | 生产组织 + 夏季 + 第二次打卡 |
| 短章节规则 | 完整保留 | 小于等于 800 tokens；overlap 0 | `4.2.1.2 丧假` |
| 中等章节规则 | 完整保留优先；超过硬上限才切 | 约 400–800；必要时 overlap 64 | `4.2.1.7 事假` |
| 长章节/多段规则 | 先按段落、编号条目；再按中文句子装箱 | 目标 400；硬上限 800；overlap 64 | `4.2.1.6 病假` |
| 附录表单 | 先转结构化行；表单说明另成规则 Chunk | 表格行 overlap 0 | 《假期工资申请表》 |
| 封面、前言 | 独立 `front_matter` / `policy_rule`，不参与大规则拼接 | 尽量完整 | 文号、版本、发布日期 |

## 4. 为什么不直接使用固定 1024 tokens？

LlamaIndex 的 `SentenceSplitter` 常见默认值是 `chunk_size=1024`，历史 API 文档也给出了 `chunk_overlap=200` 的默认配置；示例中常用 1024/20。它是一个通用起点，不是所有业务的最佳参数。[LlamaIndex SentenceSplitter 文档](https://docs.llamaindex.ai/en/v0.9.48/api/llama_index.node_parser.SentenceSplitter.html)

对企业政策，直接固定 1024 有三个问题：

1. 一个 1024-token Chunk 可能包含多个假别、多个审批条件，命中“事假 15 天”时会带入无关规则；
2. 很短的规则会被无意义合并，引用章节变粗；
3. 我们已经拥有 Markdown 层级与表格字段结构，丢掉这些结构去做纯字符切分是不必要的。

因此本项目的 400-token 目标不是否定 1024，而是将其替换为更适合“可引用制度证据”的结构优先策略。最终也会把 768/1024 作为对照实验，而不是凭直觉排除。

## 5. 需要避免的误区

### 误区 A：模型支持 8K，就切 8K

这通常会让一个向量表示过多规则。输入上限解决的是“能否编码”，不是“检索是否足够精确”。

### 误区 B：所有规则都切成 128 tokens

细粒度对“金额、天数、章节号”可能很有利，但容易把“条件—例外—结果”拆开。例如“请病假累计两个月以上，不享受当年的带薪年休假”必须与“年休假”章节和条件关联。

### 误区 C：固定 overlap 越大越好

overlap 会提高索引量、Embedding 成本、近重复召回和 Rerank 成本。结构边界正确时不需要 overlap；只有无法避免的长规则切分才使用少量 overlap。

### 误区 D：把 Embedding 向量维度和文本 Chunk 长度混为一谈

`text-embedding-3-large` 的维度可缩短，这影响 Milvus 存储、计算和可能的精度；它不改变文本应如何按规则边界切分。[OpenAI 官方说明](https://openai.com/index/new-embedding-models-and-api-updates/)

## 6. 最终参数应如何评估

不应只看“Chunk 数量”或人工阅读感觉。项目需要建立一个可复现的小型评估集，并把切分策略作为可实验变量。

### 6.1 第一版评估集

建议从当前 16 份制度中人工/合成并复核 80–120 个问题，至少包含：

- 30 个精确事实题：天数、金额、时间、部门、章节号；
- 25 个条件与例外题：病假与年休假、审批层级、跨组织规则；
- 15 个表格题：组织、季节、打卡时间、检查责任；
- 10 个多证据题：需要两个章节共同支持答案；
- 10 个无依据/拒答题：制度中没有答案或前提不完整。

每题标注：正确 `chunk_id`、正确章节、必要证据文本和是否应拒答。

### 6.2 待对比的实验矩阵

| 实验 | target / hard max / overlap | 目的 |
|---|---|---|
| A | 256 / 512 / 32 | 精确事实、编号、表格外短规则 |
| B（推荐起点） | 400 / 800 / 64 | 政策规则完整性与精确召回的平衡 |
| C | 600 / 1024 / 80 | 条件多、上下文要求较强的规则 |
| D | 结构不切分 | 验证“完整章节优先”的收益与代价 |

先在同一个 Embedding 模型、同一个 Milvus 检索参数下比较 `Recall@5`、`Recall@10`、`MRR@10` 和“正确引用章节率”；再加入 BM25、RRF、Reranker，确认最优参数是否变化。最终问答阶段再评估答案正确率、引用支持率、拒答正确率和平均延迟。

## 7. 对当前代码的直接落地要求

下一步的 `PolicyChunk` splitter 应遵守：

```text
1. table_row 不再切分；
2. 普通 policy_rule 先按 Markdown 段落和编号列表分段；
3. 小于等于 hard_max_tokens 的章节保持完整；
4. 超长时按中文句子装箱到 target_tokens；
5. 只有相邻子块来自同一条长规则时，复制不超过 overlap_tokens 的末尾句子；
6. 每个子块继承 doc_id、version、section_id、header_path；
7. 新子块 ID 需包含 parent chunk 与序号，保证增量入库稳定；
8. token 计数器必须可插拔，随最终 Embedding 模型确定。
```

## 8. 本项目当前决策

当前先实现**模型无关的结构化切分器**，默认采用 `400 / 800 / 64`，但不把它写死进业务逻辑。Embedding 模型选定后，使用上述评估集在 256、400、600 三档目标长度上比较，再将获胜配置写入 `configs/`。

这条路线既符合企业政策的可解释性需求，也为后续 Hybrid Retrieval、Reranker、LangGraph Agent、LoRA 和 Agentic RL 保留可度量的检索基础。

## 参考资料

1. [Rethinking Chunk Size For Long-Document Retrieval: A Multi-Dataset Analysis](https://arxiv.org/abs/2505.21700)
2. [Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models](https://arxiv.org/abs/2409.04701)
3. [OpenAI Embeddings API Reference](https://developers.openai.com/api/reference/ruby/resources/embeddings/methods/create)
4. [OpenAI: New embedding models and API updates](https://openai.com/index/new-embedding-models-and-api-updates/)
5. [BAAI/bge-m3 model card](https://huggingface.co/BAAI/bge-m3)
6. [Cohere: Effective Chunking Strategies for RAG](https://docs.cohere.com/page/chunking-strategies)
7. [Voyage: Text Embeddings](https://docs.voyageai.com/docs/embeddings)
8. [Voyage: Contextualized Chunk Embeddings](https://docs.voyageai.com/docs/contextualized-chunk-embeddings)
9. [Cohere Embed v4 announcement](https://docs.cohere.com/changelog/embed-multimodal-v4)
10. [Nomic Embed technical report](https://arxiv.org/abs/2402.01613)
11. [LlamaIndex SentenceSplitter reference](https://docs.llamaindex.ai/en/v0.9.48/api/llama_index.node_parser.SentenceSplitter.html)
