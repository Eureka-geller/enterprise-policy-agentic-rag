# 对照实现

该目录保存学习过程中有价值、但不进入正式 RAG 主链路的代码。

`legacy_tree_parser/` 是手写 Markdown 标题树解析器。正式系统使用
LlamaIndex `MarkdownNodeParser`，再通过 `PolicyNodeBuilder` 生成
`PolicyChunk`；保留这份代码是为了理解标题层级、栈和树结构的实现原理。
