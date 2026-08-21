"""观察企业政策从 Markdown 到最终语义 Chunk 的完整处理结果。"""

from pathlib import Path
import sys

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser

from app.chunking.policy_chunker import PolicyChunker
from app.parser.policy_node_builder import PolicyNodeBuilder


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    """运行解析、表格语义化和长规则切分，并输出长度检查结果。"""
    md_path = next(Path("data/raw").glob("*2090631706451398663.md"))
    document = Document(
        text=md_path.read_text(encoding="utf-8"),
        metadata={
            "doc_id": "Q_RZ_2SS021_2025",
            "title": "集团假勤管理规定",
            "version": "A3",
            "effective_date": "2025-03-31",
        },
    )

    nodes = MarkdownNodeParser().get_nodes_from_documents([document])
    policy_chunks = PolicyNodeBuilder().build(nodes)
    chunker = PolicyChunker()
    semantic_chunks = chunker.chunk(policy_chunks)

    print(f"LlamaIndex Node 数量: {len(nodes)}")
    print(f"PolicyNodeBuilder Chunk 数量: {len(policy_chunks)}")
    print(f"PolicyChunker 后数量: {len(semantic_chunks)}")
    print(f"长度配置: {chunker.target_tokens}/{chunker.hard_max_tokens}/{chunker.overlap_tokens}")
    print()

    for chunk in semantic_chunks:
        token_count = chunker.token_counter.count(chunk.content)
        part = ""
        if chunk.part_index is not None:
            part = f" part={chunk.part_index}/{chunk.part_count}"
        print(
            f"{chunk.section_id or '-':<10} {chunk.chunk_type:<12} "
            f"units={token_count:<4}{part} {chunk.section_title or '前置信息'}"
        )


if __name__ == "__main__":
    main()
