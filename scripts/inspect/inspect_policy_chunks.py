from pathlib import Path
import sys

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser

from app.parser.policy_node_builder import PolicyNodeBuilder


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    """执行 Markdown → LlamaIndex Node → PolicyChunk 的端到端演示。"""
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
    chunks = PolicyNodeBuilder().build(nodes)

    print(f"LlamaIndex Node 数量: {len(nodes)}")
    print(f"PolicyChunk 数量: {len(chunks)}")
    for chunk in chunks:
        table_location = ""
        if chunk.table_index is not None:
            table_location = f" table={chunk.table_index}, row={chunk.table_row_index}"
        print(
            f"{chunk.section_id or '-':<10} "
            f"{chunk.chunk_type:<12} "
            f"{chunk.section_title or '前置信息'}"
            f"{table_location}"
        )


if __name__ == "__main__":
    main()
