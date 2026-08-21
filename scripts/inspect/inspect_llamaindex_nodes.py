from pathlib import Path
import sys

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def print_node_summary(nodes):
    print("=" * 80)
    print("Node Summary")
    print("=" * 80)

    for i, node in enumerate(nodes):

        print(f"\n[{i}]")
        print(f"node_id: {node.node_id}")

        print(f"metadata: {node.metadata}")

        text = node.text.replace("\n", " ")

        if len(text) > 200:
            text = text[:200] + "..."

        print(f"text: {text}")
def main():
    # ============================================================
    # 1. 读取 MinerU 输出的 Markdown
    # ============================================================

    md_path = Path("data/raw/MinerU_markdown_集团假勤管理规定_2090631706451398663.md")

    text = md_path.read_text(encoding="utf-8")

    print("=" * 80)
    print("原始 Markdown")
    print("=" * 80)

    print(f"字符数: {len(text)}")
    print()


    # ============================================================
    # 2. Markdown -> LlamaIndex Document
    # ============================================================

    document = Document(
        text=text,
        metadata={
            "doc_id": "Q_RZ_2SS021_2025",
            "title": "集团假勤管理规定",
            "version": "A3",
            "effective_date": "2025-03-31",
        }
    )


    # ============================================================
    # 3. Document -> Nodes
    # ============================================================

    parser = MarkdownNodeParser()

    nodes = parser.get_nodes_from_documents(
        [document]
    )


    # ============================================================
    # 4. 打印 Node 总数
    # ============================================================

    print("=" * 80)
    print("LlamaIndex MarkdownNodeParser")
    print("=" * 80)

    print(f"Node 数量: {len(nodes)}")
    print()


    # ============================================================
    # 5. 打印每一个 Node
    # ============================================================

    # for i, node in enumerate(nodes):

    #     print("=" * 80)
    #     print(f"Node #{i}")
    #     print("=" * 80)

    #     print(f"node_id: {node.node_id}")
    #     print(f"metadata: {node.metadata}")

    #     print("\n--- text ---")

    #     print(node.text)

    #     print()
        
    print_node_summary(nodes)



if __name__ == "__main__":
    main()
