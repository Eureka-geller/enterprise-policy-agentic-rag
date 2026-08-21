       
from pathlib import Path
import sys

from examples.legacy_tree_parser.chunker import parse_markdown
from examples.legacy_tree_parser.chunker import print_tree


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    """运行手写解析器，作为 LlamaIndex 方案的学习对照。"""

    path = Path("data/raw/MinerU_markdown_集团假勤管理规定_2090631706451398663.md")

    text = path.read_text(
        encoding="utf-8"
    )

    nodes = parse_markdown(text)

    print_tree(nodes)


if __name__ == "__main__":
    main()
