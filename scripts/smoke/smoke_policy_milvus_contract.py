"""用确定性测试向量验证 PolicyChunk 到 Milvus 的完整数据契约。"""

from pathlib import Path
import sys

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser

from app.chunking.policy_chunker import PolicyChunker
from app.embedding.policy_embedding_service import HashingTestEmbedder, PolicyEmbeddingService
from app.parser.policy_node_builder import PolicyNodeBuilder
from app.storage.milvus_policy_store import MilvusPolicyStore


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "policy_contract_smoke"
DIMENSION = 64


def main() -> None:
    """写入、检索并删除临时 collection，验证 Milvus 数据契约。"""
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
    chunks = PolicyChunker().chunk(PolicyNodeBuilder().build(nodes))

    embedder = HashingTestEmbedder(dimension=DIMENSION)
    records = PolicyEmbeddingService(embedder).embed(chunks)
    store = MilvusPolicyStore(
        uri=MILVUS_URI,
        collection_name=COLLECTION_NAME,
        dimension=embedder.dimension,
    )

    try:
        store.drop_collection()
        store.upsert(records)
        hits = store.search(records[0].embedding, limit=1)
        if not hits:
            raise RuntimeError("Milvus returned no hit for an inserted test vector")

        print(f"写入记录数: {len(records)}")
        print(f"检索命中数: {len(hits)}")
        print(f"首条命中 ID: {hits[0]['id']}")
        print(f"首条章节: {hits[0]['entity']['section_id']}")
    finally:
        store.drop_collection()
        print(f"已删除临时 collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()
