import unittest

from app.embedding.policy_embedding_service import (
    HashingTestEmbedder,
    PolicyEmbeddingService,
)
from app.models.schemas import PolicyChunk


class PolicyEmbeddingServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        """创建一条包含章节上下文的政策 Chunk。"""
        self.chunk = PolicyChunk(
            chunk_id="Q_RZ_2SS021_2025:example",
            doc_id="Q_RZ_2SS021_2025",
            document_title="集团假勤管理规定",
            section_id="4.2.1.7",
            section_title="事假",
            header_path=("4 假勤管理规定", "4.2 请假管理", "4.2.1.7 事假"),
            content="单次事假最长不得超过15天。",
            chunk_type="policy_rule",
            version="A3",
            effective_date="2025-03-31",
        )

    def test_creates_schema_compatible_record(self) -> None:
        """验证向量化结果保留内容、过滤字段和固定维度。"""
        embedder = HashingTestEmbedder(dimension=8)
        records = PolicyEmbeddingService(embedder).embed([self.chunk])

        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record.id, self.chunk.chunk_id)
        self.assertEqual(record.embedding_model, "hashing-test-embedder")
        self.assertEqual(len(record.embedding), 8)
        self.assertEqual(record.section_id, "4.2.1.7")
        self.assertEqual(record.to_insert_dict()["chunk_type"], "policy_rule")

    def test_hashing_embedder_is_deterministic(self) -> None:
        """验证测试向量器对相同输入总能产生相同向量。"""
        embedder = HashingTestEmbedder(dimension=8)

        self.assertEqual(
            embedder.embed_query(self.chunk.embedding_text),
            embedder.embed_query(self.chunk.embedding_text),
        )


if __name__ == "__main__":
    unittest.main()
