import unittest
from unittest.mock import MagicMock

from app.models.milvus_record import MilvusPolicyRecord
from app.storage.milvus_policy_store import MilvusPolicyStore


def make_record(dimension: int = 4) -> MilvusPolicyRecord:
    """构造最小的 Milvus 政策记录测试样本。"""
    return MilvusPolicyRecord(
        id="policy:1",
        embedding=[0.1] * dimension,
        embedding_model="test",
        content="制度原文",
        doc_id="policy",
        document_title="测试制度",
        version="A1",
        effective_date="2025-01-01",
        section_id="1",
        section_title="目的",
        header_path="1 目的",
        chunk_type="policy_rule",
        parent_chunk_id="",
        part_index=-1,
        part_count=-1,
        table_index=-1,
        table_row_index=-1,
    )


class MilvusPolicyStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        """创建不访问真实 Milvus 的 client 替身和 Store。"""
        self.client = MagicMock()
        self.client.has_collection.return_value = True
        self.store = MilvusPolicyStore(
            uri="http://unused",
            collection_name="policy_test",
            dimension=4,
            client=self.client,
        )

    def test_upsert_writes_contract_record(self) -> None:
        """验证 upsert 使用记录契约的字段名和内容。"""
        record = make_record()

        self.store.upsert([record])

        self.client.upsert.assert_called_once_with(
            collection_name="policy_test",
            data=[record.to_insert_dict()],
        )
        self.client.flush.assert_called_once_with(collection_name="policy_test")

    def test_rejects_wrong_vector_dimension(self) -> None:
        """验证错误维度在调用 Milvus 前被拦截。"""
        with self.assertRaisesRegex(ValueError, "dimension"):
            self.store.upsert([make_record(dimension=3)])

    def test_search_passes_filter_and_output_fields(self) -> None:
        """验证检索会传递可选过滤条件和引用所需的返回字段。"""
        self.client.search.return_value = [[{"id": "policy:1", "distance": 0.9}]]

        hits = self.store.search([0.1] * 4, limit=3, filter_expression='doc_id == "policy"')

        self.assertEqual(hits[0]["id"], "policy:1")
        kwargs = self.client.search.call_args.kwargs
        self.assertEqual(kwargs["filter"], 'doc_id == "policy"')
        self.assertIn("section_id", kwargs["output_fields"])


if __name__ == "__main__":
    unittest.main()
