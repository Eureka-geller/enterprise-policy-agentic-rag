import unittest

from app.chunking.policy_chunker import PolicyChunker
from app.models.schemas import PolicyChunk


class LengthCounter:
    """测试专用计数器：一个字符视为一个 token，便于精确断言。"""

    def count(self, text: str) -> int:
        """返回字符数。"""
        return len(text)


def make_chunk(content: str, chunk_type: str = "policy_rule") -> PolicyChunk:
    """构造一条最小但完整的政策 Chunk 测试样本。"""
    return PolicyChunk(
        chunk_id="policy:source",
        doc_id="policy",
        document_title="测试制度",
        section_id="4.2.1.7",
        section_title="事假",
        header_path=("4 假勤管理", "4.2 请假管理", "4.2.1.7 事假"),
        content=content,
        chunk_type=chunk_type,
    )


class PolicyChunkerTests(unittest.TestCase):
    def setUp(self) -> None:
        """创建使用确定性字符计数器的 Chunker。"""
        self.chunker = PolicyChunker(
            target_tokens=16,
            hard_max_tokens=24,
            overlap_tokens=6,
            token_counter=LengthCounter(),
        )

    def test_keeps_short_rule_and_table_row_unchanged(self) -> None:
        """验证短规则和表格行不会被无意义地再次切分。"""
        short_rule = make_chunk("单次事假最长不得超过15天。")
        table_row = make_chunk("组织：生产组织\n季节：夏季", chunk_type="table_row")

        self.assertEqual(self.chunker.chunk_one(short_rule), [short_rule])
        self.assertEqual(self.chunker.chunk_one(table_row), [table_row])

    def test_splits_long_rule_and_preserves_traceability(self) -> None:
        """验证长规则按句子切分，并继承元数据和父子关系。"""
        chunk = make_chunk("第一项规则需要提前申请。第二项规则需要部门审批。第三项规则存在例外。")

        parts = self.chunker.chunk_one(chunk)

        self.assertGreater(len(parts), 1)
        self.assertEqual([part.part_index for part in parts], list(range(1, len(parts) + 1)))
        self.assertTrue(all(part.part_count == len(parts) for part in parts))
        self.assertTrue(all(part.parent_chunk_id == chunk.chunk_id for part in parts))
        self.assertTrue(all(part.section_id == chunk.section_id for part in parts))
        self.assertTrue(all(self.chunker.token_counter.count(part.content) <= 24 for part in parts))

    def test_uses_paragraph_boundary_before_sentence_boundary(self) -> None:
        """验证未超上限的段落不会被提前拆成句子。"""
        chunk = make_chunk("第一段有两个句子。仍属于第一段。\n\n第二段也完整保留。")

        parts = self.chunker.chunk_one(chunk)

        self.assertGreater(len(parts), 1)
        self.assertIn("第一段有两个句子。仍属于第一段。", parts[0].content)


if __name__ == "__main__":
    unittest.main()
