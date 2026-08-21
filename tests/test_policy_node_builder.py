from types import SimpleNamespace
import unittest

from app.parser.policy_node_builder import PolicyNodeBuilder


class PolicyNodeBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        """为每个测试创建构建器和一份公共政策元数据。"""
        self.builder = PolicyNodeBuilder()
        self.metadata = {
            "doc_id": "Q_RZ_2SS021_2025",
            "title": "集团假勤管理规定",
            "version": "A3",
            "effective_date": "2025-03-31",
            "header_path": "/4 假勤管理规定/4.2 请假管理/",
        }

    def test_builds_policy_rule_with_section_context(self) -> None:
        """验证有正文的编号标题能生成带章节上下文的规则 Chunk。"""
        node = SimpleNamespace(
            node_id="source-1",
            metadata=self.metadata,
            text="# 4.2.1.7 事假\n\n单次事假最长不得超过15天。",
        )

        chunks = self.builder.build_node(node)

        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk.section_id, "4.2.1.7")
        self.assertEqual(chunk.section_title, "事假")
        self.assertEqual(chunk.chunk_type, "policy_rule")
        self.assertEqual(chunk.header_path[-1], "4.2.1.7 事假")
        self.assertIn("4.2 请假管理", chunk.embedding_text)
        self.assertEqual(chunk.to_metadata()["version"], "A3")

    def test_omits_heading_only_node(self) -> None:
        """验证纯标题不会被错误地单独存为可检索 Chunk。"""
        node = SimpleNamespace(
            node_id="source-2",
            metadata=self.metadata,
            text="### 4.2.1 假别",
        )

        self.assertEqual(self.builder.build_node(node), [])

    def test_builds_table_rows_and_preserves_prose(self) -> None:
        """验证表格会按行拆分，同时保留表格外的补充规则。"""
        node = SimpleNamespace(
            node_id="source-3",
            metadata=self.metadata,
            text=(
                "#### 4.1.1.1 济南地区\n\n"
                "<table><tr><td>组织</td><td>季节</td></tr>"
                "<tr><td>生产组织</td><td>夏季</td></tr></table>\n\n"
                "午休时间不得低于一小时。"
            ),
        )

        chunks = self.builder.build_node(node)

        self.assertEqual([chunk.chunk_type for chunk in chunks], ["table_row", "policy_rule"])
        self.assertEqual(chunks[0].table_index, 1)
        self.assertEqual(chunks[0].table_row_index, 1)
        self.assertIn("组织：生产组织", chunks[0].content)
        self.assertEqual(chunks[1].content, "午休时间不得低于一小时。")

    def test_ignores_empty_layout_table_but_preserves_front_matter(self) -> None:
        """验证封面中的空排版表格不会生成无意义的 table Chunk。"""
        node = SimpleNamespace(
            node_id="source-4",
            metadata={**self.metadata, "header_path": "/"},
            text="集团假勤管理规定\n<table><tr><td></td></tr></table>\n2025-03-31实施",
        )

        chunks = self.builder.build_node(node)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_type, "front_matter")
        self.assertIn("2025-03-31实施", chunks[0].content)


if __name__ == "__main__":
    unittest.main()
