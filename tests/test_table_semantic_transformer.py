import unittest

from app.parser.table_semantic_transformer import TableSemanticTransformer


class TableSemanticTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        """为每项测试创建一个独立的表格语义转换器。"""
        self.transformer = TableSemanticTransformer()

    def test_expands_rowspan_and_colspan_into_semantic_rows(self) -> None:
        """验证跨行、跨列单元格可还原为完整且可检索的数据行。"""
        html = """
        <table>
          <tr><td>组织</td><td>季节</td><td>第一次</td><td>第二次</td><td>第三次</td></tr>
          <tr><td rowspan='2'>生产组织</td><td>夏季</td><td>0:00-7:30</td>
              <td colspan='2'>11:30-14:00</td></tr>
          <tr><td>冬季</td><td>0:00-7:30</td><td colspan='2'>11:30-13:30</td></tr>
        </table>
        """

        table = self.transformer.transform(html)

        self.assertEqual(table.headers, ("组织", "季节", "第一次", "第二次", "第三次"))
        self.assertEqual(len(table.rows), 2)
        self.assertEqual(table.rows[0].as_dict()["组织"], "生产组织")
        self.assertEqual(table.rows[1].as_dict()["组织"], "生产组织")
        self.assertEqual(table.rows[0].as_dict()["第二次"], "11:30-14:00")
        self.assertEqual(table.rows[0].as_dict()["第三次"], "11:30-14:00")
        self.assertIn("季节：夏季", table.rows[0].semantic_text)

    def test_gives_blank_and_duplicate_headers_stable_names(self) -> None:
        """验证空表头和重复表头不会导致字典字段丢失。"""
        html = "<table><tr><td>名称</td><td>名称</td><td></td></tr><tr><td>A</td><td>B</td><td>C</td></tr></table>"

        table = self.transformer.transform(html)

        self.assertEqual(table.headers, ("名称", "名称_2", "字段3"))
        self.assertEqual(table.rows[0].as_dict()["字段3"], "C")


if __name__ == "__main__":
    unittest.main()
