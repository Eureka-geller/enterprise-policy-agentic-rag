"""将 MinerU 输出的 HTML 表格转换为结构化行和语义化文本。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser

from app.models.schemas import SemanticTable, TableRow


WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass
class _RawCell:
    """HTML 解析阶段使用的单元格，保留跨行、跨列信息。"""

    text: str
    rowspan: int
    colspan: int


class _TableHTMLParser(HTMLParser):
    """只解析表格所需的 tr、td、th 和其内部文本。"""

    def __init__(self) -> None:
        """初始化一张表的行列表和当前正在读取的单元格。"""
        super().__init__()
        self.rows: list[list[_RawCell]] = []
        self._current_row: list[_RawCell] | None = None
        self._current_cell: _RawCell | None = None
        self._cell_text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """在行或单元格开始时创建对应的临时对象。"""
        if tag == "tr":
            self._current_row = []
            return

        if tag not in {"td", "th"} or self._current_row is None:
            return

        attributes = dict(attrs)
        self._current_cell = _RawCell(
            text="",
            rowspan=self._positive_span(attributes.get("rowspan")),
            colspan=self._positive_span(attributes.get("colspan")),
        )
        self._cell_text_parts = []

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        """将 <br/> 等自闭合换行标签转换为空格。"""
        if tag == "br" and self._current_cell is not None:
            self._cell_text_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        """在单元格或行结束时收集文本并写入行列表。"""
        if tag in {"td", "th"} and self._current_cell is not None:
            self._current_cell.text = self._normalize_text("".join(self._cell_text_parts))
            assert self._current_row is not None
            self._current_row.append(self._current_cell)
            self._current_cell = None
            self._cell_text_parts = []
            return

        if tag == "tr" and self._current_row is not None:
            self.rows.append(self._current_row)
            self._current_row = None

    def handle_data(self, data: str) -> None:
        """累积单元格内部的文字，忽略表格外的正文。"""
        if self._current_cell is not None:
            self._cell_text_parts.append(data)

    @staticmethod
    def _positive_span(value: str | None) -> int:
        """将 HTML 的 span 属性转换为至少为 1 的整数。"""
        try:
            return max(1, int(value)) if value is not None else 1
        except ValueError:
            return 1

    @staticmethod
    def _normalize_text(text: str) -> str:
        """压缩 HTML 标签带来的多余空白，保留可读的单元格内容。"""
        return WHITESPACE_PATTERN.sub(" ", text).strip()


class TableSemanticTransformer:
    """将单个 HTML table 还原为表头、数据行和逐行语义文本。"""

    def transform(self, html: str) -> SemanticTable:
        """解析单个 HTML 表格，并假设第一行是表头。"""
        parser = _TableHTMLParser()
        parser.feed(html)
        parser.close()

        grid = self._expand_spans(parser.rows)
        if not grid:
            return SemanticTable(headers=(), rows=())

        headers = self._unique_headers(grid[0])
        rows = tuple(
            TableRow(headers=headers, values=tuple(self._pad(row, len(headers))))
            for row in grid[1:]
            if any(row)
        )
        return SemanticTable(headers=headers, rows=rows)

    @staticmethod
    def _expand_spans(raw_rows: list[list[_RawCell]]) -> list[list[str]]:
        """展开 rowspan 和 colspan，将视觉表格还原为没有合并单元格的网格。"""
        expanded: list[list[str]] = []
        active_spans: dict[int, tuple[int, str]] = {}

        for raw_row in raw_rows:
            row: dict[int, str] = {}
            for column, (remaining_rows, value) in list(active_spans.items()):
                row[column] = value
                if remaining_rows == 1:
                    del active_spans[column]
                else:
                    active_spans[column] = (remaining_rows - 1, value)

            column = 0
            for cell in raw_row:
                while column in row:
                    column += 1
                for offset in range(cell.colspan):
                    target_column = column + offset
                    row[target_column] = cell.text
                    if cell.rowspan > 1:
                        active_spans[target_column] = (cell.rowspan - 1, cell.text)
                column += cell.colspan

            width = max(row, default=-1) + 1
            expanded.append([row.get(index, "") for index in range(width)])

        max_width = max((len(row) for row in expanded), default=0)
        return [TableSemanticTransformer._pad(row, max_width) for row in expanded]

    @staticmethod
    def _unique_headers(headers: list[str]) -> tuple[str, ...]:
        """补齐空表头并给重复表头加序号，保证每列都有唯一字段名。"""
        seen: dict[str, int] = {}
        normalized: list[str] = []
        for index, header in enumerate(headers, start=1):
            base = header or f"字段{index}"
            seen[base] = seen.get(base, 0) + 1
            normalized.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
        return tuple(normalized)

    @staticmethod
    def _pad(row: list[str], width: int) -> list[str]:
        """将行补齐到指定列数，保证其能与表头一一对应。"""
        return row + [""] * (width - len(row))
