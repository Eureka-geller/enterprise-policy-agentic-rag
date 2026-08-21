"""将 LlamaIndex Markdown Node 转换为企业政策领域的 PolicyChunk。"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

from app.models.schemas import PolicyChunk
from app.parser.table_semantic_transformer import TableSemanticTransformer


HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SECTION_PATTERN = re.compile(r"^(\d+(?:\.\d+)*)\s+(.+)$")
TABLE_PATTERN = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
EMPTY_ANCHOR_PATTERN = re.compile(r"<a\b[^>]*>\s*</a>", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


class PolicyNodeBuilder:
    """将基础 Node 转换成可检索的政策 Chunk。

    普通 Node 通常生成一条 ``policy_rule``；一个含表格的 Node 可以生成多条
    ``table_row``，因此 Node 和最终 Chunk 并非一一对应。
    """

    def __init__(self, table_transformer: TableSemanticTransformer | None = None) -> None:
        """初始化转换器，并允许测试或后续版本替换表格语义化实现。"""
        self._table_transformer = table_transformer or TableSemanticTransformer()

    def build(self, nodes: Iterable[Any]) -> list[PolicyChunk]:
        """批量转换 Node，保持原顺序，并自动忽略空 Node 或纯标题。"""
        chunks: list[PolicyChunk] = []
        for node in nodes:
            chunks.extend(self.build_node(node))
        return chunks

    def build_node(self, node: Any) -> list[PolicyChunk]:
        """转换单个 Node；表格 Node 会按数据行返回多条 Chunk。"""
        metadata = self._metadata(node)
        text = self._text(node).strip()
        if not text:
            return []

        header, content = self._split_header(text)
        header_path = self._header_path(metadata.get("header_path"))
        section_id: str | None = None
        section_title: str | None = None

        if header:
            section_id, section_title = self._section_parts(header)
            header_path = (*header_path, header)
            content = content.strip()
            if not content:
                return []
        else:
            content = text

        common = {
            "doc_id": self._required_metadata(metadata, "doc_id"),
            "document_title": self._required_metadata(metadata, "title"),
            "version": self._optional_metadata(metadata, "version"),
            "effective_date": self._optional_metadata(metadata, "effective_date"),
            "section_id": section_id,
            "section_title": section_title or header,
            "header_path": header_path,
            "source_node_id": self._source_node_id(node),
        }

        table_matches = list(TABLE_PATTERN.finditer(content))
        if not table_matches:
            return [
                self._create_chunk(
                    content=content,
                    chunk_type=self._chunk_type(header),
                    **common,
                )
            ]

        return self._build_table_node_chunks(
            content=content,
            table_matches=table_matches,
            header=header,
            common=common,
        )

    def _build_table_node_chunks(
        self,
        *,
        content: str,
        table_matches: list[re.Match[str]],
        header: str | None,
        common: dict[str, Any],
    ) -> list[PolicyChunk]:
        """将每张表拆成行 Chunk，并保留表格之外的说明文字。"""
        chunks: list[PolicyChunk] = []

        for table_index, match in enumerate(table_matches, start=1):
            semantic_table = self._table_transformer.transform(match.group())
            if semantic_table.rows:
                for row_index, row in enumerate(semantic_table.rows, start=1):
                    chunks.append(
                        self._create_chunk(
                            content=row.semantic_text,
                            chunk_type="table_row",
                            table_index=table_index,
                            table_row_index=row_index,
                            identity_suffix=f"table:{table_index}:row:{row_index}",
                            **common,
                        )
                    )
            else:
                # 表格结构异常时保留有文字的原始 HTML，避免静默丢失制度内容。
                if self._has_visible_text(match.group()):
                    chunks.append(
                        self._create_chunk(
                            content=match.group(),
                            chunk_type="table",
                            table_index=table_index,
                            identity_suffix=f"table:{table_index}",
                            **common,
                        )
                    )

        prose = self._clean_prose(TABLE_PATTERN.sub("", content))
        if prose:
            chunks.append(
                self._create_chunk(
                    content=prose,
                    chunk_type=self._chunk_type(header),
                    **common,
                )
            )

        return chunks

    def _create_chunk(
        self,
        *,
        doc_id: str,
        document_title: str,
        content: str,
        chunk_type: str,
        version: str | None,
        effective_date: str | None,
        section_id: str | None,
        section_title: str | None,
        header_path: tuple[str, ...],
        source_node_id: str | None,
        table_index: int | None = None,
        table_row_index: int | None = None,
        identity_suffix: str = "",
    ) -> PolicyChunk:
        """使用统一的文档和章节上下文创建一条稳定的 PolicyChunk。"""
        return PolicyChunk(
            chunk_id=self._chunk_id(
                doc_id, header_path, content, chunk_type, identity_suffix
            ),
            doc_id=doc_id,
            document_title=document_title,
            content=content,
            chunk_type=chunk_type,
            version=version,
            effective_date=effective_date,
            section_id=section_id,
            section_title=section_title,
            header_path=header_path,
            source_node_id=source_node_id,
            table_index=table_index,
            table_row_index=table_row_index,
        )

    @staticmethod
    def _metadata(node: Any) -> Mapping[str, Any]:
        """读取并校验 Node 的 metadata，确保其为字典式映射对象。"""
        metadata = getattr(node, "metadata", {})
        if not isinstance(metadata, Mapping):
            raise TypeError("LlamaIndex node metadata must be a mapping")
        return metadata

    @staticmethod
    def _text(node: Any) -> str:
        """读取并校验 Node 的正文文本。"""
        text = getattr(node, "text", None)
        if not isinstance(text, str):
            raise TypeError("LlamaIndex node must expose string text")
        return text

    @staticmethod
    def _source_node_id(node: Any) -> str | None:
        """读取 LlamaIndex Node ID，仅作回溯来源使用而不作为 Chunk 主键。"""
        node_id = getattr(node, "node_id", None)
        return str(node_id) if node_id else None

    @staticmethod
    def _split_header(text: str) -> tuple[str | None, str]:
        """从文本首行提取 Markdown 标题，并返回标题和其余正文。"""
        first_line, separator, remainder = text.partition("\n")
        match = HEADER_PATTERN.match(first_line)
        if not match:
            return None, text
        return match.group(2), remainder if separator else ""

    @staticmethod
    def _section_parts(header: str) -> tuple[str | None, str]:
        """从标题中提取章节编号和章节名；无编号标题返回 ``None``。"""
        match = SECTION_PATTERN.match(header)
        if not match:
            return None, header
        return match.group(1), match.group(2)

    @staticmethod
    def _header_path(value: Any) -> tuple[str, ...]:
        """将 LlamaIndex 的 '/父章节/子章节/' 路径转换成元组。"""
        if not isinstance(value, str) or value == "/":
            return ()
        return tuple(part.strip() for part in value.split("/") if part.strip())

    @staticmethod
    def _chunk_type(header: str | None) -> str:
        """根据是否具有章节标题判断正文是规则还是文档前置信息。"""
        return "front_matter" if header is None else "policy_rule"

    @staticmethod
    def _has_visible_text(html: str) -> bool:
        """判断解析失败的表格是否仍含有不可丢失的可见文字。"""
        return bool(HTML_TAG_PATTERN.sub("", html).strip())

    @staticmethod
    def _clean_prose(text: str) -> str:
        """移除空锚点等版式标记，保留表格外真正的制度说明文字。"""
        return EMPTY_ANCHOR_PATTERN.sub("", text).strip()

    @staticmethod
    def _required_metadata(metadata: Mapping[str, Any], key: str) -> str:
        """读取必填字符串元数据；缺失或为空时立即报错。"""
        value = metadata.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Policy node requires non-empty metadata: {key}")
        return value.strip()

    @staticmethod
    def _optional_metadata(metadata: Mapping[str, Any], key: str) -> str | None:
        """读取可选字符串元数据；缺失或为空时统一返回 ``None``。"""
        value = metadata.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _chunk_id(
        doc_id: str,
        header_path: tuple[str, ...],
        content: str,
        chunk_type: str,
        identity_suffix: str = "",
    ) -> str:
        """基于稳定业务内容计算 Chunk ID，支持重复解析和增量入库。"""
        identity = "\x1f".join(
            (doc_id, "/".join(header_path), content, chunk_type, identity_suffix)
        )
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        return f"{doc_id}:{digest}"
