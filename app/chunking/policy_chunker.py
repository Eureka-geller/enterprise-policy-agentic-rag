"""按企业政策语义边界切分过长的 PolicyChunk。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from typing import Protocol

from app.models.schemas import PolicyChunk


PARAGRAPH_PATTERN = re.compile(r"\n\s*\n+")
SENTENCE_PATTERN = re.compile(r"(?<=[。！？；.!?])\s*")
TOKEN_UNIT_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+|[^\s]")


class TokenCounter(Protocol):
    """供 Chunker 注入的 token 计数器接口。"""

    def count(self, text: str) -> int:
        """返回文本在目标 Embedding tokenizer 中的 token 数。"""


class ApproximateTokenCounter:
    """用于本地结构测试的近似计数器，不能替代最终模型 tokenizer。"""

    def count(self, text: str) -> int:
        """将汉字、英文数字串和标点估算为 token 单位。"""
        return len(TOKEN_UNIT_PATTERN.findall(text))


class PolicyChunker:
    """将超长制度规则按段落和句子拆成带上下文的子 Chunk。"""

    def __init__(
        self,
        *,
        target_tokens: int = 400,
        hard_max_tokens: int = 800,
        overlap_tokens: int = 64,
        token_counter: TokenCounter | None = None,
    ) -> None:
        """初始化长度阈值和计数器，并校验这些阈值的关系。"""
        if target_tokens <= 0:
            raise ValueError("target_tokens must be positive")
        if hard_max_tokens < target_tokens:
            raise ValueError("hard_max_tokens must be at least target_tokens")
        if overlap_tokens < 0 or overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must be non-negative and below target_tokens")

        self.target_tokens = target_tokens
        self.hard_max_tokens = hard_max_tokens
        self.overlap_tokens = overlap_tokens
        self.token_counter = token_counter or ApproximateTokenCounter()

    def chunk(self, chunks: list[PolicyChunk]) -> list[PolicyChunk]:
        """批量切分政策规则，并保持原始 Chunk 的先后顺序。"""
        result: list[PolicyChunk] = []
        for chunk in chunks:
            result.extend(self.chunk_one(chunk))
        return result

    def chunk_one(self, chunk: PolicyChunk) -> list[PolicyChunk]:
        """只切分超过硬上限的普通规则；表格行和短规则原样返回。"""
        if chunk.chunk_type != "policy_rule":
            return [chunk]
        if self.token_counter.count(chunk.content) <= self.hard_max_tokens:
            return [chunk]

        primary_parts = self._pack_units(self._content_units(chunk.content))
        parts = self._add_overlap(primary_parts)
        return self._make_child_chunks(chunk, parts)

    def _content_units(self, content: str) -> list[str]:
        """优先保留段落；只有超长段落才按中英文句末符继续拆分。"""
        units: list[str] = []
        for paragraph in (part.strip() for part in PARAGRAPH_PATTERN.split(content)):
            if not paragraph:
                continue
            if self.token_counter.count(paragraph) <= self.hard_max_tokens:
                units.append(paragraph)
            else:
                units.extend(self._sentence_units(paragraph))
        return units

    def _sentence_units(self, paragraph: str) -> list[str]:
        """将长段落拆成句子；极长单句再退化为受硬上限保护的小片段。"""
        sentences = [part.strip() for part in SENTENCE_PATTERN.split(paragraph) if part.strip()]
        units: list[str] = []
        for sentence in sentences or [paragraph]:
            if self.token_counter.count(sentence) <= self.hard_max_tokens:
                units.append(sentence)
            else:
                units.extend(self._force_split(sentence))
        return units

    def _force_split(self, text: str) -> list[str]:
        """处理没有可用句界的超长文本，确保任何子块不超过硬上限。"""
        pieces: list[str] = []
        current = ""
        for character in text:
            candidate = current + character
            if current and self.token_counter.count(candidate) > self.hard_max_tokens:
                pieces.append(current)
                current = character
            else:
                current = candidate
        if current:
            pieces.append(current)
        return pieces

    def _pack_units(self, units: list[str]) -> list[str]:
        """将语义单元装箱到目标长度，且任何主块不超过硬上限。"""
        parts: list[str] = []
        current: list[str] = []

        for unit in units:
            candidate = "\n\n".join((*current, unit))
            if current and self.token_counter.count(candidate) > self.target_tokens:
                parts.append("\n\n".join(current))
                current = [unit]
            else:
                current.append(unit)

        if current:
            parts.append("\n\n".join(current))
        return parts

    def _add_overlap(self, primary_parts: list[str]) -> list[str]:
        """在同一长规则的相邻子块间加入受限的尾句 overlap。"""
        if len(primary_parts) < 2 or self.overlap_tokens == 0:
            return primary_parts

        parts = [primary_parts[0]]
        for previous, current in zip(primary_parts, primary_parts[1:]):
            overlap = self._tail_overlap(previous)
            combined = f"{overlap}\n\n{current}" if overlap else current
            parts.append(
                combined
                if self.token_counter.count(combined) <= self.hard_max_tokens
                else current
            )
        return parts

    def _tail_overlap(self, text: str) -> str:
        """从上一子块末尾选择不超过 overlap 上限的完整句子。"""
        sentences = [part.strip() for part in SENTENCE_PATTERN.split(text) if part.strip()]
        selected: list[str] = []
        for sentence in reversed(sentences):
            candidate = " ".join((sentence, *selected))
            if selected and self.token_counter.count(candidate) > self.overlap_tokens:
                break
            if self.token_counter.count(sentence) > self.overlap_tokens:
                continue
            selected.insert(0, sentence)
        return " ".join(selected)

    def _make_child_chunks(
        self,
        parent: PolicyChunk,
        parts: list[str],
    ) -> list[PolicyChunk]:
        """为每个子文本复制政策元数据，并生成稳定且可回溯的子 Chunk ID。"""
        return [
            replace(
                parent,
                chunk_id=self._child_chunk_id(parent.chunk_id, index, content),
                content=content,
                parent_chunk_id=parent.chunk_id,
                part_index=index,
                part_count=len(parts),
            )
            for index, content in enumerate(parts, start=1)
        ]

    @staticmethod
    def _child_chunk_id(parent_chunk_id: str, index: int, content: str) -> str:
        """使用父 Chunk、子块序号和文本内容生成稳定的子 Chunk 标识。"""
        identity = f"{parent_chunk_id}\x1f{index}\x1f{content}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        return f"{parent_chunk_id}:part:{index}:{digest}"
