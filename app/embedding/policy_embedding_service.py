"""将 PolicyChunk 的检索文本转换成带向量的 Milvus 入库记录。"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from app.models.milvus_record import MilvusPolicyRecord
from app.models.schemas import PolicyChunk


TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


class Embedder(Protocol):
    """真实 Embedding 模型适配器必须满足的最小接口。"""

    @property
    def model_name(self) -> str:
        """返回用于审计和配置记录的模型名称。"""

    @property
    def dimension(self) -> int:
        """返回该模型输出向量的固定维度。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量将文档文本转换为向量。"""

    def embed_query(self, text: str) -> list[float]:
        """将用户查询转换为向量。"""


class HashingTestEmbedder:
    """无外部依赖的确定性测试向量器，绝不可用于真实语义检索。"""

    def __init__(self, dimension: int = 64) -> None:
        """初始化测试向量维度。"""
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        """返回明确标识测试用途的模型名称。"""
        return "hashing-test-embedder"

    @property
    def dimension(self) -> int:
        """返回测试向量的固定维度。"""
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量生成确定性测试向量。"""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """按与文档相同的规则生成查询测试向量。"""
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        """使用词项哈希和 L2 归一化生成可重复但不具语义能力的向量。"""
        vector = [0.0] * self.dimension
        for token in TOKEN_PATTERN.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


class PolicyEmbeddingService:
    """将最终 PolicyChunk 批量转换为带向量的 MilvusPolicyRecord。"""

    def __init__(self, embedder: Embedder) -> None:
        """注入真实或测试用 Embedding 模型适配器。"""
        self.embedder = embedder

    def embed(self, chunks: list[PolicyChunk]) -> list[MilvusPolicyRecord]:
        """向量化 Chunk 的上下文化文本，并校验向量数量和维度。"""
        texts = [chunk.embedding_text for chunk in chunks]
        vectors = self.embedder.embed_documents(texts)
        if len(vectors) != len(chunks):
            raise ValueError("embedder returned a vector count different from chunk count")

        records: list[MilvusPolicyRecord] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self.embedder.dimension:
                raise ValueError("embedder returned a vector with an unexpected dimension")
            records.append(
                MilvusPolicyRecord.from_chunk(
                    chunk=chunk,
                    embedding=vector,
                    embedding_model=self.embedder.model_name,
                )
            )
        return records
