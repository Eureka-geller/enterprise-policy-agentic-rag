"""企业政策向量记录在 Milvus 中的 collection 创建与读写封装。"""

from __future__ import annotations

from typing import Any

from pymilvus import DataType, MilvusClient

from app.models.milvus_record import MilvusPolicyRecord


class MilvusPolicyStore:
    """管理一个固定维度、固定字段的企业政策 Milvus collection。"""

    def __init__(
        self,
        *,
        uri: str,
        collection_name: str,
        dimension: int,
        token: str | None = None,
        client: Any | None = None,
    ) -> None:
        """初始化 collection 配置；测试时可注入 MilvusClient 替身。"""
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.collection_name = collection_name
        self.dimension = dimension
        self.client = client or MilvusClient(uri=uri, token=token)

    def ensure_collection(self) -> None:
        """不存在时创建带 HNSW/COSINE 索引的政策 collection；存在时直接复用。"""
        if self.client.has_collection(collection_name=self.collection_name):
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        self._add_schema_fields(schema)
        self.client.create_collection(collection_name=self.collection_name, schema=schema)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 128},
        )
        self.client.create_index(
            collection_name=self.collection_name,
            index_params=index_params,
        )
        self.client.load_collection(collection_name=self.collection_name)

    def upsert(self, records: list[MilvusPolicyRecord]) -> None:
        """校验向量维度后按主键写入或更新政策记录。"""
        if not records:
            return
        self._validate_records(records)
        self.ensure_collection()
        self.client.upsert(
            collection_name=self.collection_name,
            data=[record.to_insert_dict() for record in records],
        )
        self.client.flush(collection_name=self.collection_name)

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int = 10,
        filter_expression: str | None = None,
    ) -> list[dict[str, Any]]:
        """执行向量近邻检索，返回后续 Retriever 可转换的原始命中结果。"""
        if len(query_vector) != self.dimension:
            raise ValueError("query vector dimension does not match collection dimension")
        if limit <= 0:
            raise ValueError("limit must be positive")

        self.ensure_collection()
        result = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            anns_field="embedding",
            limit=limit,
            filter=filter_expression,
            output_fields=self._output_fields(),
            search_params={"params": {"ef": 64}},
        )
        return result[0]

    def drop_collection(self) -> None:
        """删除当前 collection；仅供明确标记的临时 smoke collection 使用。"""
        if self.client.has_collection(collection_name=self.collection_name):
            self.client.drop_collection(collection_name=self.collection_name)

    def _add_schema_fields(self, schema: Any) -> None:
        """按数据契约创建主键、向量、内容和可过滤的政策元数据字段。"""
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=256)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dimension)
        schema.add_field("embedding_model", DataType.VARCHAR, max_length=128)
        schema.add_field("content", DataType.VARCHAR, max_length=16384)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=256)
        schema.add_field("document_title", DataType.VARCHAR, max_length=512)
        schema.add_field("version", DataType.VARCHAR, max_length=64)
        schema.add_field("effective_date", DataType.VARCHAR, max_length=32)
        schema.add_field("section_id", DataType.VARCHAR, max_length=64)
        schema.add_field("section_title", DataType.VARCHAR, max_length=512)
        schema.add_field("header_path", DataType.VARCHAR, max_length=2048)
        schema.add_field("chunk_type", DataType.VARCHAR, max_length=64)
        schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
        schema.add_field("part_index", DataType.INT64)
        schema.add_field("part_count", DataType.INT64)
        schema.add_field("table_index", DataType.INT64)
        schema.add_field("table_row_index", DataType.INT64)

    def _validate_records(self, records: list[MilvusPolicyRecord]) -> None:
        """确保一批记录的向量维度一致，防止 collection 写入失败。"""
        for record in records:
            if len(record.embedding) != self.dimension:
                raise ValueError(
                    f"record {record.id} has dimension {len(record.embedding)}, "
                    f"expected {self.dimension}"
                )

    @staticmethod
    def _output_fields() -> list[str]:
        """定义检索阶段需要返回的内容和引用元数据字段。"""
        return [
            "embedding_model",
            "content",
            "doc_id",
            "document_title",
            "version",
            "effective_date",
            "section_id",
            "section_title",
            "header_path",
            "chunk_type",
            "parent_chunk_id",
            "part_index",
            "part_count",
            "table_index",
            "table_row_index",
        ]
