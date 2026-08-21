from pymilvus import MilvusClient, DataType


MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "policy_test"


def main():
    client = MilvusClient(uri=MILVUS_URI)

    # 如果之前运行过测试，先删除旧 Collection
    if client.has_collection(collection_name=COLLECTION_NAME):
        client.drop_collection(collection_name=COLLECTION_NAME)

    # 1. 创建 Schema
    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )

    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
    )

    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=1000,
    )

    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=4,
    )

    # 2. 创建 Collection
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
    )

    # 3. 创建 HNSW 索引
    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={
            "M": 16,
            "efConstruction": 128,
        },
    )

    client.create_index(
        collection_name=COLLECTION_NAME,
        index_params=index_params,
    )

    # 4. 插入测试数据
    data = [
        {
            "id": 1,
            "text": "员工年假管理办法",
            "vector": [0.10, 0.20, 0.30, 0.40],
        },
        {
            "id": 2,
            "text": "员工报销管理办法",
            "vector": [0.20, 0.10, 0.40, 0.30],
        },
        {
            "id": 3,
            "text": "员工出差管理办法",
            "vector": [0.90, 0.80, 0.10, 0.20],
        },
    ]

    client.insert(
        collection_name=COLLECTION_NAME,
        data=data,
    )

    # 5. 加载 Collection
    client.load_collection(
        collection_name=COLLECTION_NAME
    )

    # 6. 向量检索
    query_vector = [0.11, 0.19, 0.31, 0.39]

    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        limit=2,
        output_fields=["text"],
        search_params={
            "params": {
                "ef": 64,
            }
        },
    )

    print("\nSearch Result:")
    for result in results[0]:
        print(
            f"id={result['id']}, "
            f"distance={result['distance']}, "
            f"text={result['entity']['text']}"
        )


if __name__ == "__main__":
    main()