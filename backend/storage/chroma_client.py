"""
ChromaDB 向量数据库客户端
用于存储和检索语义向量
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings


class ChromaDBClient:
    """ChromaDB 向量数据库客户端"""

    def __init__(self, persist_directory: str = None, collection_name: str = None):
        """
        初始化 ChromaDB 客户端

        Args:
            persist_directory: 持久化目录
            collection_name: 集合名称
        """
        self.persist_directory = persist_directory or settings.CHROMA_PERSIST_DIR
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME

        # 确保目录存在
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # 创建客户端（持久化模式）
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

        # 获取或创建集合
        self._collection = None

    @property
    def collection(self):
        """获取集合（懒加载）"""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",  # 使用余弦相似度
                    "hnsw:construction_ef": 200,
                    "hnsw:search_ef": 100,
                },
            )
        return self._collection

    async def add_vectors(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """
        添加向量到集合

        Args:
            ids: 向量ID列表
            embeddings: 向量列表
            documents: 文档内容列表
            metadatas: 元数据列表
        """
        self.collection.add(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

    async def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None,
        include: List[str] = None,
    ) -> Dict[str, Any]:
        """
        查询相似向量

        Args:
            query_embeddings: 查询向量列表
            n_results: 返回结果数量
            where: 过滤条件
            include: 包含的字段

        Returns:
            查询结果
        """
        include = include or ["documents", "metadatas", "distances"]

        # 检查集合是否为空
        if self.collection.count() == 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

        try:
            return self.collection.query(
                query_embeddings=query_embeddings,
                n_results=n_results,
                where=where,
                include=include,
            )
        except Exception as e:
            print(f"[WARNING] ChromaDB query error: {e}")
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

    async def get_by_ids(self, ids: List[str]) -> Dict[str, Any]:
        """
        根据ID获取向量

        Args:
            ids: 向量ID列表

        Returns:
            向量数据
        """
        return self.collection.get(
            ids=ids, include=["documents", "metadatas", "embeddings"]
        )

    async def delete_by_ids(self, ids: List[str]) -> None:
        """
        根据ID删除向量

        Args:
            ids: 向量ID列表
        """
        self.collection.delete(ids=ids)

    async def delete_by_file_id(self, file_id: str) -> None:
        """
        删除指定文件的所有向量

        Args:
            file_id: 文件ID
        """
        self.collection.delete(where={"file_id": file_id})

    async def count(self) -> int:
        """获取集合中的向量数量"""
        return self.collection.count()

    async def reset(self) -> None:
        """重置集合（删除所有数据）"""
        self.client.delete_collection(self.collection_name)
        self._collection = None


# 全局客户端实例
_chroma_client: Optional[ChromaDBClient] = None


def get_chroma_client() -> ChromaDBClient:
    """获取 ChromaDB 客户端单例"""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = ChromaDBClient()
    return _chroma_client


# 允许创建命名集合的便捷工厂
def create_chroma_client(collection_name: str) -> ChromaDBClient:
    return ChromaDBClient(collection_name=collection_name)
