"""
Vector Store Service - 向量存储服务
实现向量的存储、检索和管理，基于 ChromaDB
"""

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.settings import settings
from storage.chroma_client import ChromaDBClient, get_chroma_client


class VectorStoreError(Exception):
    """向量存储相关错误"""

    pass


@dataclass
class VectorMetadata:
    """向量元数据"""

    chunk_id: str
    file_id: str
    database_id: str
    chunk_index: int
    file_type: Optional[str] = None
    page_number: Optional[int] = None
    heading_level: Optional[int] = None
    # Temporal metadata for multimodal support
    modality: Optional[str] = None  # 'text', 'audio', 'video'
    start_time: Optional[float] = None  # For audio/video (seconds)
    end_time: Optional[float] = None  # For audio/video (seconds)
    speaker_id: Optional[str] = None  # For audio segments
    frame_index: Optional[int] = None  # For video segments
    paper_key: Optional[str] = None
    paper_title: Optional[str] = None
    section_title: Optional[str] = None
    section_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "database_id": self.database_id,
            "chunk_index": self.chunk_index,
        }
        if self.file_type:
            result["file_type"] = self.file_type
        if self.page_number is not None:
            result["page_number"] = self.page_number
        if self.heading_level is not None:
            result["heading_level"] = self.heading_level
        # Add temporal metadata
        if self.modality:
            result["modality"] = self.modality
        if self.start_time is not None:
            result["start_time"] = self.start_time
        if self.end_time is not None:
            result["end_time"] = self.end_time
        if self.speaker_id:
            result["speaker_id"] = self.speaker_id
        if self.frame_index is not None:
            result["frame_index"] = self.frame_index
        if self.paper_key:
            result["paper_key"] = self.paper_key
        if self.paper_title:
            result["paper_title"] = self.paper_title
        if self.section_title:
            result["section_title"] = self.section_title
        if self.section_type:
            result["section_type"] = self.section_type
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorMetadata":
        """从字典创建"""
        return cls(
            chunk_id=data.get("chunk_id", ""),
            file_id=data.get("file_id", ""),
            database_id=data.get("database_id", ""),
            chunk_index=data.get("chunk_index", 0),
            file_type=data.get("file_type"),
            page_number=data.get("page_number"),
            heading_level=data.get("heading_level"),
            modality=data.get("modality"),
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            speaker_id=data.get("speaker_id"),
            frame_index=data.get("frame_index"),
            paper_key=data.get("paper_key"),
            paper_title=data.get("paper_title"),
            section_title=data.get("section_title"),
            section_type=data.get("section_type"),
        )


@dataclass
class SearchResult:
    """检索结果"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    metadata: VectorMetadata


class VectorStoreServiceInterface(ABC):
    """向量存储服务接口"""

    @abstractmethod
    async def add_vectors(
        self,
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[VectorMetadata],
    ) -> List[str]:
        """添加向量到存储"""
        pass

    @abstractmethod
    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """搜索相似向量"""
        pass

    @abstractmethod
    async def get_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """根据ID获取向量"""
        pass

    @abstractmethod
    async def delete_by_file_id(self, file_id: str) -> int:
        """删除指定文件的所有向量"""
        pass


class VectorStoreService(VectorStoreServiceInterface):
    """
    向量存储服务实现

    基于 ChromaDB 实现向量的存储和检索，支持:
    - HNSW 索引配置
    - 元数据关联
    - 按文件ID删除
    - 过滤检索
    """

    def __init__(
        self, chroma_client: ChromaDBClient = None, collection_name: str = None
    ):
        """
        初始化向量存储服务

        Args:
            chroma_client: ChromaDB 客户端实例
            collection_name: 集合名称
        """
        self._client = chroma_client
        self._collection_name = collection_name or settings.CHROMA_COLLECTION_NAME

    @property
    def client(self) -> ChromaDBClient:
        """获取 ChromaDB 客户端（懒加载）"""
        if self._client is None:
            # 如果指定了集合名，则创建单独客户端
            if (
                self._collection_name
                and self._collection_name != settings.CHROMA_COLLECTION_NAME
            ):
                from storage.chroma_client import create_chroma_client

                self._client = create_chroma_client(self._collection_name)
            else:
                self._client = get_chroma_client()
        return self._client

    async def add_vectors(
        self,
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[VectorMetadata],
    ) -> List[str]:
        """
        添加向量到存储

        Args:
            embeddings: 向量列表
            documents: 文档内容列表
            metadatas: 元数据列表

        Returns:
            添加的向量ID列表
        """
        if not embeddings:
            return []

        if len(embeddings) != len(documents) or len(embeddings) != len(metadatas):
            raise VectorStoreError("embeddings, documents, metadatas 长度必须一致")

        # 生成或使用已有的 chunk_id
        ids = []
        metadata_dicts = []

        for metadata in metadatas:
            chunk_id = metadata.chunk_id or str(uuid.uuid4())
            ids.append(chunk_id)

            # 确保元数据中包含 chunk_id
            meta_dict = metadata.to_dict()
            meta_dict["chunk_id"] = chunk_id
            metadata_dicts.append(meta_dict)

        try:
            await self.client.add_vectors(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadata_dicts,
            )
            return ids
        except Exception as e:
            raise VectorStoreError(f"添加向量失败: {str(e)}")

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        modality_filter: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """
        搜索相似向量

        Args:
            query_embedding: 查询向量
            top_k: 返回结果数量
            filters: 过滤条件 (如 {"file_type": "pdf", "database_id": "xxx"})
            modality_filter: 模态过滤 (如 ["text", "audio", "video"])

        Returns:
            检索结果列表
        """
        try:
            # 构建 ChromaDB where 条件
            where = None
            if filters or modality_filter:
                if filters and any(
                    isinstance(k, str) and k.startswith("$") for k in filters.keys()
                ):
                    where = filters
                    if modality_filter:
                        where = {
                            "$and": [where, {"modality": {"$in": modality_filter}}]
                        }
                else:
                    combined_filters = filters.copy() if filters else {}
                    if modality_filter:
                        combined_filters["modality"] = modality_filter
                    where = self._build_where_clause(combined_filters)

            results = await self.client.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )

            # 转换结果格式
            search_results = []

            if results and results.get("ids") and results["ids"][0]:
                ids = results["ids"][0]
                documents = results.get("documents", [[]])[0]
                metadatas = results.get("metadatas", [[]])[0]
                distances = results.get("distances", [[]])[0]

                for i, chunk_id in enumerate(ids):
                    # ChromaDB 返回的是距离，转换为相似度分数
                    # 对于余弦距离: similarity = 1 - distance
                    distance = distances[i] if i < len(distances) else 0
                    score = 1 - distance

                    content = documents[i] if i < len(documents) else ""
                    metadata_dict = metadatas[i] if i < len(metadatas) else {}

                    search_results.append(
                        SearchResult(
                            chunk_id=chunk_id,
                            file_id=metadata_dict.get("file_id", ""),
                            content=content,
                            score=score,
                            metadata=VectorMetadata.from_dict(metadata_dict),
                        )
                    )

            return search_results
        except Exception as e:
            raise VectorStoreError(f"搜索向量失败: {str(e)}")

    def _build_where_clause(self, filters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        构建 ChromaDB where 子句

        Args:
            filters: 过滤条件

        Returns:
            ChromaDB where 子句
        """
        conditions = []

        for key, value in filters.items():
            if value is not None:
                if isinstance(value, list):
                    # 列表值使用 $in 操作符
                    conditions.append({key: {"$in": value}})
                else:
                    conditions.append({key: value})

        if not conditions:
            return None
        elif len(conditions) == 1:
            return conditions[0]
        else:
            return {"$and": conditions}

    async def get_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        根据ID获取向量

        Args:
            chunk_id: 向量ID

        Returns:
            向量数据，包含 embedding, document, metadata
        """
        try:
            results = await self.client.get_by_ids([chunk_id])

            if results and results.get("ids") and len(results["ids"]) > 0:
                idx = 0
                embeddings = results.get("embeddings")
                documents = results.get("documents")
                metadatas = results.get("metadatas")

                return {
                    "id": results["ids"][idx],
                    "embedding": (
                        embeddings[idx]
                        if embeddings is not None and len(embeddings) > idx
                        else None
                    ),
                    "document": (
                        documents[idx]
                        if documents is not None and len(documents) > idx
                        else ""
                    ),
                    "metadata": (
                        metadatas[idx]
                        if metadatas is not None and len(metadatas) > idx
                        else {}
                    ),
                }
            return None
        except Exception as e:
            raise VectorStoreError(f"获取向量失败: {str(e)}")

    async def get_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """
        根据ID列表获取向量

        Args:
            chunk_ids: 向量ID列表

        Returns:
            向量数据列表
        """
        try:
            results = await self.client.get_by_ids(chunk_ids)

            vectors = []
            if results and results.get("ids"):
                embeddings = results.get("embeddings")
                documents = results.get("documents")
                metadatas = results.get("metadatas")

                for i, chunk_id in enumerate(results["ids"]):
                    vectors.append(
                        {
                            "id": chunk_id,
                            "embedding": (
                                embeddings[i]
                                if embeddings is not None and len(embeddings) > i
                                else None
                            ),
                            "document": (
                                documents[i]
                                if documents is not None and len(documents) > i
                                else ""
                            ),
                            "metadata": (
                                metadatas[i]
                                if metadatas is not None and len(metadatas) > i
                                else {}
                            ),
                        }
                    )
            return vectors
        except Exception as e:
            raise VectorStoreError(f"获取向量失败: {str(e)}")

    async def delete_by_file_id(self, file_id: str) -> int:
        """
        删除指定文件的所有向量

        Args:
            file_id: 文件ID

        Returns:
            删除的向量数量
        """
        try:
            # 先查询该文件的所有向量数量
            count_before = await self.client.count()

            # 删除
            await self.client.delete_by_file_id(file_id)

            # 计算删除数量
            count_after = await self.client.count()
            return count_before - count_after
        except Exception as e:
            raise VectorStoreError(f"删除向量失败: {str(e)}")

    async def delete_by_ids(self, chunk_ids: List[str]) -> None:
        """
        根据ID列表删除向量

        Args:
            chunk_ids: 向量ID列表
        """
        try:
            await self.client.delete_by_ids(chunk_ids)
        except Exception as e:
            raise VectorStoreError(f"删除向量失败: {str(e)}")

    async def search_by_temporal_range(
        self,
        query_embedding: List[float],
        file_id: str,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        top_k: int = 10,
    ) -> List[SearchResult]:
        """
        在指定时间范围内搜索向量

        Args:
            query_embedding: 查询向量
            file_id: 文件ID
            start_time: 开始时间（秒）
            end_time: 结束时间（秒）
            top_k: 返回结果数量

        Returns:
            检索结果列表
        """
        # 构建过滤条件
        filters = {"file_id": file_id}

        # Note: ChromaDB doesn't support range queries directly in where clause
        # We'll filter after retrieval
        results = await self.search(
            query_embedding=query_embedding,
            top_k=top_k * 2,  # Get more results to filter
            filters=filters,
        )

        # Filter by temporal range
        filtered_results = []
        for result in results:
            metadata = result.metadata
            if metadata.start_time is not None and metadata.end_time is not None:
                # Check if segment overlaps with query range
                if start_time is not None and metadata.end_time < start_time:
                    continue
                if end_time is not None and metadata.start_time > end_time:
                    continue
            filtered_results.append(result)

            if len(filtered_results) >= top_k:
                break

        return filtered_results[:top_k]

    async def count(self) -> int:
        """获取向量总数"""
        return await self.client.count()

    async def reset(self) -> None:
        """重置存储（删除所有数据）"""
        await self.client.reset()


# 全局服务实例
_vector_store_service: Optional[VectorStoreService] = None


def get_vector_store_service() -> VectorStoreService:
    """获取向量存储服务单例"""
    global _vector_store_service
    if _vector_store_service is None:
        _vector_store_service = VectorStoreService()
    return _vector_store_service
