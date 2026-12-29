"""
Cross-Modal Search Service - 跨模态检索服务

实现以文搜图和以图搜文的跨模态检索功能

Requirements: 5.6
"""

import os
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.settings import settings


class CrossModalSearchError(Exception):
    """跨模态检索错误"""

    pass


@dataclass
class CrossModalResult:
    """跨模态检索结果"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    file_type: str
    source_modality: str  # "text" or "image"
    target_modality: str  # "text" or "image"
    metadata: Optional[Dict[str, Any]] = None


class CrossModalSearchService:
    """
    跨模态检索服务

    支持:
    - 以文搜图 (text-to-image): 使用文本查询检索图片
    - 以图搜文 (image-to-text): 使用图片检索相关文本

    Requirements: 5.6
    """

    # 图片文件类型
    IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tiff", "gif", "webp"]

    # 文档文件类型
    DOCUMENT_TYPES = ["pdf", "docx", "doc", "xlsx", "xls", "md", "txt"]

    def __init__(self, embedding_service=None, vector_store=None, ocr_service=None):
        """
        初始化跨模态检索服务

        Args:
            embedding_service: Embedding 服务
            vector_store: 向量存储服务
            ocr_service: OCR 服务
        """
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._ocr_service = ocr_service

    @property
    def embedding_service(self):
        """获取 Embedding 服务（懒加载）"""
        if self._embedding_service is None:
            from services.embedding.embedding_service import get_embedding_service

            self._embedding_service = get_embedding_service()
        return self._embedding_service

    @property
    def vector_store(self):
        """获取向量存储服务（懒加载）"""
        if self._vector_store is None:
            from services.vector.vector_store import get_vector_store_service

            self._vector_store = get_vector_store_service()
        return self._vector_store

    @property
    def ocr_service(self):
        """获取 OCR 服务（懒加载）"""
        if self._ocr_service is None:
            from services.parser.ocr_service import PaddleOCRService

            self._ocr_service = PaddleOCRService()
        return self._ocr_service

    async def text_to_image_search(
        self, query: str, database_id: str, top_k: int = 10
    ) -> List[CrossModalResult]:
        """
        以文搜图：使用文本查询检索图片

        将文本查询转换为向量，在图片类型的文档中检索

        Args:
            query: 文本查询
            database_id: 知识库ID
            top_k: 返回结果数量

        Returns:
            跨模态检索结果列表

        Requirements: 5.6
        """
        if not query or not query.strip():
            raise CrossModalSearchError("查询文本不能为空")

        try:
            # 1. 将查询文本转换为向量
            query_embedding = self.embedding_service.embed_text(query)

            # 2. 构建过滤条件：只检索图片类型
            filters = {
                "database_id": database_id,
                "file_type": {"$in": self.IMAGE_TYPES},
            }

            # 3. 执行向量检索
            results = await self.vector_store.search(
                query_embedding=query_embedding, top_k=top_k, filters=filters
            )

            # 4. 转换为跨模态结果
            cross_modal_results = []
            for r in results:
                cross_modal_results.append(
                    CrossModalResult(
                        chunk_id=r.chunk_id,
                        file_id=r.file_id,
                        content=r.content,
                        score=r.score,
                        file_type=r.metadata.file_type if r.metadata else "",
                        source_modality="text",
                        target_modality="image",
                        metadata=r.metadata.to_dict() if r.metadata else None,
                    )
                )

            return cross_modal_results

        except Exception as e:
            raise CrossModalSearchError(f"以文搜图失败: {str(e)}")

    async def image_to_text_search(
        self, image_path: str, database_id: str, top_k: int = 10
    ) -> List[CrossModalResult]:
        """
        以图搜文：使用图片检索相关文本

        先使用 OCR 提取图片中的文字，再进行文本检索

        Args:
            image_path: 图片文件路径
            database_id: 知识库ID
            top_k: 返回结果数量

        Returns:
            跨模态检索结果列表

        Requirements: 5.6
        """
        if not os.path.exists(image_path):
            raise CrossModalSearchError(f"图片文件不存在: {image_path}")

        try:
            # 1. OCR 提取图片文字
            image_text = self.ocr_service.parse_image(image_path)

            if not image_text or not image_text.strip():
                return []

            # 2. 将提取的文字转换为向量
            query_embedding = self.embedding_service.embed_text(image_text)

            # 3. 构建过滤条件：检索文档类型
            filters = {
                "database_id": database_id,
                "file_type": {"$in": self.DOCUMENT_TYPES},
            }

            # 4. 执行向量检索
            results = await self.vector_store.search(
                query_embedding=query_embedding, top_k=top_k, filters=filters
            )

            # 5. 转换为跨模态结果
            cross_modal_results = []
            for r in results:
                cross_modal_results.append(
                    CrossModalResult(
                        chunk_id=r.chunk_id,
                        file_id=r.file_id,
                        content=r.content,
                        score=r.score,
                        file_type=r.metadata.file_type if r.metadata else "",
                        source_modality="image",
                        target_modality="text",
                        metadata=r.metadata.to_dict() if r.metadata else None,
                    )
                )

            return cross_modal_results

        except Exception as e:
            raise CrossModalSearchError(f"以图搜文失败: {str(e)}")

    async def image_to_text_search_bytes(
        self, image_bytes: bytes, database_id: str, top_k: int = 10
    ) -> List[CrossModalResult]:
        """
        以图搜文（字节数据版本）

        Args:
            image_bytes: 图片字节数据
            database_id: 知识库ID
            top_k: 返回结果数量

        Returns:
            跨模态检索结果列表

        Requirements: 5.6
        """
        # 创建临时文件
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            tmp_file.write(image_bytes)
            tmp_path = tmp_file.name

        try:
            return await self.image_to_text_search(
                image_path=tmp_path, database_id=database_id, top_k=top_k
            )
        finally:
            # 清理临时文件
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    async def unified_search(
        self,
        query: str,
        database_id: str,
        top_k: int = 10,
        include_images: bool = True,
        include_documents: bool = True,
    ) -> List[CrossModalResult]:
        """
        统一检索：同时检索图片和文档

        Args:
            query: 文本查询
            database_id: 知识库ID
            top_k: 返回结果数量
            include_images: 是否包含图片结果
            include_documents: 是否包含文档结果

        Returns:
            跨模态检索结果列表
        """
        if not query or not query.strip():
            raise CrossModalSearchError("查询文本不能为空")

        try:
            # 1. 将查询文本转换为向量
            query_embedding = self.embedding_service.embed_text(query)

            # 2. 构建文件类型过滤
            file_types = []
            if include_images:
                file_types.extend(self.IMAGE_TYPES)
            if include_documents:
                file_types.extend(self.DOCUMENT_TYPES)

            if not file_types:
                return []

            # 3. 构建过滤条件
            filters = {"database_id": database_id, "file_type": {"$in": file_types}}

            # 4. 执行向量检索
            results = await self.vector_store.search(
                query_embedding=query_embedding, top_k=top_k, filters=filters
            )

            # 5. 转换为跨模态结果
            cross_modal_results = []
            for r in results:
                file_type = r.metadata.file_type if r.metadata else ""
                target_modality = (
                    "image" if file_type.lower() in self.IMAGE_TYPES else "text"
                )

                cross_modal_results.append(
                    CrossModalResult(
                        chunk_id=r.chunk_id,
                        file_id=r.file_id,
                        content=r.content,
                        score=r.score,
                        file_type=file_type,
                        source_modality="text",
                        target_modality=target_modality,
                        metadata=r.metadata.to_dict() if r.metadata else None,
                    )
                )

            return cross_modal_results

        except Exception as e:
            raise CrossModalSearchError(f"统一检索失败: {str(e)}")


# 全局服务实例
_cross_modal_service: Optional[CrossModalSearchService] = None


def get_cross_modal_search_service() -> CrossModalSearchService:
    """获取跨模态检索服务单例"""
    global _cross_modal_service
    if _cross_modal_service is None:
        _cross_modal_service = CrossModalSearchService()
    return _cross_modal_service
