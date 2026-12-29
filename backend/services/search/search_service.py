"""
Search Service - 跨模态语义检索服务

实现语义检索、重排序、过滤和跨模态检索功能

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from config.settings import settings
from services.search.chunk_filters import filter_page_only_chunks, filter_references_chunks
from services.embedding.embedding_service import EmbeddingService, get_embedding_service
from services.embedding.image_embedding_service import (
    ImageEmbeddingNotAvailable,
    get_image_embedding_service,
)
from services.search.reranker_loader import load_reranker_model
from services.vector.vector_store import (
    VectorMetadata,
    VectorStoreService,
    get_vector_store_service,
)

logger = logging.getLogger(__name__)


class SearchError(Exception):
    """检索相关错误"""

    pass


class VectorSearchError(SearchError):
    """向量检索错误"""

    pass


class RerankError(SearchError):
    """重排序错误"""

    pass


@dataclass
class SearchFilter:
    """检索过滤条件"""

    database_id: Optional[str] = None
    file_types: Optional[List[str]] = None
    date_start: Optional[datetime] = None
    date_end: Optional[datetime] = None
    file_ids: Optional[List[str]] = None
    modalities: Optional[List[str]] = (
        None  # Filter by modality: 'text', 'audio', 'video', 'image'
    )

    def to_chroma_filter(self) -> Optional[Dict[str, Any]]:
        """
        转换为 ChromaDB 过滤条件

        Returns:
            ChromaDB where 子句
        """
        conditions: List[Dict[str, Any]] = []

        if self.database_id:
            conditions.append({"database_id": self.database_id})

        if self.file_types:
            if len(self.file_types) == 1:
                conditions.append({"file_type": self.file_types[0]})
            else:
                conditions.append({"file_type": {"$in": self.file_types}})

        if self.file_ids:
            if len(self.file_ids) == 1:
                conditions.append({"file_id": self.file_ids[0]})
            else:
                conditions.append({"file_id": {"$in": self.file_ids}})

        if self.modalities:
            if len(self.modalities) == 1:
                conditions.append({"modality": self.modalities[0]})
            else:
                conditions.append({"modality": {"$in": self.modalities}})

        if not conditions:
            return None
        elif len(conditions) == 1:
            return conditions[0]
        else:
            return {"$and": conditions}


@dataclass
class FileMetadata:
    """文件元数据（用于检索结果）"""

    file_id: str
    filename: str = ""
    file_type: str = ""
    uploaded_at: Optional[datetime] = None


@dataclass
class SearchResult:
    """检索结果"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    metadata: Optional[VectorMetadata] = None
    file_metadata: Optional[FileMetadata] = None
    # Multimodal fields
    modality: str = "text"  # 'text', 'audio', 'video', 'image'
    start_time: Optional[float] = None  # For audio/video (seconds)
    end_time: Optional[float] = None  # For audio/video (seconds)
    speaker_id: Optional[str] = None  # For audio
    frame_index: Optional[int] = None  # For video

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            "chunk_id": self.chunk_id,
            "file_id": self.file_id,
            "content": self.content,
            "score": self.score,
            "modality": self.modality,
            "metadata": self.metadata.to_dict() if self.metadata else None,
            "file_metadata": (
                {
                    "file_id": self.file_metadata.file_id,
                    "filename": self.file_metadata.filename,
                    "file_type": self.file_metadata.file_type,
                }
                if self.file_metadata
                else None
            ),
        }

        # Add temporal metadata for audio/video
        if self.modality in ["audio", "video"]:
            if self.start_time is not None:
                result["start_time"] = self.start_time
            if self.end_time is not None:
                result["end_time"] = self.end_time

        # Add speaker_id for audio
        if self.modality == "audio" and self.speaker_id:
            result["speaker_id"] = self.speaker_id

        # Add frame_index for video
        if self.modality == "video" and self.frame_index is not None:
            result["frame_index"] = self.frame_index

        return result


class SearchServiceInterface(ABC):
    """检索服务接口"""

    @abstractmethod
    async def semantic_search(
        self,
        query: str,
        database_id: str,
        top_k: int = 10,
        filters: Optional[SearchFilter] = None,
    ) -> List[SearchResult]:
        """语义检索"""
        pass

    @abstractmethod
    async def rerank_results(
        self, query: str, results: List[SearchResult], top_k: int = 5
    ) -> List[SearchResult]:
        """重排序检索结果"""
        pass


class SearchService(SearchServiceInterface):
    """
    跨模态语义检索服务

    实现功能:
    - 语义向量检索 (Requirements 5.1, 5.2)
    - BGE-Reranker 重排序 (Requirements 5.3)
    - 检索结果过滤 (Requirements 5.5)
    - 跨模态检索 (Requirements 5.6)
    """

    def __init__(
        self,
        embedding_service: EmbeddingService = None,
        vector_store: VectorStoreService = None,
        reranker_model: str = None,
        use_cache: bool = None,
    ):
        """
        初始化检索服务

        Args:
            embedding_service: Embedding 服务实例
            vector_store: 向量存储服务实例
            reranker_model: Reranker 模型名称
            use_cache: 是否启用向量缓存（默认使用配置 ENABLE_VECTOR_CACHE）
        """
        self._embedding_service = embedding_service
        self._cached_embedding_service = None  # 缓存增强的embedding服务
        self._use_cache = use_cache if use_cache is not None else settings.ENABLE_VECTOR_CACHE
        self._vector_store = vector_store
        self._reranker_model = (
            reranker_model or settings.RERANKER_MODEL_PATH or settings.RERANKER_MODEL
        )
        self._reranker = None
        self._reranker_type: str = "none"

        # 缓存命中统计
        self._cache_hits = 0
        self._cache_misses = 0
        self._last_cache_hit: Optional[bool] = None

    @property
    def embedding_service(self) -> EmbeddingService:
        """获取 Embedding 服务（懒加载，优先使用缓存增强版本）"""
        if self._use_cache:
            # 使用缓存增强的embedding服务
            if self._cached_embedding_service is None:
                try:
                    # 创建缓存增强的embedding服务
                    from services.qa.vector_cache import get_cached_embedding_service
                    base_service = self._embedding_service or get_embedding_service()
                    self._cached_embedding_service = get_cached_embedding_service(base_service)
                except Exception as e:
                    # 缓存服务初始化失败，降级使用原始服务
                    print(f"[WARNING] CachedEmbeddingService初始化失败，使用原始服务: {e}")
                    if self._embedding_service is None:
                        self._embedding_service = get_embedding_service()
                    return self._embedding_service
            return self._cached_embedding_service
        else:
            # 不使用缓存，直接使用原始服务
            if self._embedding_service is None:
                self._embedding_service = get_embedding_service()
            return self._embedding_service

    @property
    def vector_store(self) -> VectorStoreService:
        """获取向量存储服务（懒加载）"""
        if self._vector_store is None:
            self._vector_store = get_vector_store_service()
        return self._vector_store

    async def semantic_search(
        self,
        query: str,
        database_id: str,
        top_k: int = 10,
        filters: Optional[SearchFilter] = None,
    ) -> List[SearchResult]:
        """
        语义检索

        将查询文本转化为向量，在 ChromaDB 中执行相似性搜索
        集成向量缓存，减少重复计算

        Args:
            query: 查询文本
            database_id: 知识库ID
            top_k: 返回结果数量
            filters: 过滤条件

        Returns:
            检索结果列表

        Requirements: 5.1, 5.2
        """
        if not query or not query.strip():
            return []

        if not database_id:
            database_id = "default"

        try:
            # 1. 将查询文本转化为语义向量 (Requirements 5.1)
            # 使用缓存增强的embedding服务，自动处理缓存查询和存储
            query_embedding = None
            cache_hit = False

            try:
                if self._use_cache and settings.ENABLE_VECTOR_CACHE:
                    # 先尝试从缓存获取
                    from services.qa.vector_cache import get_vector_cache_manager
                    try:
                        cache_manager = get_vector_cache_manager()
                        if cache_manager.is_enabled():
                            cached_embedding = cache_manager.get_embedding(query)
                            if cached_embedding is not None:
                                query_embedding = cached_embedding
                                cache_hit = True
                                self._cache_hits += 1
                                self._last_cache_hit = True
                                logger.info(f"Vector cache hit for query: {query[:50]}...")
                    except Exception as cache_error:
                        logger.warning(f"Vector cache lookup failed, falling back to embedding: {cache_error}")
                        # 缓存查询失败，继续使用embedding服务

                if query_embedding is None:
                    # 缓存未命中或缓存不可用，使用embedding服务
                    query_embedding = self.embedding_service.embed_text(query)
                    
                    if not cache_hit:
                        self._cache_misses += 1
                        self._last_cache_hit = False
                        logger.debug(f"Vector cache miss for query: {query[:50]}...")
                    
                    # 尝试存入缓存（即使之前缓存查询失败）
                    if self._use_cache and settings.ENABLE_VECTOR_CACHE and query_embedding:
                        try:
                            cache_manager = get_vector_cache_manager()
                            if cache_manager.is_enabled():
                                cache_manager.set(query, query_embedding)
                        except Exception as cache_save_error:
                            logger.warning(f"Failed to save to vector cache (non-critical): {cache_save_error}")

            except Exception as e:
                # embedding生成失败，使用降级处理
                logger.error(f"Embedding generation failed: {e}")
                self._cache_misses += 1
                self._last_cache_hit = False

                # 尝试使用原始embedding服务作为降级方案
                try:
                    base_service = get_embedding_service()
                    query_embedding = base_service.embed_text(query)
                    logger.info("Embedding fallback succeeded")
                except Exception as e2:
                    # 完全失败，返回空结果
                    logger.error(f"Embedding fallback also failed: {e2}")
                    return []

            if not query_embedding:
                logger.warning("Empty embedding returned, returning empty results")
                return []

            # 2. 构建过滤条件
            search_filter = filters or SearchFilter()
            search_filter.database_id = database_id
            chroma_filter = search_filter.to_chroma_filter()

            # 3. 执行向量检索 (Requirements 5.2)
            vector_results = await self.vector_store.search(
                query_embedding=query_embedding, top_k=top_k, filters=chroma_filter
            )

            # 4. 转换结果格式，包含多模态元数据
            search_results = []
            for vr in vector_results:
                # Extract modality and temporal metadata
                modality = (
                    vr.metadata.modality
                    if vr.metadata and vr.metadata.modality
                    else "text"
                )
                start_time = vr.metadata.start_time if vr.metadata else None
                end_time = vr.metadata.end_time if vr.metadata else None
                speaker_id = vr.metadata.speaker_id if vr.metadata else None
                frame_index = vr.metadata.frame_index if vr.metadata else None

                search_results.append(
                    SearchResult(
                        chunk_id=vr.chunk_id,
                        file_id=vr.file_id,
                        content=vr.content,
                        score=vr.score,
                        metadata=vr.metadata,
                        file_metadata=FileMetadata(
                            file_id=vr.file_id,
                            file_type=(
                                (vr.metadata.file_type or "") if vr.metadata else ""
                            ),
                        ),
                        modality=modality,
                        start_time=start_time,
                        end_time=end_time,
                        speaker_id=speaker_id,
                        frame_index=frame_index,
                    )
                )

            return search_results

        except Exception as e:
            logger.error(f"Semantic search failed: {str(e)}")
            return []

    def _load_reranker(self):
        """加载 Reranker 模型"""
        if self._reranker is not None:
            return

        try:
            self._reranker, self._reranker_type = load_reranker_model(
                self._reranker_model
            )
            print(
                f"[Reranker] backend={self._reranker_type} model={self._reranker_model}"
            )
        except Exception as e:
            print(f"[WARNING] 无法加载 Reranker 模型，使用原始分数排序: {e}")
            self._reranker = None
            self._reranker_type = "none"

    async def rerank_results(
        self, query: str, results: List[SearchResult], top_k: int = 5
    ) -> List[SearchResult]:
        """
        使用 BGE-Reranker 对检索结果进行重排序

        Args:
            query: 查询文本
            results: 初始检索结果
            top_k: 返回结果数量

        Returns:
            重排序后的检索结果

        Requirements: 5.3
        """
        if not results:
            return []

        if len(results) <= 1:
            return results[:top_k]

        try:
            self._load_reranker()

            if self._reranker is None or self._reranker_type == "none":
                # 没有 Reranker，直接按原始分数排序
                sorted_results = sorted(results, key=lambda x: x.score, reverse=True)
                return sorted_results[:top_k]

            # 构建 query-document 对
            pairs = [(query, r.content) for r in results]

            # 计算重排序分数
            if self._reranker_type == "flag":
                scores = self._reranker.compute_score(pairs)
            else:  # cross_encoder
                scores = self._reranker.predict(pairs)

            # 确保 scores 是列表
            if not isinstance(scores, list):
                scores = scores.tolist() if hasattr(scores, "tolist") else [scores]

            if scores:
                try:
                    min_s = float(min(scores))
                    max_s = float(max(scores))
                except Exception:
                    min_s = 0.0
                    max_s = 0.0

                if max_s > 1.0 or min_s < 0.0:
                    import math

                    def _sigmoid(x: float) -> float:
                        if x >= 0:
                            z = math.exp(-x)
                            return 1.0 / (1.0 + z)
                        z = math.exp(x)
                        return z / (1.0 + z)

                    scores = [_sigmoid(float(s)) for s in scores]

            # 更新分数并排序
            for i, result in enumerate(results):
                if i < len(scores):
                    result.score = float(scores[i])

            # 按新分数排序
            sorted_results = sorted(results, key=lambda x: x.score, reverse=True)

            return sorted_results[:top_k]

        except Exception as e:
            # 重排序失败时，直接返回按原始分数排序的结果
            print(f"[WARNING] 重排序失败，使用原始分数: {str(e)}")
            sorted_results = sorted(results, key=lambda x: x.score, reverse=True)
            return sorted_results[:top_k]

    async def search_with_rerank(
        self,
        query: str,
        database_id: str,
        top_k: int = 5,
        initial_top_k: int = 20,
        filters: Optional[SearchFilter] = None,
        exclude_references: bool = True,
    ) -> List[SearchResult]:
        """
        带重排序的语义检索

        先进行大范围检索，再用 Reranker 精细排序

        Args:
            query: 查询文本
            database_id: 知识库ID
            top_k: 最终返回结果数量
            initial_top_k: 初始检索数量
            filters: 过滤条件

        Returns:
            重排序后的检索结果
        """
        # 1. 初始检索
        initial_results = await self.semantic_search(
            query=query, database_id=database_id, top_k=initial_top_k, filters=filters
        )
        initial_count = len(initial_results)

        # 丢弃仅页码的空 chunk，避免占用重排候选位
        initial_results = filter_page_only_chunks(initial_results)
        if exclude_references:
            initial_results = filter_references_chunks(initial_results)

        # 2. 关键词轻量加权（混合检索的简版，无额外依赖）
        initial_results = self._keyword_boost_results(query, initial_results, alpha=0.7)

        rerank_candidate_limit = max(12, top_k * 2)
        rerank_window = min(len(initial_results), max(top_k, rerank_candidate_limit))
        rerank_candidates = initial_results[:rerank_window]
        reranked_results = await self.rerank_results(
            query=query,
            results=rerank_candidates,
            top_k=min(top_k, len(rerank_candidates)),
        )
        if len(reranked_results) >= top_k:
            final = reranked_results[:top_k]
        else:
            remain = top_k - len(reranked_results)
            final = (
                reranked_results + initial_results[rerank_window : rerank_window + remain]
            )
        if settings.DEBUG:
            print(
                f"[Search] search_with_rerank initial={initial_count} "
                f"after_page_filter={len(initial_results)} "
                f"rerank_window={rerank_window} final={len(final)}"
            )
        return final

    def _keyword_boost_results(
        self, query: str, results: List[SearchResult], alpha: float = 0.7
    ) -> List[SearchResult]:
        """对初始结果进行关键词加权融合，提升专有名词/编号等命中"""
        if not results or not query or not query.strip():
            return results

        tokens = self._tokenize(query)
        if not tokens:
            return results

        boosted: List[SearchResult] = []
        for r in results:
            kw_score = self._keyword_score(tokens, r.content)
            # 归一化后与语义分数融合
            fused = (alpha * r.score) + ((1 - alpha) * kw_score)

            # 创建新结果，保留所有原始元数据
            boosted.append(
                SearchResult(
                    chunk_id=r.chunk_id,
                    file_id=r.file_id,
                    content=r.content,
                    score=fused,
                    metadata=r.metadata,
                    file_metadata=r.file_metadata,
                    modality=r.modality,
                    start_time=r.start_time,
                    end_time=r.end_time,
                    speaker_id=r.speaker_id,
                    frame_index=r.frame_index,
                )
            )
        # 先按融合分排序，保留排名信息传给 reranker
        boosted.sort(key=lambda x: x.score, reverse=True)
        return boosted

    def _tokenize(self, text: str) -> List[str]:
        """极简分词：按空白分割 + 中文连续字符片段"""
        import re

        parts = [p for p in re.split(r"\s+", text.strip()) if p]
        # 将长中文串拆成不重叠的2-3字片段用于匹配
        zh = "".join([c for c in text if "\u4e00" <= c <= "\u9fff"])
        ngrams = []
        for n in (2, 3):
            ngrams += [zh[i : i + n] for i in range(0, max(len(zh) - n + 1, 0))]
        return list(set(parts + ngrams))

    def _keyword_score(self, tokens: List[str], content: str) -> float:
        """基于出现次数的轻量打分，归一化到[0,1]"""
        if not content:
            return 0.0
        import re

        total = 0
        length = max(len(content), 1)
        for t in tokens:
            try:
                total += len(re.findall(re.escape(t), content, flags=re.IGNORECASE))
            except Exception:
                continue
        # 频次/长度的启发式归一化，上限裁剪
        score = min(total / (length**0.5), 1.0)
        return float(score)

    async def search_by_file_type(
        self, query: str, database_id: str, file_types: List[str], top_k: int = 10
    ) -> List[SearchResult]:
        """
        按文件类型过滤的检索

        Args:
            query: 查询文本
            database_id: 知识库ID
            file_types: 文件类型列表
            top_k: 返回结果数量

        Returns:
            检索结果列表

        Requirements: 5.5
        """
        filters = SearchFilter(file_types=file_types)
        return await self.semantic_search(
            query=query, database_id=database_id, top_k=top_k, filters=filters
        )

    async def multimodal_search(
        self,
        query: str,
        database_id: str,
        modalities: Optional[List[str]] = None,
        top_k: int = 10,
        filters: Optional[SearchFilter] = None,
    ) -> List[SearchResult]:
        """
        跨模态检索：支持按模态类型过滤的语义检索

        Args:
            query: 查询文本
            database_id: 知识库ID
            modalities: 模态类型列表 ['text', 'audio', 'video', 'image']，None表示所有模态
            top_k: 返回结果数量
            filters: 额外的过滤条件

        Returns:
            检索结果列表，包含模态类型、置信度分数和时间戳

        Requirements: 5.1, 5.2, 5.3, 5.5
        """
        # 构建过滤条件
        search_filter = filters or SearchFilter()
        if modalities:
            search_filter.modalities = modalities

        # 执行语义检索
        return await self.semantic_search(
            query=query, database_id=database_id, top_k=top_k, filters=search_filter
        )

    def _normalize_scores(self, results: List[SearchResult]) -> List[SearchResult]:
        """
        归一化不同模态的分数，确保公平比较

        使用 min-max 归一化将所有分数映射到 [0, 1] 范围

        Args:
            results: 检索结果列表

        Returns:
            归一化后的结果列表

        Requirements: 5.4
        """
        if not results:
            return results

        # 按模态分组
        modality_groups: Dict[Optional[str], List[SearchResult]] = {}
        for result in results:
            modality_key = result.modality
            if modality_key not in modality_groups:
                modality_groups[modality_key] = []
            modality_groups[modality_key].append(result)

        # 对每个模态进行归一化
        normalized_results: List[SearchResult] = []
        for modality, group in modality_groups.items():
            if not group:
                continue

            scores = [r.score for r in group]
            min_score = min(scores)
            max_score = max(scores)

            # 避免除以零
            score_range = max_score - min_score
            if score_range < 1e-6:
                # 所有分数相同，保持原样
                normalized_results.extend(group)
            else:
                # Min-max 归一化
                for result in group:
                    normalized_score = (result.score - min_score) / score_range
                    result.score = normalized_score
                normalized_results.extend(group)

        return normalized_results

    def _apply_temporal_proximity_boost(
        self, results: List[SearchResult], boost_factor: float = 0.1
    ) -> List[SearchResult]:
        """
        对视频结果应用时间邻近性加权

        如果同一文件的多个片段在时间上接近，提升它们的分数

        Args:
            results: 检索结果列表
            boost_factor: 加权因子 (0-1)

        Returns:
            加权后的结果列表

        Requirements: 5.4
        """
        if not results:
            return results

        # 按文件ID分组视频结果
        video_groups: Dict[str, List[SearchResult]] = {}
        for result in results:
            if result.modality == "video" and result.start_time is not None:
                file_id = result.file_id
                if file_id not in video_groups:
                    video_groups[file_id] = []
                video_groups[file_id].append(result)

        # 对每个文件的视频片段应用时间邻近性加权
        for file_id, group in video_groups.items():
            if len(group) < 2:
                continue

            # 按时间排序
            group.sort(key=lambda x: x.start_time or 0)

            # 计算时间邻近性
            for i, result in enumerate(group):
                proximity_score = 0.0

                # 检查前一个片段
                if i > 0:
                    prev = group[i - 1]
                    if prev.end_time is not None and result.start_time is not None:
                        time_gap = result.start_time - prev.end_time
                        # 时间间隔越小，加权越大（最大10秒）
                        if time_gap < 10.0:
                            proximity_score += (10.0 - time_gap) / 10.0

                # 检查后一个片段
                if i < len(group) - 1:
                    next_result = group[i + 1]
                    if (
                        result.end_time is not None
                        and next_result.start_time is not None
                    ):
                        time_gap = next_result.start_time - result.end_time
                        if time_gap < 10.0:
                            proximity_score += (10.0 - time_gap) / 10.0

                # 应用加权（最多加权 2 * boost_factor）
                if proximity_score > 0:
                    boost = min(proximity_score * boost_factor, 2 * boost_factor)
                    result.score = min(result.score + boost, 1.0)

        return results

    async def multimodal_search_with_ranking(
        self,
        query: str,
        database_id: str,
        modalities: Optional[List[str]] = None,
        top_k: int = 10,
        normalize_scores: bool = True,
        apply_temporal_boost: bool = True,
        filters: Optional[SearchFilter] = None,
    ) -> List[SearchResult]:
        """
        跨模态检索，带有分数归一化和时间邻近性加权

        Args:
            query: 查询文本
            database_id: 知识库ID
            modalities: 模态类型列表
            top_k: 返回结果数量
            normalize_scores: 是否归一化分数
            apply_temporal_boost: 是否应用时间邻近性加权
            filters: 额外的过滤条件

        Returns:
            排序后的检索结果列表

        Requirements: 5.1, 5.2, 5.4
        """
        # 1. 执行跨模态检索（获取更多结果用于排序）
        initial_top_k = top_k * 3 if normalize_scores or apply_temporal_boost else top_k
        results = await self.multimodal_search(
            query=query,
            database_id=database_id,
            modalities=modalities,
            top_k=initial_top_k,
            filters=filters,
        )

        if not results:
            return []

        # 2. 归一化分数（确保不同模态的分数可比较）
        if normalize_scores:
            results = self._normalize_scores(results)

        # 3. 应用时间邻近性加权（视频结果）
        if apply_temporal_boost:
            results = self._apply_temporal_proximity_boost(results)

        # 4. 按分数重新排序
        results.sort(key=lambda x: x.score, reverse=True)

        # 5. 返回 top_k 结果
        return results[:top_k]

    async def search_images(
        self, query: str, database_id: str, top_k: int = 10
    ) -> List[SearchResult]:
        """
        以文搜图：使用文本查询检索图片

        Args:
            query: 查询文本
            database_id: 知识库ID
            top_k: 返回结果数量

        Returns:
            图片相关的检索结果

        Requirements: 5.6
        """
        # 优先使用 CLIP 文本向量对图片集合检索；不可用则回退到按图片类型过滤 + 语义文本检索
        try:
            img_embed_service = get_image_embedding_service()
            if img_embed_service.available:
                query_vec = img_embed_service.embed_text(query)
                image_vector_store = VectorStoreService(collection_name="image_vectors")
                # 不需要 database_id 过滤（集合已区分），可在未来扩展 metadata 过滤
                raw = await image_vector_store.search(
                    query_embedding=query_vec, top_k=top_k
                )
                results: List[SearchResult] = []
                for r in raw:
                    results.append(
                        SearchResult(
                            chunk_id=r.chunk_id,
                            file_id=r.file_id,
                            content=r.content,
                            score=r.score,
                            metadata=r.metadata,
                            file_metadata=FileMetadata(
                                file_id=r.file_id,
                                filename="",  # 文件名在后续 UI 通过文件元数据可补充
                                file_type="image",
                            ),
                        )
                    )
                return results
        except ImageEmbeddingNotAvailable:
            pass
        except Exception as e:
            print(f"[WARNING] CLIP image search failed: {e}")

        image_types = ["png", "jpg", "jpeg", "bmp", "tiff"]
        return await self.search_by_file_type(
            query=query, database_id=database_id, file_types=image_types, top_k=top_k
        )

    async def search_by_image(
        self, image_path: str, database_id: str, top_k: int = 10
    ) -> List[SearchResult]:
        """
        以图搜文：先 OCR 提取图片文字，再进行文本检索

        Args:
            image_path: 图片文件路径
            database_id: 知识库ID
            top_k: 返回结果数量

        Returns:
            检索结果列表

        Requirements: 5.6
        """
        try:
            from services.parser.ocr_service import PaddleOCRService

            # 1. OCR 提取图片文字
            ocr_service = PaddleOCRService()
            image_text = ocr_service.parse_image(image_path)

            if not image_text or not image_text.strip():
                return []

            # 2. 使用提取的文字进行检索
            return await self.semantic_search(
                query=image_text, database_id=database_id, top_k=top_k
            )

        except Exception as e:
            raise SearchError(f"以图搜文失败: {str(e)}")

    async def search_by_image_bytes(
        self, image_bytes: bytes, database_id: str, top_k: int = 10
    ) -> List[SearchResult]:
        """
        以图搜文（字节数据版本）

        Args:
            image_bytes: 图片字节数据
            database_id: 知识库ID
            top_k: 返回结果数量

        Returns:
            检索结果列表

        Requirements: 5.6
        """
        try:
            from services.parser.ocr_service import PaddleOCRService

            # 1. OCR 提取图片文字
            ocr_service = PaddleOCRService()
            image_text = ocr_service.parse_image_bytes(image_bytes)

            if not image_text or not image_text.strip():
                return []

            # 2. 使用提取的文字进行检索
            return await self.semantic_search(
                query=image_text, database_id=database_id, top_k=top_k
            )

        except Exception as e:
            raise SearchError(f"以图搜文失败: {str(e)}")

    def apply_date_filter(
        self,
        results: List[SearchResult],
        date_start: Optional[datetime] = None,
        date_end: Optional[datetime] = None,
    ) -> List[SearchResult]:
        """
        按时间范围过滤结果（后处理）

        注意：ChromaDB 不直接支持日期过滤，需要后处理

        Args:
            results: 检索结果
            date_start: 开始时间
            date_end: 结束时间

        Returns:
            过滤后的结果

        Requirements: 5.5
        """
        if not date_start and not date_end:
            return results

        filtered = []
        for result in results:
            if result.file_metadata and result.file_metadata.uploaded_at:
                upload_time = result.file_metadata.uploaded_at

                if date_start and upload_time < date_start:
                    continue
                if date_end and upload_time > date_end:
                    continue

            filtered.append(result)

        return filtered

    def get_vector_cache_stats(self) -> Dict[str, Any]:
        """
        获取向量缓存统计信息

        Returns:
            包含缓存统计信息的字典
        """
        stats = {
            "service_hits": self._cache_hits,
            "service_misses": self._cache_misses,
            "service_hit_rate": 0.0,
            "cache_enabled": self._use_cache,
        }

        total = self._cache_hits + self._cache_misses
        if total > 0:
            stats["service_hit_rate"] = round(self._cache_hits / total * 100, 2)

        if self._use_cache and self._cached_embedding_service:
            try:
                cache_stats = self._cached_embedding_service.get_cache_stats()
                stats.update({
                    "total_entries": cache_stats.total_entries,
                    "total_accesses": cache_stats.total_accesses,
                    "cache_hits": cache_stats.cache_hits,
                    "cache_misses": cache_stats.cache_misses,
                    "hit_rate": cache_stats.hit_rate,
                    "avg_vector_dimension": cache_stats.avg_vector_dimension,
                    "storage_size_mb": cache_stats.storage_size_mb,
                })
            except Exception as e:
                print(f"[WARNING] 获取向量缓存统计失败: {e}")

        return stats

    def clear_vector_cache(self) -> None:
        """
        清空向量缓存
        """
        if self._cached_embedding_service:
            try:
                self._cached_embedding_service.clear_cache()
                print("[Search] 向量缓存已清空")
            except Exception as e:
                print(f"[WARNING] 清空向量缓存失败: {e}")

        self._cache_hits = 0
        self._cache_misses = 0

    async def warmup_cache(
        self,
        queries: List[str],
        force: bool = False,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """
        缓存预热：预计算并缓存一组查询的向量

        Args:
            queries: 查询文本列表
            force: 是否强制重新计算（跳过现有缓存）
            batch_size: 批处理大小

        Returns:
            预热结果字典
        """
        if not self._use_cache or not settings.ENABLE_VECTOR_CACHE:
            logger.info("Vector cache not enabled, skipping warmup")
            return {
                "total_queries": len(queries),
                "success_count": 0,
                "skipped_count": 0,
                "failed_count": len(queries),
                "success_rate": 0.0,
                "message": "Vector cache not enabled"
            }

        if not queries:
            return {
                "total_queries": 0,
                "success_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "success_rate": 0.0
            }

        try:
            from services.qa.vector_cache import get_vector_cache_warmer
            warmer = get_vector_cache_warmer()
            result = warmer.warmup(queries, force=force, batch_size=batch_size)
            logger.info(f"Vector cache warmup completed: {result.success_count}/{result.total_queries} success")
            return result.to_dict()
        except Exception as e:
            logger.error(f"Vector cache warmup failed: {e}")
            return {
                "total_queries": len(queries),
                "success_count": 0,
                "skipped_count": 0,
                "failed_count": len(queries),
                "success_rate": 0.0,
                "error": str(e)
            }
    
    async def warmup_cache_from_answer_cache(
        self,
        limit: int = 100,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        从答案缓存中提取高频问题进行预热

        Args:
            limit: 提取的问题数量
            force: 是否强制重新计算

        Returns:
            预热结果字典
        """
        if not self._use_cache or not settings.ENABLE_VECTOR_CACHE:
            return {
                "total_queries": 0,
                "success_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "success_rate": 0.0,
                "message": "Vector cache not enabled"
            }

        try:
            from services.qa.vector_cache import get_vector_cache_warmer
            warmer = get_vector_cache_warmer()
            result = warmer.warmup_from_answer_cache(limit=limit, force=force)
            logger.info(f"Vector cache warmup from answer cache completed: {result.success_count}/{result.total_queries} success")
            return result.to_dict()
        except Exception as e:
            logger.error(f"Vector cache warmup from answer cache failed: {e}")
            return {
                "total_queries": 0,
                "success_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "success_rate": 0.0,
                "error": str(e)
            }
    
    async def warmup_cache_common_queries(
        self,
        limit: int = 50,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        使用常见问题模板进行预热

        Args:
            limit: 预热的问题数量
            force: 是否强制重新计算

        Returns:
            预热结果字典
        """
        if not self._use_cache or not settings.ENABLE_VECTOR_CACHE:
            return {
                "total_queries": 0,
                "success_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "success_rate": 0.0,
                "message": "Vector cache not enabled"
            }

        try:
            from services.qa.vector_cache import get_vector_cache_warmer
            warmer = get_vector_cache_warmer()
            result = warmer.warmup_common_queries(limit=limit, force=force)
            logger.info(f"Vector cache warmup with common queries completed: {result.success_count}/{result.total_queries} success")
            return result.to_dict()
        except Exception as e:
            logger.error(f"Vector cache warmup with common queries failed: {e}")
            return {
                "total_queries": 0,
                "success_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "success_rate": 0.0,
                "error": str(e)
            }


# 全局服务实例
_search_service: Optional[SearchService] = None


def get_search_service() -> SearchService:
    """获取检索服务单例"""
    global _search_service
    if _search_service is None:
        _search_service = SearchService()
    return _search_service
