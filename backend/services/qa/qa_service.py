"""
智能问答服务 - QA Service

实现基于 RAG 和知识图谱的智能问答功能

Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional
import logging

from config.settings import settings
from services.qa.mempalace_retrieval import get_mempalace_retrieval_service
from services.llm.client import LLMClient, LLMError
from services.knowledge.knowledge_service import KnowledgeService, get_knowledge_service
from services.knowledge.paper_citation_utils import (
    canonicalize_paper_name,
    filter_paper_citation_titles,
    format_paper_display,
    paper_key_from_name,
)
from services.search.search_service import (
    SearchFilter,
    SearchResult,
    SearchService,
    FileMetadata,
    get_search_service,
)
from services.search.result_enrichment import filter_and_enrich_search_results
from services.qa.retrieval_helpers import (
    detect_target_paper,
    expand_bibliography_query,
    extract_citation_path_endpoints,
    extract_cited_paper_query,
    extract_cites_check_endpoints,
    is_bibliography_question,
    is_citation_path_question,
    is_cites_check_question,
    log_retrieval_diagnostics,
    merge_search_results,
    resolve_file_ids_for_paper,
)
from services.zhuai_service import get_zhuai_service
from services.qa.cache import QACacheManager, get_cache_manager
from services.qa.reranker import get_default_reranker, RerankResult
from services.qa.vector_cache import get_vector_cache_manager, VectorCacheManager
from services.evaluation import get_bad_case_service, QAMetrics
from utils.snippet_preview import build_snippet_preview
from services.ab_testing.traffic_router import TrafficRouter
from services.qa.retrieval import (
    UnifiedSearchResult as RetrievalUnifiedSearchResult,
    graph_result_to_unified,
    async_fuse_retrieval_parallel,
)
from services.memory.memory_retrieval_coordinator import (
    MemoryRetrievalCoordinator,
    get_memory_retrieval_coordinator,
)

# 配置日志
logger = logging.getLogger(__name__)

# ==================== 异常类 ====================


class QAError(Exception):
    """问答相关错误"""

    pass


class ContextTooLongError(QAError):
    """上下文过长错误"""

    pass


# ==================== 数据模型 ====================


@dataclass
class ChatMessage:
    """对话消息"""

    role: str  # user, assistant, system
    content: str
    timestamp: Optional[datetime] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "content": self.content}


@dataclass
class QAResponse:
    """问答响应"""

    answer: str
    sources: List[SearchResult] = field(default_factory=list)
    graph_context: Optional[Dict[str, Any]] = None
    agent_trace: Optional[List[Dict[str, Any]]] = None
    router_topology: Optional[str] = None
    validation_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "graph_context": self.graph_context,
            "agent_trace": self.agent_trace,
            "router_topology": self.router_topology,
            "validation_warnings": self.validation_warnings,
        }


@dataclass
class UnifiedSearchResult:
    """
    统一的检索结果结构
    
    用于统一图检索和语义检索的结果格式，便于后续融合和重排序
    """
    content: str  # 文本内容
    source_type: str  # 来源类型: "graph" 或 "semantic"
    score: float = 0.0  # 原始检索分数
    rerank_score: float = 0.0  # 重排序分数
    metadata: Optional[Dict[str, Any]] = None  # 元数据
    original_result: Optional[Any] = None  # 原始检索结果对象
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "content": self.content,
            "source_type": self.source_type,
            "score": self.score,
            "rerank_score": self.rerank_score,
            "metadata": self.metadata
        }


# ==================== Prompt 模板 ====================

RAG_SYSTEM_PROMPT = """你是一个专业的知识库问答助手。你的任务是根据提供的参考文档内容，准确回答用户的问题。

请遵循以下规则：
1. 只根据提供的参考文档内容回答问题，不要编造信息
2. 如果参考文档中没有相关信息，请明确告知用户
3. 回答时引用参考文档编号，格式为（文档N），N 必须与参考文档中的 [文档N] 编号一致
4. 保持回答简洁、准确、专业
5. 如果问题不清楚，可以请求用户澄清"""

RAG_USER_PROMPT_TEMPLATE = """参考文档内容：
{context}

用户问题：{question}

请根据上述参考文档内容回答用户的问题。如果文档中没有相关信息，请明确说明。"""

GRAPH_QA_SYSTEM_PROMPT = """你是一个专业的知识图谱问答助手。你的任务是根据提供的知识图谱信息和参考文档，回答用户关于实体关系的问题。

请遵循以下规则：
1. 优先使用知识图谱中的实体和关系信息
2. 结合参考文档内容提供更详细的解释
3. 如果知识图谱中没有相关信息，请明确告知用户
4. 回答时说明信息来源（知识图谱或文档）
5. 当结构化图结果（引用列表、是否引用、引用路径）已给出时，不得与图结果矛盾；图结果是权威依据"""

GRAPH_QA_CITES_LIST_PROMPT = """补充规则（引用列表题）：
- 必须完整列出「引用文献列表」中的条目，优先使用 Author et al. YYYY 格式
- 不要添加会议名、期刊名等噪声条目"""

GRAPH_QA_CITES_CHECK_PROMPT = """补充规则（是否引用题）：
- 第一句必须明确回答「是」或「否」
- 解释须与图边的 cites 检查结果一致，不得 contradict"""

GRAPH_QA_CITATION_PATH_PROMPT = """补充规则（引用路径题）：
- 若给出引用路径，用 -> 连接节点名称
- 若标明未找到路径，明确说明抽取图中不存在该路径，不要编造路径"""

GRAPH_QA_USER_PROMPT_TEMPLATE = """知识图谱信息：
{graph_context}

参考文档内容：
{context}

用户问题：{question}

请根据上述知识图谱信息和参考文档回答用户的问题。"""

EMPTY_KNOWLEDGE_BASE_RESPONSE = """抱歉，当前知识库中没有找到与您问题相关的信息。

建议您：
1. 尝试使用不同的关键词重新提问
2. 检查是否已上传相关文档到知识库
3. 如果需要特定领域的信息，请先上传相关资料

如果您有其他问题，欢迎继续提问。"""

# ==================== QA 服务接口 ====================


class QAServiceInterface(ABC):
    """问答服务接口"""

    @abstractmethod
    async def chat(
        self,
        question: str,
        database_id: str,
        history: List[ChatMessage] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
    ) -> QAResponse:
        """基于知识库的问答"""
        pass

    @abstractmethod
    async def graph_qa(
        self,
        question: str,
        database_id: str,
        file_ids: Optional[List[str]] = None,
    ) -> QAResponse:
        """基于知识图谱的问答"""
        pass


# ==================== QA 服务实现 ====================


class QAService(QAServiceInterface):
    """
    智能问答服务

    实现功能:
    - RAG 问答 (Requirements 6.1, 6.3)
    - 知识图谱增强问答 (Requirements 6.2)
    - 答案来源标注 (Requirements 6.4)
    - 空知识库处理 (Requirements 6.5)
    - 多轮对话 (Requirements 6.6)
    """

    def __init__(
        self,
        search_service: SearchService = None,
        knowledge_service: KnowledgeService = None,
        llm_client: LLMClient = None,
        top_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        cache_manager: QACacheManager = None,
        reranker: Optional[Any] = None,
        vector_cache_manager: VectorCacheManager = None,
        traffic_router: TrafficRouter = None,
        memory_coordinator: MemoryRetrievalCoordinator = None,
    ):
        """
        初始化问答服务

        Args:
            search_service: 检索服务实例
            knowledge_service: 知识图谱服务实例
            llm_client: LLM 客户端实例
            top_k: 检索结果数量
            rerank_top_k: 重排序后保留数量
            cache_manager: 缓存管理器实例（答案缓存）
            reranker: 重排序器实例
            vector_cache_manager: 向量缓存管理器实例（embedding缓存）
            traffic_router: A/B测试流量路由器实例
            memory_coordinator: 记忆检索协调器实例
        """
        self._search_service = search_service
        self._knowledge_service = knowledge_service
        self._llm_client = llm_client
        self._cache_manager = cache_manager
        self._reranker = reranker
        self._vector_cache_manager = vector_cache_manager
        self._traffic_router = traffic_router
        self._memory_coordinator = memory_coordinator
        self.top_k = top_k if top_k is not None else settings.QA_TOP_K
        self.rerank_top_k = (
            rerank_top_k if rerank_top_k is not None else settings.QA_RERANK_TOP_K
        )

        # 对话历史存储（简单实现，生产环境应使用 Redis 等）
        self._conversation_history: Dict[str, List[ChatMessage]] = {}

        # 缓存统计信息（答案缓存）
        self._cache_hits = 0
        self._cache_misses = 0
        self._similar_hits = 0
        
        # 向量缓存统计信息
        self._vector_cache_hits = 0
        self._vector_cache_misses = 0
        
        # 性能监控统计
        self._rerank_times: List[float] = []
        self._total_rerank_calls = 0

        # Bad Case 服务
        self._bad_case_service = None

        # 评估指标计算器
        self._metrics_calculator = None

        # A/B测试配置
        self._ab_test = None
        self._ab_test_enabled = False

    @property
    def search_service(self) -> SearchService:
        """获取检索服务（懒加载）"""
        if self._search_service is None:
            self._search_service = get_search_service()
        return self._search_service

    @property
    def knowledge_service(self) -> KnowledgeService:
        """获取知识图谱服务（懒加载）"""
        if self._knowledge_service is None:
            self._knowledge_service = get_knowledge_service()
        return self._knowledge_service

    @property
    def llm_client(self) -> LLMClient:
        """获取 LLM 客户端（懒加载）"""
        if self._llm_client is None:
            self._llm_client = LLMClient()
        return self._llm_client

    @property
    def cache_manager(self) -> QACacheManager:
        """获取缓存管理器（懒加载）"""
        if self._cache_manager is None:
            self._cache_manager = get_cache_manager()
        return self._cache_manager
    
    @property
    def reranker(self) -> Any:
        """获取重排序器（懒加载）"""
        if self._reranker is None:
            self._reranker = get_default_reranker()
        return self._reranker

    @property
    def vector_cache_manager(self) -> VectorCacheManager:
        """获取向量缓存管理器（懒加载）"""
        if self._vector_cache_manager is None:
            self._vector_cache_manager = get_vector_cache_manager()
        return self._vector_cache_manager

    @property
    def bad_case_service(self):
        """获取 Bad Case 服务（懒加载）"""
        if self._bad_case_service is None:
            self._bad_case_service = get_bad_case_service()
        return self._bad_case_service

    @property
    def traffic_router(self) -> TrafficRouter:
        """获取A/B测试流量路由器（懒加载）"""
        if self._traffic_router is None:
            self._traffic_router = TrafficRouter()
        return self._traffic_router

    @property
    def memory_coordinator(self) -> MemoryRetrievalCoordinator:
        """获取记忆检索协调器（懒加载）"""
        if self._memory_coordinator is None:
            self._memory_coordinator = get_memory_retrieval_coordinator()
        return self._memory_coordinator

    def set_ab_test(self, ab_test) -> None:
        """
        设置A/B测试配置

        Args:
            ab_test: A/B测试对象
        """
        self._ab_test = ab_test
        self._ab_test_enabled = ab_test is not None

    def get_ab_variant(self, user_id: Optional[str] = None, session_id: Optional[str] = None):
        """
        获取当前用户/会话的A/B测试变体

        Args:
            user_id: 用户ID
            session_id: 会话ID

        Returns:
            分配的变体，如果A/B测试未启用则返回None
        """
        if not self._ab_test_enabled or self._ab_test is None:
            return None
        return self.traffic_router.assign_variant(
            self._ab_test, user_id=user_id, session_id=session_id
        )

    def _apply_variant_retrieval_config(self, variant, retrieval_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        应用变体配置到检索配置

        Args:
            variant: A/B测试变体
            retrieval_config: 原始检索配置

        Returns:
            应用变体配置后的检索配置
        """
        if variant is None or not variant.config:
            return retrieval_config
        
        config = retrieval_config.copy()
        
        if "top_k" in variant.config:
            config["top_k"] = variant.config["top_k"]
        if "rerank_top_k" in variant.config:
            config["rerank_top_k"] = variant.config["rerank_top_k"]
        if "use_reranker" in variant.config:
            config["use_reranker"] = variant.config["use_reranker"]
        if "retrieval_strategy" in variant.config:
            config["retrieval_strategy"] = variant.config["retrieval_strategy"]
        if "similarity_threshold" in variant.config:
            config["similarity_threshold"] = variant.config["similarity_threshold"]
        
        return config

    @property
    def metrics_calculator(self):
        """获取评估指标计算器（懒加载）"""
        if self._metrics_calculator is None:
            self._metrics_calculator = get_metrics_calculator()
        return self._metrics_calculator

    def _save_conversation_memory(
        self,
        conversation_id: Optional[str],
        question: str,
        answer: str,
        database_id: str,
    ) -> None:
        """
        保存对话记忆

        Args:
            conversation_id: 会话ID
            question: 用户问题
            answer: 助手回答
            database_id: 知识库ID
        """
        if not settings.MEMORY_ENABLED or not settings.MEMORY_AUTO_SAVE_CONVERSATION:
            return

        try:
            if not conversation_id:
                conversation_id = f"conv_{database_id}_{hash(question) % 10000}"

            self.memory_coordinator.add_conversation_turn(
                conversation_id=conversation_id,
                role="user",
                content=question,
            )

            self.memory_coordinator.add_conversation_turn(
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
            )

            logger.debug(f"Conversation memory saved: conversation_id={conversation_id}")
        except Exception as e:
            logger.warning(f"Failed to save conversation memory: {e}")

    def _is_vector_cache_enabled(self) -> bool:
        """检查向量缓存是否启用"""
        try:
            if not settings.ENABLE_VECTOR_CACHE:
                return False
            return self.vector_cache_manager.is_enabled()
        except Exception as e:
            logger.warning(f"Error checking vector cache status: {e}")
            return False

    def _compute_qa_metrics(
        self,
        question: str,
        answer: str,
        sources: List[SearchResult],
    ) -> QAMetrics:
        """
        计算问答评估指标

        Args:
            question: 用户问题
            answer: 答案
            sources: 检索来源

        Returns:
            评估指标
        """
        try:
            return self.metrics_calculator.calculate_overall_metrics(
                question=question,
                answer=answer,
                sources=sources,
            )
        except Exception as e:
            logger.warning(f"Metrics calculation failed: {e}")
            return QAMetrics()

    def _detect_and_create_bad_case(
        self,
        question: str,
        answer: str,
        sources: List[SearchResult],
    ) -> None:
        """
        检测并创建 Bad Case（如果符合条件）

        Args:
            question: 用户问题
            answer: 答案
            sources: 检索来源
        """
        try:
            metrics = self._compute_qa_metrics(question, answer, sources)
            qa_result = {
                "question": question,
                "answer": answer,
                "sources": [s.to_dict() for s in sources],
            }
            bad_case = self.bad_case_service.detect_bad_case(qa_result, metrics)
            if bad_case:
                self.bad_case_service.create_bad_case(bad_case.to_dict())
                logger.info(f"Bad Case detected and created: {bad_case.case_id} - {bad_case.issue_type.value}")
        except Exception as e:
            logger.warning(f"Bad Case detection failed: {e}")

    # ==================== RAG 问答 ====================

    async def chat(
        self,
        question: str,
        database_id: str,
        history: List[ChatMessage] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
    ) -> QAResponse:
        """
        基于知识库的 RAG 问答

        流程:
        1. 检查缓存（如果启用）
        2. 语义检索获取相关文档片段 (Requirements 6.1)
        3. 构建上下文
        4. 调用 LLM 生成答案 (Requirements 6.3)
        5. 标注答案来源 (Requirements 6.4)
        6. 将结果存入缓存（如果启用）

        Args:
            question: 用户问题
            database_id: 知识库ID
            history: 对话历史

        Returns:
            问答响应
        """
        if not question or not question.strip():
            raise QAError("问题不能为空")

        if not database_id:
            raise QAError("知识库ID不能为空")

        # 0. 检查缓存（如果启用）
        if self._is_cache_enabled():
            try:
                # 先尝试精确匹配
                cached_entry = self.cache_manager.get(question)
                if cached_entry:
                    logger.info(f"Cache hit for question: {question[:50]}...")
                    self._cache_hits += 1

                    # 从缓存中恢复答案和来源
                    cached_sources = []
                    for source_data in cached_entry.sources:
                        cached_sources.append(SearchResult(
                            chunk_id=source_data.get("chunk_id", ""),
                            file_id=source_data.get("file_id", ""),
                            content=source_data.get("content", ""),
                            score=source_data.get("score", 0.0),
                            metadata=source_data.get("metadata"),
                            file_metadata=source_data.get("file_metadata")
                        ))

                    return QAResponse(
                        answer=cached_entry.answer,
                        sources=cached_sources,
                        graph_context=None,
                        validation_warnings=[]
                    )
                else:
                    logger.debug(f"Cache miss for question: {question[:50]}...")
                    self._cache_misses += 1
                
                # 精确匹配失败，尝试相似匹配
                question_embedding = self._get_question_embedding(question)
                if question_embedding:
                    similar_entry = self.cache_manager.find_similar(
                        question=question,
                        embedding=question_embedding,
                        threshold=self.cache_manager.similarity_threshold
                    )
                    if similar_entry:
                        logger.info(f"Similar cache hit for question: {question[:50]}... (matched: {similar_entry.question[:50]}...)")
                        self._similar_hits += 1

                        # 从缓存中恢复答案和来源
                        cached_sources = []
                        for source_data in similar_entry.sources:
                            cached_sources.append(SearchResult(
                                chunk_id=source_data.get("chunk_id", ""),
                                file_id=source_data.get("file_id", ""),
                                content=source_data.get("content", ""),
                                score=source_data.get("score", 0.0),
                                metadata=source_data.get("metadata"),
                                file_metadata=source_data.get("file_metadata")
                            ))

                        return QAResponse(
                            answer=similar_entry.answer,
                            sources=cached_sources,
                            graph_context=None,
                            validation_warnings=[]
                        )
            except Exception as e:
                logger.warning(f"Cache query failed, continuing without cache: {e}")
                self._cache_misses += 1

        conversation_id = None
        if history and len(history) > 0:
            conversation_id = getattr(history[0], 'conversation_id', None)
        if not conversation_id:
            conversation_id = f"conv_{database_id}_{hash(question) % 100000}"

        # 1. 语义检索获取相关文档片段 (Requirements 6.1)
        search_results = await self._retrieve_context(
            question=question,
            database_id=database_id,
            use_mempalace=use_mempalace,
            mempalace_wing=mempalace_wing,
            mempalace_room=mempalace_room,
            file_ids=file_ids,
            conversation_id=conversation_id,
        )

        # 2. 检查是否有相关内容 (Requirements 6.5)
        if not search_results:
            return QAResponse(
                answer=EMPTY_KNOWLEDGE_BASE_RESPONSE, sources=[], graph_context=None
            )

        # 3. 构建上下文
        context = self._build_context(search_results)

        # 4. 构建消息列表（包含历史对话）(Requirements 6.6)
        messages = self._build_messages(
            question=question, context=context, history=history
        )

        # 5. 调用 LLM 生成答案 (Requirements 6.3)
        answer = await self.llm_client.chat(messages)

        # 6. 验证引用格式 (自反式 RAG)
        validation_warnings = self._validate_citations(answer, len(search_results))

        # 7. 将结果存入缓存（如果启用）
        if self._is_cache_enabled():
            try:
                # 将 SearchResult 转换为字典格式
                sources_dict = []
                for source in search_results:
                    source_dict = {
                        "chunk_id": source.chunk_id,
                        "file_id": source.file_id,
                        "content": source.content,
                        "score": source.score,
                        "metadata": source.metadata,
                        "file_metadata": source.file_metadata
                    }
                    sources_dict.append(source_dict)

                # 获取问题向量并存入缓存
                question_embedding = self._get_question_embedding(question)
                
                # 存入缓存
                self.cache_manager.set(
                    question=question,
                    answer=answer,
                    sources=sources_dict,
                    metadata={"database_id": database_id, "validation_warnings": validation_warnings},
                    embedding=question_embedding
                )
                logger.debug(f"Cache set for question: {question[:50]}...")
            except Exception as e:
                logger.warning(f"Cache storage failed, continuing without cache: {e}")

        # 8. 自动检测 Bad Case
        self._detect_and_create_bad_case(question, answer, search_results)

        # 9. 自动保存对话记忆
        self._save_conversation_memory(conversation_id, question, answer, database_id)

        # 10. 返回响应（包含来源标注）(Requirements 6.4)
        return QAResponse(
            answer=answer,
            sources=search_results,
            graph_context=None,
            validation_warnings=validation_warnings,
        )

    def _resolve_retrieval_limits(
        self, file_ids: Optional[List[str]] = None
    ) -> tuple[int, int]:
        """返回 (initial_top_k, rerank_top_k)。"""
        single_file = bool(file_ids and len(file_ids) == 1)
        if single_file:
            return settings.QA_SINGLE_FILE_INITIAL_TOP_K, settings.QA_SINGLE_FILE_RERANK_TOP_K
        return self.top_k, self.rerank_top_k

    async def _retrieve_context(
        self,
        question: str,
        database_id: str,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
        use_memory: bool = True,
    ) -> List[SearchResult]:
        """
        检索相关上下文

        流程：
        1. 检查向量缓存（如果启用）
        2. 语义检索获取相关文档片段
        3. 过滤和丰富检索结果
        4. 融合记忆检索结果（如果启用）

        Args:
            question: 用户问题
            database_id: 知识库ID
            use_mempalace: 是否使用记忆宫殿
            mempalace_wing: 记忆宫殿侧翼
            mempalace_room: 记忆宫殿房间
            file_ids: 文件ID列表
            conversation_id: 会话ID（用于记忆检索）
            use_memory: 是否使用记忆增强检索

        Returns:
            检索结果列表
        """
        try:
            # 在检索前检查向量缓存，更新统计信息
            # 注意：实际的embedding缓存使用由search_service内部处理
            # 这里仅用于统计和日志记录
            if settings.ENABLE_VECTOR_CACHE:
                try:
                    cache_manager = self.vector_cache_manager
                    if cache_manager.is_enabled():
                        cached_embedding = cache_manager.get_embedding(question)
                        if cached_embedding is not None:
                            self._vector_cache_hits += 1
                            logger.info(f"Vector cache hit for question: {question[:50]}...")
                        else:
                            self._vector_cache_misses += 1
                            logger.debug(f"Vector cache miss for question: {question[:50]}...")
                except Exception as e:
                    logger.warning(f"Vector cache check failed (non-critical): {e}")
                    # 缓存检查失败不影响正常流程，继续检索

            if use_mempalace:
                mp = get_mempalace_retrieval_service()
                status = mp.get_status()
                if settings.DEBUG:
                    print(
                        f"[QA] MemPalace mode=on available={status.available} "
                        f"wing={mempalace_wing} room={mempalace_room}"
                    )
                resolved_file_ids = list(file_ids or [])
                if not resolved_file_ids:
                    target_paper_key = detect_target_paper(question)
                    if target_paper_key:
                        resolved_file_ids = await resolve_file_ids_for_paper(
                            target_paper_key, database_id
                        )
                route_file_ids = resolved_file_ids if resolved_file_ids else file_ids
                initial_top_k, rerank_top_k = self._resolve_retrieval_limits(route_file_ids)
                mp_result = await mp.search(
                    query=question,
                    database_id=database_id,
                    top_k=rerank_top_k,
                    file_ids=route_file_ids,
                    wing=mempalace_wing,
                    room=mempalace_room,
                )
                return await filter_and_enrich_search_results(mp_result.results)

            filters = None
            resolved_file_ids = list(file_ids or [])
            target_paper_key = None
            if not resolved_file_ids:
                target_paper_key = detect_target_paper(question)
                if target_paper_key:
                    resolved_file_ids = await resolve_file_ids_for_paper(
                        target_paper_key, database_id
                    )

            if resolved_file_ids:
                filters = SearchFilter(file_ids=resolved_file_ids)

            route_file_ids = resolved_file_ids if resolved_file_ids else file_ids
            initial_top_k, rerank_top_k = self._resolve_retrieval_limits(route_file_ids)
            bibliography = is_bibliography_question(question)
            single_file = bool(route_file_ids and len(route_file_ids) == 1)
            search_query = expand_bibliography_query(question)

            results = await self.search_service.search_with_rerank(
                query=search_query,
                database_id=database_id,
                top_k=rerank_top_k,
                initial_top_k=initial_top_k,
                filters=filters,
                exclude_references=not bibliography,
            )

            if bibliography:
                merge_cap = rerank_top_k + 4 if single_file else rerank_top_k + 2
                secondary = await self.search_service.search_with_rerank(
                    query="References bibliography 参考文献",
                    database_id=database_id,
                    top_k=merge_cap,
                    initial_top_k=initial_top_k,
                    filters=filters,
                    exclude_references=False,
                )
                results = merge_search_results(results, secondary, max_total=merge_cap)

            if settings.DEBUG:
                log_retrieval_diagnostics(
                    question,
                    initial_top_k,
                    rerank_top_k,
                    results,
                    bibliography=bibliography,
                    single_file=single_file,
                    paper_key=target_paper_key,
                )

            enriched = await filter_and_enrich_search_results(results)
            if not enriched and filters:
                fallback = await self.search_service.search_with_rerank(
                    query=search_query,
                    database_id=database_id,
                    top_k=rerank_top_k,
                    initial_top_k=initial_top_k,
                    filters=None,
                    exclude_references=not bibliography,
                )
                enriched = await filter_and_enrich_search_results(fallback)

            if (
                settings.QA_EXTERNAL_SEARCH_ENABLED
                and len(enriched) < settings.QA_EXTERNAL_SEARCH_MIN_LOCAL_HITS
            ):
                external_results = await self._search_external(
                    query=search_query, top_k=settings.QA_EXTERNAL_SEARCH_TOP_K
                )
                enriched.extend(external_results)

            if use_memory and settings.MEMORY_ENABLED:
                memory_enriched = await self._enrich_with_memory(
                    question=question,
                    search_results=enriched,
                    conversation_id=conversation_id,
                    database_id=database_id,
                    top_k=rerank_top_k,
                )
                enriched = memory_enriched

            return enriched

        except Exception as e:
            # 检索失败时返回空列表
            print(f"Context retrieval failed: {e}")
            return []

    async def _enrich_with_memory(
        self,
        question: str,
        search_results: List[SearchResult],
        conversation_id: Optional[str],
        database_id: str,
        top_k: int,
    ) -> List[SearchResult]:
        """
        使用记忆检索结果丰富检索结果

        Args:
            question: 用户问题
            search_results: 原始检索结果
            conversation_id: 会话ID
            database_id: 知识库ID
            top_k: 返回结果数量

        Returns:
            融合后的检索结果列表
        """
        try:
            memory_results = await self.memory_coordinator.unified_search(
                query=question,
                conversation_id=conversation_id,
                top_k=top_k,
                database_id=database_id,
                use_external_search=False,
            )

            if not memory_results:
                return search_results

            memory_search_results = []
            for entry in memory_results:
                file_metadata = None
                if entry.metadata:
                    file_metadata = FileMetadata(
                        file_id=entry.metadata.get("file_id", entry.id),
                        filename=entry.metadata.get("filename", "记忆"),
                        file_type=entry.metadata.get("file_type", "memory"),
                    )

                memory_result = SearchResult(
                    chunk_id=entry.id,
                    file_id=entry.conversation_id or entry.id,
                    content=entry.content,
                    score=entry.importance * 0.8,
                    metadata=None,
                    file_metadata=file_metadata,
                )
                memory_search_results.append(memory_result)

            merged = search_results + memory_search_results
            merged.sort(key=lambda x: x.score, reverse=True)

            logger.debug(
                f"Memory enrichment: added {len(memory_search_results)} memory entries, "
                f"total {len(merged)} results"
            )

            return merged[:top_k]

        except Exception as e:
            logger.warning(f"Memory enrichment failed: {e}")
            return search_results

    async def _retrieve_semantic_only(
        self,
        question: str,
        database_id: str,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """
        仅执行语义检索（不含结果丰富化），用于并行检索场景

        Args:
            question: 用户问题
            database_id: 知识库ID
            use_mempalace: 是否使用记忆宫殿
            mempalace_wing: 记忆宫殿侧翼
            mempalace_room: 记忆宫殿房间
            file_ids: 文件ID列表

        Returns:
            检索结果列表
        """
        try:
            if use_mempalace:
                mp = get_mempalace_retrieval_service()
                resolved_file_ids = list(file_ids or [])
                if not resolved_file_ids:
                    target_paper_key = detect_target_paper(question)
                    if target_paper_key:
                        resolved_file_ids = await resolve_file_ids_for_paper(
                            target_paper_key, database_id
                        )
                route_file_ids = resolved_file_ids if resolved_file_ids else file_ids
                _, rerank_top_k = self._resolve_retrieval_limits(route_file_ids)
                mp_result = await mp.search(
                    query=question,
                    database_id=database_id,
                    top_k=rerank_top_k,
                    file_ids=route_file_ids,
                    wing=mempalace_wing,
                    room=mempalace_room,
                )
                return mp_result.results

            filters = None
            resolved_file_ids = list(file_ids or [])
            if not resolved_file_ids:
                target_paper_key = detect_target_paper(question)
                if target_paper_key:
                    resolved_file_ids = await resolve_file_ids_for_paper(
                        target_paper_key, database_id
                    )

            if resolved_file_ids:
                filters = SearchFilter(file_ids=resolved_file_ids)

            route_file_ids = resolved_file_ids if resolved_file_ids else file_ids
            initial_top_k, rerank_top_k = self._resolve_retrieval_limits(route_file_ids)
            bibliography = is_bibliography_question(question)
            single_file = bool(route_file_ids and len(route_file_ids) == 1)
            search_query = expand_bibliography_query(question)

            results = await self.search_service.search_with_rerank(
                query=search_query,
                database_id=database_id,
                top_k=rerank_top_k,
                initial_top_k=initial_top_k,
                filters=filters,
                exclude_references=not bibliography,
            )

            if bibliography:
                merge_cap = rerank_top_k + 4 if single_file else rerank_top_k + 2
                secondary = await self.search_service.search_with_rerank(
                    query="References bibliography 参考文献",
                    database_id=database_id,
                    top_k=merge_cap,
                    initial_top_k=initial_top_k,
                    filters=filters,
                    exclude_references=False,
                )
                results = merge_search_results(results, secondary, max_total=merge_cap)

            return results

        except Exception as e:
            logger.warning(f"Semantic retrieval failed: {e}")
            return []

    async def _retrieve_graph_context(
        self,
        question: str,
        database_id: str,
        file_ids: Optional[List[str]] = None,
    ) -> List[RetrievalUnifiedSearchResult]:
        """
        执行图检索，返回 UnifiedSearchResult 格式列表，用于并行检索

        Args:
            question: 用户问题
            database_id: 知识库ID
            file_ids: 文件ID列表

        Returns:
            图检索结果列表（UnifiedSearchResult 格式）
        """
        try:
            graph_context = None

            if is_citation_path_question(question):
                from_q, to_q = extract_citation_path_endpoints(question)
                graph_context = await self._query_citation_path_context(from_q, to_q, question)
            elif is_cites_check_question(question):
                src_q, tgt_q = extract_cites_check_endpoints(question)
                graph_context = await self._query_cites_check_context(src_q, tgt_q, question)
            elif extract_cited_paper_query(question):
                cited_q = extract_cited_paper_query(question)
                graph_context = await self._query_paper_citations_context(cited_q, question)
            elif is_bibliography_question(question) and file_ids and len(file_ids) == 1:
                graph_context = await self._query_file_graph_context(file_ids[0])
            else:
                entity_names = await self.knowledge_service.extract_entities_from_query(question)
                if entity_names:
                    graph_context = await self._query_graph_context(
                        entity_names, file_ids=file_ids
                    )

            if graph_context:
                return graph_result_to_unified(graph_context, question)
            return []

        except Exception as e:
            logger.warning(f"Graph retrieval failed: {e}")
            return []

    async def _retrieve_context_parallel(
        self,
        question: str,
        database_id: str,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
        use_graph: bool = True,
        timeout: float = 30.0,
    ) -> tuple[List[SearchResult], Optional[Dict[str, Any]], Dict[str, Any]]:
        """
        并行检索上下文（语义检索 + 图检索并行执行）

        Args:
            question: 用户问题
            database_id: 知识库ID
            use_mempalace: 是否使用记忆宫殿
            mempalace_wing: 记忆宫殿侧翼
            mempalace_room: 记忆宫殿房间
            file_ids: 文件ID列表
            use_graph: 是否使用图检索
            timeout: 单个检索超时时间（秒）

        Returns:
            (检索结果列表, 图谱上下文, 性能统计信息)
        """
        import time

        stats: Dict[str, Any] = {
            "parallel_enabled": use_graph,
            "total_time": 0.0,
        }

        total_start = time.time()

        if settings.ENABLE_VECTOR_CACHE:
            try:
                cache_manager = self.vector_cache_manager
                if cache_manager.is_enabled():
                    cached_embedding = cache_manager.get_embedding(question)
                    if cached_embedding is not None:
                        self._vector_cache_hits += 1
                    else:
                        self._vector_cache_misses += 1
            except Exception as e:
                logger.warning(f"Vector cache check failed (non-critical): {e}")

        if not use_graph:
            search_results = await self._retrieve_context(
                question=question,
                database_id=database_id,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
                file_ids=file_ids,
            )
            stats["total_time"] = time.time() - total_start
            return search_results, None, stats

        async def semantic_fn():
            return await self._retrieve_semantic_only(
                question=question,
                database_id=database_id,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
                file_ids=file_ids,
            )

        async def graph_fn():
            return await self._retrieve_graph_context(
                question=question,
                database_id=database_id,
                file_ids=file_ids,
            )

        fused_results, retrieval_stats = await async_fuse_retrieval_parallel(
            query=question,
            semantic_retrieval_fn=semantic_fn,
            graph_retrieval_fn=graph_fn,
            top_k=self.rerank_top_k,
            timeout=timeout,
            enable_parallel_rerank=False,
            enrichment_fn=filter_and_enrich_search_results,
        )

        graph_context = None
        if retrieval_stats.get("graph_success", False) and retrieval_stats.get("graph_count", 0) > 0:
            try:
                if is_citation_path_question(question):
                    from_q, to_q = extract_citation_path_endpoints(question)
                    graph_context = await self._query_citation_path_context(from_q, to_q, question)
                elif is_cites_check_question(question):
                    src_q, tgt_q = extract_cites_check_endpoints(question)
                    graph_context = await self._query_cites_check_context(src_q, tgt_q, question)
                elif extract_cited_paper_query(question):
                    cited_q = extract_cited_paper_query(question)
                    graph_context = await self._query_paper_citations_context(cited_q, question)
            except Exception:
                pass

        stats.update(retrieval_stats)
        stats["total_time"] = time.time() - total_start

        if not fused_results:
            fallback_results = await self._retrieve_context(
                question=question,
                database_id=database_id,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
                file_ids=file_ids,
            )
            return fallback_results, graph_context, stats

        if (
            settings.QA_EXTERNAL_SEARCH_ENABLED
            and len(fused_results) < settings.QA_EXTERNAL_SEARCH_MIN_LOCAL_HITS
        ):
            search_query = expand_bibliography_query(question)
            external_results = await self._search_external(
                query=search_query, top_k=settings.QA_EXTERNAL_SEARCH_TOP_K
            )
            fused_results.extend(external_results)

        return fused_results, graph_context, stats

    async def _search_external(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[SearchResult]:
        """
        外部搜索：当本地知识库不足时，调用 Zhuai 学术搜索获取补充上下文

        Args:
            query: 搜索查询词
            top_k: 返回结果数量

        Returns:
            外部搜索结果列表（已转换为 SearchResult 格式）
        """
        try:
            zhuai = get_zhuai_service()
            if not zhuai.is_available():
                if settings.DEBUG:
                    print("[QA] Zhuai not available, skipping external search")
                return []

            papers = await zhuai.search(query=query, max_results=top_k)

            external_results = []
            for idx, paper in enumerate(papers[:top_k], 1):
                title = paper.get("title", "")
                authors = paper.get("authors", "")
                abstract = paper.get("abstract", "") or ""
                source = paper.get("source", "external")

                content = f"标题: {title}\n作者: {authors}\n摘要: {abstract}"
                if len(content) > 2000:
                    content = content[:2000] + "..."

                external_results.append(
                    SearchResult(
                        chunk_id=f"external_{idx}_{hash(query) % 10000}",
                        file_id=f"external_{idx}",
                        content=content,
                        score=0.7 + (0.1 / idx),
                        metadata=None,
                        file_metadata={
                            "filename": title[:100] or "external_paper",
                            "source": source,
                            "is_external": True,
                        },
                    )
                )

            if settings.DEBUG:
                print(f"[QA] External search returned {len(external_results)} papers")

            return external_results

        except Exception as e:
            if settings.DEBUG:
                print(f"[QA] External search failed: {e}")
            return []

    def _validate_citations(
        self,
        answer: str,
        num_sources: int,
    ) -> List[str]:
        """
        规则验证：检查答案中引用的文档编号是否与实际检索结果对应

        Args:
            answer: LLM 生成的答案
            num_sources: 实际检索到的文档数量

        Returns:
            验证警告列表
        """
        if not settings.QA_VALIDATION_ENABLED:
            return []

        warnings = []

        import re
        cited_refs = set()
        for match in re.finditer(r"[（(]?文档(\d+)[）)]?", answer):
            cited_refs.add(int(match.group(1)))

        if cited_refs:
            for ref_num in cited_refs:
                if ref_num < 1 or ref_num > num_sources:
                    warnings.append(
                        f"答案引用了文档{ref_num}，但实际检索结果只有{num_sources}个文档"
                    )

            unused_refs = set(range(1, num_sources + 1)) - cited_refs
            if len(unused_refs) > max(1, num_sources // 2):
                warnings.append(
                    f"答案未引用 {len(unused_refs)} 个检索到的文档（文档{', '.join(map(str, sorted(unused_refs)))}）"
                )

        if not cited_refs and num_sources > 0:
            warnings.append("答案未引用任何参考文档，请检查回答是否基于检索内容")

        return warnings

    def _build_context(self, search_results: List[SearchResult]) -> str:
        """
        构建上下文文本

        Args:
            search_results: 检索结果

        Returns:
            格式化的上下文文本
        """
        context_parts = []

        for i, result in enumerate(search_results, 1):
            filename = "未知文件"
            paper_title = None
            is_external = False
            if result.metadata:
                paper_title = result.metadata.paper_title
            if result.file_metadata:
                filename = result.file_metadata.filename or result.file_id
                is_external = getattr(result.file_metadata, "is_external", False) if result.file_metadata else False

            source_label = (
                f"{paper_title} ({filename})" if paper_title else filename
            )
            external_mark = " [外部搜索]" if is_external else ""
            context_parts.append(f"[文档{i}] 来源: {source_label}{external_mark}\n{result.content}")

        return "\n\n".join(context_parts)

    def _build_messages(
        self,
        question: str,
        context: str,
        history: List[ChatMessage] = None,
        system_prompt: str = None,
        user_prompt_template: str = None,
    ) -> List[Dict[str, str]]:
        """
        构建 LLM 消息列表

        Args:
            question: 用户问题
            context: 上下文内容
            history: 对话历史
            system_prompt: 系统提示词
            user_prompt_template: 用户提示词模板

        Returns:
            消息列表
        """
        messages = []

        # 系统提示
        messages.append(
            {"role": "system", "content": system_prompt or RAG_SYSTEM_PROMPT}
        )

        # 添加历史对话 (Requirements 6.6)
        if history:
            for msg in history[-6:]:  # 只保留最近6轮对话
                messages.append(msg.to_dict())

        # 用户问题（包含上下文）
        template = user_prompt_template or RAG_USER_PROMPT_TEMPLATE
        user_content = template.format(context=context, question=question)

        messages.append({"role": "user", "content": user_content})

        return messages

    async def _query_citation_path_context(
        self, from_query: str, to_query: str, question: str
    ) -> Dict[str, Any]:
        from_q = (from_query or "").strip()
        to_q = (to_query or "").strip()
        if not from_q or not to_q:
            return {
                "nodes": [],
                "edges": [],
                "meta": {
                    "mode": "citation_path",
                    "question": question,
                    "from": from_q,
                    "to": to_q,
                    "path": [],
                    "path_display": "",
                    "found": False,
                    "message": (
                        "未能从问题中识别引用路径的起点与终点论文；"
                        "请使用「从 A 到 B 的引用路径」或 "
                        "「from A to B citation path」格式提问"
                    ),
                    "graph_backend": type(self.knowledge_service.graph_client).__name__,
                },
            }
        result = await self.knowledge_service.query_citation_path(from_q, to_q)
        nodes = result.get("nodes") or []
        raw_path = result.get("path") or []
        node_by_name = {
            (node.get("name") or "").strip(): node for node in nodes if node.get("name")
        }
        path = []
        for name in raw_path:
            node = node_by_name.get(name.strip(), {})
            props = node.get("properties") or {}
            if isinstance(props, str):
                props = {}
            path.append(
                format_paper_display(
                    name,
                    props.get("paper_key") or paper_key_from_name(name),
                    props.get("full_title", ""),
                )
            )
        edges = []
        if len(path) >= 2:
            for i in range(len(path) - 1):
                edges.append(
                    {
                        "source": path[i + 1],
                        "target": path[i],
                        "type": "cites",
                    }
                )
        if path:
            path_message = " -> ".join(path)
        else:
            path_message = (
                f"抽取图中未找到从 {from_q} 到 {to_q} 的引用路径"
            )
        return {
            "nodes": nodes,
            "edges": edges,
            "meta": {
                "mode": "citation_path",
                "question": question,
                "from": from_q,
                "to": to_q,
                "path": path,
                "path_display": path_message,
                "found": bool(path),
                "message": path_message if path else result.get("message"),
                "graph_backend": type(self.knowledge_service.graph_client).__name__,
            },
        }

    async def _query_cites_check_context(
        self, source_query: str, target_query: str, question: str
    ) -> Dict[str, Any]:
        result = await self.knowledge_service.query_paper_cites_target(
            source_query, target_query
        )
        source = result.get("source")
        target = result.get("target")
        edges = []
        if result.get("cites") and source and target:
            edges.append(
                {
                    "source": source.get("name"),
                    "target": target.get("name"),
                    "type": "cites",
                }
            )
        nodes = [n for n in [source, target] if n]
        cites_value = bool(result.get("cites", False))
        return {
            "nodes": nodes,
            "edges": edges,
            "meta": {
                "mode": "cites_check",
                "question": question,
                "source_query": source_query,
                "target_query": target_query,
                "cites": cites_value,
                "cites_label": "是" if cites_value else "否",
                "graph_backend": type(self.knowledge_service.graph_client).__name__,
            },
        }

    async def _query_paper_citations_context(
        self, paper_query: str, question: str
    ) -> Dict[str, Any]:
        result = await self.knowledge_service.query_paper_citations(paper_query)
        paper = result.get("paper")
        citations = result.get("citations") or []
        citation_titles = filter_paper_citation_titles(
            [c.get("name", "") for c in citations]
        )
        filtered_citations = []
        for cite in citations:
            canonical = format_paper_display(
                cite.get("name", ""),
                cite.get("paper_key", ""),
                (cite.get("properties") or {}).get("full_title", "")
                if isinstance(cite.get("properties"), dict)
                else "",
            )
            if canonical in citation_titles:
                filtered_citations.append(
                    {
                        "name": canonical,
                        "entity_type": "paper",
                        "paper_key": cite.get("paper_key"),
                    }
                )
        edges = []
        if paper:
            for cite in filtered_citations:
                edges.append(
                    {
                        "source": paper.get("name"),
                        "target": cite.get("name"),
                        "type": "cites",
                    }
                )
        nodes = [paper] if paper else []
        nodes.extend(filtered_citations)
        return {
            "nodes": nodes,
            "edges": edges,
            "meta": {
                "mode": "paper_citations",
                "question": question,
                "paper_query": paper_query,
                "citation_count": len(citation_titles),
                "citation_titles": citation_titles,
                "graph_backend": type(self.knowledge_service.graph_client).__name__,
            },
        }

    # ==================== 知识图谱增强问答 ====================

    async def graph_qa(
        self,
        question: str,
        database_id: str,
        file_ids: Optional[List[str]] = None,
    ) -> QAResponse:
        """
        基于知识图谱的增强问答

        流程:
        1. 检查缓存（如果启用）
        2. 从问题中提取实体
        3. 在知识图谱中进行实体链接和子图召回 (Requirements 6.2)
        4. 结合语义检索结果
        5. 调用 LLM 生成答案
        6. 将结果存入缓存（如果启用）

        Args:
            question: 用户问题
            database_id: 知识库ID

        Returns:
            问答响应
        """
        if not question or not question.strip():
            raise QAError("问题不能为空")

        if not database_id:
            raise QAError("知识库ID不能为空")

        # 0. 检查缓存（如果启用）
        if self._is_cache_enabled():
            try:
                # 先尝试精确匹配
                cached_entry = self.cache_manager.get(question)
                if cached_entry:
                    logger.info(f"Cache hit for graph question: {question[:50]}...")
                    self._cache_hits += 1

                    # 从缓存中恢复答案和来源
                    cached_sources = []
                    for source_data in cached_entry.sources:
                        cached_sources.append(SearchResult(
                            chunk_id=source_data.get("chunk_id", ""),
                            file_id=source_data.get("file_id", ""),
                            content=source_data.get("content", ""),
                            score=source_data.get("score", 0.0),
                            metadata=source_data.get("metadata"),
                            file_metadata=source_data.get("file_metadata")
                        ))

                    # 恢复 graph_context
                    graph_context = cached_entry.metadata.get("graph_context") if cached_entry.metadata else None

                    return QAResponse(
                        answer=cached_entry.answer,
                        sources=cached_sources,
                        graph_context=graph_context,
                        validation_warnings=[]
                    )
                else:
                    logger.debug(f"Cache miss for graph question: {question[:50]}...")
                    self._cache_misses += 1
                
                # 精确匹配失败，尝试相似匹配
                question_embedding = self._get_question_embedding(question)
                if question_embedding:
                    similar_entry = self.cache_manager.find_similar(
                        question=question,
                        embedding=question_embedding,
                        threshold=self.cache_manager.similarity_threshold
                    )
                    if similar_entry:
                        logger.info(f"Similar cache hit for graph question: {question[:50]}... (matched: {similar_entry.question[:50]}...)")
                        self._similar_hits += 1

                        # 从缓存中恢复答案和来源
                        cached_sources = []
                        for source_data in similar_entry.sources:
                            cached_sources.append(SearchResult(
                                chunk_id=source_data.get("chunk_id", ""),
                                file_id=source_data.get("file_id", ""),
                                content=source_data.get("content", ""),
                                score=source_data.get("score", 0.0),
                                metadata=source_data.get("metadata"),
                                file_metadata=source_data.get("file_metadata")
                            ))

                        # 恢复 graph_context
                        graph_context = similar_entry.metadata.get("graph_context") if similar_entry.metadata else None

                        return QAResponse(
                            answer=similar_entry.answer,
                            sources=cached_sources,
                            graph_context=graph_context,
                            validation_warnings=[]
                        )
            except Exception as e:
                logger.warning(f"Cache query failed for graph QA, continuing without cache: {e}")
                self._cache_misses += 1

        # 1. 查询知识图谱子图 (Requirements 6.2)
        graph_context = None
        entity_names: List[str] = []

        if is_citation_path_question(question):
            from_q, to_q = extract_citation_path_endpoints(question)
            graph_context = await self._query_citation_path_context(from_q, to_q, question)
        elif is_cites_check_question(question):
            src_q, tgt_q = extract_cites_check_endpoints(question)
            graph_context = await self._query_cites_check_context(src_q, tgt_q, question)
        elif extract_cited_paper_query(question):
            cited_q = extract_cited_paper_query(question)
            graph_context = await self._query_paper_citations_context(cited_q, question)
        elif is_bibliography_question(question) and file_ids and len(file_ids) == 1:
            graph_context = await self._query_file_graph_context(file_ids[0])
        else:
            entity_names = await self.knowledge_service.extract_entities_from_query(
                question
            )
            if entity_names:
                graph_context = await self._query_graph_context(
                    entity_names, file_ids=file_ids
                )
            elif settings.DEBUG:
                graph_context = {
                    "nodes": [],
                    "edges": [],
                    "meta": {
                        "entity_names": [],
                        "graph_backend": type(
                            self.knowledge_service.graph_client
                        ).__name__,
                    },
                }

        # 2. 语义检索获取相关文档
        search_results = await self._retrieve_context(
            question, database_id, file_ids=file_ids
        )

        # 3. 检查是否有相关内容 (Requirements 6.5)
        if not search_results and not graph_context:
            return QAResponse(
                answer=EMPTY_KNOWLEDGE_BASE_RESPONSE, sources=[], graph_context=None
            )

        # 4. 构建上下文
        doc_context = self._build_context(search_results) if search_results else ""
        graph_context_str = (
            self._format_graph_context(graph_context) if graph_context else ""
        )

        # 5. 构建消息
        messages = self._build_graph_qa_messages(
            question=question,
            doc_context=doc_context,
            graph_context=graph_context_str,
            graph_context_obj=graph_context,
        )

        # 6. 调用 LLM 生成答案
        answer = await self.llm_client.chat(messages)

        graph_nodes_count = len(graph_context.get("nodes", [])) if graph_context else 0
        graph_edges_count = len(graph_context.get("edges", [])) if graph_context else 0
        doc_chunks_count = len(search_results) if search_results else 0
        if graph_nodes_count or graph_edges_count:
            source_note = f"信息来源：知识图谱（{graph_nodes_count} 实体 / {graph_edges_count} 关系）"
            if doc_chunks_count:
                source_note += f" + 文档检索（{doc_chunks_count} 片段）"
        else:
            source_note = "信息来源：文档检索"
            if doc_chunks_count:
                source_note += f"（{doc_chunks_count} 片段）"

        if settings.DEBUG:
            backend_name = type(self.knowledge_service.graph_client).__name__
            extracted = "、".join(entity_names[:5]) if entity_names else "无"
            source_note += f"｜GraphBackend={backend_name}｜提取实体={extracted}"

        answer = f"{answer}\n\n{source_note}"

        # 7. 将结果存入缓存（如果启用）
        if self._is_cache_enabled():
            try:
                # 将 SearchResult 转换为字典格式
                sources_dict = []
                for source in search_results:
                    source_dict = {
                        "chunk_id": source.chunk_id,
                        "file_id": source.file_id,
                        "content": source.content,
                        "score": source.score,
                        "metadata": source.metadata,
                        "file_metadata": source.file_metadata
                    }
                    sources_dict.append(source_dict)

                # 获取问题向量并存入缓存
                question_embedding = self._get_question_embedding(question)
                
                # 存入缓存（包含 graph_context）
                self.cache_manager.set(
                    question=question,
                    answer=answer,
                    sources=sources_dict,
                    metadata={
                        "database_id": database_id,
                        "graph_context": graph_context,
                        "entity_names": entity_names
                    },
                    embedding=question_embedding
                )
                logger.debug(f"Cache set for graph question: {question[:50]}...")
            except Exception as e:
                logger.warning(f"Cache storage failed for graph QA, continuing without cache: {e}")

        # 自动检测 Bad Case
        self._detect_and_create_bad_case(question, answer, search_results)

        return QAResponse(
            answer=answer, sources=search_results, graph_context=graph_context
        )

    async def graph_qa_parallel(
        self,
        question: str,
        database_id: str,
        file_ids: Optional[List[str]] = None,
        timeout: float = 30.0,
    ) -> tuple[QAResponse, Dict[str, Any]]:
        """
        基于知识图谱的增强问答（并行检索版本）

        使用并行检索同时执行图检索和语义检索，提高检索速度。

        Args:
            question: 用户问题
            database_id: 知识库ID
            file_ids: 文件ID列表
            timeout: 单个检索超时时间（秒）

        Returns:
            (问答响应, 性能统计信息)
        """
        import time

        stats: Dict[str, Any] = {
            "method": "graph_qa_parallel",
            "total_time": 0.0,
        }

        total_start = time.time()

        if not question or not question.strip():
            raise QAError("问题不能为空")

        if not database_id:
            raise QAError("知识库ID不能为空")

        if self._is_cache_enabled():
            try:
                cached_entry = self.cache_manager.get(question)
                if cached_entry:
                    logger.info(f"Cache hit for graph question (parallel): {question[:50]}...")
                    self._cache_hits += 1

                    cached_sources = []
                    for source_data in cached_entry.sources:
                        cached_sources.append(SearchResult(
                            chunk_id=source_data.get("chunk_id", ""),
                            file_id=source_data.get("file_id", ""),
                            content=source_data.get("content", ""),
                            score=source_data.get("score", 0.0),
                            metadata=source_data.get("metadata"),
                            file_metadata=source_data.get("file_metadata")
                        ))

                    graph_context = cached_entry.metadata.get("graph_context") if cached_entry.metadata else None

                    stats["cache_hit"] = True
                    stats["total_time"] = time.time() - total_start
                    return QAResponse(
                        answer=cached_entry.answer,
                        sources=cached_sources,
                        graph_context=graph_context,
                        validation_warnings=[]
                    ), stats
                else:
                    self._cache_misses += 1

                question_embedding = self._get_question_embedding(question)
                if question_embedding:
                    similar_entry = self.cache_manager.find_similar(
                        question=question,
                        embedding=question_embedding,
                        threshold=self.cache_manager.similarity_threshold
                    )
                    if similar_entry:
                        logger.info(f"Similar cache hit for graph question (parallel): {question[:50]}...")
                        self._similar_hits += 1

                        cached_sources = []
                        for source_data in similar_entry.sources:
                            cached_sources.append(SearchResult(
                                chunk_id=source_data.get("chunk_id", ""),
                                file_id=source_data.get("file_id", ""),
                                content=source_data.get("content", ""),
                                score=source_data.get("score", 0.0),
                                metadata=source_data.get("metadata"),
                                file_metadata=source_data.get("file_metadata")
                            ))

                        graph_context = similar_entry.metadata.get("graph_context") if similar_entry.metadata else None

                        stats["cache_hit"] = True
                        stats["similar_hit"] = True
                        stats["total_time"] = time.time() - total_start
                        return QAResponse(
                            answer=similar_entry.answer,
                            sources=cached_sources,
                            graph_context=graph_context,
                            validation_warnings=[]
                        ), stats
            except Exception as e:
                logger.warning(f"Cache query failed for graph QA (parallel): {e}")
                self._cache_misses += 1

        search_results, graph_context, retrieval_stats = await self._retrieve_context_parallel(
            question=question,
            database_id=database_id,
            file_ids=file_ids,
            use_graph=True,
            timeout=timeout,
        )

        stats["retrieval"] = retrieval_stats

        if not search_results and not graph_context:
            stats["total_time"] = time.time() - total_start
            return QAResponse(
                answer=EMPTY_KNOWLEDGE_BASE_RESPONSE, sources=[], graph_context=None
            ), stats

        doc_context = self._build_context(search_results) if search_results else ""
        graph_context_str = (
            self._format_graph_context(graph_context) if graph_context else ""
        )

        messages = self._build_graph_qa_messages(
            question=question,
            doc_context=doc_context,
            graph_context=graph_context_str,
            graph_context_obj=graph_context,
        )

        llm_start = time.time()
        answer = await self.llm_client.chat(messages)
        stats["llm_time"] = time.time() - llm_start

        graph_nodes_count = len(graph_context.get("nodes", [])) if graph_context else 0
        graph_edges_count = len(graph_context.get("edges", [])) if graph_context else 0
        doc_chunks_count = len(search_results) if search_results else 0
        if graph_nodes_count or graph_edges_count:
            source_note = f"信息来源：知识图谱（{graph_nodes_count} 实体 / {graph_edges_count} 关系）"
            if doc_chunks_count:
                source_note += f" + 文档检索（{doc_chunks_count} 片段）"
        else:
            source_note = "信息来源：文档检索"
            if doc_chunks_count:
                source_note += f"（{doc_chunks_count} 片段）"

        if settings.DEBUG:
            backend_name = type(self.knowledge_service.graph_client).__name__
            source_note += f"｜GraphBackend={backend_name}"

        answer = f"{answer}\n\n{source_note}"

        if self._is_cache_enabled():
            try:
                sources_dict = []
                for source in search_results:
                    source_dict = {
                        "chunk_id": source.chunk_id,
                        "file_id": source.file_id,
                        "content": source.content,
                        "score": source.score,
                        "metadata": source.metadata,
                        "file_metadata": source.file_metadata
                    }
                    sources_dict.append(source_dict)

                question_embedding = self._get_question_embedding(question)

                self.cache_manager.set(
                    question=question,
                    answer=answer,
                    sources=sources_dict,
                    metadata={
                        "database_id": database_id,
                        "graph_context": graph_context,
                    },
                    embedding=question_embedding
                )
            except Exception as e:
                logger.warning(f"Cache storage failed for graph QA (parallel): {e}")

        self._detect_and_create_bad_case(question, answer, search_results)

        stats["total_time"] = time.time() - total_start

        return QAResponse(
            answer=answer, sources=search_results, graph_context=graph_context
        ), stats

    async def _query_file_graph_context(
        self, file_id: str, limit: int = 50
    ) -> Optional[Dict[str, Any]]:
        """参考文献等场景：按文件拉取实体子图，避免从问题误抽实体。"""
        try:
            subgraph = await self.knowledge_service.query_subgraph_by_file_id(
                file_id, limit=limit
            )
        except Exception as e:
            print(f"File graph query failed for {file_id}: {e}")
            subgraph = {"nodes": [], "edges": []}

        nodes = subgraph.get("nodes", [])
        if not nodes:
            if settings.DEBUG:
                return {
                    "nodes": [],
                    "edges": [],
                    "meta": {
                        "mode": "file_subgraph",
                        "file_id": file_id,
                        "graph_backend": type(
                            self.knowledge_service.graph_client
                        ).__name__,
                    },
                }
            return None

        if settings.DEBUG:
            subgraph = {
                **subgraph,
                "meta": {
                    "mode": "file_subgraph",
                    "file_id": file_id,
                    "graph_backend": type(self.knowledge_service.graph_client).__name__,
                },
            }
        return subgraph

    async def _query_graph_context(
        self,
        entity_names: List[str],
        depth: int = 2,
        file_ids: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        查询知识图谱上下文

        Args:
            entity_names: 实体名称列表
            depth: 查询深度

        Returns:
            图谱上下文
        """
        all_nodes = []
        all_edges = []

        # 先做实体链接，提升匹配准确性
        linked = await self.knowledge_service.link_entities(
            "，".join(entity_names), file_ids=file_ids
        )
        linked_names = [e.name for e in linked] if linked else []
        candidates: List[str] = []
        for name in linked_names + entity_names:
            name = (name or "").strip()
            if name and name not in candidates:
                candidates.append(name)

        for name in candidates[:3]:  # 限制查询实体数量
            try:
                subgraph = await self.knowledge_service.query_subgraph(
                    entity_name=name, depth=depth, file_ids=file_ids
                )

                if subgraph:
                    all_nodes.extend(subgraph.get("nodes", []))
                    all_edges.extend(subgraph.get("edges", []))
            except Exception as e:
                print(f"Graph query failed for entity {name}: {e}")
                continue

        if not all_nodes:
            if settings.DEBUG:
                return {
                    "nodes": [],
                    "edges": [],
                    "meta": {
                        "entity_names": entity_names,
                        "candidates": candidates[:10],
                        "graph_backend": type(
                            self.knowledge_service.graph_client
                        ).__name__,
                    },
                }
            return None

        # 去重
        seen_nodes = set()
        unique_nodes = []
        for node in all_nodes:
            node_id = node.get("entity_id") or node.get("name")
            if node_id not in seen_nodes:
                seen_nodes.add(node_id)
                unique_nodes.append(node)

        id_to_name: Dict[str, str] = {}
        for node in unique_nodes:
            entity_id = node.get("entity_id")
            name = node.get("name")
            if entity_id and name:
                id_to_name[entity_id] = name

        seen_edges = set()
        unique_edges = []
        for edge in all_edges:
            source = edge.get("source") or edge.get("source_id") or edge.get("sourceId")
            target = edge.get("target") or edge.get("target_id") or edge.get("targetId")
            relation = edge.get("type") or "related"
            if source in id_to_name:
                source = id_to_name[source]
            if target in id_to_name:
                target = id_to_name[target]
            if not source or not target:
                continue
            key = (str(source), str(target), str(relation))
            if key in seen_edges:
                continue
            seen_edges.add(key)
            unique_edges.append({"source": source, "target": target, "type": relation})

        result: Dict[str, Any] = {"nodes": unique_nodes, "edges": unique_edges}
        if settings.DEBUG:
            result["meta"] = {
                "entity_names": entity_names,
                "candidates": candidates[:10],
                "graph_backend": type(self.knowledge_service.graph_client).__name__,
            }
        return result

    def _format_graph_context(self, graph_context: Dict[str, Any]) -> str:
        """
        格式化知识图谱上下文为文本

        Args:
            graph_context: 图谱上下文

        Returns:
            格式化的文本
        """
        if not graph_context:
            return ""

        parts = []

        # 格式化节点
        nodes = graph_context.get("nodes", [])
        if nodes:
            parts.append("实体信息：")
            for node in nodes[:10]:  # 限制数量
                name = node.get("name", "未知")
                entity_type = (
                    node.get("type")
                    or node.get("entity_type")
                    or node.get("entityType")
                    or "未知类型"
                )
                parts.append(f"- {name} ({entity_type})")

        # 格式化边
        edges = graph_context.get("edges", [])
        if edges:
            parts.append("\n关系信息：")
            for edge in edges[:20]:
                source = edge.get("source", "未知")
                target = edge.get("target", "未知")
                relation = edge.get("type", "相关")
                parts.append(f"- {source} --[{relation}]--> {target}")

        meta = graph_context.get("meta") or {}
        if meta.get("mode") == "citation_path":
            path_display = meta.get("path_display") or ""
            if path_display:
                parts.append(f"\n引用路径（图结果）：{path_display}")
            else:
                parts.append(
                    f"\n引用路径：{meta.get('message') or '抽取图中未找到路径'}"
                )
        elif meta.get("mode") == "cites_check":
            parts.append(
                f"\n引用检查结果（图结果）：{meta.get('cites_label') or ('是' if meta.get('cites') else '否')}"
            )
        elif meta.get("mode") == "paper_citations":
            titles = meta.get("citation_titles") or []
            parts.append(f"\n引用数量（图结果）：{meta.get('citation_count', 0)}")
            if titles:
                parts.append("引用文献列表（须完整照抄）：")
                for title in titles:
                    parts.append(f"- {title}")

        return "\n".join(parts)

    def _build_graph_qa_messages(
        self,
        question: str,
        doc_context: str,
        graph_context: str,
        graph_context_obj: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, str]]:
        """
        构建知识图谱问答的消息列表

        Args:
            question: 用户问题
            doc_context: 文档上下文
            graph_context: 图谱上下文
            graph_context_obj: 原始图谱上下文对象（用于模式化 prompt）

        Returns:
            消息列表
        """
        system_prompt = GRAPH_QA_SYSTEM_PROMPT
        meta = (graph_context_obj or {}).get("meta") or {}
        mode = meta.get("mode")
        if mode == "paper_citations":
            system_prompt = f"{GRAPH_QA_SYSTEM_PROMPT}\n\n{GRAPH_QA_CITES_LIST_PROMPT}"
        elif mode == "cites_check":
            system_prompt = f"{GRAPH_QA_SYSTEM_PROMPT}\n\n{GRAPH_QA_CITES_CHECK_PROMPT}"
        elif mode == "citation_path":
            system_prompt = f"{GRAPH_QA_SYSTEM_PROMPT}\n\n{GRAPH_QA_CITATION_PATH_PROMPT}"

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": GRAPH_QA_USER_PROMPT_TEMPLATE.format(
                    graph_context=graph_context or "无相关知识图谱信息",
                    context=doc_context or "无相关文档内容",
                    question=question,
                ),
            },
        ]

        return messages

    # ==================== 空知识库处理 ====================

    def is_empty_response(self, response: QAResponse) -> bool:
        """
        检查是否为空知识库响应

        Args:
            response: 问答响应

        Returns:
            是否为空响应
        """
        return (
            not response.sources
            and not response.graph_context
            and response.answer == EMPTY_KNOWLEDGE_BASE_RESPONSE
        )

    # ==================== 多轮对话 ====================

    def get_conversation_history(self, conversation_id: str) -> List[ChatMessage]:
        """
        获取对话历史

        Args:
            conversation_id: 对话ID

        Returns:
            对话历史列表
        """
        return self._conversation_history.get(conversation_id, [])

    def add_to_history(self, conversation_id: str, message: ChatMessage):
        """
        添加消息到对话历史

        Args:
            conversation_id: 对话ID
            message: 消息
        """
        if conversation_id not in self._conversation_history:
            self._conversation_history[conversation_id] = []

        self._conversation_history[conversation_id].append(message)

        # 限制历史长度
        if len(self._conversation_history[conversation_id]) > 20:
            self._conversation_history[conversation_id] = self._conversation_history[
                conversation_id
            ][-20:]

    def clear_history(self, conversation_id: str):
        """
        清除对话历史

        Args:
            conversation_id: 对话ID
        """
        if conversation_id in self._conversation_history:
            del self._conversation_history[conversation_id]

    async def chat_with_history(
        self,
        question: str,
        database_id: str,
        conversation_id: str,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
    ) -> QAResponse:
        """
        带历史记录的对话

        Args:
            question: 用户问题
            database_id: 知识库ID
            conversation_id: 对话ID

        Returns:
            问答响应
        """
        # 获取历史
        history = self.get_conversation_history(conversation_id)

        # 添加用户消息到历史
        user_message = ChatMessage(role="user", content=question)
        self.add_to_history(conversation_id, user_message)

        # 执行问答
        response = await self.chat(
            question=question,
            database_id=database_id,
            history=history,
            use_mempalace=use_mempalace,
            mempalace_wing=mempalace_wing,
            mempalace_room=mempalace_room,
            file_ids=file_ids,
        )

        # 添加助手回复到历史
        assistant_message = ChatMessage(role="assistant", content=response.answer)
        self.add_to_history(conversation_id, assistant_message)

        return response

    # ==================== 流式问答 ====================

    async def chat_stream(
        self,
        question: str,
        database_id: str,
        history: List[ChatMessage] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        流式 RAG 问答

        Args:
            question: 用户问题
            database_id: 知识库ID
            history: 对话历史

        Yields:
            结构化事件字典
        """
        if not question or not question.strip():
            yield {"type": "content", "content": "问题不能为空"}
            yield {"type": "end", "sources": [], "graph_context": None}
            return

        # 1. 检索上下文
        search_results = await self._retrieve_context(
            question=question,
            database_id=database_id,
            use_mempalace=use_mempalace,
            mempalace_wing=mempalace_wing,
            mempalace_room=mempalace_room,
            file_ids=file_ids,
        )

        # 2. 检查是否有相关内容
        if not search_results:
            yield {"type": "content", "content": EMPTY_KNOWLEDGE_BASE_RESPONSE}
            yield {"type": "end", "sources": [], "graph_context": None}
            return

        # 3. 构建上下文和消息
        context = self._build_context(search_results)
        messages = self._build_messages(
            question=question, context=context, history=history
        )

        # 4. 流式调用 LLM
        async for chunk in self.llm_client.chat_stream(messages):
            yield {"type": "content", "content": chunk}

        # 5. 构建 SourceCitation 格式的来源列表
        sources = []
        for i, source in enumerate(search_results):
            filename = "未知文件"
            file_type = ""
            if source.file_metadata:
                filename = source.file_metadata.filename or source.file_id
                file_type = source.file_metadata.file_type or ""

            paper_title = None
            page_number = None
            section_title = None
            chunk_index = None
            if source.metadata:
                paper_title = getattr(source.metadata, "paper_title", None)
                page_number = getattr(source.metadata, "page_number", None)
                section_title = getattr(source.metadata, "section_title", None)
                chunk_index = getattr(source.metadata, "chunk_index", None)

            sources.append(
                {
                    "index": i + 1,
                    "file_id": source.file_id,
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_id": source.chunk_id,
                    "score": source.score,
                    "content_preview": build_snippet_preview(
                        source.content or "",
                        query=question,
                        max_length=settings.QA_CONTENT_PREVIEW_LENGTH,
                    ),
                    "paper_title": paper_title,
                    "page_number": page_number,
                    "section_title": section_title,
                    "chunk_index": chunk_index,
                    "file_available": True,
                }
            )

        # 6. 返回结束事件（包含来源）
        yield {
            "type": "end",
            "sources": sources,
            "graph_context": None,
        }

    async def chat_stream_parallel(
        self,
        question: str,
        database_id: str,
        history: List[ChatMessage] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
        use_graph: bool = False,
        timeout: float = 30.0,
    ) -> AsyncGenerator[str, None]:
        """
        流式 RAG 问答（并行检索版本）

        使用并行检索提高检索速度。

        Args:
            question: 用户问题
            database_id: 知识库ID
            history: 对话历史
            use_mempalace: 是否使用记忆宫殿
            mempalace_wing: 记忆宫殿侧翼
            mempalace_room: 记忆宫殿房间
            file_ids: 文件ID列表
            use_graph: 是否使用图检索并行
            timeout: 单个检索超时时间（秒）

        Yields:
            答案文本片段
        """
        if not question or not question.strip():
            yield "问题不能为空"
            return

        search_results, graph_context, _ = await self._retrieve_context_parallel(
            question=question,
            database_id=database_id,
            use_mempalace=use_mempalace,
            mempalace_wing=mempalace_wing,
            mempalace_room=mempalace_room,
            file_ids=file_ids,
            use_graph=use_graph,
            timeout=timeout,
        )

        if not search_results and not graph_context:
            yield EMPTY_KNOWLEDGE_BASE_RESPONSE
            return

        if use_graph and graph_context:
            doc_context = self._build_context(search_results) if search_results else ""
            graph_context_str = self._format_graph_context(graph_context) if graph_context else ""
            messages = self._build_graph_qa_messages(
                question=question,
                doc_context=doc_context,
                graph_context=graph_context_str,
                graph_context_obj=graph_context,
            )
        else:
            context = self._build_context(search_results)
            messages = self._build_messages(
                question=question, context=context, history=history
            )

        async for chunk in self.llm_client.chat_stream(messages):
            yield chunk

    async def graph_qa_stream_parallel(
        self,
        question: str,
        database_id: str,
        file_ids: Optional[List[str]] = None,
        timeout: float = 30.0,
    ) -> AsyncGenerator[str, None]:
        """
        基于知识图谱的增强流式问答（并行检索版本）

        使用并行检索同时执行图检索和语义检索，提高检索速度。

        Args:
            question: 用户问题
            database_id: 知识库ID
            file_ids: 文件ID列表
            timeout: 单个检索超时时间（秒）

        Yields:
            答案文本片段
        """
        if not question or not question.strip():
            yield "问题不能为空"
            return

        if not database_id:
            yield "知识库ID不能为空"
            return

        search_results, graph_context, _ = await self._retrieve_context_parallel(
            question=question,
            database_id=database_id,
            file_ids=file_ids,
            use_graph=True,
            timeout=timeout,
        )

        if not search_results and not graph_context:
            yield EMPTY_KNOWLEDGE_BASE_RESPONSE
            return

        doc_context = self._build_context(search_results) if search_results else ""
        graph_context_str = self._format_graph_context(graph_context) if graph_context else ""

        messages = self._build_graph_qa_messages(
            question=question,
            doc_context=doc_context,
            graph_context=graph_context_str,
            graph_context_obj=graph_context,
        )

        async for chunk in self.llm_client.chat_stream(messages):
            yield chunk

    # ==================== 来源格式化 ====================

    def format_sources(self, sources: List[SearchResult]) -> str:
        """
        格式化来源引用

        Args:
            sources: 检索结果列表

        Returns:
            格式化的来源文本

        Requirements: 6.4
        """
        if not sources:
            return ""

        parts = ["\n\n---\n参考来源："]

        for i, source in enumerate(sources, 1):
            filename = "未知文件"
            if source.file_metadata:
                filename = source.file_metadata.filename or source.file_id

            parts.append(f"{i}. {filename}")

        return "\n".join(parts)

    def format_sources_detailed(self, sources: List[SearchResult]) -> str:
        """
        格式化详细的来源引用（包含内容摘要）

        Args:
            sources: 检索结果列表

        Returns:
            格式化的详细来源文本

        Requirements: 6.4
        """
        if not sources:
            return ""

        parts = ["\n\n---\n参考来源："]

        for i, source in enumerate(sources, 1):
            filename = "未知文件"
            file_type = ""

            if source.file_metadata:
                filename = source.file_metadata.filename or source.file_id
                file_type = source.file_metadata.file_type or ""

            # 截取内容摘要
            content_preview = (
                source.content[:100] + "..."
                if len(source.content) > 100
                else source.content
            )

            parts.append(f"\n[{i}] {filename}")
            if file_type:
                parts.append(f"    类型: {file_type}")
            parts.append(f"    相关度: {source.score:.2f}")
            parts.append(f"    摘要: {content_preview}")

        return "\n".join(parts)

    def format_source_citation(
        self, source: SearchResult, index: int
    ) -> Dict[str, Any]:
        """
        格式化单个来源引用为字典

        Args:
            source: 检索结果
            index: 引用序号

        Returns:
            格式化的来源字典

        Requirements: 6.4
        """
        filename = "未知文件"
        file_type = ""
        file_id = source.file_id

        if source.file_metadata:
            filename = source.file_metadata.filename or source.file_id
            file_type = source.file_metadata.file_type or ""

        return {
            "index": index,
            "file_id": file_id,
            "filename": filename,
            "file_type": file_type,
            "chunk_id": source.chunk_id,
            "score": source.score,
            "content_preview": source.content[:200] if source.content else "",
        }

    def get_formatted_citations(
        self, sources: List[SearchResult]
    ) -> List[Dict[str, Any]]:
        """
        获取格式化的引用列表

        Args:
            sources: 检索结果列表

        Returns:
            格式化的引用列表

        Requirements: 6.4
        """
        return [
            self.format_source_citation(source, i + 1)
            for i, source in enumerate(sources)
        ]

    # ==================== 缓存管理 ====================

    def _is_cache_enabled(self) -> bool:
        """
        检查缓存是否启用

        Returns:
            是否启用缓存
        """
        try:
            # 检查配置和缓存管理器状态
            return (
                settings.ENABLE_REDIS_CACHE
                and self.cache_manager is not None
                and self.cache_manager.is_enabled()
            )
        except Exception as e:
            logger.warning(f"Error checking cache status: {e}")
            return False
    
    def _get_question_embedding(self, question: str) -> Optional[List[float]]:
        """
        获取问题的向量表示
        
        优先从向量缓存获取，如果没有则调用embedding服务
        
        Args:
            question: 问题文本
            
        Returns:
            向量表示，如果获取失败则返回None
        """
        try:
            # 先尝试从向量缓存获取
            if self._is_vector_cache_enabled():
                cached_embedding = self.vector_cache_manager.get_embedding(question)
                if cached_embedding is not None:
                    return cached_embedding
            
            # 尝试使用embedding服务生成
            try:
                from services.embedding.embedding_service import get_embedding_service
                embedding_service = get_embedding_service()
                embedding = embedding_service.embed_text(question)
                return embedding
            except Exception as e:
                logger.debug(f"Failed to get embedding from service: {e}")
                return None
        except Exception as e:
            logger.warning(f"Error getting question embedding: {e}")
            return None

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息

        Returns:
            缓存统计信息字典，包含命中率、热点问题等
        """
        stats = {
            "answer_cache": {},
            "vector_cache": {},
        }

        # 获取答案缓存统计
        if not self._is_cache_enabled():
            stats["answer_cache"] = {
                "enabled": False,
                "local_hits": self._cache_hits,
                "local_misses": self._cache_misses,
                "local_similar_hits": self._similar_hits,
                "local_hit_rate": 0.0,
                "total_entries": 0,
                "total_hits": 0,
                "total_misses": 0,
                "similar_hits": 0,
                "hit_rate": 0.0,
                "hot_questions": [],
                "message": "缓存未启用或Redis连接失败"
            }
        else:
            try:
                redis_stats = self.cache_manager.get_stats()
                local_total = self._cache_hits + self._cache_misses
                local_hit_rate = (self._cache_hits / local_total * 100) if local_total > 0 else 0.0

                hot_questions = []
                try:
                    hot_entries = self.cache_manager.get_hot_questions(limit=10)
                    for entry in hot_entries:
                        hot_questions.append({
                            "question": entry.question,
                            "hit_count": entry.hit_count,
                            "timestamp": entry.timestamp.isoformat() if isinstance(entry.timestamp, datetime) else entry.timestamp
                        })
                except Exception as e:
                    logger.warning(f"Error getting hot questions: {e}")

                total_requests = redis_stats.total_hits + redis_stats.total_misses
                overall_hit_rate = (redis_stats.total_hits / total_requests * 100) if total_requests > 0 else 0.0

                stats["answer_cache"] = {
                    "enabled": True,
                    "local_hits": self._cache_hits,
                    "local_misses": self._cache_misses,
                    "local_similar_hits": self._similar_hits,
                    "local_hit_rate": round(local_hit_rate, 2),
                    "total_entries": redis_stats.total_entries,
                    "total_hits": redis_stats.total_hits,
                    "total_misses": redis_stats.total_misses,
                    "similar_hits": redis_stats.similar_hits,
                    "hit_rate": redis_stats.hit_rate,
                    "overall_hit_rate": round(overall_hit_rate, 2),
                    "hot_questions": hot_questions,
                    "cache_status": "healthy"
                }
            except Exception as e:
                logger.error(f"Error getting answer cache stats: {e}")
                stats["answer_cache"] = {
                    "enabled": False,
                    "error": str(e),
                    "local_hits": self._cache_hits,
                    "local_misses": self._cache_misses,
                    "local_similar_hits": self._similar_hits,
                    "local_hit_rate": 0.0,
                    "total_entries": 0,
                    "total_hits": 0,
                    "total_misses": 0,
                    "similar_hits": 0,
                    "hit_rate": 0.0,
                    "hot_questions": [],
                    "cache_status": "error"
                }

        # 获取向量缓存统计
        vector_cache_enabled = self._is_vector_cache_enabled()
        if not vector_cache_enabled:
            stats["vector_cache"] = {
                "enabled": False,
                "local_hits": self._vector_cache_hits,
                "local_misses": self._vector_cache_misses,
                "local_hit_rate": 0.0,
                "total_entries": 0,
                "total_hits": 0,
                "total_misses": 0,
                "hit_rate": 0.0,
                "message": "向量缓存未启用或Redis连接失败"
            }
        else:
            try:
                vector_stats = self.vector_cache_manager.get_stats()
                local_total = self._vector_cache_hits + self._vector_cache_misses
                local_hit_rate = (self._vector_cache_hits / local_total * 100) if local_total > 0 else 0.0

                stats["vector_cache"] = {
                    "enabled": True,
                    "local_hits": self._vector_cache_hits,
                    "local_misses": self._vector_cache_misses,
                    "local_hit_rate": round(local_hit_rate, 2),
                    "total_entries": vector_stats.total_entries,
                    "total_vectors_cached": vector_stats.total_vectors_cached,
                    "total_accesses": vector_stats.total_accesses,
                    "total_hits": vector_stats.cache_hits,
                    "total_misses": vector_stats.cache_misses,
                    "hit_rate": vector_stats.hit_rate,
                    "avg_vector_dimension": vector_stats.avg_vector_dimension,
                    "storage_size_mb": vector_stats.storage_size_mb,
                    "cache_status": "healthy"
                }
            except Exception as e:
                logger.error(f"Error getting vector cache stats: {e}")
                stats["vector_cache"] = {
                    "enabled": False,
                    "error": str(e),
                    "local_hits": self._vector_cache_hits,
                    "local_misses": self._vector_cache_misses,
                    "local_hit_rate": 0.0,
                    "total_entries": 0,
                    "total_hits": 0,
                    "total_misses": 0,
                    "hit_rate": 0.0,
                    "cache_status": "error"
                }

        return stats

    def reset_cache_stats(self) -> None:
        """
        重置本地缓存统计信息
        """
        self._cache_hits = 0
        self._cache_misses = 0
        self._similar_hits = 0
        self._vector_cache_hits = 0
        self._vector_cache_misses = 0
        logger.info("Local cache stats reset")


# ==================== 全局服务实例 ====================

_qa_service: Optional[QAService] = None


def get_qa_service() -> QAService:
    """获取问答服务单例"""
    global _qa_service
    if _qa_service is None:
        _qa_service = QAService(
            top_k=settings.QA_TOP_K,
            rerank_top_k=settings.QA_RERANK_TOP_K,
        )
    return _qa_service
