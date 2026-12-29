"""
QA Reranker Service - 学习型重排序模型

基于 cross-encoder 的查询-文档相关性重排序服务

Requirements: 5.2
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple, Dict
import logging
from dataclasses import dataclass

from config.settings import settings

logger = logging.getLogger(__name__)


class RerankerError(Exception):
    """重排序相关错误"""
    pass


@dataclass
class RerankResult:
    """重排序结果"""
    index: int  # 原始候选列表中的索引
    score: float  # 相关性分数
    content: Optional[str] = None  # 文档内容
    metadata: Optional[Dict[str, Any]] = None  # 元数据
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "index": self.index,
            "score": self.score,
            "content": self.content,
            "metadata": self.metadata
        }


class RerankerInterface(ABC):
    """重排序器接口"""
    
    @abstractmethod
    def rerank(
        self, 
        query: str, 
        candidates: List[Any], 
        top_k: int = 5
    ) -> List[RerankResult]:
        """
        对候选结果进行重排序
        
        Args:
            query: 查询文本
            candidates: 候选结果列表（可以是字符串、字典或对象）
            top_k: 返回数量
            
        Returns:
            重排序后的结果列表
        """
        pass
    
    @abstractmethod
    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        计算查询与文档的相关性分数
        
        Args:
            query: 查询文本
            documents: 文档内容列表
            
        Returns:
            相关性分数列表
        """
        pass


class CrossEncoderReranker(RerankerInterface):
    """
    基于 Cross-Encoder 的学习型重排序器
    
    使用 sentence-transformers 的 CrossEncoder 模型进行精确重排序
    支持本地模型和远程API两种方式
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        model_path: Optional[str] = None,
        use_api: bool = False,
        api_url: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 512,
        device: Optional[str] = None
    ):
        """
        初始化 CrossEncoder 重排序器
        
        Args:
            model_name: 模型名称（如 'cross-encoder/ms-marco-MiniLM-L-6-v2'）
            model_path: 本地模型路径
            use_api: 是否使用API服务
            api_url: API服务地址
            batch_size: 批处理大小
            max_length: 最大序列长度
            device: 运行设备（cuda/cpu）
        """
        self.model_name = model_name or settings.RERANKER_MODEL
        self.model_path = model_path or settings.RERANKER_MODEL_PATH
        self.use_api = use_api
        self.api_url = api_url
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        
        self._model: Optional[Any] = None
        self._is_loaded = False
        
    def _load_model(self):
        """加载模型"""
        if self._is_loaded:
            return
            
        try:
            if self.use_api:
                # 使用API方式
                logger.info(f"使用API重排序服务: {self.api_url}")
                self._is_loaded = True
                return
                
            # 使用本地模型
            model_source = self.model_path if self.model_path else self.model_name
            
            if settings.MODEL_OFFLINE and self.model_path:
                # 离线模式
                from pathlib import Path
                if not Path(self.model_path).exists():
                    raise FileNotFoundError(f"离线模式下未找到本地模型: {self.model_path}")
            
            logger.info(f"加载 CrossEncoder 模型: {model_source}")
            
            from sentence_transformers import CrossEncoder
            
            self._model = CrossEncoder(
                model_source,
                max_length=self.max_length,
                device=self.device
            )
            
            # 测试模型是否正常工作
            test_score = self._model.predict([('test query', 'test document')])
            logger.info(f"模型加载成功，测试分数: {test_score}")
            
            self._is_loaded = True
            
        except Exception as e:
            logger.error(f"加载重排序模型失败: {str(e)}")
            self._is_loaded = False
            raise RerankerError(f"无法加载重排序模型: {str(e)}")
    
    def _extract_content(self, candidate: Any) -> str:
        """从候选对象中提取文本内容"""
        if isinstance(candidate, str):
            return candidate
        elif isinstance(candidate, dict):
            return candidate.get('content', '') or candidate.get('text', '') or str(candidate)
        elif hasattr(candidate, 'content'):
            return candidate.content
        elif hasattr(candidate, 'text'):
            return candidate.text
        else:
            return str(candidate)
    
    def _extract_metadata(self, candidate: Any) -> Optional[Dict[str, Any]]:
        """从候选对象中提取元数据"""
        if isinstance(candidate, dict):
            # 移除content字段，避免重复
            metadata = candidate.copy()
            metadata.pop('content', None)
            metadata.pop('text', None)
            return metadata
        elif hasattr(candidate, 'metadata'):
            return candidate.metadata if hasattr(candidate.metadata, 'to_dict') else candidate.metadata
        elif hasattr(candidate, 'to_dict'):
            data = candidate.to_dict()
            data.pop('content', None)
            data.pop('text', None)
            return data
        else:
            return None
    
    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        计算查询与文档的相关性分数
        
        Args:
            query: 查询文本
            documents: 文档内容列表
            
        Returns:
            相关性分数列表
        """
        if not documents:
            return []
            
        self._load_model()
        
        if self.use_api:
            return self._compute_scores_api(query, documents)
        else:
            return self._compute_scores_local(query, documents)
    
    def _compute_scores_local(self, query: str, documents: List[str]) -> List[float]:
        """使用本地模型计算分数"""
        try:
            # 构建query-document pairs
            pairs = [(query, doc) for doc in documents]
            
            # 批处理计算
            scores = self._model.predict(pairs, batch_size=self.batch_size)
            
            # 转换为列表
            if hasattr(scores, 'tolist'):
                scores = scores.tolist()
            elif not isinstance(scores, list):
                scores = [float(scores)]
            
            # 确保所有分数都是float类型
            return [float(s) for s in scores]
            
        except Exception as e:
            logger.error(f"计算重排序分数失败: {str(e)}")
            raise RerankerError(f"计算分数失败: {str(e)}")
    
    def _compute_scores_api(self, query: str, documents: List[str]) -> List[float]:
        """使用API计算分数"""
        try:
            import httpx
            
            payload = {
                'query': query,
                'documents': documents,
                'batch_size': self.batch_size
            }
            
            response = httpx.post(
                self.api_url,
                json=payload,
                timeout=30.0
            )
            
            if response.status_code != 200:
                raise RerankerError(f"API请求失败: {response.status_code}")
            
            data = response.json()
            return data.get('scores', [])
            
        except Exception as e:
            logger.error(f"API重排序失败: {str(e)}")
            raise RerankerError(f"API请求失败: {str(e)}")
    
    def rerank(
        self, 
        query: str, 
        candidates: List[Any], 
        top_k: int = 5
    ) -> List[RerankResult]:
        """
        对候选结果进行重排序
        
        Args:
            query: 查询文本
            candidates: 候选结果列表
            top_k: 返回数量
            
        Returns:
            重排序后的结果列表
        """
        if not candidates:
            return []
            
        if len(candidates) <= top_k:
            # 如果候选数量不足，直接返回
            results = []
            for i, candidate in enumerate(candidates):
                content = self._extract_content(candidate)
                metadata = self._extract_metadata(candidate)
                results.append(RerankResult(
                    index=i,
                    score=1.0,  # 默认分数
                    content=content,
                    metadata=metadata
                ))
            return results
        
        try:
            # 提取文档内容
            documents = [self._extract_content(c) for c in candidates]
            
            # 计算相关性分数
            scores = self.compute_scores(query, documents)
            
            # 构建结果并排序
            indexed_scores = []
            for i, (candidate, score) in enumerate(zip(candidates, scores)):
                content = self._extract_content(candidate)
                metadata = self._extract_metadata(candidate)
                indexed_scores.append(RerankResult(
                    index=i,
                    score=score,
                    content=content,
                    metadata=metadata
                ))
            
            # 按分数降序排序
            sorted_results = sorted(indexed_scores, key=lambda x: x.score, reverse=True)
            
            return sorted_results[:top_k]
            
        except Exception as e:
            logger.warning(f"重排序失败，使用默认排序: {str(e)}")
            # 降级逻辑：返回前top_k个结果
            results = []
            for i, candidate in enumerate(candidates[:top_k]):
                content = self._extract_content(candidate)
                metadata = self._extract_metadata(candidate)
                results.append(RerankResult(
                    index=i,
                    score=1.0,
                    content=content,
                    metadata=metadata
                ))
            return results


class SimpleReranker(RerankerInterface):
    """
    简单重排序器（降级方案）
    
    当学习型模型不可用时，使用基于关键词匹配的简单重排序
    """
    
    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        基于关键词重叠计算分数
        
        Args:
            query: 查询文本
            documents: 文档列表
            
        Returns:
            相关性分数列表
        """
        if not documents:
            return []
        
        query_tokens = set(query.lower().split())
        scores = []
        
        for doc in documents:
            doc_tokens = set(doc.lower().split())
            # 计算词重叠率
            overlap = len(query_tokens & doc_tokens)
            total = len(query_tokens)
            score = overlap / max(total, 1) if total > 0 else 0.0
            scores.append(score)
        
        return scores
    
    def rerank(
        self, 
        query: str, 
        candidates: List[Any], 
        top_k: int = 5
    ) -> List[RerankResult]:
        """
        简单重排序
        
        Args:
            query: 查询文本
            candidates: 候选结果列表
            top_k: 返回数量
            
        Returns:
            重排序后的结果列表
        """
        if not candidates:
            return []
        
        # 提取文档内容
        documents = [self._extract_content(c) for c in candidates]
        
        # 计算分数
        scores = self.compute_scores(query, documents)
        
        # 构建结果并排序
        indexed_scores = []
        for i, (candidate, score) in enumerate(zip(candidates, scores)):
            content = self._extract_content(candidate)
            metadata = self._extract_metadata(candidate)
            indexed_scores.append(RerankResult(
                index=i,
                score=score,
                content=content,
                metadata=metadata
            ))
        
        # 按分数降序排序
        sorted_results = sorted(indexed_scores, key=lambda x: x.score, reverse=True)
        
        return sorted_results[:top_k]
    
    def _extract_content(self, candidate: Any) -> str:
        """从候选对象中提取文本内容"""
        if isinstance(candidate, str):
            return candidate
        elif isinstance(candidate, dict):
            return candidate.get('content', '') or candidate.get('text', '') or str(candidate)
        elif hasattr(candidate, 'content'):
            return candidate.content
        elif hasattr(candidate, 'text'):
            return candidate.text
        else:
            return str(candidate)
    
    def _extract_metadata(self, candidate: Any) -> Optional[Dict[str, Any]]:
        """从候选对象中提取元数据"""
        if isinstance(candidate, dict):
            metadata = candidate.copy()
            metadata.pop('content', None)
            metadata.pop('text', None)
            return metadata
        elif hasattr(candidate, 'metadata'):
            return candidate.metadata
        elif hasattr(candidate, 'to_dict'):
            data = candidate.to_dict()
            data.pop('content', None)
            data.pop('text', None)
            return data
        else:
            return None


class HybridReranker(RerankerInterface):
    """
    混合重排序器
    
    结合学习型模型和简单重排序的优势
    当学习型模型失败时自动降级到简单重排序
    """
    
    def __init__(
        self,
        cross_encoder: Optional[CrossEncoderReranker] = None,
        simple_reranker: Optional[SimpleReranker] = None
    ):
        """
        初始化混合重排序器
        
        Args:
            cross_encoder: CrossEncoder重排序器实例
            simple_reranker: 简单重排序器实例
        """
        self.cross_encoder = cross_encoder or CrossEncoderReranker()
        self.simple_reranker = simple_reranker or SimpleReranker()
        self._use_simple = False
        
    def compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        计算分数，失败时自动降级
        
        Args:
            query: 查询文本
            documents: 文档列表
            
        Returns:
            相关性分数列表
        """
        try:
            if self._use_simple:
                return self.simple_reranker.compute_scores(query, documents)
            return self.cross_encoder.compute_scores(query, documents)
        except Exception as e:
            logger.warning(f"学习型重排序失败，降级到简单重排序: {str(e)}")
            self._use_simple = True
            return self.simple_reranker.compute_scores(query, documents)
    
    def rerank(
        self, 
        query: str, 
        candidates: List[Any], 
        top_k: int = 5
    ) -> List[RerankResult]:
        """
        重排序，失败时自动降级
        
        Args:
            query: 查询文本
            candidates: 候选结果列表
            top_k: 返回数量
            
        Returns:
            重排序后的结果列表
        """
        try:
            if self._use_simple:
                return self.simple_reranker.rerank(query, candidates, top_k)
            return self.cross_encoder.rerank(query, candidates, top_k)
        except Exception as e:
            logger.warning(f"学习型重排序失败，降级到简单重排序: {str(e)}")
            self._use_simple = True
            return self.simple_reranker.rerank(query, candidates, top_k)


# 工厂函数和全局实例
_default_reranker: Optional[HybridReranker] = None


def get_reranker(
    use_cross_encoder: bool = True,
    use_api: bool = False,
    model_name: Optional[str] = None,
    **kwargs
) -> RerankerInterface:
    """
    获取重排序器实例
    
    Args:
        use_cross_encoder: 是否使用CrossEncoder模型
        use_api: 是否使用API服务
        model_name: 模型名称
        **kwargs: 其他参数
        
    Returns:
        重排序器实例
    """
    if use_cross_encoder:
        try:
            cross_encoder = CrossEncoderReranker(
                model_name=model_name,
                use_api=use_api,
                **kwargs
            )
            return HybridReranker(cross_encoder=cross_encoder)
        except Exception as e:
            logger.warning(f"无法创建CrossEncoder重排序器，使用简单重排序: {str(e)}")
            return SimpleReranker()
    else:
        return SimpleReranker()


def get_default_reranker() -> RerankerInterface:
    """
    获取默认重排序器单例
    
    Returns:
        默认重排序器实例
    """
    global _default_reranker
    if _default_reranker is None:
        _default_reranker = HybridReranker()
    return _default_reranker