"""问题复杂度评估器

基于多维度评分判断问题是否需要启用Agent模式。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class ComplexityScore:
    """复杂度评分结果"""
    total_score: float
    length_score: float
    comparison_score: float
    reasoning_score: float
    tool_score: float
    multi_entity_score: float
    entity_count: int
    matched_keywords: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "total_score": self.total_score,
            "length_score": self.length_score,
            "comparison_score": self.comparison_score,
            "reasoning_score": self.reasoning_score,
            "tool_score": self.tool_score,
            "multi_entity_score": self.multi_entity_score,
            "entity_count": self.entity_count,
            "matched_keywords": self.matched_keywords,
        }


# 权重配置
WEIGHTS = {
    "length": 0.15,      # 问题长度
    "comparison": 0.25,  # 比较词检测
    "reasoning": 0.30,   # 推理词检测
    "tool": 0.20,        # 工具调用关键词
    "multi_entity": 0.10,  # 多实体检测
}

# 比较关键词列表
COMPARISON_KEYWORDS = [
    "对比", "区别", "优劣", "差异", "比较", "不同",
    "相同", "相似", "优于", "劣于", "相当于",
]

# 推理关键词列表
REASONING_KEYWORDS = [
    "为什么", "如何", "原因", "原理", "机制",
    "怎么", "怎样", "为何", "缘由", "分析",
    "解释", "理解", "推导", "论证",
]

# 工具调用关键词列表
TOOL_KEYWORDS = [
    "计算", "统计", "分析数据", "生成报表", "查询数据",
    "提取", "汇总", "排序", "筛选", "生成报告",
    "生成分析", "数据统计",
]

# 并列词模式（用于识别多实体）
CONJUNCTION_PATTERNS = [
    r"[和与及]",           # 单字并列词
    r"[、，,]",           # 标点符号
    r"以及",
    r"另外",
    r"同时",
    r"分别是",
    r"包括",
]

# 文档引用模式
DOCUMENT_REFERENCE_PATTERNS = [
    r"文档\s*[A-Za-z0-9\u4e00-\u9fa5]+",
    r"第\s*\d+\s*[章节篇]",
    r"[「『【\[].*?[」』】\]]",
]


class QuestionComplexityEvaluator:
    """问题复杂度评估器

    通过多维度评分判断问题是否需要启用Agent模式。

    示例:
        >>> evaluator = QuestionComplexityEvaluator()
        >>> score = evaluator.calculate_overall_score("什么是机器学习？")
        >>> print(score.total_score)  # 0.03
        >>> evaluator.should_use_agent(score.total_score)  # False
    """

    def __init__(self, enable_cache: bool = True, cache_size: int = 1000):
        """初始化评估器

        Args:
            enable_cache: 是否启用评分缓存
            cache_size: 缓存大小
        """
        self.enable_cache = enable_cache
        self._cache_size = cache_size
        self._cache: Dict[str, ComplexityScore] = {}

        # 预编译正则表达式以提高性能
        self._comparison_pattern = self._build_keyword_pattern(COMPARISON_KEYWORDS)
        self._reasoning_pattern = self._build_keyword_pattern(REASONING_KEYWORDS)
        self._tool_pattern = self._build_keyword_pattern(TOOL_KEYWORDS)
        self._conjunction_pattern = self._build_pattern_from_list(CONJUNCTION_PATTERNS)
        self._doc_ref_pattern = self._build_pattern_from_list(DOCUMENT_REFERENCE_PATTERNS)

        # 尝试导入jieba进行分词
        self._jieba_available = self._check_jieba()

    def _check_jieba(self) -> bool:
        """检查jieba是否可用"""
        try:
            import jieba  # noqa: F401
            return True
        except ImportError:
            return False

    def _build_keyword_pattern(self, keywords: List[str]) -> re.Pattern:
        """构建关键词正则模式"""
        escaped = [re.escape(kw) for kw in keywords]
        return re.compile("|".join(escaped), re.IGNORECASE)

    def _build_pattern_from_list(self, patterns: List[str]) -> re.Pattern:
        """从模式列表构建正则表达式"""
        return re.compile("|".join(patterns), re.IGNORECASE)

    def _get_cache_key(self, question: str) -> str:
        """生成缓存键"""
        return hashlib.md5(question.encode('utf-8')).hexdigest()

    def clear_cache(self) -> None:
        """清空缓存"""
        self._cache.clear()

    def calculate_length_score(self, question: str) -> float:
        """计算问题长度分数

        评分规则:
            - 0-20字: 0.2分
            - 21-50字: 0.5分
            - 51-100字: 0.8分
            - 101字以上: 1.0分

        Args:
            question: 问题文本

        Returns:
            长度分数 (0.2-1.0)
        """
        length = len(question.strip())
        if length <= 20:
            return 0.2
        elif length <= 50:
            return 0.5
        elif length <= 100:
            return 0.8
        else:
            return 1.0

    def detect_comparison_words(self, question: str) -> Tuple[float, List[str]]:
        """检测比较类关键词

        Args:
            question: 问题文本

        Returns:
            (分数, 匹配的关键词列表)
            分数为 0 或 1
        """
        matches = self._comparison_pattern.findall(question)
        # 确保返回的是字符串
        matched_keywords = [str(m) for m in matches] if matches else []
        return (1.0, matched_keywords) if matched_keywords else (0.0, [])

    def detect_reasoning_words(self, question: str) -> Tuple[float, List[str]]:
        """检测推理类关键词

        Args:
            question: 问题文本

        Returns:
            (分数, 匹配的关键词列表)
            分数为 0 或 1
        """
        matches = self._reasoning_pattern.findall(question)
        matched_keywords = [str(m) for m in matches] if matches else []
        return (1.0, matched_keywords) if matched_keywords else (0.0, [])

    def detect_tool_keywords(self, question: str) -> Tuple[float, List[str]]:
        """检测工具调用关键词

        Args:
            question: 问题文本

        Returns:
            (分数, 匹配的关键词列表)
            分数为 0 或 1
        """
        matches = self._tool_pattern.findall(question)
        matched_keywords = [str(m) for m in matches] if matches else []
        return (1.0, matched_keywords) if matched_keywords else (0.0, [])

    def detect_multi_entity(self, question: str) -> Tuple[float, int, List[str]]:
        """检测多实体

        通过检测并列结构和文档引用识别多个实体。

        Args:
            question: 问题文本

        Returns:
            (分数, 实体数量, 检测到的实体列表)
            分数规则:
                - 1个实体: 0分
                - 2个实体: 0.5分
                - 3个及以上: 1.0分
        """
        entities: List[str] = []

        # 检测文档引用
        doc_matches = self._doc_ref_pattern.findall(question)
        entities.extend([str(m) for m in doc_matches])

        # 检测并列结构
        if self._jieba_available:
            entities.extend(self._detect_entities_with_jieba(question))
        else:
            entities.extend(self._detect_entities_simple(question))

        # 去重
        unique_entities = list(set(entities))
        entity_count = len(unique_entities)

        # 计算分数
        if entity_count <= 1:
            score = 0.0
        elif entity_count == 2:
            score = 0.5
        else:
            score = 1.0

        return score, entity_count, unique_entities

    def _detect_entities_with_jieba(self, question: str) -> List[str]:
        """使用jieba分词检测实体"""
        try:
            import jieba
            import jieba.posseg as pseg

            entities = []
            words = pseg.cut(question)

            # 提取名词和专有名词
            for word, flag in words:
                if flag in ['n', 'nr', 'ns', 'nt', 'nz', 'nw']:
                    if len(word) >= 2:  # 过滤单字
                        entities.append(word)

            return entities
        except Exception:
            return self._detect_entities_simple(question)

    def _detect_entities_simple(self, question: str) -> List[str]:
        """简单实体检测（不依赖jieba）

        基于并列词分割和模式匹配
        """
        entities = []

        # 使用并列词分割
        parts = re.split(r'[和与及、，,]', question)
        for part in parts:
            part = part.strip()
            # 过滤掉太短或太长的片段
            if 2 <= len(part) <= 20:
                entities.append(part)

        return entities

    def calculate_overall_score(self, question: str) -> ComplexityScore:
        """计算问题整体复杂度分数

        公式:
            复杂度分数 = (问题长度分数 × 0.15) +
                       (比较词分数 × 0.25) +
                       (推理词分数 × 0.30) +
                       (工具调用分数 × 0.20) +
                       (多实体分数 × 0.10)

        Args:
            question: 问题文本

        Returns:
            ComplexityScore 对象，包含各项分数和总分数
        """
        # 检查缓存
        if self.enable_cache:
            cache_key = self._get_cache_key(question)
            if cache_key in self._cache:
                return self._cache[cache_key]

        # 计算各项分数
        length_score = self.calculate_length_score(question)
        comparison_score, comparison_keywords = self.detect_comparison_words(question)
        reasoning_score, reasoning_keywords = self.detect_reasoning_words(question)
        tool_score, tool_keywords = self.detect_tool_keywords(question)
        multi_entity_score, entity_count, entities = self.detect_multi_entity(question)

        # 计算总分数
        total_score = (
            length_score * WEIGHTS["length"] +
            comparison_score * WEIGHTS["comparison"] +
            reasoning_score * WEIGHTS["reasoning"] +
            tool_score * WEIGHTS["tool"] +
            multi_entity_score * WEIGHTS["multi_entity"]
        )

        # 确保分数在0-1范围内
        total_score = min(max(total_score, 0.0), 1.0)

        # 收集匹配的关键词
        matched_keywords = {}
        if comparison_keywords:
            matched_keywords["comparison"] = comparison_keywords
        if reasoning_keywords:
            matched_keywords["reasoning"] = reasoning_keywords
        if tool_keywords:
            matched_keywords["tool"] = tool_keywords
        if entities:
            matched_keywords["entities"] = entities

        result = ComplexityScore(
            total_score=total_score,
            length_score=length_score,
            comparison_score=comparison_score,
            reasoning_score=reasoning_score,
            tool_score=tool_score,
            multi_entity_score=multi_entity_score,
            entity_count=entity_count,
            matched_keywords=matched_keywords,
        )

        # 缓存结果
        if self.enable_cache:
            cache_key = self._get_cache_key(question)
            # 限制缓存大小
            if len(self._cache) >= self._cache_size:
                # 简单的LRU策略：删除一半
                keys_to_remove = list(self._cache.keys())[:self._cache_size // 2]
                for key in keys_to_remove:
                    del self._cache[key]
            self._cache[cache_key] = result

        return result


def should_use_agent(score: float, threshold: float = 0.7) -> bool:
    """判断是否应该使用Agent模式

    Args:
        score: 复杂度分数 (0-1)
        threshold: 决策阈值，默认0.7

    Returns:
        True 表示应该使用Agent模式，False 表示使用直连RAG路径
    """
    return score >= threshold


# 便捷函数
@lru_cache(maxsize=1000)
def evaluate_question_complexity(question: str, threshold: float = 0.7) -> Tuple[float, bool]:
    """评估问题复杂度（带缓存的便捷函数）

    Args:
        question: 问题文本
        threshold: Agent阈值，默认0.7

    Returns:
        (复杂度分数, 是否使用Agent)
    """
    evaluator = QuestionComplexityEvaluator(enable_cache=False)
    result = evaluator.calculate_overall_score(question)
    return result.total_score, should_use_agent(result.total_score, threshold)