"""
意图分类器：单一意图识别与路由决策

实现基于关键词的快速通道和规则分类器，用于识别用户问题的意图类型。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class IntentType(str, Enum):
    """意图类型枚举"""
    DEFINITION = "definition"      # 定义类问题（"什么是xxx"）
    COMPARISON = "comparison"      # 比较类问题（"对比A和B"）
    REASONING = "reasoning"        # 推理类问题（"为什么xxx"）
    CITATION = "citation"          # 引用类问题（"引用路径"、"参考文献"）
    TOOL_CALL = "tool_call"        # 工具调用类问题（"计算xxx"）
    SIMPLE_QUERY = "simple_query"  # 简单查询（直接RAG）
    GLOBAL = "global"              # 全局搜索（"这些论文的共同主题"、"整体趋势"）
    DRIFT = "drift"                # DRIFT 混合搜索（需要实体细节+全局背景）


@dataclass
class RouteDecision:
    """路由决策结果"""
    topology: str  # vector, graph, complex
    confidence: float
    reasoning: str
    intent: IntentType
    needs_agent: bool = False


class IntentClassifier:
    """
    意图分类器

    实现基于关键词的快速通道和规则分类器
    """

    # 定义类问题的强正则模式
    DEFINITION_PATTERNS = [
        r"什么是",
        r"是什么",
        r"解释一下",
        r"介绍一下",
        r"的定义",
        r"what\s+is",
        r"define",
        r"definition\s+of",
        r"explain",
    ]

    # 比较类问题的强正则模式
    COMPARISON_PATTERNS = [
        r"比较",
        r"对比",
        r"的区别",
        r"的差异",
        r"有什么不同",
        r"compare",
        r"difference\s+between",
        r"vs\.?",
        r"versus",
    ]

    # 推理类问题的强正则模式
    REASONING_PATTERNS = [
        r"为什么",
        r"的原因",
        r"如何理解",
        r"怎么理解",
        r"why",
        r"how\s+does",
        r"explain\s+why",
    ]

    # 引用类问题的强正则模式
    CITATION_PATTERNS = [
        r"引用路径",
        r"citation\s*path",
        r"path\s+from",
        r"是否引用",
        r"有没有引用",
        r"does\s+.+\s+cite",
        r"引用了哪些",
        r"which\s+papers?\s+does\s+.+\s+cite",
        r"参考文献",
        r"引用文献",
        r"references",
        r"bibliography",
        r"cite",
    ]

    # 工具调用类问题的强正则模式
    TOOL_CALL_PATTERNS = [
        r"计算",
        r"统计",
        r"分析.*数据",
        r"生成.*图表",
        r"画图",
        r"运行.*代码",
        r"执行",
        r"calculate",
        r"compute",
        r"run\s+.*code",
        r"execute",
        r"generate\s+.*chart",
        r"statistics",
    ]

    # 简单查询的弱正则模式（用于默认分类）
    SIMPLE_QUERY_INDICATORS = [
        r"怎么",
        r"如何",
        r"怎样",
        r"可以\s*.+吗",
        r"能不能",
        r"有没有",
        r"是多少",
        r"有哪些",
        r"列出",
        r"查询",
        r"搜索",
        r"查找",
    ]

    # 全局搜索模式：需要全局视角/趋势分析的问题
    GLOBAL_PATTERNS = [
        r"共同主题",
        r"整体趋势",
        r"研究热点",
        r"领域概览",
        r"整体情况",
        r"全局",
        r"综述",
        r"研究方向",
        r"主要关注",
        r"common.*theme",
        r"overall.*trend",
        r"research.*landscape",
        r"holistic",
        r"big picture",
        r"state of the art",
        r"survey",
    ]

    # DRIFT 混合搜索模式：同时需要细节和全局
    DRIFT_PATTERNS = [
        r"结合.*背景",
        r"背景下.*具体",
        r"在.*领域.*如何",
        r"该领域.*这个",
        r"overview.*detail",
        r"context.*specific",
    ]

    def __init__(self):
        """初始化意图分类器，编译正则表达式"""
        # 编译所有模式的正则表达式（忽略大小写）
        self._definition_re = re.compile(
            "|".join(self.DEFINITION_PATTERNS), re.IGNORECASE
        )
        self._comparison_re = re.compile(
            "|".join(self.COMPARISON_PATTERNS), re.IGNORECASE
        )
        self._reasoning_re = re.compile(
            "|".join(self.REASONING_PATTERNS), re.IGNORECASE
        )
        self._citation_re = re.compile(
            "|".join(self.CITATION_PATTERNS), re.IGNORECASE
        )
        self._tool_call_re = re.compile(
            "|".join(self.TOOL_CALL_PATTERNS), re.IGNORECASE
        )
        self._simple_query_re = re.compile(
            "|".join(self.SIMPLE_QUERY_INDICATORS), re.IGNORECASE
        )
        self._global_re = re.compile(
            "|".join(self.GLOBAL_PATTERNS), re.IGNORECASE
        )
        self._drift_re = re.compile(
            "|".join(self.DRIFT_PATTERNS), re.IGNORECASE
        )

        # 复杂问题指示器（多意图、复杂结构）
        self._complex_indicators = re.compile(
            r"同时|并且|以及|另外|此外|还|也|分别|对应|关联|关系|并|而且",
            re.IGNORECASE
        )

    def classify(self, question: str) -> IntentType:
        """
        分类问题意图

        Args:
            question: 用户问题

        Returns:
            意图类型
        """
        if not question or not question.strip():
            return IntentType.SIMPLE_QUERY

        q = question.strip()

        # 1. 快速通道：强正则匹配（按优先级）
        # 优先级：引用类 > 工具调用类 > 全局搜索 > DRIFT > 比较类 > 推理类 > 定义类

        if self._citation_re.search(q):
            return IntentType.CITATION

        if self._tool_call_re.search(q):
            return IntentType.TOOL_CALL

        if self._global_re.search(q):
            return IntentType.GLOBAL

        if self._drift_re.search(q):
            return IntentType.DRIFT

        if self._comparison_re.search(q):
            return IntentType.COMPARISON

        if self._reasoning_re.search(q):
            return IntentType.REASONING

        if self._definition_re.search(q):
            return IntentType.DEFINITION

        # 2. 默认：简单查询
        return IntentType.SIMPLE_QUERY

    def get_route(self, intent: IntentType) -> RouteDecision:
        """
        根据意图类型获取路由决策

        Args:
            intent: 意图类型

        Returns:
            路由决策
        """
        # 意图到路由拓扑的映射
        route_mapping = {
            IntentType.CITATION: ("graph", 1.0, "引用关系查询使用图检索"),
            IntentType.COMPARISON: ("complex", 1.0, "比较类问题需要复杂处理"),
            IntentType.TOOL_CALL: ("complex", 1.0, "工具调用需要Agent处理"),
            IntentType.GLOBAL: ("global", 1.0, "全局搜索使用社区报告 map-reduce"),
            IntentType.DRIFT: ("drift", 0.95, "DRIFT 混合搜索结合局部实体和全局社区报告"),
            IntentType.REASONING: ("vector", 0.9, "推理类问题使用向量检索"),
            IntentType.DEFINITION: ("vector", 0.95, "定义类问题使用向量检索"),
            IntentType.SIMPLE_QUERY: ("vector", 0.85, "简单查询使用向量检索"),
        }

        topology, confidence, reasoning = route_mapping[intent]
        needs_agent = intent in [IntentType.COMPARISON, IntentType.TOOL_CALL]

        return RouteDecision(
            topology=topology,
            confidence=confidence,
            reasoning=reasoning,
            intent=intent,
            needs_agent=needs_agent,
        )

    def classify_with_route(self, question: str) -> RouteDecision:
        """
        一步完成意图分类和路由决策

        Args:
            question: 用户问题

        Returns:
            路由决策（包含意图信息）
        """
        intent = self.classify(question)
        return self.get_route(intent)

    def is_complex_question(self, question: str) -> bool:
        """
        判断是否为复杂问题（需要多步骤推理或多意图）

        Args:
            question: 用户问题

        Returns:
            是否为复杂问题
        """
        if not question:
            return False

        # 检查是否有复杂问题指示器
        if self._complex_indicators.search(question):
            return True

        # 检查意图类型
        intent = self.classify(question)
        return intent in [IntentType.COMPARISON, IntentType.TOOL_CALL,
                          IntentType.GLOBAL, IntentType.DRIFT]

    def get_intent_keywords(self, intent: IntentType) -> list[str]:
        """
        获取特定意图类型的关键词列表

        Args:
            intent: 意图类型

        Returns:
            关键词列表
        """
        keyword_map = {
            IntentType.DEFINITION: ["什么是", "定义", "解释", "介绍", "what is", "define"],
            IntentType.COMPARISON: ["比较", "对比", "区别", "差异", "compare", "difference"],
            IntentType.REASONING: ["为什么", "原因", "如何理解", "why", "how"],
            IntentType.CITATION: ["引用", "参考文献", "citation", "reference", "bibliography"],
            IntentType.TOOL_CALL: ["计算", "统计", "分析", "生成", "calculate", "compute"],
            IntentType.GLOBAL: ["共同主题", "整体趋势", "研究热点", "领域概览", "综述"],
            IntentType.DRIFT: ["背景下", "结合背景", "该领域"],
            IntentType.SIMPLE_QUERY: ["怎么", "如何", "查询", "搜索", "how", "what"],
        }
        return keyword_map.get(intent, [])


# 全局分类器实例
_classifier: Optional[IntentClassifier] = None


def get_intent_classifier() -> IntentClassifier:
    """获取意图分类器单例"""
    global _classifier
    if _classifier is None:
        _classifier = IntentClassifier()
    return _classifier


# 便捷函数
def classify_intent(question: str) -> IntentType:
    """
    分类问题意图（便捷函数）

    Args:
        question: 用户问题

    Returns:
        意图类型
    """
    return get_intent_classifier().classify(question)


def get_route_decision(intent: IntentType) -> RouteDecision:
    """
    获取路由决策（便捷函数）

    Args:
        intent: 意图类型

    Returns:
        路由决策
    """
    return get_intent_classifier().get_route(intent)


def classify_and_route(question: str) -> RouteDecision:
    """
    一步完成意图分类和路由决策（便捷函数）

    Args:
        question: 用户问题

    Returns:
        路由决策
    """
    return get_intent_classifier().classify_with_route(question)