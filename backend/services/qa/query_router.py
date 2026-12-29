"""查询路由器：基于意图分类的单一路由决策"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from services.qa.intent_classifier import (
    IntentClassifier,
    IntentType,
    RouteDecision,
)


class QueryTopology(str, Enum):
    """查询拓扑类型"""
    VECTOR = "vector"
    GRAPH = "graph"
    COMPLEX = "complex"


def classify_query_topology(question: str) -> QueryTopology:
    """
    兼容旧接口的路由分类

    Args:
        question: 用户问题

    Returns:
        查询拓扑类型
    """
    decision = route_query(question)

    # 将字符串 topology 转换为 QueryTopology 枚举
    topology_map = {
        "vector": QueryTopology.VECTOR,
        "graph": QueryTopology.GRAPH,
        "complex": QueryTopology.COMPLEX,
    }
    return topology_map.get(decision.topology, QueryTopology.VECTOR)


def route_query(question: str) -> RouteDecision:
    """
    路由查询到合适的处理通道

    新的路由流程：
    1. 调用意图分类器识别意图类型
    2. 根据意图类型直接路由到对应通道（vector/graph/complex）
    3. 记录路由耗时用于性能监控
    4. 分类失败时降级到vector通道

    Args:
        question: 用户问题

    Returns:
        路由决策结果
    """
    start_time = time.time()

    try:
        # 使用意图分类器进行意图识别和路由决策
        classifier = IntentClassifier()
        decision = classifier.classify_with_route(question)

        # 将 IntentType 转换为 QueryTopology 字符串
        # decision.topology 已经是 "vector"/"graph"/"complex" 字符串
        return decision

    except Exception as e:
        # 降级逻辑：分类失败时默认使用vector通道
        elapsed_ms = (time.time() - start_time) * 1000
        return RouteDecision(
            topology="vector",
            confidence=0.5,
            reasoning=f"意图分类失败，降级到vector通道: {str(e)}",
            intent=IntentType.SIMPLE_QUERY,
            needs_agent=False,
        )
    finally:
        # 性能监控：记录路由耗时
        elapsed_ms = (time.time() - start_time) * 1000
        # TODO: 集成到监控系统（如 Prometheus）
        # 对于当前阶段，仅在 debug 模式下记录
        # logger.debug(f"Query routing took {elapsed_ms:.2f}ms")


# 向后兼容：保留旧的类名和函数
@dataclass
class RoutingResult:
    """路由结果（向后兼容）"""
    topology: QueryTopology
    confidence: float
    reasoning: str


def hybrid_classify(question: str) -> RoutingResult:
    """
    兼容旧接口的混合分类函数

    Args:
        question: 用户问题

    Returns:
        路由结果（旧格式）
    """
    decision = route_query(question)

    # 将字符串 topology 转换为 QueryTopology 枚举
    topology_map = {
        "vector": QueryTopology.VECTOR,
        "graph": QueryTopology.GRAPH,
        "complex": QueryTopology.COMPLEX,
    }
    topology_enum = topology_map.get(decision.topology, QueryTopology.VECTOR)

    return RoutingResult(
        topology=topology_enum,
        confidence=decision.confidence,
        reasoning=decision.reasoning,
    )