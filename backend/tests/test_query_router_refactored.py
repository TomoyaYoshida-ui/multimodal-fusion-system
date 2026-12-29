"""
查询路由器重构后的单元测试

测试重构后的路由逻辑，包括：
- 所有意图类型的路由正确性
- 降级逻辑（异常情况下默认vector）
- 路由性能（确保<100ms）
- 边界情况（空问题、超长问题、特殊字符）
"""

import pytest
import time
from unittest.mock import patch, MagicMock

from services.qa.query_router import (
    QueryTopology,
    RouteDecision,
    route_query,
    classify_query_topology,
    hybrid_classify,
    RoutingResult,
)
from services.qa.intent_classifier import IntentType


class TestRouteQueryTopology:
    """测试路由拓扑映射"""

    def test_definition_routes_to_vector(self):
        """测试定义类问题应路由到vector通道"""
        questions = [
            "什么是RAG",
            "什么是知识图谱",
            "深度学习的定义",
            "What is machine learning",
            "解释一下Transformer模型",
            "介绍一下BERT",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology == "vector", f"问题 '{question}' 应路由到vector通道，但得到: {decision.topology}"
            assert decision.intent == IntentType.DEFINITION

    def test_comparison_routes_to_complex(self):
        """测试比较类问题应路由到complex通道"""
        questions = [
            "比较BERT和GPT",
            "对比RAG和传统检索",
            "CNN和RNN的区别",
            "Compare LSTM and Transformer",
            "BERT vs GPT",
            "Transformer versus LSTM",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology == "complex", f"问题 '{question}' 应路由到complex通道，但得到: {decision.topology}"
            assert decision.intent == IntentType.COMPARISON
            assert decision.needs_agent is True

    def test_citation_routes_to_graph(self):
        """测试引用类问题应路由到graph通道"""
        questions = [
            "引用路径",
            "从BERT到GPT的引用路径",
            "BERT论文是否引用了Transformer",
            "citation path from paper A to paper B",
            "参考文献",
            "列出这篇论文的引用文献",
            "bibliography",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology == "graph", f"问题 '{question}' 应路由到graph通道，但得到: {decision.topology}"
            assert decision.intent == IntentType.CITATION

    def test_reasoning_routes_to_vector(self):
        """测试推理类问题应路由到vector通道"""
        questions = [
            "为什么需要知识图谱",
            "为什么Transformer效果好",
            "模型性能下降的原因",
            "Why use RAG",
            "如何理解注意力机制",
            "怎么理解BERT的预训练",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology == "vector", f"问题 '{question}' 应路由到vector通道，但得到: {decision.topology}"
            assert decision.intent == IntentType.REASONING

    def test_tool_call_routes_to_complex(self):
        """测试工具调用类问题应路由到complex通道"""
        questions = [
            "计算模型参数量",
            "统计文档数量",
            "分析这些数据的分布",
            "Calculate the accuracy",
            "Run this code",
            "执行数据分析",
            "生成统计图表",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology == "complex", f"问题 '{question}' 应路由到complex通道，但得到: {decision.topology}"
            assert decision.intent == IntentType.TOOL_CALL
            assert decision.needs_agent is True

    def test_simple_query_routes_to_vector(self):
        """测试简单查询应路由到vector通道"""
        questions = [
            "怎么实现RAG",
            "如何部署模型",
            "有哪些主流模型",
            "查询相关文档",
            "搜索Transformer相关内容",
            "深度学习",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology == "vector", f"问题 '{question}' 应路由到vector通道，但得到: {decision.topology}"
            assert decision.intent == IntentType.SIMPLE_QUERY


class TestRouteDecisionDataclass:
    """测试路由决策数据类"""

    def test_route_decision_structure(self):
        """测试路由决策结构完整性"""
        decision = route_query("什么是RAG")
        assert isinstance(decision, RouteDecision)
        assert hasattr(decision, 'topology')
        assert hasattr(decision, 'confidence')
        assert hasattr(decision, 'reasoning')
        assert hasattr(decision, 'intent')
        assert hasattr(decision, 'needs_agent')

    def test_route_decision_confidence_range(self):
        """测试置信度在合理范围内"""
        questions = [
            "什么是RAG",
            "比较BERT和GPT",
            "引用路径",
            "为什么需要知识图谱",
            "计算模型参数量",
            "怎么使用BERT",
        ]
        for question in questions:
            decision = route_query(question)
            assert 0 <= decision.confidence <= 1.0, f"置信度应在0-1之间，得到: {decision.confidence}"

    def test_route_decision_reasoning_not_empty(self):
        """测试路由原因不为空"""
        questions = [
            "什么是RAG",
            "比较BERT和GPT",
            "引用路径",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.reasoning, f"路由原因不应为空"
            assert isinstance(decision.reasoning, str)


class TestDegradationLogic:
    """测试降级逻辑"""

    @patch('services.qa.query_router.IntentClassifier')
    def test_degradation_on_classifier_error(self, mock_classifier_class):
        """测试分类器异常时降级到vector通道"""
        # 模拟分类器抛出异常
        mock_instance = MagicMock()
        mock_instance.classify_with_route.side_effect = Exception("模拟分类器错误")
        mock_classifier_class.return_value = mock_instance

        decision = route_query("测试问题")

        # 应该降级到vector通道
        assert decision.topology == "vector"
        assert decision.confidence == 0.5
        assert "降级" in decision.reasoning or "意图分类失败" in decision.reasoning
        assert decision.intent == IntentType.SIMPLE_QUERY

    @patch('services.qa.query_router.IntentClassifier')
    def test_degradation_on_unexpected_error(self, mock_classifier_class):
        """测试意外异常时降级到vector通道"""
        # 模拟分类器抛出各种异常
        for error in [
            ValueError("值错误"),
            KeyError("键错误"),
            RuntimeError("运行时错误"),
            AttributeError("属性错误"),
        ]:
            mock_instance = MagicMock()
            mock_instance.classify_with_route.side_effect = error
            mock_classifier_class.return_value = mock_instance

            decision = route_query("测试问题")

            assert decision.topology == "vector", f"异常 {error} 应导致降级到vector"
            assert decision.confidence == 0.5
            assert decision.intent == IntentType.SIMPLE_QUERY

    def test_empty_question_degradation(self):
        """测试空问题的处理"""
        # 空字符串
        decision = route_query("")
        assert decision.topology == "vector"

        # 纯空格
        decision = route_query("   ")
        assert decision.topology == "vector"


class TestPerformance:
    """测试路由性能"""

    def test_single_route_under_100ms(self):
        """测试单次路由在100ms内完成"""
        questions = [
            "什么是RAG",
            "比较BERT和GPT",
            "引用路径",
            "为什么需要知识图谱",
            "计算模型参数量",
            "怎么使用BERT",
        ]

        for question in questions:
            start_time = time.time()
            decision = route_query(question)
            elapsed_ms = (time.time() - start_time) * 1000

            assert elapsed_ms < 100, f"路由 '{question}' 耗时 {elapsed_ms:.2f}ms，超过100ms限制"
            assert decision is not None

    def test_batch_route_performance(self):
        """测试批量路由性能"""
        questions = [
            "什么是RAG",
            "比较BERT和GPT",
            "引用路径",
            "为什么需要知识图谱",
            "计算模型参数量",
            "怎么使用BERT",
            "深度学习的定义",
            "Transformer vs LSTM",
            "BERT论文的参考文献",
            "统计文档数量",
        ]

        # 预热
        for q in questions[:2]:
            route_query(q)

        # 批量测试
        start_time = time.time()
        for _ in range(10):  # 重复10次
            for q in questions:
                route_query(q)
        elapsed_ms = (time.time() - start_time) * 1000

        # 100次路由应该在1000ms内完成（平均每次<10ms）
        avg_time_per_route = elapsed_ms / 100
        assert avg_time_per_route < 10, f"平均路由时间 {avg_time_per_route:.2f}ms 超过10ms"

    def test_route_query_timing_consistency(self):
        """测试路由时间的一致性"""
        question = "什么是深度学习"

        times = []
        for _ in range(50):
            start = time.time()
            route_query(question)
            elapsed_ms = (time.time() - start) * 1000
            times.append(elapsed_ms)

        avg_time = sum(times) / len(times)
        max_time = max(times)

        # 最大时间不应超过平均时间的5倍（避免偶发性延迟）
        assert max_time < avg_time * 5 + 10, f"最大路由时间 {max_time:.2f}ms 远超平均 {avg_time:.2f}ms"


class TestEdgeCases:
    """测试边界情况"""

    def test_empty_string(self):
        """测试空字符串"""
        decision = route_query("")
        assert decision.topology == "vector"
        assert decision.intent == IntentType.SIMPLE_QUERY

    def test_whitespace_only(self):
        """测试仅包含空格"""
        decision = route_query("   ")
        assert decision.topology == "vector"
        assert decision.intent == IntentType.SIMPLE_QUERY

    def test_none_input(self):
        """测试None输入"""
        decision = route_query(None)
        assert decision.topology == "vector"
        assert decision.intent == IntentType.SIMPLE_QUERY

    def test_very_long_question(self):
        """测试超长问题"""
        # 构造一个超长问题
        long_question = "什么是" + "RAG" * 1000 + "技术"
        decision = route_query(long_question)

        assert decision.topology == "vector"
        assert decision.intent == IntentType.DEFINITION
        assert decision is not None

    def test_special_characters(self):
        """测试包含特殊字符的问题"""
        questions = [
            "什么是BERT？！",
            "比较Transformer vs. LSTM...",
            "为什么需要知识图谱？？",
            "引用路径##",
            "计算$100+200",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology in ["vector", "graph", "complex"]

    def test_chinese_and_english_mix(self):
        """测试中英文混合问题"""
        questions = [
            "What is 什么是知识图谱",
            "Compare比较BERT和GPT",
            "Why为什么需要RAG",
            "引用路径citation path",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology in ["vector", "graph", "complex"]

    def test_newline_and_tab(self):
        """测试包含换行符和制表符的问题"""
        questions = [
            "什么是\nRAG",
            "比较BERT\t和GPT",
            "为什么\n需要\t知识图谱",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology in ["vector", "graph", "complex"]

    def test_case_insensitivity(self):
        """测试大小写不敏感"""
        questions = [
            ("WHAT IS RAG", IntentType.DEFINITION),
            ("COMPARE bert AND gpt", IntentType.COMPARISON),
            ("WHY USE KNOWLEDGE GRAPH", IntentType.REASONING),
        ]
        for question, expected_intent in questions:
            decision = route_query(question)
            assert decision.intent == expected_intent, f"问题 '{question}' 应为 {expected_intent}"

    def test_multiple_intents_priority(self):
        """测试多意图问题优先级"""
        # 优先级：引用类 > 工具调用类 > 比较类 > 推理类 > 定义类
        test_cases = [
            ("为什么参考文献很重要", IntentType.CITATION),
            ("计算模型参数量并比较性能", IntentType.TOOL_CALL),
            ("为什么BERT和GPT的区别", IntentType.COMPARISON),
            ("什么是RAG的引用路径", IntentType.CITATION),
        ]
        for question, expected_intent in test_cases:
            decision = route_query(question)
            assert decision.intent == expected_intent, f"问题 '{question}' 应为 {expected_intent}"


class TestBackwardCompatibility:
    """测试向后兼容性"""

    def test_classify_query_topology_function(self):
        """测试classify_query_topology函数"""
        questions = [
            ("什么是RAG", QueryTopology.VECTOR),
            ("比较BERT和GPT", QueryTopology.COMPLEX),
            ("引用路径", QueryTopology.GRAPH),
            ("为什么需要知识图谱", QueryTopology.VECTOR),
            ("计算模型参数量", QueryTopology.COMPLEX),
            ("怎么使用BERT", QueryTopology.VECTOR),
        ]
        for question, expected_topology in questions:
            result = classify_query_topology(question)
            assert result == expected_topology, f"问题 '{question}' 应为 {expected_topology}"

    def test_hybrid_classify_function(self):
        """测试hybrid_classify函数"""
        result = hybrid_classify("什么是RAG")
        assert isinstance(result, RoutingResult)
        assert result.topology == QueryTopology.VECTOR
        assert isinstance(result.confidence, float)
        assert isinstance(result.reasoning, str)

    def test_routing_result_structure(self):
        """测试RoutingResult数据结构"""
        result = hybrid_classify("比较BERT和GPT")
        assert hasattr(result, 'topology')
        assert hasattr(result, 'confidence')
        assert hasattr(result, 'reasoning')
        assert isinstance(result.topology, QueryTopology)


class TestTopologyEnum:
    """测试QueryTopology枚举"""

    def test_topology_values(self):
        """测试拓扑类型枚举值"""
        assert QueryTopology.VECTOR.value == "vector"
        assert QueryTopology.GRAPH.value == "graph"
        assert QueryTopology.COMPLEX.value == "complex"

    def test_topology_string_conversion(self):
        """测试拓扑类型字符串转换"""
        assert str(QueryTopology.VECTOR.value) == "vector"
        assert str(QueryTopology.GRAPH.value) == "graph"
        assert str(QueryTopology.COMPLEX.value) == "complex"


class TestIntegration:
    """集成测试"""

    def test_full_routing_pipeline(self):
        """测试完整路由流水线"""
        test_cases = [
            {
                "question": "什么是检索增强生成RAG技术",
                "expected_intent": IntentType.DEFINITION,
                "expected_topology": "vector",
                "needs_agent": False,
            },
            {
                "question": "比较BERT和GPT的性能差异",
                "expected_intent": IntentType.COMPARISON,
                "expected_topology": "complex",
                "needs_agent": True,
            },
            {
                "question": "从BERT到GPT的引用路径",
                "expected_intent": IntentType.CITATION,
                "expected_topology": "graph",
                "needs_agent": False,
            },
            {
                "question": "为什么Transformer模型效果这么好",
                "expected_intent": IntentType.REASONING,
                "expected_topology": "vector",
                "needs_agent": False,
            },
            {
                "question": "计算模型的参数量",
                "expected_intent": IntentType.TOOL_CALL,
                "expected_topology": "complex",
                "needs_agent": True,
            },
            {
                "question": "如何部署一个深度学习模型",
                "expected_intent": IntentType.SIMPLE_QUERY,
                "expected_topology": "vector",
                "needs_agent": False,
            },
        ]

        for case in test_cases:
            decision = route_query(case["question"])

            assert decision.intent == case["expected_intent"], \
                f"问题 '{case['question']}' 意图应为 {case['expected_intent']}，实际为 {decision.intent}"

            assert decision.topology == case["expected_topology"], \
                f"问题 '{case['question']}' 拓扑应为 {case['expected_topology']}，实际为 {decision.topology}"

            assert decision.needs_agent == case["needs_agent"], \
                f"问题 '{case['question']}' needs_agent应为 {case['needs_agent']}，实际为 {decision.needs_agent}"

    def test_route_decision_consistency(self):
        """测试路由决策的一致性"""
        question = "什么是BERT"

        # 多次路由同一问题应得到相同结果
        decisions = [route_query(question) for _ in range(10)]

        topologies = [d.topology for d in decisions]
        intents = [d.intent for d in decisions]

        assert len(set(topologies)) == 1, "同一问题的路由拓扑应一致"
        assert len(set(intents)) == 1, "同一问题的意图分类应一致"


class TestComplexQuestions:
    """测试复杂问题处理"""

    def test_multi_intent_questions(self):
        """测试多意图问题"""
        questions = [
            "比较BERT和GPT，同时列出应用场景",
            "介绍Transformer，并且解释注意力机制",
            "分析数据并生成图表",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology in ["vector", "graph", "complex"]

    def test_nested_questions(self):
        """测试嵌套问题"""
        questions = [
            "为什么BERT和GPT在NLP任务中的区别是什么",
            "什么是Transformer，以及为什么它比LSTM更好",
        ]
        for question in questions:
            decision = route_query(question)
            assert decision.topology in ["vector", "graph", "complex"]


class TestConfidenceScores:
    """测试置信度分数"""

    def test_high_confidence_for_clear_intents(self):
        """测试明确意图的高置信度"""
        clear_questions = [
            ("什么是BERT", IntentType.DEFINITION, 0.95),
            ("比较BERT和GPT", IntentType.COMPARISON, 1.0),
            ("引用路径", IntentType.CITATION, 1.0),
            ("计算模型参数量", IntentType.TOOL_CALL, 1.0),
        ]
        for question, expected_intent, min_confidence in clear_questions:
            decision = route_query(question)
            assert decision.intent == expected_intent
            assert decision.confidence >= min_confidence, \
                f"问题 '{question}' 置信度应 >= {min_confidence}，实际为 {decision.confidence}"

    def test_reasonable_confidence_for_all_types(self):
        """测试所有意图类型的置信度合理性"""
        test_cases = [
            IntentType.DEFINITION,
            IntentType.COMPARISON,
            IntentType.CITATION,
            IntentType.TOOL_CALL,
            IntentType.REASONING,
            IntentType.SIMPLE_QUERY,
        ]
        for intent_type in test_cases:
            # 获取该意图类型对应的路由决策
            from services.qa.intent_classifier import IntentClassifier
            classifier = IntentClassifier()
            decision = classifier.get_route(intent_type)

            assert 0 < decision.confidence <= 1.0, \
                f"{intent_type} 的置信度 {decision.confidence} 不在合理范围内"