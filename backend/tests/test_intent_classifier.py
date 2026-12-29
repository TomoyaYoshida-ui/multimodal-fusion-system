"""
意图分类器单元测试

测试意图分类器的各种功能，包括：
- 定义类问题识别
- 比较类问题识别
- 推理类问题识别
- 引用类问题识别
- 工具调用类问题识别
- 简单查询识别
- 路由决策正确性
"""

import pytest

from services.qa.intent_classifier import (
    IntentType,
    RouteDecision,
    IntentClassifier,
    classify_intent,
    get_route_decision,
    classify_and_route,
    get_intent_classifier,
)


class TestIntentType:
    """测试意图类型枚举"""

    def test_intent_types_defined(self):
        """测试所有意图类型都已定义"""
        expected_types = [
            "definition",
            "comparison",
            "reasoning",
            "citation",
            "tool_call",
            "simple_query",
        ]
        actual_types = [intent.value for intent in IntentType]
        assert set(expected_types) == set(actual_types)

    def test_intent_type_string_conversion(self):
        """测试意图类型可以转换为字符串"""
        # Enum 的 str() 返回 Enum 名称，value 属性返回值
        assert IntentType.DEFINITION.value == "definition"
        assert IntentType.COMPARISON.value == "comparison"
        assert str(IntentType.DEFINITION.value) == "definition"


class TestIntentClassifier:
    """测试意图分类器"""

    @pytest.fixture
    def classifier(self):
        """获取分类器实例"""
        return IntentClassifier()

    # ========== 定义类问题测试 ==========

    def test_definition_what_is(self, classifier):
        """测试定义类问题：什么是xxx"""
        questions = [
            "什么是RAG",
            "什么是知识图谱",
            "What is machine learning",
            "What is deep learning",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.DEFINITION

    def test_definition_explain(self, classifier):
        """测试定义类问题：解释一下"""
        questions = [
            "解释一下Transformer模型",
            "介绍一下BERT",
            "Explain RAG system",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.DEFINITION

    def test_definition_pattern(self, classifier):
        """测试定义类问题：xxx的定义"""
        questions = [
            "深度学习的定义",
            "definition of neural network",
            "Define transformer",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.DEFINITION

    # ========== 比较类问题测试 ==========

    def test_comparison_compare(self, classifier):
        """测试比较类问题：比较A和B"""
        questions = [
            "比较RAG和传统检索",
            "对比BERT和GPT",
            "Compare LSTM and Transformer",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.COMPARISON

    def test_comparison_difference(self, classifier):
        """测试比较类问题：A和B的区别"""
        questions = [
            "BERT和GPT的区别",
            "RAG和传统检索的差异",
            "difference between CNN and RNN",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.COMPARISON

    def test_comparison_versus(self, classifier):
        """测试比较类问题：A vs B"""
        questions = [
            "Transformer vs LSTM",
            "BERT versus GPT",
            "RAG vs traditional search",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.COMPARISON

    # ========== 推理类问题测试 ==========

    def test_reasoning_why(self, classifier):
        """测试推理类问题：为什么xxx"""
        questions = [
            "为什么需要知识图谱",
            "为什么Transformer效果好",
            "Why use RAG",
            "Why is deep learning popular",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.REASONING

    def test_reasoning_how_work(self, classifier):
        """测试推理类问题：如何理解xxx"""
        questions = [
            "如何理解注意力机制",
            "怎么理解BERT的预训练",
            "How does Transformer work",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.REASONING

    def test_reasoning_cause(self, classifier):
        """测试推理类问题：xxx的原因"""
        questions = [
            "模型性能下降的原因",
            "embedding效果好的原因",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.REASONING

    # ========== 引用类问题测试 ==========

    def test_citation_path(self, classifier):
        """测试引用类问题：引用路径"""
        questions = [
            "引用路径",
            "从BERT到GPT的引用路径",
            "citation path from paper A to paper B",
            "path from Transformer to BERT",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.CITATION

    def test_citation_check(self, classifier):
        """测试引用类问题：是否引用"""
        questions = [
            "BERT论文是否引用了Transformer",
            "有没有引用这篇论文",
            "Does paper A cite paper B",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.CITATION

    def test_citation_references(self, classifier):
        """测试引用类问题：参考文献"""
        questions = [
            "参考文献",
            "BERT论文的参考文献",
            "references",
            "bibliography",
            "列出这篇论文的引用文献",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.CITATION

    # ========== 工具调用类问题测试 ==========

    def test_tool_call_calculate(self, classifier):
        """测试工具调用类问题：计算xxx"""
        questions = [
            "计算模型参数量",
            "Calculate the accuracy",
            "Compute the F1 score",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.TOOL_CALL

    def test_tool_call_statistics(self, classifier):
        """测试工具调用类问题：统计xxx"""
        questions = [
            "统计文档数量",
            "分析这些数据的分布",
            "Generate statistics chart",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.TOOL_CALL

    def test_tool_call_execute(self, classifier):
        """测试工具调用类问题：执行xxx"""
        questions = [
            "运行Python代码",
            "执行数据分析",
            "Run this code",
            "Execute this command",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.TOOL_CALL

    # ========== 简单查询测试 ==========

    def test_simple_query_how(self, classifier):
        """测试简单查询：怎么xxx"""
        questions = [
            "怎么实现RAG",
            "如何部署模型",
            "怎样使用BERT",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.SIMPLE_QUERY

    def test_simple_query_what_list(self, classifier):
        """测试简单查询：有哪些xxx"""
        questions = [
            "有哪些主流模型",
            "列出相关论文",
            "有哪些应用场景",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.SIMPLE_QUERY

    def test_simple_query_search(self, classifier):
        """测试简单查询：查询xxx"""
        questions = [
            "查询相关文档",
            "搜索Transformer相关内容",
            "查找BERT论文",
        ]
        for q in questions:
            assert classifier.classify(q) == IntentType.SIMPLE_QUERY

    def test_simple_query_default(self, classifier):
        """测试默认简单查询"""
        questions = [
            "深度学习",
            "Transformer模型",
            "knowledge graph",
        ]
        for q in questions:
            # 这些没有明确意图指示器，应该被分类为简单查询
            assert classifier.classify(q) == IntentType.SIMPLE_QUERY

    # ========== 边界情况测试 ==========

    def test_empty_question(self, classifier):
        """测试空问题"""
        assert classifier.classify("") == IntentType.SIMPLE_QUERY
        assert classifier.classify(None) == IntentType.SIMPLE_QUERY
        assert classifier.classify("   ") == IntentType.SIMPLE_QUERY

    def test_mixed_intent_priority(self, classifier):
        """测试多意图优先级"""
        # 引用类 > 工具调用类 > 比较类 > 推理类 > 定义类
        assert classifier.classify("为什么参考文献很重要") == IntentType.CITATION
        assert classifier.classify("计算模型参数量并比较性能") == IntentType.TOOL_CALL
        assert classifier.classify("为什么BERT和GPT的区别") == IntentType.COMPARISON

    def test_complexity_detection(self, classifier):
        """测试复杂问题检测"""
        complex_questions = [
            "比较BERT和GPT，同时列出应用场景",
            "分析数据并生成图表",
            "介绍Transformer，并且解释注意力机制",
        ]
        for q in complex_questions:
            assert classifier.is_complex_question(q) is True

        simple_questions = [
            "什么是RAG",
            "BERT论文的参考文献",
            "怎么使用模型",
        ]
        for q in simple_questions:
            assert classifier.is_complex_question(q) is False


class TestRouteDecision:
    """测试路由决策"""

    @pytest.fixture
    def classifier(self):
        """获取分类器实例"""
        return IntentClassifier()

    def test_route_topology_mapping(self, classifier):
        """测试路由拓扑映射"""
        # 引用类 -> graph
        route = classifier.get_route(IntentType.CITATION)
        assert route.topology == "graph"
        assert route.confidence == 1.0
        assert route.needs_agent is False

        # 比较类 -> complex
        route = classifier.get_route(IntentType.COMPARISON)
        assert route.topology == "complex"
        assert route.confidence == 1.0
        assert route.needs_agent is True

        # 工具调用类 -> complex
        route = classifier.get_route(IntentType.TOOL_CALL)
        assert route.topology == "complex"
        assert route.confidence == 1.0
        assert route.needs_agent is True

        # 定义类 -> vector
        route = classifier.get_route(IntentType.DEFINITION)
        assert route.topology == "vector"
        assert route.confidence == 0.95
        assert route.needs_agent is False

        # 简单查询 -> vector
        route = classifier.get_route(IntentType.SIMPLE_QUERY)
        assert route.topology == "vector"
        assert route.confidence == 0.85
        assert route.needs_agent is False

    def test_route_decision_dataclass(self, classifier):
        """测试路由决策数据类"""
        route = classifier.classify_with_route("什么是RAG")
        assert isinstance(route, RouteDecision)
        assert route.intent == IntentType.DEFINITION
        assert route.topology == "vector"
        assert isinstance(route.confidence, float)
        assert isinstance(route.reasoning, str)

    def test_classify_with_route(self, classifier):
        """测试一步分类和路由"""
        test_cases = [
            ("什么是BERT", IntentType.DEFINITION, "vector"),
            ("比较BERT和GPT", IntentType.COMPARISON, "complex"),
            ("为什么需要知识图谱", IntentType.REASONING, "vector"),
            ("BERT论文的参考文献", IntentType.CITATION, "graph"),
            ("计算模型参数量", IntentType.TOOL_CALL, "complex"),
            ("怎么使用RAG", IntentType.SIMPLE_QUERY, "vector"),
        ]

        for question, expected_intent, expected_topology in test_cases:
            route = classifier.classify_with_route(question)
            assert route.intent == expected_intent
            assert route.topology == expected_topology


class TestConvenienceFunctions:
    """测试便捷函数"""

    def test_classify_intent_function(self):
        """测试classify_intent便捷函数"""
        assert classify_intent("什么是RAG") == IntentType.DEFINITION
        assert classify_intent("比较BERT和GPT") == IntentType.COMPARISON

    def test_get_route_decision_function(self):
        """测试get_route_decision便捷函数"""
        route = get_route_decision(IntentType.CITATION)
        assert route.topology == "graph"

    def test_classify_and_route_function(self):
        """测试classify_and_route便捷函数"""
        route = classify_and_route("什么是Transformer")
        assert route.intent == IntentType.DEFINITION
        assert route.topology == "vector"

    def test_get_intent_classifier_singleton(self):
        """测试单例模式"""
        classifier1 = get_intent_classifier()
        classifier2 = get_intent_classifier()
        assert classifier1 is classifier2


class TestIntentKeywords:
    """测试意图关键词获取"""

    def test_get_keywords_definition(self):
        """测试获取定义类关键词"""
        classifier = IntentClassifier()
        keywords = classifier.get_intent_keywords(IntentType.DEFINITION)
        assert "什么是" in keywords
        assert "定义" in keywords
        assert "what is" in keywords

    def test_get_keywords_comparison(self):
        """测试获取比较类关键词"""
        classifier = IntentClassifier()
        keywords = classifier.get_intent_keywords(IntentType.COMPARISON)
        assert "比较" in keywords
        assert "对比" in keywords
        assert "compare" in keywords

    def test_get_keywords_all_intents(self):
        """测试所有意图的关键词"""
        classifier = IntentClassifier()
        for intent in IntentType:
            keywords = classifier.get_intent_keywords(intent)
            assert isinstance(keywords, list)
            assert len(keywords) > 0


class TestPerformance:
    """性能测试"""

    @pytest.fixture
    def classifier(self):
        """获取分类器实例"""
        return IntentClassifier()

    def test_classification_speed(self, classifier):
        """测试分类速度（应该在100ms内完成）"""
        import time

        questions = [
            "什么是RAG",
            "比较BERT和GPT",
            "为什么需要知识图谱",
            "BERT论文的参考文献",
            "计算模型参数量",
            "怎么使用BERT",
        ]

        start_time = time.time()
        for q in questions * 10:  # 重复10次测试
            classifier.classify(q)
        elapsed_time = time.time() - start_time

        # 60个问题的分类应该在100ms内完成
        assert elapsed_time < 0.1, f"分类速度过慢：{elapsed_time}秒"

    def test_route_decision_speed(self, classifier):
        """测试路由决策速度"""
        import time

        questions = [
            "什么是Transformer",
            "比较CNN和RNN",
            "为什么深度学习重要",
            "从BERT到GPT的引用路径",
            "统计文档数量",
            "如何实现RAG",
        ]

        start_time = time.time()
        for q in questions * 10:  # 重复10次测试
            classifier.classify_with_route(q)
        elapsed_time = time.time() - start_time

        # 60个问题的分类+路由应该在100ms内完成
        assert elapsed_time < 0.1, f"路由决策速度过慢：{elapsed_time}秒"


class TestEdgeCases:
    """边界情况和异常测试"""

    @pytest.fixture
    def classifier(self):
        """获取分类器实例"""
        return IntentClassifier()

    def test_chinese_and_english_mix(self, classifier):
        """测试中英文混合问题"""
        questions = [
            "What is 什么是知识图谱",
            "Compare比较BERT和GPT",
            "Why为什么需要RAG",
        ]
        # 这些混合问题可能匹配多个意图，测试优先级处理
        for q in questions:
            intent = classifier.classify(q)
            assert intent in IntentType

    def test_long_question(self, classifier):
        """测试长问题"""
        long_question = (
            "请详细解释什么是检索增强生成RAG技术，"
            "并且比较它与传统检索方法的区别和优势，"
            "同时列出主要的应用场景和实现方式"
        )
        # 长问题应该被正确分类
        intent = classifier.classify(long_question)
        assert intent in IntentType

    def test_special_characters(self, classifier):
        """测试包含特殊字符的问题"""
        questions = [
            "什么是BERT？",
            "比较Transformer vs. LSTM！",
            "为什么需要知识图谱...",
        ]
        for q in questions:
            intent = classifier.classify(q)
            assert intent in IntentType

    def test_case_insensitivity(self, classifier):
        """测试大小写不敏感"""
        questions = [
            "WHAT IS RAG",
            "COMPARE bert AND gpt",
            "WHY USE KNOWLEDGE GRAPH",
        ]
        expected_intents = [
            IntentType.DEFINITION,
            IntentType.COMPARISON,
            IntentType.REASONING,
        ]
        for q, expected in zip(questions, expected_intents):
            assert classifier.classify(q) == expected