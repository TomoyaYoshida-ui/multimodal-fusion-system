"""Agent输出验证器全面异常输入测试

测试验证器的各种异常输入处理场景：
- 空字符串输入
- 纯文本输入（非JSON格式）
- 损坏的JSON（缺少花括号、引号不匹配）
- 缺失必填字段
- 字段类型错误
- 无效的枚举值
- 嵌套结构损坏
- 数组格式错误
- 带有代码块标记的JSON
- JSON前后有多余文本
- 超长JSON输入
- Unicode特殊字符
- 三层容错解析策略
- 批量验证功能
- strict模式和lenient模式的行为差异

Task 7.4: 测试各种异常输入的处理
"""

import pytest
import logging
from pydantic import ValidationError

from services.qa.agent_output_validator import (
    AgentOutputValidator,
    ValidationResult,
    ValidationWarning,
    get_agent_output_validator,
    reset_validator_instance,
    validate_agent_plan,
    validate_agent_result,
    validate_stream_event,
    batch_validate,
)
from services.qa.agent_models import (
    ActionType,
    AgentPlan,
    AgentResult,
    QueryTopologyType,
    StreamEvent,
)


logging.basicConfig(level=logging.DEBUG)


# ==================== 异常输入测试基类 ====================


class TestEmptyStringInput:
    """测试空字符串输入"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_empty_string_plan(self):
        """测试空字符串验证AgentPlan"""
        plan = self.validator.validate_plan("")
        assert plan.action == ActionType.SEMANTIC_SEARCH
        assert isinstance(plan.arguments, dict)

    def test_empty_string_result(self):
        """测试空字符串验证AgentResult"""
        result = self.validator.validate_result("")
        assert result.answer == "无法生成有效答案"
        assert result.question == ""
        assert result.steps == []

    def test_empty_string_stream_event(self):
        """测试空字符串验证StreamEvent"""
        event = self.validator.validate_stream_event("")
        assert event.type == "end"

    def test_whitespace_only_string(self):
        """测试仅含空白字符的字符串"""
        plan = self.validator.validate_plan("   \n\t  ")
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_none_input(self):
        """测试None输入（应安全处理）"""
        plan = self.validator.validate_plan(None)
        assert plan.action == ActionType.SEMANTIC_SEARCH


class TestPureTextInput:
    """测试纯文本输入（非JSON格式）"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_chinese_text_plan(self):
        """测试中文纯文本"""
        plan = self.validator.validate_plan("我想搜索关于机器学习的论文")
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_english_text_plan(self):
        """测试英文纯文本"""
        plan = self.validator.validate_plan("search for deep learning papers")
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_random_text_result(self):
        """测试随机文本验证Result"""
        result = self.validator.validate_result("这是一个随机的回答内容")
        assert result.answer is not None
        assert len(result.answer) > 0

    def test_action_keyword_in_text(self):
        """测试文本中包含action关键字"""
        plan = self.validator.validate_plan("action: finish 结束任务")
        assert plan.action == ActionType.FINISH

    def test_type_keyword_in_text(self):
        """测试文本中包含type关键字"""
        event = self.validator.validate_stream_event("type: step 开始第一步")
        assert event.type == "step"


class TestBrokenJsonInput:
    """测试损坏的JSON输入"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_missing_opening_brace(self):
        """测试缺少左花括号"""
        json_str = '"action": "semantic_search", "arguments": {}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_missing_closing_brace(self):
        """测试缺少右花括号"""
        json_str = '{"action": "semantic_search", "arguments": {}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_mismatched_quotes_single(self):
        """测试单引号不匹配"""
        json_str = "{'action': 'semantic_search'}"
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_trailing_comma(self):
        """测试尾随逗号"""
        json_str = '{"action": "semantic_search", "arguments": {},}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_missing_colon(self):
        """测试缺少冒号"""
        json_str = '{"action" "semantic_search", "arguments": {}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_invalid_escape_sequence(self):
        """测试无效转义序列"""
        json_str = '{"action": "semantic\\_search", "arguments": {}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_partial_json(self):
        """测试部分JSON"""
        json_str = '{"action": "s'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH


class TestMissingRequiredFields:
    """测试缺失必填字段"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_plan_missing_action(self):
        """测试Plan缺失action字段"""
        json_str = '{"arguments": {"query": "test"}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_plan_missing_arguments(self):
        """测试Plan缺失arguments字段"""
        json_str = '{"action": "semantic_search"}'
        plan = self.validator.validate_plan(json_str)
        assert isinstance(plan.arguments, dict)
        assert plan.arguments == {}

    def test_result_missing_answer(self):
        """测试Result缺失answer字段"""
        json_str = '{"question": "测试问题", "steps": []}'
        result = self.validator.validate_result(json_str)
        assert result.answer == "无法生成有效答案"

    def test_result_missing_question(self):
        """测试Result缺失question字段"""
        json_str = '{"answer": "测试答案", "steps": []}'
        result = self.validator.validate_result(json_str)
        assert result.question == ""

    def test_result_missing_steps(self):
        """测试Result缺失steps字段"""
        json_str = '{"answer": "测试答案", "question": "测试问题"}'
        result = self.validator.validate_result(json_str)
        assert result.steps == []

    def test_stream_event_missing_type(self):
        """测试StreamEvent缺失type字段"""
        json_str = '{"step": 1, "action": "search"}'
        event = self.validator.validate_stream_event(json_str)
        assert event.type == "end"

    def test_all_fields_missing_plan(self):
        """测试Plan所有必需字段都缺失"""
        json_str = '{}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH
        assert isinstance(plan.arguments, dict)

    def test_all_fields_missing_result(self):
        """测试Result所有必需字段都缺失"""
        json_str = '{}'
        result = self.validator.validate_result(json_str)
        assert result.answer is not None
        assert isinstance(result.steps, list)


class TestFieldTypeErrors:
    """测试字段类型错误"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_action_not_string(self):
        """测试action不是字符串"""
        json_str = '{"action": 123, "arguments": {}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_arguments_not_dict(self):
        """测试arguments不是字典"""
        test_cases = [
            '{"action": "semantic_search", "arguments": "string"}',
            '{"action": "semantic_search", "arguments": 123}',
            '{"action": "semantic_search", "arguments": ["list"]}',
            '{"action": "semantic_search", "arguments": null}',
        ]
        for json_str in test_cases:
            plan = self.validator.validate_plan(json_str)
            assert isinstance(plan.arguments, dict)

    def test_steps_not_list(self):
        """测试steps不是列表"""
        test_cases = [
            '{"answer": "test", "question": "test", "steps": "string"}',
            '{"answer": "test", "question": "test", "steps": 123}',
            '{"answer": "test", "question": "test", "steps": {}}',
        ]
        for json_str in test_cases:
            result = self.validator.validate_result(json_str)
            assert isinstance(result.steps, list)

    def test_sources_count_not_int(self):
        """测试sources_count不是整数"""
        json_str = '{"answer": "test", "question": "test", "sources_count": "not_a_number"}'
        result = self.validator.validate_result(json_str)
        assert result.sources_count == 0

    def test_complexity_score_not_float(self):
        """测试complexity_score不是浮点数"""
        json_str = '{"answer": "test", "question": "test", "complexity_score": "high"}'
        result = self.validator.validate_result(json_str)
        assert result.complexity_score == 0.0

    def test_step_not_int(self):
        """测试step不是整数"""
        json_str = '{"type": "step", "step": "first"}'
        event = self.validator.validate_stream_event(json_str)
        assert event.step == 0

    def test_hits_not_int(self):
        """测试hits不是整数"""
        json_str = '{"type": "step", "hits": "many"}'
        event = self.validator.validate_stream_event(json_str)
        assert event.hits == 0

    def test_score_not_float(self):
        """测试score不是浮点数"""
        json_str = '{"type": "complexity_evaluation", "score": "very_high"}'
        event = self.validator.validate_stream_event(json_str)
        assert event.score == 0.0


class TestInvalidEnumValues:
    """测试无效的枚举值"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_invalid_action_value(self):
        """测试无效的action值"""
        invalid_actions = [
            "unknown_tool",
            "invalid_action",
            "search",
            "",
            "SEMANTIC_SEARCH",
        ]
        for action in invalid_actions:
            json_str = f'{{"action": "{action}", "arguments": {{}}}}'
            plan = self.validator.validate_plan(json_str)
            assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_invalid_router_topology(self):
        """测试无效的router_topology值"""
        invalid_topologies = [
            "invalid",
            "unknown",
            "",
            "VECTOR",
        ]
        for topology in invalid_topologies:
            json_str = f'{{"answer": "test", "question": "test", "router_topology": "{topology}"}}'
            result = self.validator.validate_result(json_str)
            assert result.router_topology == QueryTopologyType.COMPLEX

    def test_invalid_stream_event_type(self):
        """测试无效的事件类型"""
        invalid_types = [
            "invalid_type",
            "unknown",
            "",
            "STEP",
        ]
        for event_type in invalid_types:
            json_str = f'{{"type": "{event_type}"}}'
            event = self.validator.validate_stream_event(json_str)
            assert event.type == "end"

    def test_case_insensitive_action(self):
        """测试action大小写不敏感"""
        json_str = '{"action": "SEMANTIC_SEARCH", "arguments": {"query": "test"}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH


class TestNestedStructureDamage:
    """测试嵌套结构损坏"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_broken_nested_arguments(self):
        """测试嵌套arguments结构损坏"""
        json_str = '{"action": "semantic_search", "arguments": {"query": "test", "top_k": }}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_deeply_nested_broken_json(self):
        """测试深层嵌套损坏的JSON"""
        json_str = '{"a": {"b": {"c": {"d": "value"'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_result_with_broken_step(self):
        """测试Result中包含损坏的step"""
        json_str = '''{
            "answer": "test answer",
            "question": "test question",
            "steps": [
                {"step": 1, "action": "search", "status": "done"},
                {"step": 2, "action": "broken", "status": }
            ]
        }'''
        result = self.validator.validate_result(json_str)
        assert result.answer is not None
        assert isinstance(result.steps, list)

    def test_result_with_completely_broken_steps(self):
        """测试Result中steps数组完全损坏"""
        json_str = '{"answer": "test", "question": "test", "steps": [{"step": 1, "action": "test"'
        result = self.validator.validate_result(json_str)
        assert result.answer is not None
        assert isinstance(result.steps, list)


class TestArrayFormatErrors:
    """测试数组格式错误"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_steps_empty_array(self):
        """测试空数组steps"""
        json_str = '{"answer": "test", "question": "test", "steps": []}'
        result = self.validator.validate_result(json_str)
        assert result.steps == []

    def test_steps_with_invalid_items(self):
        """测试steps包含无效项"""
        json_str = '''{
            "answer": "test",
            "question": "test",
            "steps": [
                "not_a_dict",
                123,
                null,
                {"step": 1, "action": "search", "status": "done"}
            ]
        }'''
        result = self.validator.validate_result(json_str)
        assert isinstance(result.steps, list)

    def test_file_ids_not_array(self):
        """测试file_ids不是数组"""
        json_str = '{"action": "semantic_search", "arguments": {"query": "test", "file_ids": "not_array"}}'
        plan = self.validator.validate_plan(json_str)
        assert isinstance(plan.arguments, dict)

    def test_nested_array_broken(self):
        """测试嵌套数组损坏"""
        json_str = '{"action": "semantic_search", "arguments": {"query": "test", "file_ids": ["id1", "id2"'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH


class TestCodeBlockJson:
    """测试带有代码块标记的JSON"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_json_code_block_with_language(self):
        """测试带语言标识的代码块"""
        json_str = '```json\n{"action": "finish", "arguments": {}}\n```'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.FINISH

    def test_json_code_block_without_language(self):
        """测试不带语言标识的代码块"""
        json_str = '```\n{"action": "list_papers", "arguments": {}}\n```'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.LIST_PAPERS

    def test_code_block_with_extra_text(self):
        """测试代码块前后有额外文本"""
        json_str = '''好的，我将为您规划以下步骤：
```json
{"action": "semantic_search", "arguments": {"query": "机器学习"}}
```
希望这对您有帮助。'''
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH
        assert plan.arguments.get("query") == "机器学习"

    def test_code_block_with_broken_json(self):
        """测试代码块中的损坏JSON"""
        json_str = '```json\n{"action": "semantic_search", "arguments": \n```'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_multiple_code_blocks(self):
        """测试多个代码块（应取第一个）"""
        json_str = '''```json
{"action": "finish", "arguments": {}}
```
```json
{"action": "list_papers", "arguments": {}}
```'''
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.FINISH


class TestJsonWithSurroundingText:
    """测试JSON前后有多余文本"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_json_with_prefix_text(self):
        """测试JSON前有文本"""
        json_str = '基于您的问题，我规划如下： {"action": "semantic_search", "arguments": {"query": "test"}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_json_with_suffix_text(self):
        """测试JSON后有文本"""
        json_str = '{"action": "semantic_search", "arguments": {"query": "test"}} 以上是我的规划。'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_json_both_sides_text(self):
        """测试JSON两侧都有文本"""
        json_str = '好的，{"action": "finish", "arguments": {}} 任务结束。'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.FINISH

    def test_json_in_long_paragraph(self):
        """测试JSON嵌在长段落中"""
        json_str = '''经过仔细分析您的问题，我认为需要执行以下操作：
首先进行语义检索，
{"action": "semantic_search", "arguments": {"query": "深度学习"}}
然后根据结果进行综合分析。'''
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH
        assert plan.arguments.get("query") == "深度学习"


class TestVeryLongJsonInput:
    """测试超长JSON输入"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_long_answer_result(self):
        """测试超长答案文本"""
        long_answer = "这是一个很长的答案内容。" * 500
        json_str = f'{{"answer": "{long_answer}", "question": "测试问题"}}'
        result = self.validator.validate_result(json_str)
        assert len(result.answer) > 1000

    def test_long_query_plan(self):
        """测试超长查询参数"""
        long_query = "测试查询" * 200
        json_str = f'{{"action": "semantic_search", "arguments": {{"query": "{long_query}"}}}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_many_steps_result(self):
        """测试包含大量steps的Result"""
        steps = []
        for i in range(100):
            steps.append(f'{{"step": {i+1}, "action": "step_{i}", "status": "done"}}')
        steps_json = ", ".join(steps)
        json_str = f'{{"answer": "test", "question": "test", "steps": [{steps_json}]}}'
        result = self.validator.validate_result(json_str)
        assert isinstance(result.steps, list)

    def test_extremely_long_input(self):
        """测试极端超长输入"""
        very_long_text = "x" * 100000
        result = self.validator.validate_result(very_long_text)
        assert result.answer is not None


class TestUnicodeSpecialCharacters:
    """测试Unicode特殊字符"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_chinese_characters(self):
        """测试中文字符"""
        json_str = '{"action": "semantic_search", "arguments": {"query": "机器学习深度学习"}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.arguments.get("query") == "机器学习深度学习"

    def test_japanese_characters(self):
        """测试日文字符"""
        json_str = '{"action": "semantic_search", "arguments": {"query": "機械学習"}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.arguments.get("query") == "機械学習"

    def test_emoji_characters(self):
        """测试emoji字符"""
        json_str = '{"answer": "答案包含emoji 🚀✨", "question": "测试问题"}'
        result = self.validator.validate_result(json_str)
        assert "🚀" in result.answer
        assert "✨" in result.answer

    def test_special_unicode_symbols(self):
        """测试特殊Unicode符号"""
        json_str = '{"answer": "数学符号：∑∫∞≈≠≤≥", "question": "测试"}'
        result = self.validator.validate_result(json_str)
        assert "∑" in result.answer
        assert "∞" in result.answer

    def test_rtl_characters(self):
        """测试从右到左书写字符"""
        json_str = '{"answer": "Arabic: مرحبا بالعالم", "question": "test"}'
        result = self.validator.validate_result(json_str)
        assert "مرحبا" in result.answer

    def test_newline_and_tabs_in_strings(self):
        """测试字符串中的换行和制表符"""
        json_str = '{"answer": "第一行\\n第二行\\t缩进", "question": "测试"}'
        result = self.validator.validate_result(json_str)
        assert "\n" in result.answer
        assert "\t" in result.answer


# ==================== 三层容错解析策略测试 ====================


class TestThreeLayerToleranceStrategy:
    """测试三层容错解析策略"""

    def setup_method(self):
        self.validator = AgentOutputValidator()
        self.validator.reset_validation_stats()

    def test_layer1_strict_validation_pass(self):
        """测试第一层：Pydantic严格验证通过"""
        json_str = '{"action": "semantic_search", "arguments": {"query": "test"}}'
        plan = self.validator.validate_plan(json_str)

        stats = self.validator.get_validation_stats()
        assert stats["successful_validations"] == 1
        assert stats["fixed_validations"] == 0
        assert stats["fallback_validations"] == 0
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_layer2_fix_validation_pass(self):
        """测试第二层：修复后验证通过"""
        json_str = '{"arguments": {"query": "test"}}'
        plan = self.validator.validate_plan(json_str)

        stats = self.validator.get_validation_stats()
        assert stats["successful_validations"] == 0
        assert stats["fixed_validations"] == 1
        assert stats["fallback_validations"] == 0
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_layer3_fallback_validation(self):
        """测试第三层：降级策略生效"""
        json_str = '完全无效的输入'
        plan = self.validator.validate_plan(json_str)

        stats = self.validator.get_validation_stats()
        assert stats["successful_validations"] == 0
        assert stats["fixed_validations"] == 0
        assert stats["fallback_validations"] == 1
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_all_three_layers_result(self):
        """测试AgentResult的三层策略"""
        validator = AgentOutputValidator()
        validator.reset_validation_stats()

        # 第一层：严格验证
        result1 = validator.validate_result('{"answer": "a", "question": "q", "steps": []}')
        assert result1.answer == "a"

        # 第二层：修复验证
        result2 = validator.validate_result('{"question": "q", "steps": []}')
        assert result2.answer == "无法生成有效答案"

        # 第三层：降级验证
        result3 = validator.validate_result('garbage text')
        assert result3.answer is not None

        stats = validator.get_validation_stats()
        assert stats["total_validations"] == 3
        assert stats["successful_validations"] == 1
        assert stats["fixed_validations"] == 1
        assert stats["fallback_validations"] == 1

    def test_all_three_layers_stream_event(self):
        """测试StreamEvent的三层策略"""
        validator = AgentOutputValidator()
        validator.reset_validation_stats()

        # 第一层
        event1 = validator.validate_stream_event('{"type": "step", "step": 1}')
        assert event1.type == "step"

        # 第二层
        event2 = validator.validate_stream_event('{"step": 1}')
        assert event2.type == "end"

        # 第三层
        event3 = validator.validate_stream_event('random text')
        assert event3.type == "end"

        stats = validator.get_validation_stats()
        assert stats["total_validations"] == 3
        assert stats["successful_validations"] == 1
        assert stats["fixed_validations"] == 1
        assert stats["fallback_validations"] == 1

    def test_stats_total_correct(self):
        """测试统计总数正确"""
        for i in range(5):
            self.validator.validate_plan('{"action": "semantic_search", "arguments": {"query": "test"}}')

        for i in range(3):
            self.validator.validate_plan('{"arguments": {"query": "test"}}')

        for i in range(2):
            self.validator.validate_plan('invalid')

        stats = self.validator.get_validation_stats()
        assert stats["total_validations"] == 10
        assert stats["successful_validations"] == 5
        assert stats["fixed_validations"] == 3
        assert stats["fallback_validations"] == 2


# ==================== 批量验证功能测试 ====================


class TestBatchValidationComprehensive:
    """全面测试批量验证功能"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_batch_all_success(self):
        """测试批量验证全部成功"""
        items = [
            ("plan", '{"action": "semantic_search", "arguments": {"query": "test"}}'),
            ("result", '{"answer": "答案", "question": "问题"}'),
            ("stream_event", '{"type": "end"}'),
        ]
        results = self.validator.validate_batch(items)
        assert len(results) == 3
        assert all(r.success for r in results)

    def test_batch_all_fail_in_lenient_mode(self):
        """测试批量验证全部失败但lenient模式返回降级结果"""
        items = [
            ("plan", "invalid input 1"),
            ("result", "invalid input 2"),
            ("stream_event", "invalid input 3"),
        ]
        results = self.validator.validate_batch(items)
        assert len(results) == 3
        assert all(r.success for r in results)  # lenient模式下都应成功（降级）

    def test_batch_mixed_validity(self):
        """测试批量验证混合有效性"""
        items = [
            ("plan", '{"action": "finish", "arguments": {}}'),
            ("plan", '{"arguments": {"query": "test"}}'),  # 修复
            ("plan", "completely invalid"),  # 降级
        ]
        results = self.validator.validate_batch(items)
        assert len(results) == 3
        assert all(r.success for r in results)  # lenient模式都成功
        assert results[0].data.action == ActionType.FINISH
        assert results[1].data.action == ActionType.SEMANTIC_SEARCH
        assert results[2].data.action == ActionType.SEMANTIC_SEARCH

    def test_batch_empty_list(self):
        """测试批量验证空列表"""
        results = self.validator.validate_batch([])
        assert results == []

    def test_batch_with_invalid_type(self):
        """测试批量验证包含无效类型"""
        items = [
            ("plan", '{"action": "finish", "arguments": {}}'),
            ("invalid_type", '{"test": "value"}'),
            ("result", '{"answer": "test", "question": "test"}'),
        ]
        results = self.validator.validate_batch(items)
        assert len(results) == 3
        assert results[0].success is True
        assert results[1].success is False
        assert "未知的验证类型" in results[1].error_message
        assert results[2].success is True

    def test_batch_strict_mode_failures(self):
        """测试strict模式下批量验证失败"""
        strict_validator = AgentOutputValidator(strict_mode=True)
        items = [
            ("plan", '{"action": "semantic_search", "arguments": {"query": "test"}}'),
            ("plan", "invalid input"),
        ]
        results = strict_validator.validate_batch(items)
        assert len(results) == 2
        assert results[0].success is True
        assert results[1].success is False

    def test_batch_result_to_dict(self):
        """测试ValidationResult的to_dict方法"""
        items = [
            ("plan", '{"action": "finish", "arguments": {}}'),
        ]
        results = self.validator.validate_batch(items)
        result_dict = results[0].to_dict()
        assert "success" in result_dict
        assert "warnings" in result_dict
        assert result_dict["success"] is True

    def test_batch_exception_handling(self):
        """测试批量验证的异常处理"""
        items = [
            ("plan", None),  # None输入
        ]
        results = self.validator.validate_batch(items)
        assert len(results) == 1
        # lenient模式下应该成功（降级）
        assert results[0].success is True


# ==================== Strict vs Lenient模式测试 ====================


class TestStrictVsLenientMode:
    """测试strict模式和lenient模式的行为差异"""

    def test_strict_mode_invalid_json_raises(self):
        """测试strict模式下无效JSON抛出异常"""
        strict_validator = AgentOutputValidator(strict_mode=True)
        with pytest.raises(ValidationError):
            strict_validator.validate_plan("invalid json")

    def test_lenient_mode_invalid_json_falls_back(self):
        """测试lenient模式下无效JSON降级"""
        lenient_validator = AgentOutputValidator(strict_mode=False)
        plan = lenient_validator.validate_plan("invalid json")
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_strict_mode_missing_fields_raises(self):
        """测试strict模式下缺失字段是否抛出异常"""
        strict_validator = AgentOutputValidator(strict_mode=True)
        # 注意：缺失字段可能在第二层被修复，所以要看修复是否能通过
        # 完全损坏的JSON才会触发strict模式异常
        with pytest.raises(ValidationError):
            strict_validator.validate_plan("")

    def test_lenient_mode_missing_fields_fixed(self):
        """测试lenient模式下缺失字段被修复"""
        lenient_validator = AgentOutputValidator(strict_mode=False)
        plan = lenient_validator.validate_plan('{"arguments": {"query": "test"}}')
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_strict_mode_result_raises(self):
        """测试strict模式下Result验证失败抛出异常"""
        strict_validator = AgentOutputValidator(strict_mode=True)
        with pytest.raises(ValidationError):
            strict_validator.validate_result("garbage")

    def test_lenient_mode_result_falls_back(self):
        """测试lenient模式下Result验证失败降级"""
        lenient_validator = AgentOutputValidator(strict_mode=False)
        result = lenient_validator.validate_result("garbage")
        assert result.answer is not None

    def test_strict_mode_stream_event_raises(self):
        """测试strict模式下StreamEvent验证失败抛出异常"""
        strict_validator = AgentOutputValidator(strict_mode=True)
        with pytest.raises(ValidationError):
            strict_validator.validate_stream_event("garbage")

    def test_lenient_mode_stream_event_falls_back(self):
        """测试lenient模式下StreamEvent验证失败降级"""
        lenient_validator = AgentOutputValidator(strict_mode=False)
        event = lenient_validator.validate_stream_event("garbage")
        assert event.type == "end"

    def test_strict_mode_valid_json_passes(self):
        """测试strict模式下有效JSON正常通过"""
        strict_validator = AgentOutputValidator(strict_mode=True)
        plan = strict_validator.validate_plan(
            '{"action": "semantic_search", "arguments": {"query": "test"}}'
        )
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_convenience_functions_strict_param(self):
        """测试便捷函数的strict参数"""
        reset_validator_instance()
        # lenient模式
        plan1 = validate_agent_plan("invalid input", strict=False)
        assert plan1.action == ActionType.SEMANTIC_SEARCH

        reset_validator_instance()
        # strict模式
        with pytest.raises(ValidationError):
            validate_agent_plan("invalid input", strict=True)


# ==================== ValidationWarning类测试 ====================


class TestValidationWarningClass:
    """测试ValidationWarning类"""

    def test_warning_creation(self):
        """测试创建ValidationWarning"""
        warning = ValidationWarning(
            field="action",
            original_value="invalid",
            fixed_value="semantic_search",
            reason="无效的action值",
        )
        assert warning.field == "action"
        assert warning.original_value == "invalid"
        assert warning.fixed_value == "semantic_search"
        assert warning.reason == "无效的action值"

    def test_warning_to_dict(self):
        """测试ValidationWarning的to_dict方法"""
        warning = ValidationWarning(
            field="action",
            original_value="invalid",
            fixed_value="semantic_search",
            reason="测试原因",
        )
        warning_dict = warning.to_dict()
        assert warning_dict["field"] == "action"
        assert warning_dict["original_value"] == "invalid"
        assert warning_dict["fixed_value"] == "semantic_search"
        assert warning_dict["reason"] == "测试原因"


# ==================== ValidationResult类测试 ====================


class TestValidationResultClass:
    """测试ValidationResult类"""

    def test_success_result(self):
        """测试成功的ValidationResult"""
        result = ValidationResult(success=True, data={"test": "value"})
        assert result.success is True
        assert result.data == {"test": "value"}
        assert result.warnings == []
        assert result.error_message is None

    def test_failure_result(self):
        """测试失败的ValidationResult"""
        result = ValidationResult(success=False, error_message="出错了")
        assert result.success is False
        assert result.data is None
        assert result.warnings == []
        assert result.error_message == "出错了"

    def test_result_with_warnings(self):
        """测试带警告的ValidationResult"""
        warning = ValidationWarning(
            field="test",
            original_value="old",
            fixed_value="new",
            reason="修复测试",
        )
        result = ValidationResult(success=True, data={}, warnings=[warning])
        assert len(result.warnings) == 1
        assert result.warnings[0].field == "test"

    def test_result_to_dict_success(self):
        """测试成功结果的to_dict"""
        result = ValidationResult(success=True, data=None)
        result_dict = result.to_dict()
        assert result_dict["success"] is True
        assert "warnings" in result_dict
        assert "data" not in result_dict  # data为None时不包含

    def test_result_to_dict_failure(self):
        """测试失败结果的to_dict"""
        result = ValidationResult(success=False, error_message="错误信息")
        result_dict = result.to_dict()
        assert result_dict["success"] is False
        assert result_dict["error_message"] == "错误信息"


# ==================== 全局实例测试 ====================


class TestGlobalInstanceManagement:
    """测试全局实例管理"""

    def test_get_validator_singleton(self):
        """测试验证器单例模式"""
        reset_validator_instance()
        v1 = get_agent_output_validator()
        v2 = get_agent_output_validator()
        assert v1 is v2

    def test_reset_validator_instance(self):
        """测试重置验证器实例"""
        v1 = get_agent_output_validator()
        reset_validator_instance()
        v2 = get_agent_output_validator()
        assert v1 is not v2

    def test_strict_mode_global_instance(self):
        """测试strict模式的全局实例"""
        reset_validator_instance()
        validator = get_agent_output_validator(strict_mode=True)
        assert validator.strict_mode is True


# ==================== 便捷函数测试 ====================


class TestConvenienceFunctions:
    """测试便捷验证函数"""

    def test_validate_agent_plan(self):
        """测试validate_agent_plan函数"""
        reset_validator_instance()
        plan = validate_agent_plan(
            '{"action": "finish", "arguments": {}}'
        )
        assert plan.action == ActionType.FINISH

    def test_validate_agent_result(self):
        """测试validate_agent_result函数"""
        reset_validator_instance()
        result = validate_agent_result(
            '{"answer": "答案", "question": "问题"}'
        )
        assert result.answer == "答案"
        assert result.question == "问题"

    def test_validate_stream_event_function(self):
        """测试validate_stream_event函数"""
        reset_validator_instance()
        event = validate_stream_event('{"type": "router", "topology": "graph"}')
        assert event.type == "router"
        assert event.topology == "graph"

    def test_batch_validate_function(self):
        """测试batch_validate函数"""
        reset_validator_instance()
        items = [
            ("plan", '{"action": "finish", "arguments": {}}'),
            ("result", '{"answer": "test", "question": "test"}'),
        ]
        results = batch_validate(items)
        assert len(results) == 2
        assert all(r.success for r in results)


# ==================== 边缘情况综合测试 ====================


class TestComprehensiveEdgeCases:
    """综合边缘情况测试"""

    def setup_method(self):
        self.validator = AgentOutputValidator()

    def test_json_with_extra_whitespace(self):
        """测试带大量空白字符的JSON"""
        json_str = '\n\n   {"action" : "finish" ,  "arguments" : { }  }\n\n'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.FINISH

    def test_json_with_escaped_quotes(self):
        """测试带转义引号的JSON"""
        json_str = '{"answer": "He said \\"hello\\"", "question": "test"}'
        result = self.validator.validate_result(json_str)
        assert 'hello' in result.answer

    def test_plan_with_all_optional_fields(self):
        """测试包含所有可选字段的Plan"""
        json_str = '''{
            "action": "semantic_search",
            "arguments": {"query": "test"},
            "reasoning": "这是规划理由",
            "confidence": 0.85
        }'''
        plan = self.validator.validate_plan(json_str)
        assert plan.reasoning == "这是规划理由"
        assert plan.confidence == 0.85

    def test_result_with_all_optional_fields(self):
        """测试包含所有可选字段的Result"""
        json_str = '''{
            "answer": "测试答案",
            "question": "测试问题",
            "steps": [],
            "router_topology": "vector",
            "sources_count": 5,
            "graph_context_available": true,
            "total_steps": 3,
            "execution_time_ms": 1500.5,
            "complexity_score": 0.65,
            "used_agent": true,
            "validation_warnings": ["warning1"]
        }'''
        result = self.validator.validate_result(json_str)
        assert result.router_topology == QueryTopologyType.VECTOR
        assert result.sources_count == 5
        assert result.graph_context_available is True
        assert result.total_steps == 3
        assert result.execution_time_ms == 1500.5
        assert result.complexity_score == 0.65
        assert result.used_agent is True
        assert len(result.validation_warnings) == 1

    def test_result_with_zero_values(self):
        """测试包含零值的Result（确保零值不被当作缺失）"""
        json_str = '''{
            "answer": "测试答案",
            "question": "测试问题",
            "sources_count": 0,
            "total_steps": 0,
            "complexity_score": 0.0
        }'''
        result = self.validator.validate_result(json_str)
        assert result.sources_count == 0
        assert result.total_steps == 0
        assert result.complexity_score == 0.0

    def test_plan_with_empty_action(self):
        """测试action为空字符串"""
        json_str = '{"action": "", "arguments": {}}'
        plan = self.validator.validate_plan(json_str)
        assert plan.action == ActionType.SEMANTIC_SEARCH

    def test_result_with_empty_strings(self):
        """测试包含空字符串的Result"""
        json_str = '{"answer": "", "question": ""}'
        result = self.validator.validate_result(json_str)
        # answer为空应该被修复
        assert len(result.answer) > 0

    def test_numeric_field_boundary_values(self):
        """测试数值字段边界值"""
        json_str = '{"type": "complexity_evaluation", "score": 0.0}'
        event = self.validator.validate_stream_event(json_str)
        assert event.score == 0.0

        json_str = '{"type": "complexity_evaluation", "score": 1.0}'
        event = self.validator.validate_stream_event(json_str)
        assert event.score == 1.0

    def test_negative_numeric_fields_clamped(self):
        """测试负数数值字段被截断"""
        json_str = '{"answer": "test", "question": "test", "sources_count": -5}'
        result = self.validator.validate_result(json_str)
        assert result.sources_count == 0

    def test_overflow_numeric_fields_clamped(self):
        """测试超出范围的数值字段被截断"""
        json_str = '{"answer": "test", "question": "test", "complexity_score": 2.5}'
        result = self.validator.validate_result(json_str)
        assert result.complexity_score == 1.0

        json_str = '{"answer": "test", "question": "test", "complexity_score": -0.5}'
        result = self.validator.validate_result(json_str)
        assert result.complexity_score == 0.0

    def test_html_content_in_strings(self):
        """测试字符串中包含HTML内容"""
        json_str = '{"answer": "<p>这是HTML内容</p>", "question": "test"}'
        result = self.validator.validate_result(json_str)
        assert "<p>" in result.answer

    def test_markdown_content_in_strings(self):
        """测试字符串中包含Markdown内容"""
        json_str = '{"answer": "**粗体** *斜体* `代码`", "question": "test"}'
        result = self.validator.validate_result(json_str)
        assert "**粗体**" in result.answer
        assert "`代码`" in result.answer


# ==================== 统计功能测试 ====================


class TestValidationStatistics:
    """测试验证统计功能"""

    def setup_method(self):
        self.validator = AgentOutputValidator()
        self.validator.reset_validation_stats()

    def test_initial_stats_all_zero(self):
        """测试初始统计全为零"""
        stats = self.validator.get_validation_stats()
        assert stats["total_validations"] == 0
        assert stats["successful_validations"] == 0
        assert stats["fixed_validations"] == 0
        assert stats["fallback_validations"] == 0

    def test_stats_after_mixed_validations(self):
        """测试混合验证后的统计"""
        # 成功验证
        self.validator.validate_plan('{"action": "finish", "arguments": {}}')
        self.validator.validate_result('{"answer": "a", "question": "q"}')

        # 修复验证
        self.validator.validate_plan('{"arguments": {"query": "test"}}')

        # 降级验证
        self.validator.validate_stream_event('random text')

        stats = self.validator.get_validation_stats()
        assert stats["total_validations"] == 4
        assert stats["successful_validations"] == 2
        assert stats["fixed_validations"] == 1
        assert stats["fallback_validations"] == 1

    def test_stats_reset_works(self):
        """测试统计重置功能"""
        self.validator.validate_plan('{"action": "finish", "arguments": {}}')
        assert self.validator.get_validation_stats()["total_validations"] == 1

        self.validator.reset_validation_stats()
        stats = self.validator.get_validation_stats()
        assert stats["total_validations"] == 0
        assert stats["successful_validations"] == 0

    def test_stats_is_copy(self):
        """测试返回的统计是副本"""
        stats1 = self.validator.get_validation_stats()
        stats1["total_validations"] = 999

        stats2 = self.validator.get_validation_stats()
        assert stats2["total_validations"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
