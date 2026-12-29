"""Agent输出结构化验证器

提供Agent输出的容错解析和验证功能，支持：
- Pydantic模型验证
- 常见错误修复（字段缺失、类型错误）
- 降级策略（返回默认值）
- 批量验证接口
- 详细的验证日志

Task 7.2: 实现结构化输出验证器
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import ValidationError

from services.qa.agent_models import (
    ActionType,
    AgentPlan,
    AgentResult,
    QueryTopologyType,
    Step,
    StepStatus,
    StreamEvent,
    ToolArguments,
    ToolCall,
)


# 配置日志
logger = logging.getLogger(__name__)


class ValidationWarning:
    """验证警告记录"""

    def __init__(
        self,
        field: str,
        original_value: Any,
        fixed_value: Any,
        reason: str,
    ):
        self.field = field
        self.original_value = original_value
        self.fixed_value = fixed_value
        self.reason = reason

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "field": self.field,
            "original_value": str(self.original_value),
            "fixed_value": str(self.fixed_value),
            "reason": self.reason,
        }


class ValidationResult:
    """验证结果容器"""

    def __init__(
        self,
        success: bool,
        data: Optional[Any] = None,
        warnings: Optional[List[ValidationWarning]] = None,
        error_message: Optional[str] = None,
    ):
        self.success = success
        self.data = data
        self.warnings = warnings or []
        self.error_message = error_message

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        result = {
            "success": self.success,
            "warnings": [w.to_dict() for w in self.warnings],
        }
        if self.data:
            result["data"] = self.data.to_dict() if hasattr(self.data, "to_dict") else self.data
        if self.error_message:
            result["error_message"] = self.error_message
        return result


class AgentOutputValidator:
    """Agent输出结构化验证器

    提供三层验证策略：
    1. Pydantic严格验证
    2. 常见错误修复（字段缺失、类型错误）
    3. 降级策略（返回默认值）
    """

    # 默认值配置
    DEFAULT_ACTION = ActionType.SEMANTIC_SEARCH
    DEFAULT_QUERY = " "
    DEFAULT_TOP_K = 8
    DEFAULT_ANSWER = "无法生成有效答案"
    DEFAULT_QUESTION = "无法解析的问题"
    DEFAULT_TOPOLOGY = QueryTopologyType.COMPLEX

    def __init__(self, strict_mode: bool = False):
        """
        Args:
            strict_mode: 严格模式，禁用降级策略
        """
        self.strict_mode = strict_mode
        self._validation_stats = {
            "total_validations": 0,
            "successful_validations": 0,
            "fixed_validations": 0,
            "fallback_validations": 0,
        }

    def validate_plan(self, json_str: str) -> AgentPlan:
        """验证Agent规划输出

        Args:
            json_str: JSON字符串输入

        Returns:
            AgentPlan对象

        Raises:
            ValidationError: strict_mode=True且无法修复时抛出
        """
        self._validation_stats["total_validations"] += 1

        logger.info(f"开始验证AgentPlan: input_length={len(json_str)}")

        # 第一层：尝试Pydantic严格解析
        try:
            data_dict = self._parse_json_string(json_str)
            if data_dict:
                plan = AgentPlan(**data_dict)
                self._validation_stats["successful_validations"] += 1
                logger.info(f"AgentPlan验证成功(严格解析): action={plan.action}")
                return plan
        except (ValidationError, json.JSONDecodeError) as e:
            logger.debug(f"严格解析失败: {str(e)}")

        # 第二层：尝试修复常见错误
        try:
            fixed_data = self._fix_plan_errors(json_str)
            plan = AgentPlan(**fixed_data)
            self._validation_stats["fixed_validations"] += 1
            logger.info(f"AgentPlan验证成功(修复模式): action={plan.action}")
            return plan
        except (ValidationError, json.JSONDecodeError) as e:
            logger.warning(f"修复解析失败: {str(e)}")

        # 第三层：降级策略（返回默认值）
        if self.strict_mode:
            logger.error("严格模式下无法降级，验证失败")
            raise ValidationError.from_exception_data(
                title="AgentPlanValidationError",
                line_errors=[{"type": "value_error", "msg": "无法验证AgentPlan输出", "loc": ("__root__",)}],
            )

        default_plan = self._create_default_plan(json_str)
        self._validation_stats["fallback_validations"] += 1
        logger.warning(f"AgentPlan验证降级: action={default_plan.action}")
        return default_plan

    def validate_result(self, json_str: str) -> AgentResult:
        """验证Agent最终结果输出

        Args:
            json_str: JSON字符串输入

        Returns:
            AgentResult对象

        Raises:
            ValidationError: strict_mode=True且无法修复时抛出
        """
        self._validation_stats["total_validations"] += 1

        logger.info(f"开始验证AgentResult: input_length={len(json_str)}")

        # 第一层：尝试Pydantic严格解析
        try:
            data_dict = self._parse_json_string(json_str)
            if data_dict:
                result = AgentResult(**data_dict)
                self._validation_stats["successful_validations"] += 1
                logger.info(f"AgentResult验证成功(严格解析): answer_length={len(result.answer)}")
                return result
        except (ValidationError, json.JSONDecodeError) as e:
            logger.debug(f"严格解析失败: {str(e)}")

        # 第二层：尝试修复常见错误
        try:
            fixed_data = self._fix_result_errors(json_str)
            result = AgentResult(**fixed_data)
            self._validation_stats["fixed_validations"] += 1
            logger.info(f"AgentResult验证成功(修复模式): answer_length={len(result.answer)}")
            return result
        except (ValidationError, json.JSONDecodeError) as e:
            logger.warning(f"修复解析失败: {str(e)}")

        # 第三层：降级策略
        if self.strict_mode:
            logger.error("严格模式下无法降级，验证失败")
            raise ValidationError.from_exception_data(
                title="AgentResultValidationError",
                line_errors=[{"type": "value_error", "msg": "无法验证AgentResult输出", "loc": ("__root__",)}],
            )

        default_result = self._create_default_result(json_str)
        self._validation_stats["fallback_validations"] += 1
        logger.warning(f"AgentResult验证降级: answer_length={len(default_result.answer)}")
        return default_result

    def validate_stream_event(self, json_str: str) -> StreamEvent:
        """验证流式事件输出

        Args:
            json_str: JSON字符串输入

        Returns:
            StreamEvent对象

        Raises:
            ValidationError: strict_mode=True且无法修复时抛出
        """
        self._validation_stats["total_validations"] += 1

        logger.info(f"开始验证StreamEvent: input_length={len(json_str)}")

        # 第一层：尝试Pydantic严格解析
        try:
            data_dict = self._parse_json_string(json_str)
            if data_dict:
                event = StreamEvent(**data_dict)
                self._validation_stats["successful_validations"] += 1
                logger.info(f"StreamEvent验证成功(严格解析): type={event.type}")
                return event
        except (ValidationError, json.JSONDecodeError) as e:
            logger.debug(f"严格解析失败: {str(e)}")

        # 第二层：尝试修复常见错误
        try:
            fixed_data = self._fix_stream_event_errors(json_str)
            event = StreamEvent(**fixed_data)
            self._validation_stats["fixed_validations"] += 1
            logger.info(f"StreamEvent验证成功(修复模式): type={event.type}")
            return event
        except (ValidationError, json.JSONDecodeError) as e:
            logger.warning(f"修复解析失败: {str(e)}")

        # 第三层：降级策略
        if self.strict_mode:
            logger.error("严格模式下无法降级，验证失败")
            raise ValidationError.from_exception_data(
                title="StreamEventValidationError",
                line_errors=[{"type": "value_error", "msg": "无法验证StreamEvent输出", "loc": ("__root__",)}],
            )

        default_event = self._create_default_stream_event(json_str)
        self._validation_stats["fallback_validations"] += 1
        logger.warning(f"StreamEvent验证降级: type={default_event.type}")
        return default_event

    def validate_batch(
        self,
        items: List[Tuple[str, str]],
    ) -> List[ValidationResult]:
        """批量验证接口

        Args:
            items: 列表，每项为(type, json_str)格式
                type可选: "plan", "result", "stream_event"

        Returns:
            ValidationResult列表
        """
        results = []

        for validation_type, json_str in items:
            try:
                if validation_type == "plan":
                    data = self.validate_plan(json_str)
                elif validation_type == "result":
                    data = self.validate_result(json_str)
                elif validation_type == "stream_event":
                    data = self.validate_stream_event(json_str)
                else:
                    raise ValueError(f"未知的验证类型: {validation_type}")

                results.append(ValidationResult(success=True, data=data))
            except ValidationError as e:
                results.append(
                    ValidationResult(
                        success=False,
                        error_message=str(e),
                    )
                )
            except Exception as e:
                logger.error(f"批量验证异常: {str(e)}")
                results.append(
                    ValidationResult(
                        success=False,
                        error_message=f"验证异常: {str(e)}",
                    )
                )

        return results

    def get_validation_stats(self) -> Dict[str, int]:
        """获取验证统计信息"""
        return self._validation_stats.copy()

    def reset_validation_stats(self) -> None:
        """重置验证统计信息"""
        self._validation_stats = {
            "total_validations": 0,
            "successful_validations": 0,
            "fixed_validations": 0,
            "fallback_validations": 0,
        }

    # ==================== 内部方法 ====================

    def _parse_json_string(self, json_str: str) -> Optional[Dict[str, Any]]:
        """解析JSON字符串（支持多种格式）"""
        text = (json_str or "").strip()
        if not text:
            return None

        # 尝试直接解析
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

        # 尝试提取代码块中的JSON
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fence_match:
            try:
                obj = json.loads(fence_match.group(1))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

        # 尝试提取花括号包裹的内容
        brace_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
        if brace_match:
            try:
                obj = json.loads(brace_match.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

        return None

    def _fix_plan_errors(self, json_str: str) -> Dict[str, Any]:
        """修复AgentPlan常见错误"""
        data = self._parse_json_string(json_str)
        if not data:
            # 尝试提取action关键字
            action_match = re.search(r'action["\s:]+([a-z_]+)', json_str, re.IGNORECASE)
            if action_match:
                return {
                    "action": action_match.group(1).strip().lower(),
                    "arguments": {},
                }
            # 无法提取任何信息，返回空字典
            return {}

        # 修复action字段
        if "action" not in data or not data.get("action"):
            data["action"] = self.DEFAULT_ACTION.value
            logger.debug("修复缺失的action字段")

        # 修复action类型错误（字符串转枚举）
        action_value = str(data.get("action")).strip().lower()
        valid_actions = [a.value for a in ActionType]
        if action_value not in valid_actions:
            data["action"] = self.DEFAULT_ACTION.value
            logger.debug(f"修复无效的action字段: {action_value} -> {self.DEFAULT_ACTION.value}")

        # 修复arguments字段
        if "arguments" not in data:
            data["arguments"] = {}
            logger.debug("修复缺失的arguments字段")
        elif not isinstance(data.get("arguments"), dict):
            data["arguments"] = {}
            logger.debug("修复arguments类型错误")

        # 修复arguments中的必需参数
        action = data.get("action")
        if action == ActionType.SEMANTIC_SEARCH.value:
            if "query" not in data.get("arguments", {}):
                # 尝试从文本中提取query
                query_match = re.search(r'query["\s:]+([^"]+)', json_str, re.IGNORECASE)
                if query_match:
                    data["arguments"]["query"] = query_match.group(1).strip()
                else:
                    data["arguments"]["query"] = self.DEFAULT_QUERY
                logger.debug("修复semantic_search的query参数")

        return data

    def _fix_result_errors(self, json_str: str) -> Dict[str, Any]:
        """修复AgentResult常见错误"""
        data = self._parse_json_string(json_str)
        if not data:
            return {
                "answer": self.DEFAULT_ANSWER,
                "question": self.DEFAULT_QUESTION,
                "steps": [],
            }

        # 修复必需字段
        if "answer" not in data or not data.get("answer"):
            # 尝试提取文本内容作为答案
            content_match = re.search(r'content["\s:]+([^"]+)', json_str, re.IGNORECASE)
            if content_match:
                data["answer"] = content_match.group(1).strip()
            else:
                data["answer"] = self.DEFAULT_ANSWER
            logger.debug("修复缺失的answer字段")

        if "question" not in data or not data.get("question"):
            # 尝试从输入中提取问题
            question_match = re.search(r'question["\s:]+([^"]+)', json_str, re.IGNORECASE)
            if question_match:
                data["question"] = question_match.group(1).strip()
            else:
                data["question"] = self.DEFAULT_QUESTION
            logger.debug("修复缺失的question字段")

        # 修复steps字段
        if "steps" not in data:
            data["steps"] = []
            logger.debug("修复缺失的steps字段")
        elif not isinstance(data.get("steps"), list):
            data["steps"] = []
            logger.debug("修复steps类型错误")

        # 修复router_topology字段
        if "router_topology" in data:
            topology_value = str(data.get("router_topology")).strip().lower()
            valid_topologies = [t.value for t in QueryTopologyType]
            if topology_value not in valid_topologies:
                data["router_topology"] = self.DEFAULT_TOPOLOGY.value
                logger.debug(f"修复无效的router_topology: {topology_value}")

        # 修复数值字段范围
        if "sources_count" in data:
            try:
                count = int(data.get("sources_count", 0))
                data["sources_count"] = max(0, count)
            except (ValueError, TypeError):
                data["sources_count"] = 0
                logger.debug("修复sources_count类型错误")

        if "complexity_score" in data:
            try:
                score = float(data.get("complexity_score", 0.0))
                data["complexity_score"] = max(0.0, min(1.0, score))
            except (ValueError, TypeError):
                data["complexity_score"] = 0.0
                logger.debug("修复complexity_score类型错误")

        return data

    def _fix_stream_event_errors(self, json_str: str) -> Dict[str, Any]:
        """修复StreamEvent常见错误"""
        data = self._parse_json_string(json_str)
        if not data:
            # 尝试提取type关键字
            type_match = re.search(r'type["\s:]+([a-z_]+)', json_str, re.IGNORECASE)
            if type_match:
                return {
                    "type": type_match.group(1).strip().lower(),
                }
            return {"type": "end"}

        # 修复必需的type字段
        if "type" not in data or not data.get("type"):
            data["type"] = "end"
            logger.debug("修复缺失的type字段")

        # 修复type值（验证是否为合法事件类型）
        type_value = str(data.get("type")).strip().lower()
        valid_types = {
            "complexity_evaluation", "router", "step",
            "synthesize", "sources", "graph_context",
            "trace", "content", "end"
        }
        if type_value not in valid_types:
            data["type"] = "end"
            logger.debug(f"修复无效的type字段: {type_value}")

        # 修复数值字段
        if "step" in data:
            try:
                step = int(data.get("step", 0))
                data["step"] = max(0, step)
            except (ValueError, TypeError):
                data["step"] = 0
                logger.debug("修复step类型错误")

        if "hits" in data:
            try:
                hits = int(data.get("hits", 0))
                data["hits"] = max(0, hits)
            except (ValueError, TypeError):
                data["hits"] = 0
                logger.debug("修复hits类型错误")

        if "score" in data:
            try:
                score = float(data.get("score", 0.0))
                data["score"] = max(0.0, min(1.0, score))
            except (ValueError, TypeError):
                data["score"] = 0.0
                logger.debug("修复score类型错误")

        return data

    def _create_default_plan(self, json_str: str) -> AgentPlan:
        """创建默认的AgentPlan（降级策略）"""
        # 尝试从输入中提取query
        query_match = re.search(r'query["\s:]+([^"]+)', json_str, re.IGNORECASE)
        query = query_match.group(1).strip() if query_match else "无法解析的查询"

        return AgentPlan(
            action=self.DEFAULT_ACTION,
            arguments={"query": query, "top_k": self.DEFAULT_TOP_K},
            reasoning="验证失败，使用默认规划",
            confidence=0.0,
        )

    def _create_default_result(self, json_str: str) -> AgentResult:
        """创建默认的AgentResult（降级策略）"""
        # 尝试提取原始问题
        question_match = re.search(r'question["\s:]+([^"]+)', json_str, re.IGNORECASE)
        question = question_match.group(1).strip() if question_match else self.DEFAULT_QUESTION

        # 尝试提取部分答案文本
        answer_match = re.search(r'answer["\s:]+([^"]+)', json_str, re.IGNORECASE)
        answer = answer_match.group(1).strip() if answer_match else self.DEFAULT_ANSWER

        return AgentResult(
            answer=answer,
            question=question,
            steps=[],
            sources_count=0,
            validation_warnings=["验证失败，使用降级结果"],
            used_agent=True,
        )

    def _create_default_stream_event(self, json_str: str) -> StreamEvent:
        """创建默认的StreamEvent（降级策略）"""
        # 尝试提取事件类型
        type_match = re.search(r'type["\s:]+([a-z_]+)', json_str, re.IGNORECASE)
        event_type = type_match.group(1).strip().lower() if type_match else "end"

        valid_types = {
            "complexity_evaluation", "router", "step",
            "synthesize", "sources", "graph_context",
            "trace", "content", "end"
        }

        if event_type not in valid_types:
            event_type = "end"

        return StreamEvent(type=event_type)


# ==================== 全局实例 ====================

_validator_instance: Optional[AgentOutputValidator] = None


def get_agent_output_validator(strict_mode: bool = False) -> AgentOutputValidator:
    """获取全局验证器实例"""
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = AgentOutputValidator(strict_mode=strict_mode)
    return _validator_instance


def reset_validator_instance() -> None:
    """重置全局验证器实例"""
    global _validator_instance
    _validator_instance = None


# ==================== 便捷验证函数 ====================


def validate_agent_plan(json_str: str, strict: bool = False) -> AgentPlan:
    """便捷验证函数：验证Agent规划"""
    validator = get_agent_output_validator(strict_mode=strict)
    return validator.validate_plan(json_str)


def validate_agent_result(json_str: str, strict: bool = False) -> AgentResult:
    """便捷验证函数：验证Agent结果"""
    validator = get_agent_output_validator(strict_mode=strict)
    return validator.validate_result(json_str)


def validate_stream_event(json_str: str, strict: bool = False) -> StreamEvent:
    """便捷验证函数：验证流式事件"""
    validator = get_agent_output_validator(strict_mode=strict)
    return validator.validate_stream_event(json_str)


def batch_validate(items: List[Tuple[str, str]]) -> List[ValidationResult]:
    """便捷验证函数：批量验证"""
    validator = get_agent_output_validator()
    return validator.validate_batch(items)


# ==================== 测试示例 ====================


def run_validator_examples() -> None:
    """运行验证器示例"""
    print("=" * 60)
    print("开始验证Agent输出验证器")
    print("=" * 60)

    validator = AgentOutputValidator()

    # 测试AgentPlan验证
    print("\n【测试AgentPlan验证】")

    # 正常JSON
    plan_json1 = '{"action": "semantic_search", "arguments": {"query": "机器学习"}}'
    plan1 = validator.validate_plan(plan_json1)
    print(f"✓ 正常JSON验证: action={plan1.action}, query={plan1.arguments.get('query')}")

    # 代码块格式
    plan_json2 = '```json\n{"action": "finish", "arguments": {}}\n```'
    plan2 = validator.validate_plan(plan_json2)
    print(f"✓ 代码块格式验证: action={plan2.action}")

    # 无效action
    plan_json3 = '{"action": "invalid_tool", "arguments": {"query": "test"}}'
    plan3 = validator.validate_plan(plan_json3)
    print(f"✓ 无效action降级: action={plan3.action} (原invalid_tool降级为semantic_search)")

    # 缺失字段
    plan_json4 = '{"arguments": {"query": "test"}}'
    plan4 = validator.validate_plan(plan_json4)
    print(f"✓ 缺失action字段修复: action={plan4.action}")

    # 纯文本（降级）
    plan_json5 = '执行语义检索'
    plan5 = validator.validate_plan(plan_json5)
    print(f"✓ 纯文本降级: action={plan5.action}")

    # 测试AgentResult验证
    print("\n【测试AgentResult验证】")

    # 正常JSON
    result_json1 = '{"answer": "机器学习是AI技术", "question": "什么是机器学习", "steps": []}'
    result1 = validator.validate_result(result_json1)
    print(f"✓ 正常JSON验证: answer_length={len(result1.answer)}")

    # 缺失answer字段
    result_json2 = '{"question": "测试问题", "steps": []}'
    result2 = validator.validate_result(result_json2)
    print(f"✓ 缺失answer字段修复: answer={result2.answer[:30]}...")

    # 测试StreamEvent验证
    print("\n【测试StreamEvent验证】")

    # 正常JSON
    event_json1 = '{"type": "step", "step": 1, "action": "semantic_search"}'
    event1 = validator.validate_stream_event(event_json1)
    print(f"✓ 正常JSON验证: type={event1.type}, step={event1.step}")

    # 无效type
    event_json2 = '{"type": "invalid_type"}'
    event2 = validator.validate_stream_event(event_json2)
    print(f"✓ 无效type降级: type={event2.type} (原invalid_type降级为end)")

    # 测试批量验证
    print("\n【测试批量验证】")

    batch_items = [
        ("plan", '{"action": "semantic_search", "arguments": {"query": "test"}}'),
        ("result", '{"answer": "测试答案", "question": "测试问题"}'),
        ("stream_event", '{"type": "end"}'),
    ]

    batch_results = validator.validate_batch(batch_items)
    success_count = sum(1 for r in batch_results if r.success)
    print(f"✓ 批量验证: {success_count}/{len(batch_results)} 成功")

    # 显示验证统计
    print("\n【验证统计】")
    stats = validator.get_validation_stats()
    print(f"总验证次数: {stats['total_validations']}")
    print(f"成功验证: {stats['successful_validations']}")
    print(f"修复验证: {stats['fixed_validations']}")
    print(f"降级验证: {stats['fallback_validations']}")

    print("=" * 60)
    print("✓ 验证器测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_validator_examples()