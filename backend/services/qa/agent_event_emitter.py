"""Agent 事件发送器，用于实时推送 Agent 思考过程到前端"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

logger = logging.getLogger(__name__)


class EventBuffer:
    """事件缓冲器，防止过于频繁发送事件"""

    def __init__(self, min_interval_ms: int = 100):
        """
        初始化事件缓冲器

        Args:
            min_interval_ms: 最小发送间隔（毫秒）
        """
        self.min_interval_ms = min_interval_ms
        self.last_emit_time: Dict[str, float] = {}
        self.buffer: deque = deque(maxlen=100)

    def should_emit(self, event_type: str) -> bool:
        """
        检查是否应该发送事件

        Args:
            event_type: 事件类型

        Returns:
            是否应该发送
        """
        # 不限制关键事件
        critical_events = {
            "complexity_evaluation",
            "plan_created",
            "step_started",
            "step_completed",
            "answer_generating",
            "answer_completed",
            "error",
        }

        if event_type in critical_events:
            return True

        # 检查距离上次发送的时间间隔
        now = time.time()
        last_time = self.last_emit_time.get(event_type, 0)
        elapsed_ms = (now - last_time) * 1000

        if elapsed_ms >= self.min_interval_ms:
            self.last_emit_time[event_type] = now
            return True

        return False

    def add_to_buffer(self, event: str) -> None:
        """将事件添加到缓冲区"""
        self.buffer.append(event)

    def flush_buffer(self) -> List[str]:
        """清空缓冲区并返回所有事件"""
        events = list(self.buffer)
        self.buffer.clear()
        return events


class AgentEventEmitter:
    """Agent 事件发送器，用于生成 SSE 格式的思考过程事件"""

    # 事件缓冲器实例
    _buffer: Optional[EventBuffer] = None

    @classmethod
    def get_buffer(cls) -> EventBuffer:
        """获取事件缓冲器实例"""
        if cls._buffer is None:
            cls._buffer = EventBuffer(min_interval_ms=100)
        return cls._buffer

    @staticmethod
    def _get_timestamp() -> str:
        """获取当前时间戳（ISO 8601格式）"""
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    @staticmethod
    def _emit_event(event_type: str, data: Dict[str, Any]) -> str:
        """
        发送事件的基础方法

        Args:
            event_type: 事件类型
            data: 事件数据

        Returns:
            SSE 格式的事件字符串
        """
        event = {
            "event_type": event_type,
            "timestamp": AgentEventEmitter._get_timestamp(),
            **data
        }
        return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    @staticmethod
    def emit_complexity_evaluation(
        score: float,
        threshold: float,
        use_agent: bool,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        发送复杂度评估结果事件

        Args:
            score: 复杂度分数
            threshold: Agent 触发阈值
            use_agent: 是否使用 Agent
            details: 详细评分信息（可选）

        Returns:
            SSE 格式的事件字符串
        """
        data = {
            "score": round(score, 3),
            "threshold": round(threshold, 3),
            "use_agent": use_agent
        }
        if details:
            data["details"] = {
                "length_score": round(details.get("length_score", 0), 3),
                "comparison_score": round(details.get("comparison_score", 0), 3),
                "reasoning_score": round(details.get("reasoning_score", 0), 3),
                "tool_score": round(details.get("tool_score", 0), 3),
                "multi_entity_score": round(details.get("multi_entity_score", 0), 3),
                "matched_keywords": details.get("matched_keywords", [])
            }

        logger.debug(
            f"emit_complexity_evaluation: score={score}, threshold={threshold}, use_agent={use_agent}"
        )
        return AgentEventEmitter._emit_event("complexity_evaluation", data)

    @staticmethod
    def emit_plan_created(
        plan: Dict[str, Any]
    ) -> str:
        """
        发送 Agent 规划完成事件

        Args:
            plan: 规划信息，包含：
                - question: 原始问题
                - topology: 路由拓扑
                - estimated_steps: 预估步骤数
                - tools: 将要使用的工具列表
                - sub_questions: 拆解的子问题（可选）

        Returns:
            SSE 格式的事件字符串
        """
        plan_id = str(uuid4())
        data = {
            "plan_id": plan_id,
            "question": plan.get("question", ""),
            "topology": plan.get("topology", "unknown"),
            "estimated_steps": plan.get("estimated_steps", 1),
            "tools": plan.get("tools", [])
        }
        if plan.get("sub_questions"):
            data["sub_questions"] = plan["sub_questions"]

        logger.debug(
            f"emit_plan_created: plan_id={plan_id}, topology={data['topology']}, "
            f"estimated_steps={data['estimated_steps']}"
        )
        return AgentEventEmitter._emit_event("plan_created", data)

    @staticmethod
    def emit_step_started(
        step_id: str,
        step_name: str,
        step_number: Optional[int] = None,
        action: Optional[str] = None,
        arguments: Optional[Dict[str, Any]] = None,
        parent_step_id: Optional[str] = None
    ) -> str:
        """
        发送步骤开始执行事件

        Args:
            step_id: 步骤唯一标识
            step_name: 步骤名称
            step_number: 步骤序号（可选）
            action: 执行的动作（可选）
            arguments: 动作参数（可选）
            parent_step_id: 父步骤ID（可选，用于嵌套步骤）

        Returns:
            SSE 格式的事件字符串
        """
        data = {
            "step_id": step_id,
            "step_name": step_name,
            "status": "started"
        }
        if step_number is not None:
            data["step_number"] = step_number
        if action:
            data["action"] = action
        if arguments:
            data["arguments"] = arguments
        if parent_step_id:
            data["parent_step_id"] = parent_step_id

        logger.debug(f"emit_step_started: step_id={step_id}, step_name={step_name}")
        return AgentEventEmitter._emit_event("step_started", data)

    @staticmethod
    def emit_step_progress(
        step_id: str,
        progress: Union[int, float],
        message: Optional[str] = None,
        intermediate_result: Optional[Any] = None
    ) -> str:
        """
        发送步骤执行进度事件

        Args:
            step_id: 对应的步骤ID
            progress: 进度百分比 (0-100)
            message: 进度消息（可选）
            intermediate_result: 中间结果（可选）

        Returns:
            SSE 格式的事件字符串
        """
        buffer = AgentEventEmitter.get_buffer()
        if not buffer.should_emit("step_progress"):
            # 不发送，但将事件添加到缓冲区
            event = AgentEventEmitter._emit_event("step_progress", {
                "step_id": step_id,
                "status": "running",
                "progress": round(progress, 1)
            })
            buffer.add_to_buffer(event)
            return ""

        data = {
            "step_id": step_id,
            "status": "running",
            "progress": round(progress, 1)
        }
        if message:
            data["message"] = message
        if intermediate_result is not None:
            data["intermediate_result"] = intermediate_result

        logger.debug(
            f"emit_step_progress: step_id={step_id}, progress={progress}, message={message}"
        )
        return AgentEventEmitter._emit_event("step_progress", data)

    @staticmethod
    def emit_step_completed(
        step_id: str,
        step_name: str,
        result: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[int] = None
    ) -> str:
        """
        发送步骤执行完成事件

        Args:
            step_id: 对应的步骤ID
            step_name: 步骤名称
            result: 执行结果（可选）
            duration_ms: 执行时长（毫秒，可选）

        Returns:
            SSE 格式的事件字符串
        """
        data = {
            "step_id": step_id,
            "step_name": step_name,
            "status": "done"
        }
        if result:
            data["result"] = result
        if duration_ms is not None:
            data["duration_ms"] = duration_ms

        logger.debug(
            f"emit_step_completed: step_id={step_id}, step_name={step_name}, "
            f"result={result}, duration_ms={duration_ms}"
        )
        return AgentEventEmitter._emit_event("step_completed", data)

    @staticmethod
    def emit_evidence_found(
        evidence: Dict[str, Any]
    ) -> str:
        """
        发送发现新证据事件

        Args:
            evidence: 证据信息，包含：
                - step_id: 发现证据的步骤ID
                - evidence_type: 证据类型
                - evidence_id: 证据唯一标识
                - content: 证据内容摘要（限制长度≤200字符）
                - source: 证据来源
                - relevance_score: 相关性分数

        Returns:
            SSE 格式的事件字符串
        """
        # 限制内容长度
        content = evidence.get("content", "")
        if len(content) > 200:
            content = content[:197] + "..."

        data = {
            "step_id": evidence.get("step_id", ""),
            "evidence_type": evidence.get("evidence_type", "document"),
            "evidence_id": evidence.get("evidence_id", str(uuid4())),
            "content": content,
            "source": evidence.get("source", {}),
            "relevance_score": round(evidence.get("relevance_score", 0), 3)
        }

        logger.debug(
            f"emit_evidence_found: evidence_id={data['evidence_id']}, "
            f"evidence_type={data['evidence_type']}"
        )
        return AgentEventEmitter._emit_event("evidence_found", data)

    @staticmethod
    def emit_reasoning(
        content: str,
        reasoning_type: Optional[str] = None,
        step_id: Optional[str] = None,
        confidence: Optional[float] = None
    ) -> str:
        """
        发送推理过程事件

        Args:
            content: 推理内容
            reasoning_type: 推理类型（可选）
            step_id: 关联的步骤ID（可选）
            confidence: 置信度（可选）

        Returns:
            SSE 格式的事件字符串
        """
        buffer = AgentEventEmitter.get_buffer()
        if not buffer.should_emit("reasoning"):
            # 不发送，但将事件添加到缓冲区
            event = AgentEventEmitter._emit_event("reasoning", {
                "content": content
            })
            buffer.add_to_buffer(event)
            return ""

        data = {
            "content": content
        }
        if reasoning_type:
            data["reasoning_type"] = reasoning_type
        if step_id:
            data["step_id"] = step_id
        if confidence is not None:
            data["confidence"] = round(confidence, 3)

        logger.debug(
            f"emit_reasoning: reasoning_type={reasoning_type}, content_length={len(content)}"
        )
        return AgentEventEmitter._emit_event("reasoning", data)

    @staticmethod
    def emit_answer_generating(
        total_evidence: int,
        sources_count: int,
        graph_entities: Optional[int] = None,
        graph_relations: Optional[int] = None
    ) -> str:
        """
        发送答案生成开始事件

        Args:
            total_evidence: 总证据数量
            sources_count: 文档源数量
            graph_entities: 图谱实体数量（可选）
            graph_relations: 图谱关系数量（可选）

        Returns:
            SSE 格式的事件字符串
        """
        data = {
            "status": "running",
            "total_evidence": total_evidence,
            "sources_count": sources_count
        }
        if graph_entities is not None:
            data["graph_entities"] = graph_entities
        if graph_relations is not None:
            data["graph_relations"] = graph_relations

        logger.debug(
            f"emit_answer_generating: total_evidence={total_evidence}, "
            f"sources_count={sources_count}"
        )
        return AgentEventEmitter._emit_event("answer_generating", data)

    @staticmethod
    def emit_answer_completed(
        answer: str,
        duration_ms: Optional[int] = None
    ) -> str:
        """
        发送答案生成完成事件

        Args:
            answer: 最终答案
            duration_ms: 答案生成时长（毫秒，可选）

        Returns:
            SSE 格式的事件字符串
        """
        data = {
            "status": "done",
            "answer_length": len(answer)
        }
        if duration_ms is not None:
            data["duration_ms"] = duration_ms

        logger.debug(
            f"emit_answer_completed: answer_length={len(answer)}, duration_ms={duration_ms}"
        )
        return AgentEventEmitter._emit_event("answer_completed", data)

    @staticmethod
    def emit_error(
        error_code: str,
        error_message: str,
        step_id: Optional[str] = None,
        error_details: Optional[Any] = None,
        recoverable: bool = False
    ) -> str:
        """
        发送错误事件

        Args:
            error_code: 错误代码
            error_message: 错误消息
            step_id: 发生错误的步骤ID（可选）
            error_details: 错误详情（可选）
            recoverable: 是否可恢复

        Returns:
            SSE 格式的事件字符串
        """
        data = {
            "error_code": error_code,
            "error_message": error_message,
            "recoverable": recoverable
        }
        if step_id:
            data["step_id"] = step_id
        if error_details is not None:
            data["error_details"] = error_details

        logger.error(
            f"emit_error: error_code={error_code}, error_message={error_message}, "
            f"step_id={step_id}, recoverable={recoverable}"
        )
        return AgentEventEmitter._emit_event("error", data)

    @staticmethod
    def flush_buffer() -> List[str]:
        """清空缓冲区并返回所有缓冲的事件"""
        buffer = AgentEventEmitter.get_buffer()
        return buffer.flush_buffer()


# 全局事件发送器实例
_event_emitter: Optional[AgentEventEmitter] = None


def get_event_emitter() -> AgentEventEmitter:
    """获取事件发送器实例"""
    global _event_emitter
    if _event_emitter is None:
        _event_emitter = AgentEventEmitter()
    return _event_emitter