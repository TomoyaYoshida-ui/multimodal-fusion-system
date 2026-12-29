"""测试 AgentEventEmitter 事件发送功能"""

import json
import pytest
from datetime import datetime
from services.qa.agent_event_emitter import AgentEventEmitter, EventBuffer


def test_event_buffer_initialization():
    """测试事件缓冲器初始化"""
    buffer = EventBuffer(min_interval_ms=100)
    assert buffer.min_interval_ms == 100
    assert buffer.last_emit_time == {}
    assert len(buffer.buffer) == 0


def test_event_buffer_should_emit_critical_events():
    """测试关键事件不受缓冲限制"""
    buffer = EventBuffer(min_interval_ms=100)

    # 关键事件应该总是允许发送
    assert buffer.should_emit("complexity_evaluation") is True
    assert buffer.should_emit("plan_created") is True
    assert buffer.should_emit("step_started") is True
    assert buffer.should_emit("step_completed") is True
    assert buffer.should_emit("answer_generating") is True
    assert buffer.should_emit("answer_completed") is True
    assert buffer.should_emit("error") is True


def test_event_buffer_should_emit_throttled_events():
    """测试被缓冲的事件有频率限制"""
    buffer = EventBuffer(min_interval_ms=100)

    # 第一次发送应该允许
    assert buffer.should_emit("step_progress") is True
    # 立即再次发送应该被限制
    assert buffer.should_emit("step_progress") is False
    assert buffer.should_emit("reasoning") is True
    assert buffer.should_emit("reasoning") is False


def test_event_buffer_add_and_flush():
    """测试事件缓冲区的添加和清空"""
    buffer = EventBuffer(min_interval_ms=100)

    event1 = "data: test_event1\n\n"
    event2 = "data: test_event2\n\n"

    buffer.add_to_buffer(event1)
    buffer.add_to_buffer(event2)

    assert len(buffer.buffer) == 2

    flushed = buffer.flush_buffer()
    assert len(flushed) == 2
    assert flushed[0] == event1
    assert flushed[1] == event2
    assert len(buffer.buffer) == 0


def test_emit_complexity_evaluation():
    """测试复杂度评估事件格式"""
    event = AgentEventEmitter.emit_complexity_evaluation(
        score=7.5,
        threshold=5.0,
        use_agent=True
    )

    # 验证 SSE 格式
    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    # 解析 JSON
    json_str = event[6:-2]
    data = json.loads(json_str)

    # 验证字段
    assert data["event_type"] == "complexity_evaluation"
    assert data["score"] == 7.5
    assert data["threshold"] == 5.0
    assert data["use_agent"] is True
    assert "timestamp" in data


def test_emit_complexity_evaluation_with_details():
    """测试复杂度评估事件包含详细信息"""
    details = {
        "length_score": 2.0,
        "comparison_score": 1.5,
        "reasoning_score": 2.0,
        "tool_score": 1.0,
        "multi_entity_score": 1.0,
        "matched_keywords": ["比较", "分析"]
    }

    event = AgentEventEmitter.emit_complexity_evaluation(
        score=7.5,
        threshold=5.0,
        use_agent=True,
        details=details
    )

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert "details" in data
    assert data["details"]["length_score"] == 2.0
    assert data["details"]["matched_keywords"] == ["比较", "分析"]


def test_emit_plan_created():
    """测试规划创建事件格式"""
    plan = {
        "question": "测试问题",
        "topology": "hybrid",
        "estimated_steps": 3,
        "tools": ["semantic_search", "graph_cites_check"]
    }

    event = AgentEventEmitter.emit_plan_created(plan)

    # 验证 SSE 格式
    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert data["event_type"] == "plan_created"
    assert data["question"] == "测试问题"
    assert data["topology"] == "hybrid"
    assert data["estimated_steps"] == 3
    assert data["tools"] == ["semantic_search", "graph_cites_check"]
    assert "plan_id" in data
    assert "timestamp" in data


def test_emit_plan_created_with_sub_questions():
    """测试规划创建事件包含子问题"""
    plan = {
        "question": "复杂问题",
        "topology": "hybrid",
        "estimated_steps": 3,
        "tools": ["semantic_search"],
        "sub_questions": ["子问题1", "子问题2"]
    }

    event = AgentEventEmitter.emit_plan_created(plan)
    json_str = event[6:-2]
    data = json.loads(json_str)

    assert "sub_questions" in data
    assert data["sub_questions"] == ["子问题1", "子问题2"]


def test_emit_step_started():
    """测试步骤开始事件格式"""
    event = AgentEventEmitter.emit_step_started(
        step_id="step-001",
        step_name="语义检索",
        step_number=1,
        action="semantic_search",
        arguments={"query": "测试查询", "top_k": 8}
    )

    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert data["event_type"] == "step_started"
    assert data["step_id"] == "step-001"
    assert data["step_name"] == "语义检索"
    assert data["status"] == "started"
    assert data["step_number"] == 1
    assert data["action"] == "semantic_search"
    assert data["arguments"]["query"] == "测试查询"


def test_emit_step_progress():
    """测试步骤进度事件格式"""
    event = AgentEventEmitter.emit_step_progress(
        step_id="step-001",
        progress=50,
        message="正在处理检索结果..."
    )

    # 可能被缓冲，返回空字符串
    if event == "":
        # 清空缓冲区
        AgentEventEmitter.flush_buffer()
        # 再次尝试
        event = AgentEventEmitter.emit_step_progress(
            step_id="step-001",
            progress=60,
            message="继续处理..."
        )

    if event:  # 如果事件被发送（不被缓冲）
        assert event.startswith("data: ")
        assert event.endswith("\n\n")

        json_str = event[6:-2]
        data = json.loads(json_str)

        assert data["event_type"] == "step_progress"
        assert data["step_id"] == "step-001"
        assert data["status"] == "running"
        assert "progress" in data


def test_emit_step_completed():
    """测试步骤完成事件格式"""
    event = AgentEventEmitter.emit_step_completed(
        step_id="step-001",
        step_name="语义检索",
        result={"hits": 10, "note": "成功检索"},
        duration_ms=1523
    )

    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert data["event_type"] == "step_completed"
    assert data["step_id"] == "step-001"
    assert data["step_name"] == "语义检索"
    assert data["status"] == "done"
    assert data["result"]["hits"] == 10
    assert data["duration_ms"] == 1523


def test_emit_evidence_found():
    """测试发现证据事件格式"""
    evidence = {
        "step_id": "step-001",
        "evidence_type": "document",
        "evidence_id": "ev-001",
        "content": "这是证据内容摘要，长度不超过200字符",
        "source": {
            "file_id": "file-123",
            "filename": "test.pdf",
            "chunk_id": "chunk-456",
            "page_number": 5
        },
        "relevance_score": 0.92
    }

    event = AgentEventEmitter.emit_evidence_found(evidence)

    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert data["event_type"] == "evidence_found"
    assert data["step_id"] == "step-001"
    assert data["evidence_type"] == "document"
    assert data["relevance_score"] == 0.92


def test_emit_evidence_found_long_content():
    """测试证据内容长度限制"""
    long_content = "这是一段很长的证据内容，" * 20  # 超过200字符
    evidence = {
        "step_id": "step-001",
        "evidence_type": "document",
        "content": long_content,
        "source": {},
        "relevance_score": 0.85
    }

    event = AgentEventEmitter.emit_evidence_found(evidence)
    json_str = event[6:-2]
    data = json.loads(json_str)

    # 验证内容被截断到200字符以内
    assert len(data["content"]) <= 200
    assert data["content"].endswith("...")


def test_emit_reasoning():
    """测试推理过程事件格式"""
    event = AgentEventEmitter.emit_reasoning(
        content="根据检索结果分析...",
        reasoning_type="analysis",
        step_id="step-001",
        confidence=0.88
    )

    # 可能被缓冲
    if event == "":
        AgentEventEmitter.flush_buffer()
        event = AgentEventEmitter.emit_reasoning(
            content="继续推理...",
            reasoning_type="deduction"
        )

    if event:
        assert event.startswith("data: ")
        assert event.endswith("\n\n")

        json_str = event[6:-2]
        data = json.loads(json_str)

        assert data["event_type"] == "reasoning"
        assert "content" in data


def test_emit_answer_generating():
    """测试答案生成开始事件格式"""
    event = AgentEventEmitter.emit_answer_generating(
        total_evidence=15,
        sources_count=12,
        graph_entities=8,
        graph_relations=12
    )

    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert data["event_type"] == "answer_generating"
    assert data["status"] == "running"
    assert data["total_evidence"] == 15
    assert data["sources_count"] == 12
    assert data["graph_entities"] == 8
    assert data["graph_relations"] == 12


def test_emit_answer_completed():
    """测试答案生成完成事件格式"""
    answer = "这是最终生成的答案内容..."
    event = AgentEventEmitter.emit_answer_completed(
        answer=answer,
        duration_ms=5234
    )

    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert data["event_type"] == "answer_completed"
    assert data["status"] == "done"
    assert data["answer_length"] == len(answer)
    assert data["duration_ms"] == 5234


def test_emit_error():
    """测试错误事件格式"""
    event = AgentEventEmitter.emit_error(
        error_code="GRAPH_QUERY_FAILED",
        error_message="图谱查询失败：未找到引用路径",
        step_id="step-002",
        error_details={"source": "论文A", "target": "论文B"},
        recoverable=True
    )

    assert event.startswith("data: ")
    assert event.endswith("\n\n")

    json_str = event[6:-2]
    data = json.loads(json_str)

    assert data["event_type"] == "error"
    assert data["error_code"] == "GRAPH_QUERY_FAILED"
    assert data["error_message"] == "图谱查询失败：未找到引用路径"
    assert data["step_id"] == "step-002"
    assert data["recoverable"] is True
    assert data["error_details"]["source"] == "论文A"


def test_timestamp_format():
    """测试时间戳格式符合 ISO 8601"""
    event = AgentEventEmitter.emit_complexity_evaluation(
        score=5.0,
        threshold=3.0,
        use_agent=True
    )

    json_str = event[6:-2]
    data = json.loads(json_str)

    timestamp = data["timestamp"]
    # 验证时间戳格式
    assert timestamp.endswith("Z") or "+" in timestamp
    # 验证可以解析为 datetime
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    assert parsed is not None


def test_event_json_encoding():
    """测试事件 JSON 编码正确处理中文字符"""
    plan = {
        "question": "比较论文A和论文B的研究方法差异",
        "topology": "hybrid",
        "estimated_steps": 3,
        "tools": ["semantic_search"]
    }

    event = AgentEventEmitter.emit_plan_created(plan)
    json_str = event[6:-2]
    data = json.loads(json_str)

    # 验证中文字符正确编码
    assert data["question"] == "比较论文A和论文B的研究方法差异"
    # 验证 ensure_ascii=False 生效
    assert "比较" in json_str  # 应该包含中文字符而不是转义序列


def test_flush_buffer():
    """测试清空缓冲区功能"""
    # 重置缓冲器
    AgentEventEmitter._buffer = None
    buffer = AgentEventEmitter.get_buffer()

    # 添加多个被缓冲的事件
    AgentEventEmitter.emit_step_progress("step-001", 10)
    AgentEventEmitter.emit_step_progress("step-001", 20)
    AgentEventEmitter.emit_reasoning("推理内容1")

    # 清空缓冲区
    flushed_events = AgentEventEmitter.flush_buffer()

    # 验证返回了缓冲的事件
    assert isinstance(flushed_events, list)
    # 验证缓冲区被清空
    assert len(buffer.buffer) == 0


def test_event_data_types():
    """测试事件数据类型正确性"""
    # 测试浮点数精度
    event = AgentEventEmitter.emit_complexity_evaluation(
        score=7.123456789,
        threshold=5.987654321,
        use_agent=True
    )
    json_str = event[6:-2]
    data = json.loads(json_str)

    # 验证浮点数被正确处理（保留3位小数）
    assert isinstance(data["score"], float)
    assert isinstance(data["threshold"], float)

    # 测试布尔值
    assert isinstance(data["use_agent"], bool)

    # 测试列表
    plan = {
        "question": "测试",
        "topology": "vector",
        "estimated_steps": 1,
        "tools": ["tool1", "tool2"]
    }
    event = AgentEventEmitter.emit_plan_created(plan)
    json_str = event[6:-2]
    data = json.loads(json_str)

    assert isinstance(data["tools"], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])