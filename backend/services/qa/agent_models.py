"""Agent输出Pydantic模型定义

为Agent规划器和执行器定义严格的数据模型，
提供类型验证、字段约束和默认值设置。

Task 7.1: 定义Agent输出的Pydantic模型
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from datetime import datetime

from pydantic import BaseModel, Field, field_validator, model_validator


# ==================== 枚举类型 ====================


class ActionType(str, Enum):
    """Agent工具动作类型"""
    FINISH = "finish"
    LIST_PAPERS = "list_papers"
    SEMANTIC_SEARCH = "semantic_search"
    GRAPH_LIST_CITATIONS = "graph_list_citations"
    GRAPH_CITES_CHECK = "graph_cites_check"
    GRAPH_CITATION_PATH = "graph_citation_path"


class StepStatus(str, Enum):
    """步骤执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


class QueryTopologyType(str, Enum):
    """查询拓扑类型"""
    VECTOR = "vector"
    GRAPH = "graph"
    COMPLEX = "complex"


# ==================== 工具调用模型 ====================


class SemanticSearchParams(BaseModel):
    """语义检索参数"""
    query: str = Field(..., min_length=1, max_length=500, description="检索查询词")
    file_ids: Optional[List[str]] = Field(None, description="目标文件ID列表")
    top_k: int = Field(default=8, ge=1, le=20, description="返回结果数量")


class GraphListCitationsParams(BaseModel):
    """图检索：列出论文引用参数"""
    paper_query: str = Field(..., min_length=1, max_length=200, description="论文简称或作者")


class GraphCitesCheckParams(BaseModel):
    """图检索：检查是否引用参数"""
    source_query: str = Field(..., min_length=1, max_length=200, description="源论文")
    target_query: str = Field(..., min_length=1, max_length=200, description="目标论文")


class GraphCitationPathParams(BaseModel):
    """图检索：引用路径参数"""
    from_query: str = Field(..., min_length=1, max_length=200, description="起点论文")
    to_query: str = Field(..., min_length=1, max_length=200, description="终点论文")


class ToolArguments(BaseModel):
    """工具参数容器（动态参数）"""
    # 语义检索参数
    query: Optional[str] = Field(None, min_length=1, max_length=500)
    file_ids: Optional[List[str]] = Field(None)
    top_k: Optional[int] = Field(None, ge=1, le=20)
    
    # 图检索参数
    paper_query: Optional[str] = Field(None, min_length=1, max_length=200)
    source_query: Optional[str] = Field(None, min_length=1, max_length=200)
    target_query: Optional[str] = Field(None, min_length=1, max_length=200)
    from_query: Optional[str] = Field(None, min_length=1, max_length=200)
    to_query: Optional[str] = Field(None, min_length=1, max_length=200)
    
    @model_validator(mode='after')
    def validate_action_specific_params(self) -> 'ToolArguments':
        """验证参数是否与action类型匹配"""
        # 这个验证在ToolCall中完成，这里只做基础检查
        return self


class ToolCall(BaseModel):
    """工具调用模型"""
    action: ActionType = Field(..., description="工具名称")
    arguments: ToolArguments = Field(default_factory=ToolArguments, description="工具参数")
    
    @model_validator(mode='after')
    def validate_arguments_match_action(self) -> 'ToolCall':
        """验证参数与action类型匹配"""
        if self.action == ActionType.SEMANTIC_SEARCH:
            if not self.arguments.query:
                raise ValueError("semantic_search需要query参数")
        elif self.action == ActionType.GRAPH_LIST_CITATIONS:
            if not self.arguments.paper_query:
                raise ValueError("graph_list_citations需要paper_query参数")
        elif self.action == ActionType.GRAPH_CITES_CHECK:
            if not self.arguments.source_query or not self.arguments.target_query:
                raise ValueError("graph_cites_check需要source_query和target_query参数")
        elif self.action == ActionType.GRAPH_CITATION_PATH:
            if not self.arguments.from_query or not self.arguments.to_query:
                raise ValueError("graph_citation_path需要from_query和to_query参数")
        
        return self
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        args_dict = {}
        if self.arguments.query:
            args_dict["query"] = self.arguments.query
        if self.arguments.file_ids:
            args_dict["file_ids"] = self.arguments.file_ids
        if self.arguments.top_k:
            args_dict["top_k"] = self.arguments.top_k
        if self.arguments.paper_query:
            args_dict["paper_query"] = self.arguments.paper_query
        if self.arguments.source_query:
            args_dict["source_query"] = self.arguments.source_query
        if self.arguments.target_query:
            args_dict["target_query"] = self.arguments.target_query
        if self.arguments.from_query:
            args_dict["from_query"] = self.arguments.from_query
        if self.arguments.to_query:
            args_dict["to_query"] = self.arguments.to_query
        
        return {
            "action": self.action.value,
            "arguments": args_dict
        }


# ==================== Agent规划模型 ====================


class AgentPlan(BaseModel):
    """Agent规划结果模型"""
    action: ActionType = Field(..., description="选择的工具")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="工具参数")
    
    # 可选的规划元数据
    reasoning: Optional[str] = Field(None, max_length=500, description="规划理由")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="决策置信度")
    
    @field_validator('action', mode='before')
    @classmethod
    def validate_action_value(cls, v: Any) -> ActionType:
        """验证action字段"""
        if isinstance(v, str):
            try:
                return ActionType(v.strip().lower())
            except ValueError:
                # 未知action，降级到semantic_search
                return ActionType.SEMANTIC_SEARCH
        return v
    
    @field_validator('arguments', mode='before')
    @classmethod
    def validate_arguments_type(cls, v: Any) -> Dict[str, Any]:
        """验证arguments字段类型"""
        if not isinstance(v, dict):
            return {}
        return v
    
    def to_tool_call(self) -> ToolCall:
        """转换为ToolCall模型"""
        args = ToolArguments(**self.arguments)
        return ToolCall(action=self.action, arguments=args)


# ==================== 执行步骤模型 ====================


class Step(BaseModel):
    """执行步骤模型"""
    step: int = Field(..., ge=1, description="步骤序号")
    action: str = Field(..., min_length=1, description="执行的action")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="执行参数")
    status: StepStatus = Field(default=StepStatus.DONE, description="执行状态")
    
    # 执行结果
    hits: Optional[int] = Field(None, ge=0, description="命中数量")
    note: Optional[str] = Field(None, max_length=500, description="执行备注")
    
    # 可选字段
    sub_question_idx: Optional[int] = Field(None, ge=0, description="子问题索引")
    error_message: Optional[str] = Field(None, max_length=300, description="错误信息")
    timestamp: Optional[datetime] = Field(None, description="执行时间")
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        result = {
            "step": self.step,
            "action": self.action,
            "arguments": self.arguments,
            "status": self.status.value
        }
        
        if self.hits is not None:
            result["hits"] = self.hits
        if self.note:
            result["note"] = self.note
        if self.sub_question_idx is not None:
            result["sub_question_idx"] = self.sub_question_idx
        if self.error_message:
            result["error_message"] = self.error_message
        
        return result


class RouterStep(BaseModel):
    """路由步骤模型"""
    step: str = Field(default="router", description="步骤名称")
    topology: str = Field(..., description="路由拓扑类型")
    question: str = Field(..., min_length=1, description="用户问题")


# ==================== 证据片段模型 ====================


class Evidence(BaseModel):
    """证据片段模型"""
    source_type: str = Field(..., description="来源类型：semantic_search/graph_query")
    content: str = Field(..., min_length=1, description="证据内容")
    
    # 元数据
    score: Optional[float] = Field(None, ge=0.0, le=1.0, description="相关性分数")
    file_id: Optional[str] = Field(None, description="来源文件ID")
    chunk_id: Optional[str] = Field(None, description="文档块ID")
    
    # 图检索特定字段
    entity_name: Optional[str] = Field(None, description="实体名称")
    relation_type: Optional[str] = Field(None, description="关系类型")
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        result = {
            "source_type": self.source_type,
            "content": self.content
        }
        
        if self.score:
            result["score"] = self.score
        if self.file_id:
            result["file_id"] = self.file_id
        if self.chunk_id:
            result["chunk_id"] = self.chunk_id
        if self.entity_name:
            result["entity_name"] = self.entity_name
        if self.relation_type:
            result["relation_type"] = self.relation_type
        
        return result


# ==================== Agent最终结果模型 ====================


class AgentResult(BaseModel):
    """Agent最终结果模型"""
    # 基本信息
    answer: str = Field(..., min_length=1, description="最终答案")
    question: str = Field(..., min_length=1, description="原始问题")
    
    # 执行轨迹
    steps: List[Step] = Field(default_factory=list, description="执行步骤列表")
    router_topology: Optional[QueryTopologyType] = Field(None, description="路由拓扑类型")
    
    # 检索结果
    sources_count: int = Field(default=0, ge=0, description="来源数量")
    graph_context_available: bool = Field(default=False, description="是否有图谱上下文")
    
    # 元数据
    total_steps: int = Field(default=0, ge=0, description="总步骤数")
    execution_time_ms: Optional[float] = Field(None, ge=0.0, description="执行耗时（毫秒）")
    
    # 复杂度评估
    complexity_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="问题复杂度分数")
    used_agent: bool = Field(default=True, description="是否使用了Agent模式")
    
    # 验证警告
    validation_warnings: List[str] = Field(default_factory=list, description="验证警告列表")
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "answer": self.answer,
            "question": self.question,
            "steps": [step.to_dict() for step in self.steps],
            "router_topology": self.router_topology.value if self.router_topology else None,
            "sources_count": self.sources_count,
            "graph_context_available": self.graph_context_available,
            "total_steps": self.total_steps,
            "execution_time_ms": self.execution_time_ms,
            "complexity_score": self.complexity_score,
            "used_agent": self.used_agent,
            "validation_warnings": self.validation_warnings
        }


# ==================== 流式事件模型 ====================


class StreamEvent(BaseModel):
    """流式事件模型"""
    type: str = Field(..., description="事件类型")
    
    # 不同事件类型的字段
    step: Optional[int] = Field(None, description="步骤序号")
    action: Optional[str] = Field(None, description="动作名称")
    status: Optional[str] = Field(None, description="状态")
    content: Optional[str] = Field(None, description="内容")
    arguments: Optional[Dict[str, Any]] = Field(None, description="参数")
    hits: Optional[int] = Field(None, description="命中数量")
    
    # 路由事件字段
    topology: Optional[str] = Field(None, description="拓扑类型")
    question: Optional[str] = Field(None, description="问题")
    
    # 复杂度评估事件字段
    score: Optional[float] = Field(None, description="复杂度分数")
    threshold: Optional[float] = Field(None, description="阈值")
    use_agent: Optional[bool] = Field(None, description="是否使用Agent")
    
    @model_validator(mode='after')
    def validate_event_fields(self) -> 'StreamEvent':
        """验证事件字段是否匹配事件类型"""
        valid_types = {
            "complexity_evaluation", "router", "step", 
            "synthesize", "sources", "graph_context",
            "trace", "content", "end"
        }
        
        if self.type not in valid_types:
            raise ValueError(f"未知的事件类型: {self.type}")
        
        return self


# ==================== 示例验证函数 ====================


def validate_agent_plan_example() -> None:
    """验证AgentPlan示例"""
    
    # 示例1：语义检索规划
    plan1 = AgentPlan(
        action="semantic_search",
        arguments={"query": "什么是机器学习", "top_k": 8}
    )
    print(f"✓ AgentPlan示例1验证成功: {plan1.to_tool_call().to_dict()}")
    
    # 示例2：图检索规划
    plan2 = AgentPlan(
        action="graph_list_citations",
        arguments={"paper_query": "ResNet"}
    )
    print(f"✓ AgentPlan示例2验证成功: {plan2.to_tool_call().to_dict()}")
    
    # 示例3：finish规划
    plan3 = AgentPlan(
        action="finish",
        arguments={}
    )
    print(f"✓ AgentPlan示例3验证成功: {plan3.action}")
    
    # 示例4：无效action降级
    plan4 = AgentPlan(
        action="invalid_action",
        arguments={"query": "test"}
    )
    print(f"✓ AgentPlan示例4降级验证: action从invalid_action降级为{plan4.action}")


def validate_tool_call_example() -> None:
    """验证ToolCall示例"""
    
    # 示例1：语义检索工具调用
    tool1 = ToolCall(
        action=ActionType.SEMANTIC_SEARCH,
        arguments=ToolArguments(query="深度学习原理", top_k=10)
    )
    print(f"✓ ToolCall示例1验证成功: {tool1.to_dict()}")
    
    # 示例2：图检索工具调用
    tool2 = ToolCall(
        action=ActionType.GRAPH_CITES_CHECK,
        arguments=ToolArguments(source_query="Transformer", target_query="BERT")
    )
    print(f"✓ ToolCall示例2验证成功: {tool2.to_dict()}")
    
    # 示例3：验证参数缺失错误
    try:
        tool3 = ToolCall(
            action=ActionType.GRAPH_CITATION_PATH,
            arguments=ToolArguments(from_query="论文A")  # 缺少to_query
        )
    except ValueError as e:
        print(f"✓ ToolCall参数验证成功捕获错误: {str(e)}")


def validate_step_example() -> None:
    """验证Step示例"""
    
    # 示例1：成功步骤
    step1 = Step(
        step=1,
        action="semantic_search",
        arguments={"query": "机器学习"},
        hits=8,
        note="语义检索命中8个片段"
    )
    print(f"✓ Step示例1验证成功: {step1.to_dict()}")
    
    # 示例2：错误步骤
    step2 = Step(
        step=2,
        action="graph_query",
        arguments={"paper_query": "ResNet"},
        status=StepStatus.ERROR,
        error_message="图谱查询失败：未找到实体"
    )
    print(f"✓ Step示例2错误状态验证: status={step2.status}")


def validate_agent_result_example() -> None:
    """验证AgentResult示例"""
    
    # 示例1：简单RAG结果
    result1 = AgentResult(
        answer="机器学习是一种人工智能技术...",
        question="什么是机器学习",
        steps=[
            Step(step=1, action="semantic_search", hits=5)
        ],
        router_topology=QueryTopologyType.VECTOR,
        sources_count=5,
        used_agent=False,
        complexity_score=0.3
    )
    print(f"✓ AgentResult示例1验证成功: 简单RAG路径")
    
    # 示例2：复杂Agent结果
    result2 = AgentResult(
        answer="Transformer和BERT的关系...",
        question="Transformer是否引用了BERT",
        steps=[
            Step(step=1, action="router", arguments={"topology": "graph"}),
            Step(step=2, action="graph_cites_check", hits=1, note="是")
        ],
        router_topology=QueryTopologyType.GRAPH,
        graph_context_available=True,
        total_steps=2,
        used_agent=True,
        complexity_score=0.8
    )
    print(f"✓ AgentResult示例2验证成功: 复杂Agent路径")


def run_all_validation_examples() -> None:
    """运行所有验证示例"""
    print("=" * 60)
    print("开始验证Agent输出Pydantic模型")
    print("=" * 60)
    
    try:
        validate_agent_plan_example()
        print()
        
        validate_tool_call_example()
        print()
        
        validate_step_example()
        print()
        
        validate_agent_result_example()
        print()
        
        print("=" * 60)
        print("✓ 所有Pydantic模型验证成功！")
        print("=" * 60)
        
    except Exception as e:
        print(f"✗ 验证失败: {str(e)}")
        raise


# ==================== 主函数 ====================


if __name__ == "__main__":
    run_all_validation_examples()