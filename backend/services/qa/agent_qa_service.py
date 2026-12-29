"""GraphSearch 式双通道 Agent 问答（Router + 工具循环 + 证据融合）。"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
from uuid import uuid4

from config.settings import settings
from services.knowledge.paper_catalog_service import get_paper_catalog_service
from services.qa.complexity_evaluator import (
    ComplexityScore,
    QuestionComplexityEvaluator,
    should_use_agent,
)
from services.qa.agent_event_emitter import AgentEventEmitter
from services.qa.agent_output_validator import get_agent_output_validator
from services.qa.agent_models import ActionType
from services.qa.mempalace_retrieval import get_mempalace_retrieval_service
from services.qa.query_router import QueryTopology, classify_query_topology
from services.qa.qa_service import (
    EMPTY_KNOWLEDGE_BASE_RESPONSE,
    ChatMessage,
    QAResponse,
    QAService,
    get_qa_service,
)
from services.qa.retrieval_helpers import (
    extract_citation_path_endpoints,
    extract_cited_paper_query,
    extract_cites_check_endpoints,
    is_bibliography_question,
    is_citation_path_question,
    is_cites_check_question,
    merge_search_results,
)
from services.llm.client import LLMClient
from services.search.result_enrichment import filter_and_enrich_search_results
from services.search.search_service import SearchResult

# 配置日志
logger = logging.getLogger(__name__)

AGENT_PLANNER_PROMPT = """你是学术知识库问答 Agent。根据用户问题选择下一步工具。
仅输出一个 JSON 对象，不要其它文字：
{"action":"<工具名>","arguments":{...}}

可用工具：
- list_papers: 列出库内论文（arguments 可为空）
- semantic_search: {"query":"检索词","file_ids":["可选file_id"],"top_k":8}
- graph_list_citations: {"paper_query":"论文简称或作者"}
- graph_cites_check: {"source_query":"源论文","target_query":"目标论文"}
- graph_citation_path: {"from_query":"起点论文","to_query":"终点论文"}
- finish: 证据已足够，准备终答（arguments 可为空）

规则：
- 内容/方法类问题优先 semantic_search，可先 list_papers 锁定 file_ids
- 引用列表/是否引用/引用路径必须调用对应 graph 工具，图结果是权威
- 无路径时不得编造；引用列表须完整照抄工具结果"""


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    brace = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
    if brace:
        try:
            obj = json.loads(brace.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    action_match = re.search(r'action["\s:]+([a-z_]+)', text, re.IGNORECASE)
    if action_match:
        return {"action": action_match.group(1), "arguments": {}}
    return None


class AgentQAService:
    def __init__(self, qa_service: Optional[QAService] = None) -> None:
        self.qa = qa_service or get_qa_service()
        self.mempalace = get_mempalace_retrieval_service()
        self.catalog = get_paper_catalog_service()
        self.complexity_evaluator = QuestionComplexityEvaluator()
        self.output_validator = get_agent_output_validator()

    def _estimate_tools_for_topology(self, topology: QueryTopology) -> List[str]:
        """根据路由拓扑预估需要使用的工具"""
        if topology == QueryTopology.VECTOR:
            return ["semantic_search"]
        elif topology == QueryTopology.GRAPH:
            return ["graph_list_citations", "graph_cites_check", "graph_citation_path"]
        else:
            return ["semantic_search", "graph_list_citations", "graph_cites_check", "graph_citation_path"]

    async def answer(
        self,
        question: str,
        database_id: str,
        history: Optional[List[ChatMessage]] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
    ) -> QAResponse:
        # 1. 复杂度评估：判断是否需要使用 Agent
        if settings.QA_COMPLEXITY_ENABLED:
            complexity_score = self.complexity_evaluator.calculate_overall_score(question)
            use_agent = should_use_agent(
                complexity_score.total_score,
                threshold=settings.QA_COMPLEXITY_THRESHOLD
            )

            logger.info(
                f"复杂度评估: score={complexity_score.total_score:.3f}, "
                f"threshold={settings.QA_COMPLEXITY_THRESHOLD}, "
                f"use_agent={use_agent}, "
                f"question='{question[:50]}...'"
            )

            if settings.DEBUG:
                logger.debug(
                    f"复杂度详情: length={complexity_score.length_score}, "
                    f"comparison={complexity_score.comparison_score}, "
                    f"reasoning={complexity_score.reasoning_score}, "
                    f"tool={complexity_score.tool_score}, "
                    f"multi_entity={complexity_score.multi_entity_score}, "
                    f"matched_keywords={complexity_score.matched_keywords}"
                )

            # 2. 如果复杂度分数低于阈值，使用直连 RAG
            if not use_agent:
                logger.info(
                    f"复杂度分数 {complexity_score.total_score:.3f} < 阈值 {settings.QA_COMPLEXITY_THRESHOLD}, "
                    f"跳过 Agent，使用直连 RAG"
                )
                # 直接调用 qa_service 的 chat 方法
                response = await self.qa.chat(
                    question=question,
                    database_id=database_id,
                    history=history,
                    use_mempalace=use_mempalace,
                    mempalace_wing=mempalace_wing,
                    mempalace_room=mempalace_room,
                    file_ids=file_ids,
                )
                # 在 response 中添加复杂度信息
                response.router_topology = "simple_rag"
                return response

        # 3. 复杂度分数 >= 阈值 或未启用复杂度评估，继续使用 Agent 流程
        await self.catalog.load_merged_registry(database_id)

        wake_context = ""
        if use_mempalace:
            wake_context = await self.mempalace.wake_up(conversation_id, database_id)

        topology = classify_query_topology(question)
        trace: List[Dict[str, Any]] = [
            {"step": "router", "topology": topology.value, "question": question}
        ]

        sources: List[SearchResult] = []
        graph_context: Optional[Dict[str, Any]] = None
        papers_cache: Optional[List[Dict[str, Any]]] = None
        reasoning_chain_data: Optional[Dict[str, Any]] = None

        if topology == QueryTopology.VECTOR:
            sources = await self._semantic_search(
                question,
                database_id,
                file_ids=file_ids,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
            )
            trace.append(
                {
                    "step": 1,
                    "action": "semantic_search",
                    "arguments": {"query": question, "file_ids": file_ids},
                    "hits": len(sources),
                }
            )
        elif topology == QueryTopology.GRAPH:
            graph_context, graph_trace, extra_sources = await self._run_graph_channel(
                question, database_id, file_ids=file_ids
            )
            trace.extend(graph_trace)
            sources = extra_sources
        else:
            if settings.QA_REASONING_CHAIN_ENABLED:
                sub_questions = await self._decompose_question(question)
                trace.append(
                    {
                        "step": 0,
                        "action": "decompose",
                        "sub_questions": sub_questions,
                    }
                )

                all_sources: List[SearchResult] = []
                all_graph_contexts: List[Dict] = []
                sub_answers: List[str] = []

                for sub_idx, sub_q in enumerate(sub_questions):
                    sub_sources, sub_graph_ctx, sub_trace = await self._run_agent_loop(
                        question=sub_q,
                        database_id=database_id,
                        wake_context=wake_context,
                        file_ids=file_ids,
                        use_mempalace=use_mempalace,
                        mempalace_wing=mempalace_wing,
                        mempalace_room=mempalace_room,
                    )
                    trace.extend(
                        [{**t, "sub_question_idx": sub_idx} for t in sub_trace]
                    )
                    all_sources = merge_search_results(
                        all_sources, sub_sources, max_total=self.qa.rerank_top_k + 8
                    )
                    if sub_graph_ctx:
                        all_graph_contexts.append(sub_graph_ctx)

                    sub_answer = await self._synthesize_answer(
                        question=sub_q,
                        sources=sub_sources,
                        graph_context=sub_graph_ctx,
                        wake_context=wake_context,
                        history=history,
                    )
                    sub_answers.append(sub_answer)

                sources = all_sources
                graph_context = all_graph_contexts[0] if all_graph_contexts else None
                reasoning_chain_data = {
                    "sub_questions": sub_questions,
                    "sub_answers": sub_answers,
                }
                trace.append(
                    {
                        "step": len(sub_questions) + 1,
                        "action": "synthesis",
                        "sub_answer_count": len(sub_answers),
                    }
                )
            else:
                sources, graph_context, agent_trace = await self._run_agent_loop(
                    question=question,
                    database_id=database_id,
                    wake_context=wake_context,
                    file_ids=file_ids,
                    use_mempalace=use_mempalace,
                    mempalace_wing=mempalace_wing,
                    mempalace_room=mempalace_room,
                )
                trace.extend(agent_trace)

        if not sources and not graph_context:
            return QAResponse(
                answer=EMPTY_KNOWLEDGE_BASE_RESPONSE,
                sources=[],
                graph_context=None,
                agent_trace=trace,
                router_topology=topology.value,
            )

        if reasoning_chain_data:
            answer = await self._synthesize_from_sub_answers(
                original_question=question,
                sub_questions=reasoning_chain_data["sub_questions"],
                sub_answers=reasoning_chain_data["sub_answers"],
                sources=sources,
            )
        else:
            answer = await self._synthesize_answer(
                question=question,
                sources=sources,
                graph_context=graph_context,
                wake_context=wake_context,
                history=history,
            )

        if use_mempalace and conversation_id:
            await self.mempalace.append_retrieval_log(
                conversation_id,
                {
                    "channel": topology.value,
                    "query": question,
                    "tools": [t.get("action") for t in trace if t.get("action")],
                    "source_hits": len(sources),
                    "graph_mode": (graph_context or {}).get("meta", {}).get("mode"),
                },
            )

        return QAResponse(
            answer=answer,
            sources=sources,
            graph_context=graph_context,
            agent_trace=trace,
            router_topology=topology.value,
        )

    async def answer_stream(
        self,
        question: str,
        database_id: str,
        history: Optional[List[ChatMessage]] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        # 1. 复杂度评估：判断是否需要使用 Agent
        if settings.QA_COMPLEXITY_ENABLED:
            complexity_score = self.complexity_evaluator.calculate_overall_score(question)
            use_agent = should_use_agent(
                complexity_score.total_score,
                threshold=settings.QA_COMPLEXITY_THRESHOLD
            )

            # 使用 AgentEventEmitter 发送复杂度评估事件
            yield AgentEventEmitter.emit_complexity_evaluation(
                score=complexity_score.total_score,
                threshold=settings.QA_COMPLEXITY_THRESHOLD,
                use_agent=use_agent,
                details={
                    "length_score": complexity_score.length_score,
                    "comparison_score": complexity_score.comparison_score,
                    "reasoning_score": complexity_score.reasoning_score,
                    "tool_score": complexity_score.tool_score,
                    "multi_entity_score": complexity_score.multi_entity_score,
                    "matched_keywords": complexity_score.matched_keywords
                }
            )

            logger.info(
                f"复杂度评估(stream): score={complexity_score.total_score:.3f}, "
                f"threshold={settings.QA_COMPLEXITY_THRESHOLD}, "
                f"use_agent={use_agent}, "
                f"question='{question[:50]}...'"
            )

            # 2. 如果复杂度分数低于阈值，使用直连 RAG
            if not use_agent:
                logger.info(
                    f"复杂度分数 {complexity_score.total_score:.3f} < 阈值 {settings.QA_COMPLEXITY_THRESHOLD}, "
                    f"跳过 Agent，使用直连 RAG(stream)"
                )
                async for event in self.qa.chat_stream(
                    question=question,
                    database_id=database_id,
                    history=history,
                    use_mempalace=use_mempalace,
                    mempalace_wing=mempalace_wing,
                    mempalace_room=mempalace_room,
                    file_ids=file_ids,
                ):
                    if event.get("type") == "end":
                        event["router_topology"] = "simple_rag"
                        event["trace"] = []
                    yield event
                return

        # 3. 复杂度分数 >= 阈值 或未启用复杂度评估，继续使用 Agent 流程
        await self.catalog.load_merged_registry(database_id)

        wake_context = ""
        if use_mempalace:
            wake_context = await self.mempalace.wake_up(conversation_id, database_id)

        topology = classify_query_topology(question)

        # 发送规划事件
        plan = {
            "question": question,
            "topology": topology.value,
            "estimated_steps": settings.AGENT_MAX_STEPS,
            "tools": self._estimate_tools_for_topology(topology)
        }
        yield AgentEventEmitter.emit_plan_created(plan)

        # 发送路由拓扑事件
        yield {
            "type": "router",
            "topology": topology.value,
            "question": question,
        }

        sources: List[SearchResult] = []
        graph_context: Optional[Dict[str, Any]] = None
        trace: List[Dict[str, Any]] = []

        if topology == QueryTopology.VECTOR:
            step_id = f"step-001"
            yield AgentEventEmitter.emit_step_started(
                step_id=step_id,
                step_name="语义检索",
                step_number=1,
                action="semantic_search",
                arguments={"query": question, "file_ids": file_ids}
            )

            start_time = time.time()
            sources = await self._semantic_search(
                question,
                database_id,
                file_ids=file_ids,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
            )
            duration_ms = int((time.time() - start_time) * 1000)

            yield AgentEventEmitter.emit_step_completed(
                step_id=step_id,
                step_name="语义检索",
                result={"hits": len(sources)},
                duration_ms=duration_ms
            )

            trace.append(
                {
                    "step": 1,
                    "action": "semantic_search",
                    "arguments": {"query": question, "file_ids": file_ids},
                    "hits": len(sources),
                }
            )
        elif topology == QueryTopology.GRAPH:
            step_id = f"step-001"
            yield AgentEventEmitter.emit_step_started(
                step_id=step_id,
                step_name="图谱查询",
                step_number=1,
                action="graph_query"
            )

            start_time = time.time()
            graph_context, graph_trace, extra_sources = await self._run_graph_channel(
                question, database_id, file_ids=file_ids
            )
            duration_ms = int((time.time() - start_time) * 1000)

            trace.extend(graph_trace)
            sources = extra_sources

            yield AgentEventEmitter.emit_step_completed(
                step_id=step_id,
                step_name="图谱查询",
                result={"hits": len(sources)},
                duration_ms=duration_ms
            )
        else:
            async for event in self._run_agent_loop_stream(
                question=question,
                database_id=database_id,
                wake_context=wake_context,
                file_ids=file_ids,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
            ):
                yield event
                if event.get("type") == "sources":
                    sources = event.get("sources", [])
                if event.get("type") == "graph_context":
                    graph_context = event.get("context")
                if event.get("type") == "trace":
                    trace.extend(event.get("trace", []))

        if not sources and not graph_context:
            yield {"type": "content", "content": EMPTY_KNOWLEDGE_BASE_RESPONSE}
            yield {"type": "end", "sources": [], "graph_context": None, "trace": trace}
            return

        # 发送答案生成开始事件
        yield AgentEventEmitter.emit_answer_generating(
            total_evidence=len(sources),
            sources_count=len(sources),
            graph_entities=len(graph_context.get("nodes", [])) if graph_context else 0,
            graph_relations=len(graph_context.get("edges", [])) if graph_context else 0
        )

        yield {"type": "synthesize", "status": "start"}

        answer_start_time = time.time()
        answer_content = ""

        try:
            async for chunk in self._synthesize_answer_stream(
                question=question,
                sources=sources,
                graph_context=graph_context,
                wake_context=wake_context,
                history=history,
            ):
                answer_content += chunk
                yield {"type": "content", "content": chunk}
        except Exception as e:
            logger.error(f"答案生成失败: {e}")
            # 发送错误事件
            yield AgentEventEmitter.emit_error(
                error_code="ANSWER_GENERATION_FAILED",
                error_message=f"生成回答时出错: {str(e)}",
                recoverable=True
            )
            yield {"type": "content", "content": f"生成回答时出错: {str(e)}"}

        answer_duration_ms = int((time.time() - answer_start_time) * 1000)

        # 发送答案完成事件
        yield AgentEventEmitter.emit_answer_completed(
            answer=answer_content,
            duration_ms=answer_duration_ms
        )

        yield {"type": "synthesize", "status": "done"}

        if use_mempalace and conversation_id:
            await self.mempalace.append_retrieval_log(
                conversation_id,
                {
                    "channel": topology.value,
                    "query": question,
                    "tools": [t.get("action") for t in trace if t.get("action")],
                    "source_hits": len(sources),
                    "graph_mode": (graph_context or {}).get("meta", {}).get("mode"),
                },
            )

        yield {
            "type": "end",
            "sources": [s.to_dict() for s in sources],
            "graph_context": graph_context,
            "trace": trace,
            "router_topology": topology.value,
        }

    async def _run_agent_loop_stream(
        self,
        question: str,
        database_id: str,
        wake_context: str,
        file_ids: Optional[List[str]] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        sources: List[SearchResult] = []
        graph_context: Optional[Dict[str, Any]] = None
        papers_cache: Optional[List[Dict[str, Any]]] = None
        evidence_notes: List[str] = []
        trace: List[Dict[str, Any]] = []
        fallback_count = 0
        max_fallback_count = max(1, settings.AGENT_MAX_STEPS // 2)

        if wake_context:
            evidence_notes.append(wake_context)

        strict_mode = settings.QA_VALIDATION_MODE == "strict"
        max_steps = max(1, settings.AGENT_MAX_STEPS)

        for step in range(1, max_steps + 1):
            step_id = f"step-{step:03d}"
            planner_input = (
                f"用户问题：{question}\n"
                f"当前步数：{step}/{max_steps}\n"
                f"已有证据摘要：\n"
                + "\n".join(evidence_notes[-6:])
                + "\n请选择下一步工具（JSON）。"
            )

            yield AgentEventEmitter.emit_step_started(
                step_id=f"{step_id}-planner",
                step_name="规划决策",
                step_number=step,
                action="planner"
            )

            start_time = time.time()
            raw = await self.qa.llm_client.chat(
                [
                    {"role": "system", "content": AGENT_PLANNER_PROMPT},
                    {"role": "user", "content": planner_input},
                ]
            )
            duration_ms = int((time.time() - start_time) * 1000)

            yield AgentEventEmitter.emit_step_completed(
                step_id=f"{step_id}-planner",
                step_name="规划决策",
                duration_ms=duration_ms
            )

            validation_result = self._parse_and_validate_plan(
                raw, question, step, strict_mode
            )
            action = validation_result["action"]
            arguments = validation_result["arguments"]
            fallback_reason = validation_result.get("fallback_reason")
            fix_details = validation_result.get("fix_details")

            if fix_details:
                logger.info(f"Agent规划解析修复详情(stream, step={step}): {fix_details}")
            
            if fallback_reason:
                fallback_count += 1
                logger.warning(f"Agent规划解析降级(stream, step={step}, reason={fallback_reason}): "
                            f"action={action}, fallback_count={fallback_count}/{max_fallback_count}")
                
                yield AgentEventEmitter.emit_reasoning(
                    content=f"规划解析失败，降级使用{action}: {fallback_reason}",
                    reasoning_type="fallback",
                    step_id=step_id
                )

            if action == "finish":
                finish_trace = {"step": step, "action": "finish", "arguments": arguments}
                if fallback_reason:
                    finish_trace["fallback_reason"] = fallback_reason
                trace.append(finish_trace)
                yield AgentEventEmitter.emit_step_completed(
                    step_id=step_id,
                    step_name="完成",
                    result={"action": "finish", "fallback_reason": fallback_reason}
                )
                break

            if fallback_count >= max_fallback_count:
                logger.warning(f"降级次数达到上限({max_fallback_count})，强制结束规划(stream)")
                force_finish_trace = {
                    "step": step,
                    "action": "finish",
                    "arguments": {},
                    "fallback_reason": "fallback_count_exceeded",
                    "note": f"连续降级{max_fallback_count}次，强制结束"
                }
                trace.append(force_finish_trace)
                yield AgentEventEmitter.emit_step_completed(
                    step_id=step_id,
                    step_name="完成",
                    result={"action": "finish", "fallback_reason": "fallback_count_exceeded"}
                )
                break

            # 发送工具执行开始事件
            yield AgentEventEmitter.emit_step_started(
                step_id=step_id,
                step_name=f"执行 {action}",
                step_number=step,
                action=action,
                arguments=arguments
            )

            try:
                start_time = time.time()
                hit_info = await self._execute_tool(
                    action=action,
                    arguments=arguments,
                    question=question,
                    database_id=database_id,
                    file_ids=file_ids,
                    use_mempalace=use_mempalace,
                    mempalace_wing=mempalace_wing,
                    mempalace_room=mempalace_room,
                    papers_cache=papers_cache,
                )
                duration_ms = int((time.time() - start_time) * 1000)

                # 发送工具执行完成事件
                yield AgentEventEmitter.emit_step_completed(
                    step_id=step_id,
                    step_name=f"执行 {action}",
                    result={"hits": hit_info.get("hits", 0), "note": hit_info.get("note")},
                    duration_ms=duration_ms
                )

                # 如果有源文档，发送发现证据事件
                if hit_info.get("sources"):
                    for idx, source in enumerate(hit_info["sources"][:3]):  # 只发送前3个
                        yield AgentEventEmitter.emit_evidence_found({
                            "step_id": step_id,
                            "evidence_type": "document",
                            "evidence_id": f"ev-{step}-{idx}",
                            "content": source.content[:200] if source.content else "",
                            "source": {
                                "file_id": source.file_id,
                                "filename": source.filename,
                                "chunk_id": source.chunk_id,
                                "page_number": source.page_number
                            },
                            "relevance_score": source.score or 0.0
                        })

                if hit_info.get("papers") is not None:
                    papers_cache = hit_info["papers"]
                if hit_info.get("sources"):
                    sources = merge_search_results(
                        sources, hit_info["sources"], max_total=self.qa.rerank_top_k + 4
                    )
                if hit_info.get("graph_context"):
                    graph_context = hit_info["graph_context"]
                if hit_info.get("note"):
                    evidence_notes.append(hit_info["note"])

                step_trace = {
                    "step": step,
                    "action": action,
                    "arguments": arguments,
                    "hits": hit_info.get("hits", 0),
                    "note": hit_info.get("note"),
                }
                if fallback_reason:
                    step_trace["fallback_reason"] = fallback_reason
                if fix_details:
                    step_trace["fix_details"] = fix_details
                trace.append(step_trace)
            except Exception as e:
                logger.error(f"步骤 {step} 执行 {action} 失败: {e}")
                # 发送错误事件
                yield AgentEventEmitter.emit_error(
                    error_code="TOOL_EXECUTION_FAILED",
                    error_message=f"执行 {action} 失败: {str(e)}",
                    step_id=step_id,
                    recoverable=True
                )
                # 继续执行，使用默认语义检索
                if action != "semantic_search":
                    yield AgentEventEmitter.emit_reasoning(
                        content=f"工具 {action} 执行失败，降级使用语义检索",
                        reasoning_type="fallback",
                        step_id=step_id
                    )

        yield {"type": "sources", "sources": sources}
        yield {"type": "graph_context", "context": graph_context}
        yield {"type": "trace", "trace": trace}

    async def _synthesize_answer_stream(
        self,
        question: str,
        sources: List[SearchResult],
        graph_context: Optional[Dict[str, Any]],
        wake_context: str,
        history: Optional[List[ChatMessage]] = None,
    ) -> AsyncGenerator[str, None]:
        if graph_context:
            doc_context = self.qa._build_context(sources) if sources else ""
            graph_str = self.qa._format_graph_context(graph_context)
            messages = self.qa._build_graph_qa_messages(
                question=question,
                doc_context=doc_context,
                graph_context=graph_str,
                graph_context_obj=graph_context,
            )
            if wake_context:
                messages[0]["content"] = (
                    f"{messages[0]['content']}\n\n会话上下文：\n{wake_context}"
                )
            if history:
                hist_msgs = [
                    {"role": m.role, "content": m.content} for m in history[-4:]
                ]
                messages = [messages[0]] + hist_msgs + messages[1:]
        else:
            context = self.qa._build_context(sources) if sources else ""
            messages = self.qa._build_messages(
                question=question,
                context=context,
                history=history,
            )
            if wake_context:
                messages[0]["content"] = (
                    f"{messages[0]['content']}\n\n会话上下文：\n{wake_context}"
                )

        async for chunk in self.qa.llm_client.chat_stream(messages):
            yield chunk

    async def _semantic_search(
        self,
        query: str,
        database_id: str,
        file_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
    ) -> List[SearchResult]:
        rerank_top_k = top_k or self.qa.rerank_top_k
        if use_mempalace:
            mp_result = await self.mempalace.search(
                query=query,
                database_id=database_id,
                top_k=rerank_top_k,
                file_ids=file_ids,
                wing=mempalace_wing,
                room=mempalace_room,
            )
            return await filter_and_enrich_search_results(mp_result.results)

        return await self.qa._retrieve_context(
            question=query,
            database_id=database_id,
            use_mempalace=False,
            file_ids=file_ids,
        )

    async def _run_graph_channel(
        self,
        question: str,
        database_id: str,
        file_ids: Optional[List[str]] = None,
    ) -> tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[SearchResult]]:
        trace: List[Dict[str, Any]] = []
        graph_context: Optional[Dict[str, Any]] = None

        if is_citation_path_question(question):
            from_q, to_q = extract_citation_path_endpoints(question)
            graph_context = await self.qa._query_citation_path_context(
                from_q, to_q, question
            )
            trace.append(
                {
                    "step": 1,
                    "action": "graph_citation_path",
                    "arguments": {"from_query": from_q, "to_query": to_q},
                }
            )
        elif is_cites_check_question(question):
            src_q, tgt_q = extract_cites_check_endpoints(question)
            graph_context = await self.qa._query_cites_check_context(
                src_q, tgt_q, question
            )
            trace.append(
                {
                    "step": 1,
                    "action": "graph_cites_check",
                    "arguments": {
                        "source_query": src_q,
                        "target_query": tgt_q,
                    },
                }
            )
        else:
            cited_q = extract_cited_paper_query(question)
            if cited_q or is_bibliography_question(question):
                paper_q = cited_q or (question or "")
                graph_context = await self.qa._query_paper_citations_context(
                    paper_q, question
                )
                trace.append(
                    {
                        "step": 1,
                        "action": "graph_list_citations",
                        "arguments": {"paper_query": paper_q},
                        "citation_count": (
                            graph_context.get("meta", {}).get("citation_count", 0)
                            if graph_context
                            else 0
                        ),
                    }
                )

        sources = await self._semantic_search(
            question, database_id, file_ids=file_ids, top_k=6
        )
        if sources:
            trace.append(
                {
                    "step": 2,
                    "action": "semantic_search",
                    "arguments": {"query": question, "file_ids": file_ids},
                    "hits": len(sources),
                }
            )
        return graph_context, trace, sources

    async def _run_agent_loop(
        self,
        question: str,
        database_id: str,
        wake_context: str,
        file_ids: Optional[List[str]] = None,
        use_mempalace: bool = False,
        mempalace_wing: Optional[str] = None,
        mempalace_room: Optional[str] = None,
    ) -> tuple[List[SearchResult], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        trace: List[Dict[str, Any]] = []
        sources: List[SearchResult] = []
        graph_context: Optional[Dict[str, Any]] = None
        papers_cache: Optional[List[Dict[str, Any]]] = None
        evidence_notes: List[str] = []
        fallback_count = 0
        max_fallback_count = max(1, settings.AGENT_MAX_STEPS // 2)

        if wake_context:
            evidence_notes.append(wake_context)

        strict_mode = settings.QA_VALIDATION_MODE == "strict"

        max_steps = max(1, settings.AGENT_MAX_STEPS)
        for step in range(1, max_steps + 1):
            planner_input = (
                f"用户问题：{question}\n"
                f"当前步数：{step}/{max_steps}\n"
                f"已有证据摘要：\n"
                + "\n".join(evidence_notes[-6:])
                + "\n请选择下一步工具（JSON）。"
            )
            raw = await self.qa.llm_client.chat(
                [
                    {"role": "system", "content": AGENT_PLANNER_PROMPT},
                    {"role": "user", "content": planner_input},
                ]
            )

            validation_result = self._parse_and_validate_plan(
                raw, question, step, strict_mode
            )
            action = validation_result["action"]
            arguments = validation_result["arguments"]
            fallback_reason = validation_result.get("fallback_reason")
            fix_details = validation_result.get("fix_details")

            if fix_details:
                logger.info(f"Agent规划解析修复详情(step={step}): {fix_details}")
            
            if fallback_reason:
                fallback_count += 1
                logger.warning(f"Agent规划解析降级(step={step}, reason={fallback_reason}): "
                            f"action={action}, fallback_count={fallback_count}/{max_fallback_count}")

            if action == "finish":
                finish_trace = {"step": step, "action": "finish", "arguments": arguments}
                if fallback_reason:
                    finish_trace["fallback_reason"] = fallback_reason
                trace.append(finish_trace)
                break

            if fallback_count >= max_fallback_count:
                logger.warning(f"降级次数达到上限({max_fallback_count})，强制结束规划")
                trace.append({
                    "step": step,
                    "action": "finish",
                    "arguments": {},
                    "fallback_reason": "fallback_count_exceeded",
                    "note": f"连续降级{max_fallback_count}次，强制结束"
                })
                break

            hit_info = await self._execute_tool(
                action=action,
                arguments=arguments,
                question=question,
                database_id=database_id,
                file_ids=file_ids,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
                papers_cache=papers_cache,
            )
            if hit_info.get("papers") is not None:
                papers_cache = hit_info["papers"]
            if hit_info.get("sources"):
                sources = merge_search_results(
                    sources, hit_info["sources"], max_total=self.qa.rerank_top_k + 4
                )
            if hit_info.get("graph_context"):
                graph_context = hit_info["graph_context"]
            if hit_info.get("note"):
                evidence_notes.append(hit_info["note"])

            step_trace = {
                "step": step,
                "action": action,
                "arguments": arguments,
                "hits": hit_info.get("hits", 0),
                "note": hit_info.get("note"),
            }
            if fallback_reason:
                step_trace["fallback_reason"] = fallback_reason
            if fix_details:
                step_trace["fix_details"] = fix_details
            trace.append(step_trace)

        return sources, graph_context, trace

    def _parse_and_validate_plan(
        self,
        raw: str,
        question: str,
        step: int,
        strict_mode: bool = False,
    ) -> Dict[str, Any]:
        """解析并验证Agent规划输出

        实现三层验证策略：
        1. 使用AgentOutputValidator进行严格验证
        2. 解析失败时尝试修复（字段缺失、类型错误）
        3. 修复失败时使用降级策略

        Args:
            raw: LLM原始输出
            question: 用户问题
            step: 当前步骤
            strict_mode: 是否严格模式

        Returns:
            包含action, arguments, fallback_reason, fix_details的字典
        """
        try:
            plan = self.output_validator.validate_plan(raw)
            action = plan.action.value
            arguments = plan.arguments
            
            fix_details = []
            if plan.reasoning and "验证失败" in plan.reasoning:
                fix_details.append("validator_fallback")
            if plan.confidence is not None and plan.confidence < 0.5:
                fix_details.append("low_confidence")
            
            result = {
                "action": action,
                "arguments": arguments,
                "fallback_reason": None,
                "fix_details": fix_details if fix_details else None,
            }
            
            logger.info(f"Agent规划解析成功(step={step}): action={action}, "
                    f"arguments_keys={list(arguments.keys()) if arguments else []}")
            return result

        except Exception as e:
            logger.error(f"Agent规划解析失败(step={step}): {str(e)[:200]}, raw_output='{raw[:100]}...'")
            
            if strict_mode:
                logger.error(f"严格模式下验证失败，抛出异常: {str(e)}")
                raise

            fix_details = []
            fallback_action = ActionType.SEMANTIC_SEARCH.value
            fallback_args = {"query": question}

            if isinstance(e, json.JSONDecodeError):
                parsed_obj = self._attempt_json_recovery(raw)
                if parsed_obj:
                    action_val = str(parsed_obj.get("action", "")).strip().lower()
                    if action_val in [a.value for a in ActionType]:
                        fallback_action = action_val
                        fallback_args = parsed_obj.get("arguments", {})
                        fix_details.append("json_recovery")
                        logger.info(f"JSON解析错误恢复成功(step={step}): action={fallback_action}")
            
            if "action" not in str(e).lower() and "arguments" not in str(e).lower():
                action_match = re.search(r'action["\s:]+([a-z_]+)', raw, re.IGNORECASE)
                if action_match:
                    extracted_action = action_match.group(1).strip().lower()
                    if extracted_action in [a.value for a in ActionType]:
                        fallback_action = extracted_action
                        fix_details.append("regex_action_extraction")
                        logger.info(f"正则提取action成功(step={step}): action={fallback_action}")
            
            if "query" not in fallback_args:
                query_match = re.search(r'query["\s:]+([^"\s}]+)', raw, re.IGNORECASE)
                if query_match:
                    fallback_args["query"] = query_match.group(1).strip()
                    fix_details.append("regex_query_extraction")
                    logger.info(f"正则提取query成功(step={step}): query={fallback_args['query'][:50]}")

            return {
                "action": fallback_action,
                "arguments": fallback_args,
                "fallback_reason": f"validation_error: {type(e).__name__}",
                "fix_details": fix_details if fix_details else ["direct_fallback"],
            }

    def _attempt_json_recovery(self, raw: str) -> Optional[Dict[str, Any]]:
        """尝试从损坏的JSON中恢复数据"""
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"```(?:json)?\s*", "", cleaned)
                cleaned = cleaned.rstrip("`")
            
            if not cleaned.startswith("{"):
                brace_start = cleaned.find("{")
                brace_end = cleaned.rfind("}") + 1
                if brace_start >= 0 and brace_end > brace_start:
                    cleaned = cleaned[brace_start:brace_end]
            
            fixed = self._fix_json_syntax(cleaned)
            if fixed:
                obj = json.loads(fixed)
                if isinstance(obj, dict):
                    return obj
        except Exception as recovery_e:
            logger.debug(f"JSON恢复失败: {str(recovery_e)}")
        
        return None

    def _fix_json_syntax(self, json_str: str) -> Optional[str]:
        """修复常见的JSON语法错误"""
        try:
            json.loads(json_str)
            return json_str
        except json.JSONDecodeError:
            pass

        fixed = json_str
        
        fixed = re.sub(r',\s*([}\]])', r'\1', fixed)
        
        single_quoted = re.findall(r"'([^']+)'", fixed)
        for q in single_quoted:
            if q not in fixed:
                continue
            safe_q = q.replace('"', '\\"')
            fixed = fixed.replace(f"'{q}'", f'"{safe_q}"')
        
        unquoted_keys = re.findall(r'(\{|\,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:', fixed)
        for prefix, key in unquoted_keys:
            fixed = fixed.replace(f"{prefix} {key}:", f'{prefix} "{key}":')
            fixed = fixed.replace(f"{prefix}{key}:", f'{prefix}"{key}":')
        
        try:
            json.loads(fixed)
            return fixed
        except json.JSONDecodeError:
            return None

    async def _execute_tool(
        self,
        action: str,
        arguments: Dict[str, Any],
        question: str,
        database_id: str,
        file_ids: Optional[List[str]],
        use_mempalace: bool,
        mempalace_wing: Optional[str],
        mempalace_room: Optional[str],
        papers_cache: Optional[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        if action == "list_papers":
            papers = await self.catalog.list_papers_for_api(database_id)
            names = [
                f"{p['canonical_name']} (key={p['paper_key']}, files={len(p['file_ids'])})"
                for p in papers[:20]
            ]
            return {
                "papers": papers,
                "hits": len(papers),
                "note": "库内论文：\n" + "\n".join(names[:15]),
            }

        if action == "semantic_search":
            query = str(arguments.get("query") or question)
            tool_file_ids = arguments.get("file_ids") or file_ids
            if isinstance(tool_file_ids, str):
                tool_file_ids = [tool_file_ids]
            top_k = int(arguments.get("top_k") or self.qa.rerank_top_k)
            results = await self._semantic_search(
                query,
                database_id,
                file_ids=tool_file_ids,
                top_k=top_k,
                use_mempalace=use_mempalace,
                mempalace_wing=mempalace_wing,
                mempalace_room=mempalace_room,
            )
            return {
                "sources": results,
                "hits": len(results),
                "note": f"semantic_search({query}) 命中 {len(results)} 片段",
            }

        if action == "graph_list_citations":
            paper_q = str(arguments.get("paper_query") or question)
            ctx = await self.qa._query_paper_citations_context(paper_q, question)
            meta = ctx.get("meta") or {}
            titles = meta.get("citation_titles") or []
            return {
                "graph_context": ctx,
                "hits": len(titles),
                "note": f"引用列表（{len(titles)}）：" + "; ".join(titles[:12]),
            }

        if action == "graph_cites_check":
            src = str(arguments.get("source_query") or "")
            tgt = str(arguments.get("target_query") or "")
            if not src or not tgt:
                src, tgt = extract_cites_check_endpoints(question)
            ctx = await self.qa._query_cites_check_context(src, tgt, question)
            label = (ctx.get("meta") or {}).get("cites_label", "")
            return {
                "graph_context": ctx,
                "hits": 1,
                "note": f"是否引用：{label} ({src} -> {tgt})",
            }

        if action == "graph_citation_path":
            from_q = str(arguments.get("from_query") or "")
            to_q = str(arguments.get("to_query") or "")
            if not from_q or not to_q:
                from_q, to_q = extract_citation_path_endpoints(question)
            ctx = await self.qa._query_citation_path_context(from_q, to_q, question)
            path = (ctx.get("meta") or {}).get("path_display") or ""
            return {
                "graph_context": ctx,
                "hits": 1,
                "note": f"引用路径：{path or '未找到'}",
            }

        # 未知工具：降级语义检索
        results = await self._semantic_search(
            question,
            database_id,
            file_ids=file_ids,
            use_mempalace=use_mempalace,
            mempalace_wing=mempalace_wing,
            mempalace_room=mempalace_room,
        )
        return {
            "sources": results,
            "hits": len(results),
            "note": f"未知工具 {action}，已降级 semantic_search",
        }

    async def _synthesize_answer(
        self,
        question: str,
        sources: List[SearchResult],
        graph_context: Optional[Dict[str, Any]],
        wake_context: str,
        history: Optional[List[ChatMessage]] = None,
    ) -> str:
        if graph_context:
            doc_context = self.qa._build_context(sources) if sources else ""
            graph_str = self.qa._format_graph_context(graph_context)
            messages = self.qa._build_graph_qa_messages(
                question=question,
                doc_context=doc_context,
                graph_context=graph_str,
                graph_context_obj=graph_context,
            )
            if wake_context:
                messages[0]["content"] = (
                    f"{messages[0]['content']}\n\n会话上下文：\n{wake_context}"
                )
            if history:
                hist_msgs = [
                    {"role": m.role, "content": m.content} for m in history[-4:]
                ]
                messages = [messages[0]] + hist_msgs + messages[1:]
            return await self.qa.llm_client.chat(messages)

        context = self.qa._build_context(sources) if sources else ""
        messages = self.qa._build_messages(
            question=question,
            context=context,
            history=history,
        )
        if wake_context:
            messages[0]["content"] = (
                f"{messages[0]['content']}\n\n会话上下文：\n{wake_context}"
            )
        return await self.qa.llm_client.chat(messages)

    async def _decompose_question(
        self,
        question: str,
    ) -> List[str]:
        """
        将复杂问题拆解为子问题链

        Args:
            question: 原始复杂问题

        Returns:
            子问题列表
        """
        if not settings.QA_REASONING_CHAIN_ENABLED:
            return [question]

        decompose_prompt = f"""
你是一个问题拆解专家。请将以下复杂问题拆解为需要依次回答的子问题链：

原始问题：{question}

要求：
1. 子问题数量不超过 {settings.QA_MAX_SUB_QUESTIONS} 个
2. 子问题之间要有逻辑顺序，后一个问题可能依赖前一个问题的答案
3. 每个子问题要具体、可回答
4. 子问题的答案组合起来应该能够回答原始问题

请直接输出子问题列表，每行一个问题，不要输出其他内容。
"""

        try:
            response = await self.qa.llm_client.chat(
                [
                    {"role": "system", "content": decompose_prompt},
                    {"role": "user", "content": "请拆解问题"},
                ]
            )
            sub_questions = [
                q.strip() for q in response.strip().split("\n") if q.strip()
            ]
            return sub_questions[: settings.QA_MAX_SUB_QUESTIONS]
        except Exception as e:
            if settings.DEBUG:
                print(f"[QA] Question decomposition failed: {e}")
            return [question]

    async def _synthesize_from_sub_answers(
        self,
        original_question: str,
        sub_questions: List[str],
        sub_answers: List[str],
        sources: List[SearchResult],
    ) -> str:
        """
        根据子问题答案综合回答原始问题

        Args:
            original_question: 原始问题
            sub_questions: 子问题列表
            sub_answers: 子问题答案列表
            sources: 所有来源

        Returns:
            综合后的最终答案
        """
        context = self.qa._build_context(sources) if sources else ""

        sub_qa_lines = "\n".join(
            [f"{i+1}. {q}\n   答案：{a}" for i, (q, a) in enumerate(zip(sub_questions, sub_answers))]
        )

        synthesis_prompt = f"""
你是一个答案综合专家。请根据以下子问题的答案，综合回答原始问题。

原始问题：{original_question}

子问题及答案：
{sub_qa_lines}

参考文档内容：
{context}

要求：
1. 综合所有子问题的答案，不要遗漏重要信息
2. 保持逻辑清晰，结构合理
3. 回答要完整、准确
4. 引用参考文档时使用（文档N）格式
5. 如果子问题答案之间有矛盾，要指出并给出合理的解释
"""

        try:
            return await self.qa.llm_client.chat(
                [
                    {"role": "system", "content": synthesis_prompt},
                    {"role": "user", "content": "请综合回答"},
                ]
            )
        except Exception as e:
            if settings.DEBUG:
                print(f"[QA] Answer synthesis failed: {e}")
            return "\n\n".join(sub_answers)


_agent_service: Optional[AgentQAService] = None


def get_agent_qa_service() -> AgentQAService:
    global _agent_service
    if _agent_service is None:
        _agent_service = AgentQAService()
    return _agent_service
