"""
智能问答 API 路由

实现智能问答接口（包括流式响应）

Requirements: 7.3
"""

import json
from typing import List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from config.settings import settings
from api.exceptions import ValidationError
from api.models import ChatMessage, ChatRequest, ChatResponse, SourceCitation
from utils.snippet_preview import build_snippet_preview
from services.qa.agent_qa_service import get_agent_qa_service
from services.qa.qa_service import ChatMessage as ServiceChatMessage
from services.qa.qa_service import QAService, get_qa_service

router = APIRouter()


def get_qa_service_dep() -> QAService:
    """获取问答服务实例"""
    return get_qa_service()


@router.post(
    "",
    response_model=ChatResponse,
    summary="智能问答",
    description="基于知识库的 RAG 问答",
)
async def chat(
    request: ChatRequest, qa_service: QAService = Depends(get_qa_service_dep)
):
    """
    智能问答

    - 语义检索获取相关文档片段
    - 可选：知识图谱增强
    - 调用 LLM 生成答案
    - 标注答案来源
    """
    # 转换对话历史格式
    history = None
    if request.history:
        history = [
            ServiceChatMessage(role=msg.role, content=msg.content)
            for msg in request.history
        ]

    # 生成或使用对话ID
    conversation_id = request.conversation_id or str(uuid4())

    # 执行问答
    use_agent = settings.QA_USE_AGENT and not settings.QA_LEGACY_MODE

    if use_agent:
        response = await get_agent_qa_service().answer(
            question=request.question,
            database_id=request.database_id,
            history=history,
            use_mempalace=request.use_mempalace,
            mempalace_wing=request.mempalace_wing,
            mempalace_room=request.mempalace_room,
            file_ids=request.file_ids,
            conversation_id=conversation_id,
        )
    elif request.use_graph:
        response = await qa_service.graph_qa(
            question=request.question,
            database_id=request.database_id,
            file_ids=request.file_ids,
        )
    elif request.conversation_id:
        response = await qa_service.chat_with_history(
            question=request.question,
            database_id=request.database_id,
            conversation_id=conversation_id,
            use_mempalace=request.use_mempalace,
            mempalace_wing=request.mempalace_wing,
            mempalace_room=request.mempalace_room,
            file_ids=request.file_ids,
        )
    else:
        response = await qa_service.chat(
            question=request.question,
            database_id=request.database_id,
            history=history,
            use_mempalace=request.use_mempalace,
            mempalace_wing=request.mempalace_wing,
            mempalace_room=request.mempalace_room,
            file_ids=request.file_ids,
        )

    # 格式化来源引用
    sources = []
    for i, source in enumerate(response.sources):
        filename = "未知文件"
        file_type = ""
        if source.file_metadata:
            filename = source.file_metadata.filename or source.file_id
            file_type = source.file_metadata.file_type or ""

        paper_title = None
        page_number = None
        section_title = None
        chunk_index = None
        if source.metadata:
            paper_title = source.metadata.paper_title
            page_number = source.metadata.page_number
            section_title = source.metadata.section_title
            chunk_index = source.metadata.chunk_index

        sources.append(
            SourceCitation(
                index=i + 1,
                file_id=source.file_id,
                filename=filename,
                file_type=file_type,
                chunk_id=source.chunk_id,
                score=source.score,
                content_preview=build_snippet_preview(
                    source.content or "",
                    query=request.question,
                    max_length=settings.QA_CONTENT_PREVIEW_LENGTH,
                ),
                paper_title=paper_title,
                page_number=page_number,
                section_title=section_title,
                chunk_index=chunk_index,
                file_available=True,
            )
        )

    graph_nodes = 0
    graph_edges = 0
    if isinstance(response.graph_context, dict):
        graph_nodes = len(response.graph_context.get("nodes", []) or [])
        graph_edges = len(response.graph_context.get("edges", []) or [])
    mode_text = "开启" if (use_agent or request.use_graph) else "关闭"
    router_text = response.router_topology or ("agent" if use_agent else "legacy")
    mem_text = "开启" if request.use_mempalace else "关闭"
    scope_text = (
        f"已限定{len(request.file_ids)}份文件"
        if request.file_ids
        else "全库"
    )
    meta_line = (
        f"请求模式：Agent/图谱增强={mode_text}；路由通道={router_text}；"
        f"记忆宫殿增强={mem_text}；资料范围={scope_text}；"
        f"图谱命中={graph_nodes}实体/{graph_edges}关系；文档命中={len(sources)}片段"
    )
    answer = f"{response.answer}\n\n{meta_line}"

    return ChatResponse(
        answer=answer,
        sources=sources,
        graph_context=response.graph_context,
        conversation_id=conversation_id,
        agent_trace=response.agent_trace,
        router_topology=response.router_topology,
        validation_warnings=response.validation_warnings if hasattr(response, "validation_warnings") else [],
    )


@router.post("/stream", summary="流式问答", description="基于知识库的流式 RAG 问答（支持 Agent 模式）")
async def chat_stream(
    request: ChatRequest, qa_service: QAService = Depends(get_qa_service_dep)
):
    """
    流式问答

    使用 Server-Sent Events 返回流式响应
    """
    history = None
    if request.history:
        history = [
            ServiceChatMessage(role=msg.role, content=msg.content)
            for msg in request.history
        ]

    use_agent = settings.QA_USE_AGENT and not settings.QA_LEGACY_MODE

    async def generate():
        """生成流式响应"""
        try:
            if use_agent:
                async for event in get_agent_qa_service().answer_stream(
                    question=request.question,
                    database_id=request.database_id,
                    history=history,
                    use_mempalace=request.use_mempalace,
                    mempalace_wing=request.mempalace_wing,
                    mempalace_room=request.mempalace_room,
                    file_ids=request.file_ids,
                    conversation_id=request.conversation_id,
                ):
                    yield f"data: {json.dumps(event)}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'start'})}\n\n"

                async for event in qa_service.chat_stream(
                    question=request.question,
                    database_id=request.database_id,
                    history=history,
                    use_mempalace=request.use_mempalace,
                    mempalace_wing=request.mempalace_wing,
                    mempalace_room=request.mempalace_room,
                    file_ids=request.file_ids,
                ):
                    yield f"data: {json.dumps(event)}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/cache/stats", summary="获取缓存统计信息", description="获取问答缓存命中率、热点问题等统计数据")
async def get_cache_stats(qa_service: QAService = Depends(get_qa_service_dep)):
    """
    获取缓存统计信息
    
    返回:
    - 缓存是否启用
    - 缓存命中次数和未命中次数
    - 缓存命中率
    - 热点问题排行榜
    - 缓存条目总数
    """
    try:
        cache_stats = qa_service.get_cache_stats()
        
        # 更新Prometheus指标
        try:
            from services.monitoring import update_cache_metrics
            update_cache_metrics(cache_stats)
        except Exception:
            pass
        
        return cache_stats
    except Exception as e:
        return {
            "enabled": False,
            "error": str(e),
            "total_entries": 0,
            "total_hits": 0,
            "total_misses": 0,
            "hit_rate": 0.0,
            "hot_questions": [],
            "cache_status": "error"
        }


@router.post("/cache/reset", summary="重置缓存统计", description="重置本地缓存统计计数器")
async def reset_cache_stats(qa_service: QAService = Depends(get_qa_service_dep)):
    """
    重置缓存统计
    
    清零本地缓存命中/未命中计数器
    """
    try:
        qa_service.reset_cache_stats()
        return {
            "success": True,
            "message": "Cache stats reset successfully"
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
