"""
知识图谱 API 路由

实现知识图谱查询接口

Requirements: 7.4
"""

from typing import Optional
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.exceptions import NotFoundError, ValidationError
from api.models import (
    EntityListResponse,
    EntityResponse,
    GraphEdge,
    GraphNode,
    SubgraphRequest,
    SubgraphResponse,
)
from config.settings import settings
from models.database import get_db
from models.schemas import File
from services.background_tasks import process_file_sync
from services.knowledge.knowledge_service import KnowledgeService, get_knowledge_service
from services.knowledge.community_detector import CommunityLevel, CommunityNode, HAS_LEIDEN
from services.knowledge.community_summarizer import CommunitySummarizer
from services.queue.task_queue import get_task_queue
from services.task_manager import TaskType, get_memory_task_manager

router = APIRouter()


@router.get(
    "/papers",
    summary="列出论文注册表及库内匹配文件",
    description="返回课程论文注册表，并标注当前知识库中已入库的 PDF",
)
async def list_papers(
    database_id: str = Query(..., description="知识库ID"),
    db: AsyncSession = Depends(get_db),
):
    from services.knowledge.paper_catalog_service import get_paper_catalog_service

    papers = await get_paper_catalog_service().list_papers_for_api(database_id)
    return {"papers": papers, "total": len(papers)}


def get_knowledge_service_dep() -> KnowledgeService:
    """获取知识图谱服务实例"""
    return get_knowledge_service()


@router.get(
    "/debug/stats",
    summary="调试：获取知识图谱统计",
    description="获取知识图谱中的实体和关系统计（仅用于调试）",
)
async def debug_stats(
    knowledge_service: KnowledgeService = Depends(get_knowledge_service_dep),
):
    """获取知识图谱统计信息（调试用）"""
    from storage.neo4j_client import MemoryGraphClient, Neo4jClient

    graph_client = knowledge_service.graph_client

    if isinstance(graph_client, MemoryGraphClient):
        return {
            "type": "MemoryGraphClient",
            "entities_count": len(graph_client.entities),
            "relations_count": len(graph_client.relations),
            "entities": list(graph_client.entities.values())[:20],  # 只返回前20个
            "relations": graph_client.relations[:20],
        }
    if isinstance(graph_client, Neo4jClient):
        try:
            entity_count_row = await graph_client.execute_cypher(
                "MATCH (e:Entity) RETURN count(e) AS c"
            )
            relation_count_row = await graph_client.execute_cypher(
                "MATCH ()-[r:RELATED_TO]->() RETURN count(r) AS c"
            )
            entities_count = int((entity_count_row[0] or {}).get("c") or 0)
            relations_count = int((relation_count_row[0] or {}).get("c") or 0)
            return {
                "type": "Neo4jClient",
                "entities_count": entities_count,
                "relations_count": relations_count,
            }
        except Exception as e:
            return {"type": "Neo4jClient", "error": str(e)}

    return {"type": type(graph_client).__name__}


@router.get(
    "/entities",
    response_model=EntityListResponse,
    summary="查询实体",
    description="查询知识图谱中的实体",
)
async def list_entities(
    database_id: Optional[str] = Query(None, description="知识库ID"),
    file_id: Optional[str] = Query(None, description="文件ID"),
    entity_type: Optional[str] = Query(None, description="实体类型"),
    keyword: Optional[str] = Query(None, description="关键词搜索"),
    limit: int = Query(100, ge=1, le=1000, description="返回数量限制"),
    db: AsyncSession = Depends(get_db),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service_dep),
):
    """
    查询实体列表

    支持按类型、关键词过滤
    """
    print(
        f"[Knowledge API] 查询实体: keyword={keyword}, entity_type={entity_type}, limit={limit}"
    )

    if database_id and file_id:
        stmt = select(File.file_id).where(
            File.database_id == database_id, File.file_id == file_id
        )
        result = await db.execute(stmt)
        if not result.first():
            raise ValidationError("file_id 不属于指定 database_id")

    scoped_file_ids: Optional[list[str]] = None
    if database_id:
        stmt = select(File.file_id).where(File.database_id == database_id)
        result = await db.execute(stmt)
        scoped_file_ids = [r[0] for r in result.all()]
    elif file_id:
        scoped_file_ids = [file_id]

    if keyword:
        entities = await knowledge_service.search_entities(
            keyword=keyword,
            entity_type=entity_type,
            limit=limit,
            file_ids=scoped_file_ids,
        )
    else:
        entities = await knowledge_service.list_entities(
            file_id=file_id,
            file_ids=scoped_file_ids if not file_id else None,
            entity_type=entity_type,
            limit=limit,
        )

    file_ids = set(scoped_file_ids or [])

    print(f"[Knowledge API] 找到 {len(entities)} 个实体")

    # 转换响应格式
    entity_responses = []
    for e in entities:
        displayed_file_id = e.file_id
        if database_id and file_ids and displayed_file_id not in file_ids:
            entity_file_ids = e.properties.get("__file_ids") or e.properties.get(
                "file_ids"
            )
            if isinstance(entity_file_ids, list):
                for fid in entity_file_ids:
                    if fid in file_ids:
                        displayed_file_id = fid
                        break

        entity_file_ids = e.properties.get("__file_ids") or e.properties.get("file_ids")
        if not isinstance(entity_file_ids, list):
            entity_file_ids = []
        if not entity_file_ids and displayed_file_id:
            entity_file_ids = [displayed_file_id]

        entity_responses.append(
            EntityResponse(
                entity_id=e.entity_id,
                name=e.name,
                entity_type=e.entity_type,
                file_id=displayed_file_id,
                file_ids=entity_file_ids,
                properties=e.properties,
            )
        )

    return EntityListResponse(entities=entity_responses, total=len(entity_responses))


@router.post(
    "/cleanup-orphans",
    summary="清理孤儿图谱实体",
    description="删除 file_id 不在指定知识库（或全库）SQLite 记录中的 Neo4j 实体。",
)
async def cleanup_orphan_entities(
    database_id: Optional[str] = Query(None, description="知识库ID，为空则使用全部文件"),
    db: AsyncSession = Depends(get_db),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service_dep),
):
    if database_id:
        stmt = select(File.file_id).where(File.database_id == database_id)
    else:
        stmt = select(File.file_id)
    result = await db.execute(stmt)
    valid_file_ids = [r[0] for r in result.all()]
    deleted = await knowledge_service.delete_orphan_entities(valid_file_ids)
    return {
        "database_id": database_id,
        "valid_file_count": len(valid_file_ids),
        "deleted_entities": deleted,
    }


@router.post(
    "/cleanup-disconnected",
    summary="清理无关系实体",
    description="删除 Neo4j 中没有任何关系的实体（LLM 抽取噪声）。",
)
async def cleanup_disconnected_entities(
    file_id: Optional[str] = Query(None, description="仅清理指定文件，为空则清理全库"),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service_dep),
):
    deleted = await knowledge_service.delete_disconnected_entities(file_id=file_id)
    return {"file_id": file_id, "deleted_entities": deleted}


@router.post(
    "/rebuild",
    summary="重建知识图谱（从已上传文件重新抽取）",
    description="对指定知识库中的已上传文件重新进行知识抽取，并写入当前图存储（Neo4j 或内存图）。",
)
async def rebuild_knowledge_graph(
    background_tasks: BackgroundTasks,
    database_id: str = Query(..., description="知识库ID"),
    limit: int = Query(50, ge=1, le=500, description="最多处理文件数量"),
    db: AsyncSession = Depends(get_db),
):
    stmt = (
        select(File.file_id, File.modality, File.status)
        .where(File.database_id == database_id)
        .limit(limit)
    )
    result = await db.execute(stmt)
    file_rows = result.all()

    task_queue = get_task_queue()
    task_manager = get_memory_task_manager()

    tasks = []
    for file_id, modality, file_status in file_rows:
        if modality == "audio":
            from services.background_tasks import process_audio_task

            task_info = await task_manager.create_task(
                task_type=TaskType.AUDIO_PROCESS.value,
                file_id=file_id,
            )
            task_queue.enqueue_background(
                background_tasks,
                process_audio_task,
                file_id=file_id,
                task_id=task_info.task_id,
            )
        elif modality == "video":
            from services.background_tasks import process_video_task

            task_info = await task_manager.create_task(
                task_type=TaskType.VIDEO_PROCESS.value,
                file_id=file_id,
                metadata={"frame_interval": settings.VIDEO_FRAME_INTERVAL},
            )
            task_queue.enqueue_background(
                background_tasks,
                process_video_task,
                file_id=file_id,
                task_id=task_info.task_id,
                frame_interval=settings.VIDEO_FRAME_INTERVAL,
            )
        else:
            if file_status not in ("indexed", "completed"):
                continue
            task_info = await task_manager.create_task(
                task_type=TaskType.FILE_PROCESS.value,
                file_id=file_id,
            )
            task_queue.enqueue_background(
                background_tasks,
                process_file_sync,
                file_id,
                task_info.task_id,
                True,
                False,
            )
        tasks.append({"file_id": file_id, "task_id": task_info.task_id})

    return {
        "database_id": database_id,
        "files_scheduled": len(file_rows),
        "tasks": tasks,
    }


@router.post(
    "/communities/detect",
    summary="触发社区检测与报告生成",
    description="对当前知识图谱执行层次化 Leiden 社区检测，并生成社区报告。",
)
async def detect_communities(
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    graph_client = knowledge_service.graph_client

    if not HAS_LEIDEN:
        raise ValidationError(
            message="leidenalg 未安装。请运行: pip install leidenalg igraph python-igraph"
        )

    try:
        # 1. 层次化 Leiden 社区检测
        from services.knowledge.community_detector import HierarchicalCommunityDetector

        detector = HierarchicalCommunityDetector()
        levels = await detector.detect_hierarchy(graph_client)
        if not levels:
            return {"status": "skipped", "reason": "图谱节点太少，无法检测社区"}

        stored_count = await detector.store_hierarchy(levels, graph_client)

        # 2. 收集所有社区节点用于报告生成
        all_communities: list = []
        for level in levels:
            all_communities.extend(level.communities)

        # 3. 社区报告生成
        try:
            from services.knowledge.community_summarizer import CommunitySummarizer

            summarizer = CommunitySummarizer()
            reports = await summarizer.generate_community_reports(
                communities=all_communities,
                graph_client=graph_client,
            )
            report_count = len(reports)
        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"社区报告生成失败: {e}")
            report_count = 0

        return {
            "status": "completed",
            "levels": len(levels),
            "communities_stored": stored_count,
            "reports_generated": report_count,
        }

    except ImportError:
        raise ValidationError(
            message="leidenalg 未安装。请运行: pip install leidenalg igraph python-igraph"
        )


@router.get(
    "/entities/{entity_id}",
    response_model=EntityResponse,
    summary="获取实体详情",
    description="获取单个实体的详细信息",
)
async def get_entity(
    entity_id: str,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service_dep),
):
    """获取实体详情"""
    entity = await knowledge_service.get_entity(entity_id)

    if not entity:
        raise NotFoundError(f"实体不存在: {entity_id}")

    return EntityResponse(
        entity_id=entity.entity_id,
        name=entity.name,
        entity_type=entity.entity_type,
        file_id=entity.file_id,
        properties=entity.properties,
    )


@router.get(
    "/graph/all",
    response_model=SubgraphResponse,
    summary="查询全量图谱",
    description="返回当前知识库中的所有实体与关系",
)
async def query_full_graph(
    database_id: Optional[str] = Query(None, description="知识库ID，建议传入以过滤范围"),
    graph_mode: str = Query(
        "full",
        description="citation=库内论文引用网络; knowledge=正文概念/机构; full=含全部参考文献",
    ),
    corpus_only: bool = Query(
        False,
        description="兼容旧参数，等价于 graph_mode=citation",
    ),
    db: AsyncSession = Depends(get_db),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service_dep),
):
    scoped_file_ids: Optional[list[str]] = None
    corpus_paper_keys: Optional[list[str]] = None
    mode = (graph_mode or "full").strip().lower()
    if corpus_only:
        mode = "citation"

    if database_id:
        stmt = select(File.file_id).where(File.database_id == database_id)
        result = await db.execute(stmt)
        scoped_file_ids = [r[0] for r in result.all()]
        if mode in {"citation", "knowledge"}:
            from services.knowledge.paper_catalog_service import get_paper_catalog_service

            papers = await get_paper_catalog_service().list_papers_for_api(database_id)
            corpus_paper_keys = [p["paper_key"] for p in papers if p.get("paper_key")]

    graph = await knowledge_service.query_full_graph(
        file_ids=scoped_file_ids,
        corpus_paper_keys=corpus_paper_keys,
        graph_mode=mode,
    )

    nodes = []
    for node_data in graph.get("nodes", []):
        props = node_data.get("properties", {}) or {}
        if not isinstance(props, dict):
            props = {}
        file_id = str(node_data.get("file_id") or props.get("file_id") or "")
        display_name = str(
            node_data.get("display_name") or props.get("display_name") or ""
        )
        if display_name:
            props["display_name"] = display_name
        nodes.append(
            GraphNode(
                entity_id=node_data.get("entity_id", ""),
                name=display_name or node_data.get("name", ""),
                entity_type=node_data.get("type")
                or node_data.get("entity_type")
                or node_data.get("entityType")
                or "other",
                file_id=file_id,
                properties=props,
            )
        )

    edges = []
    for edge_data in graph.get("edges", []):
        edges.append(
            GraphEdge(
                source=edge_data.get("source") or edge_data.get("source_id", ""),
                target=edge_data.get("target") or edge_data.get("target_id", ""),
                relation_type=edge_data.get("type", "related"),
                properties=edge_data.get("properties", {}) or {},
            )
        )

    return SubgraphResponse(nodes=nodes, edges=edges)


# ── 社区相关接口 ──────────────────────────────────────────────


@router.get("/communities")
async def get_community_hierarchy(
    database_id: str = Query(..., description="知识库ID"),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    """
    获取层次化社区结构。

    返回多层级社区列表，前端用于展示社区树面板。
    """
    graph_client = knowledge_service.graph_client

    # 从图数据库查询所有 community 类型实体
    communities: list = []
    if hasattr(graph_client, "entities"):
        # MemoryGraph: 直接遍历
        for eid, entity in graph_client.entities.items():
            if entity.get("type") == "community":
                communities.append({"entity_id": eid, **entity})
    else:
        # Neo4j: 通过子图查询获取
        try:
            result = await graph_client.query_subgraph(
                entity_types=["community"],
                relation_types=[],
                max_depth=0,
            )
            communities = result.get("nodes", [])
        except Exception:
            communities = []

    if not communities:
        return {"levels": [], "total_communities": 0}

    # 按 level 分组
    levels_map: Dict[int, list] = {}
    for comm in communities:
        props = comm.get("properties", {})
        level_val = props.get("level") if isinstance(props, dict) else getattr(props, "level", None)
        if level_val is not None:
            level = int(level_val)
        else:
            level = 0
        if level not in levels_map:
            levels_map[level] = []
        levels_map[level].append({
            "community_id": comm.get("entity_id", ""),
            "member_count": len(props.get("member_ids", []) if isinstance(props, dict) else []),
            "title": props.get("title", "") if isinstance(props, dict) else "",
        })

    levels = [
        {"level": lv, "communities": comms}
        for lv, comms in sorted(levels_map.items())
    ]
    total = sum(len(l["communities"]) for l in levels)

    return {"levels": levels, "total_communities": total}


@router.get("/communities/{community_id}/report")
async def get_community_report(
    community_id: str,
    database_id: str = Query(..., description="知识库ID"),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    """
    获取单个社区的报告详情。

    如果报告尚未生成，返回基础社区信息。
    """
    graph_client = knowledge_service.graph_client

    # 查找对应社区实体
    community = None
    if hasattr(graph_client, "entities"):
        community = graph_client.entities.get(community_id)
    elif hasattr(graph_client, "get_entity"):
        community = await graph_client.get_entity(community_id)

    if not community:
        raise NotFoundError(message=f"社区 {community_id} 不存在")

    props = community.get("properties", {}) or {}
    member_ids = props.get("member_ids", []) if isinstance(props, dict) else []

    return {
        "community_id": community_id,
        "level": props.get("level", 0) if isinstance(props, dict) else 0,
        "parent_id": props.get("parent_id") if isinstance(props, dict) else None,
        "member_count": len(member_ids),
        "title": props.get("title", "") if isinstance(props, dict) else "",
        "summary": props.get("summary", "") if isinstance(props, dict) else "",
        "rating": props.get("rating", 0) if isinstance(props, dict) else 0,
        "rating_explanation": props.get("rating_explanation", "") if isinstance(props, dict) else "",
        "findings": props.get("findings", []) if isinstance(props, dict) else [],
    }


@router.get(
    "/subgraph",
    response_model=SubgraphResponse,
    summary="查询子图",
    description="查询实体相关的子图",
)
async def query_subgraph(
    entity_id: Optional[str] = Query(None, description="实体ID"),
    entity_name: Optional[str] = Query(None, description="实体名称"),
    depth: int = Query(2, ge=1, le=5, description="查询深度"),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service_dep),
):
    """
    查询实体相关子图

    返回以指定实体为中心的子图，包含节点和边
    """
    if not entity_id and not entity_name:
        raise ValidationError("必须提供 entity_id 或 entity_name")

    if entity_id:
        entity = await knowledge_service.get_entity(entity_id)
        if not entity:
            raise NotFoundError(f"实体不存在: {entity_id}")
        subgraph = await knowledge_service.query_subgraph_by_id(
            entity_id=entity_id, depth=depth
        )
    else:
        assert entity_name is not None
        subgraph = await knowledge_service.query_subgraph(
            entity_name=entity_name, depth=depth
        )

    # 转换节点格式
    nodes = []
    for node_data in subgraph.get("nodes", []):
        props = node_data.get("properties", {}) or {}
        if not isinstance(props, dict):
            props = {}
        file_id = str(node_data.get("file_id") or props.get("file_id") or "")
        nodes.append(
            GraphNode(
                entity_id=node_data.get("entity_id", ""),
                name=node_data.get("name", ""),
                entity_type=node_data.get("type")
                or node_data.get("entity_type")
                or node_data.get("entityType")
                or "other",
                file_id=file_id,
                properties=props,
            )
        )

    # 转换边格式
    edges = []
    for edge_data in subgraph.get("edges", []):
        edges.append(
            GraphEdge(
                # 兼容不同图存储实现的字段命名
                source=edge_data.get("source") or edge_data.get("source_id", ""),
                target=edge_data.get("target") or edge_data.get("target_id", ""),
                relation_type=edge_data.get("type", "related"),
                properties=edge_data.get("properties", {}),
            )
        )

    return SubgraphResponse(nodes=nodes, edges=edges)
