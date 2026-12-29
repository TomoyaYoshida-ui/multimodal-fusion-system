"""知识图谱实体质量过滤（通用规则，不依赖具体论文）。"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Set, TypeVar

T = TypeVar("T")

_GENERIC_ENTITY_STOPWORDS = {
    "qa",
    "ai",
    "ml",
    "nlp",
    "rag",
    "llm",
    "api",
    "pdf",
    "doc",
    "txt",
    "etc",
    "fig",
    "table",
    "section",
    "figure",
    "page",
    "data",
    "model",
    "method",
    "system",
    "approach",
    "result",
    "results",
    "study",
    "paper",
    "work",
    "task",
    "tasks",
    "text",
    "context",
    "information",
    "knowledge",
    "learning",
    "training",
    "evaluation",
    "experiment",
    "analysis",
    "research",
    "language",
    "question",
    "answer",
    "retrieval",
    "generation",
    "embedding",
    "vector",
    "graph",
    "node",
    "edge",
}

_KNOWN_CONCEPT_ACRONYMS = {
    "AI",
    "ML",
    "NLP",
    "RAG",
    "LLM",
    "API",
    "PDF",
    "URL",
    "GPU",
    "CPU",
    "BERT",
    "GPT",
    "OCR",
    "NER",
    "SVM",
    "GNN",
    "VQA",
    "CNN",
    "LSTM",
    "GRU",
    "RL",
    "KG",
    "IR",
    "IE",
    "QA",
    "EM",
    "F1",
    "BLEU",
    "ROUGE",
    "CLIP",
    "VIT",
    "PCA",
    "KNN",
    "CRF",
    "HMM",
    "RLHF",
    "LORA",
    "PEFT",
    "MOE",
    "SGD",
    "Adam",
    "SGD",
}

_SHORT_UPPER_ACRONYMS = {
    "QA",
    "AI",
    "ML",
    "NLP",
    "RAG",
    "LLM",
    "API",
    "PDF",
    "URL",
    "GPU",
    "CPU",
    "ET",
    "AL",
}


def is_low_quality_entity_name(name: str, entity_type: str = "") -> bool:
    """过滤过于通用、过短或 OCR 碎片化的实体名。"""
    cleaned = (name or "").strip()
    if not cleaned or len(cleaned) < 2:
        return True

    lower = cleaned.lower()
    if lower in _GENERIC_ENTITY_STOPWORDS:
        return True

    et = (entity_type or "").lower()
    if et != "paper" and cleaned in _SHORT_UPPER_ACRONYMS:
        return True

    if et == "concept" and re.fullmatch(r"[A-Z]{2,5}", cleaned):
        if cleaned not in _KNOWN_CONCEPT_ACRONYMS:
            return True

    if et == "concept" and re.fullmatch(r"[A-Za-z]{2,4}", cleaned):
        if lower in _GENERIC_ENTITY_STOPWORDS:
            return True

    if et == "concept" and len(cleaned.split()) == 1 and len(cleaned) <= 4:
        if cleaned.isalpha() and lower in _GENERIC_ENTITY_STOPWORDS:
            return True

    alnum = sum(1 for c in cleaned if c.isalnum())
    if alnum < max(2, len(cleaned) * 0.3):
        return True

    return False


def filter_entities_by_name(entities: Iterable[T]) -> List[T]:
    kept: List[T] = []
    for entity in entities:
        name = getattr(entity, "name", "") or ""
        entity_type = getattr(entity, "entity_type", "") or ""
        if is_low_quality_entity_name(name, entity_type):
            continue
        kept.append(entity)
    return kept


def keep_connected_entities(entities: List[T], relations: Iterable) -> List[T]:
    """仅保留至少参与一条关系的实体（避免孤立 LLM 噪声入库）。"""
    connected: Set[str] = set()
    for rel in relations:
        source_id = getattr(rel, "source_id", None)
        target_id = getattr(rel, "target_id", None)
        if source_id:
            connected.add(source_id)
        if target_id:
            connected.add(target_id)

    if not connected:
        return []

    return [e for e in entities if getattr(e, "entity_id", None) in connected]


def prune_disconnected_nodes(subgraph: Dict[str, List]) -> Dict[str, List]:
    """从子图中移除没有任何边的孤立节点。"""
    edges = subgraph.get("edges") or []
    if not edges:
        return {"nodes": [], "edges": []}

    linked: Set[str] = set()
    for edge in edges:
        source = edge.get("source") or edge.get("source_id")
        target = edge.get("target") or edge.get("target_id")
        if source:
            linked.add(source)
        if target:
            linked.add(target)

    nodes = [
        n
        for n in (subgraph.get("nodes") or [])
        if (n.get("entity_id") in linked)
    ]
    return {"nodes": nodes, "edges": edges}


def prune_small_components(
    subgraph: Dict[str, List], min_nodes: int = 2
) -> Dict[str, List]:
    """移除节点数过小的连通分量（去掉 References 作者碎片簇）。"""
    nodes = subgraph.get("nodes") or []
    edges = subgraph.get("edges") or []
    if not nodes or not edges:
        return {"nodes": [], "edges": []}

    adjacency: Dict[str, Set[str]] = {}
    for edge in edges:
        source = edge.get("source") or edge.get("source_id")
        target = edge.get("target") or edge.get("target_id")
        if not source or not target:
            continue
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)

    node_by_id = {n.get("entity_id"): n for n in nodes if n.get("entity_id")}
    visited: Set[str] = set()
    keep_ids: Set[str] = set()

    for node_id in node_by_id:
        if node_id in visited:
            continue
        stack = [node_id]
        component: List[str] = []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.append(current)
            for neighbor in adjacency.get(current, set()):
                if neighbor not in visited:
                    stack.append(neighbor)

        has_paper = any(
            (node_by_id.get(nid, {}).get("entity_type") or node_by_id.get(nid, {}).get("type"))
            == "paper"
            for nid in component
        )
        component_types = {
            (node_by_id.get(nid, {}).get("entity_type") or node_by_id.get(nid, {}).get("type") or "other")
            for nid in component
        }
        author_fragment = component_types <= {"person", "organization"} and len(
            component
        ) < 8

        if author_fragment:
            continue
        if len(component) >= min_nodes or has_paper:
            keep_ids.update(component)

    filtered_nodes = [n for n in nodes if n.get("entity_id") in keep_ids]
    filtered_edges = [
        e
        for e in edges
        if (e.get("source") or e.get("source_id")) in keep_ids
        and (e.get("target") or e.get("target_id")) in keep_ids
    ]
    return {"nodes": filtered_nodes, "edges": filtered_edges}


def enrich_paper_node(node: Dict) -> Dict:
    """为论文节点补充 display_name（优先方法名/标题，而非 Author et al.）。"""
    from services.knowledge.paper_citation_utils import format_paper_display

    entity_type = (
        node.get("entity_type") or node.get("type") or node.get("entityType") or "other"
    )
    if entity_type != "paper":
        return node
    props = dict(node.get("properties") or {})
    name = node.get("name") or ""
    display = format_paper_display(
        name,
        str(props.get("paper_key") or ""),
        str(props.get("full_title") or ""),
    )
    props["display_name"] = display
    enriched = dict(node)
    enriched["properties"] = props
    enriched["display_name"] = display
    return enriched


def filter_graph_to_corpus_papers(
    graph: Dict[str, List], corpus_keys: Set[str]
) -> Dict[str, List]:
    """只保留库内已上传论文及其 cites 边（对齐考试参考引用图）。"""
    if not corpus_keys:
        return graph

    nodes = []
    for node in graph.get("nodes") or []:
        entity_type = (
            node.get("entity_type") or node.get("type") or node.get("entityType") or "other"
        )
        if entity_type != "paper":
            continue
        paper_key = (node.get("properties") or {}).get("paper_key") or ""
        if paper_key in corpus_keys:
            nodes.append(enrich_paper_node(node))

    node_ids = {n.get("entity_id") for n in nodes if n.get("entity_id")}
    cites_edges = [
        e
        for e in (graph.get("edges") or [])
        if (e.get("type") or "").lower() == "cites"
        and (e.get("source") or e.get("source_id")) in node_ids
        and (e.get("target") or e.get("target_id")) in node_ids
    ]
    return {"nodes": nodes, "edges": cites_edges or []}


def filter_graph_knowledge_layer(
    graph: Dict[str, List], corpus_keys: Set[str]
) -> Dict[str, List]:
    """库内论文 + has_topic/mentions 关联的 concept/org 及 cites 边。"""
    if not corpus_keys:
        return graph

    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []

    corpus_paper_ids: Set[str] = set()
    for node in nodes:
        entity_type = (
            node.get("entity_type") or node.get("type") or node.get("entityType") or "other"
        )
        if entity_type != "paper":
            continue
        paper_key = (node.get("properties") or {}).get("paper_key") or ""
        if paper_key in corpus_keys:
            corpus_paper_ids.add(node.get("entity_id") or "")

    corpus_paper_ids.discard("")
    keep_ids = set(corpus_paper_ids)

    for edge in edges:
        rel_type = (edge.get("type") or "").lower()
        source = edge.get("source") or edge.get("source_id")
        target = edge.get("target") or edge.get("target_id")
        if rel_type in {"has_topic", "mentions"} and source in corpus_paper_ids:
            keep_ids.add(target)
        if rel_type == "cites":
            if source in keep_ids and target in keep_ids:
                keep_ids.add(source)
                keep_ids.add(target)
            elif source in corpus_paper_ids:
                keep_ids.add(source)
                keep_ids.add(target)

    filtered_nodes = []
    for node in nodes:
        if node.get("entity_id") not in keep_ids:
            continue
        entity_type = (
            node.get("entity_type") or node.get("type") or node.get("entityType") or "other"
        )
        if entity_type == "paper":
            filtered_nodes.append(enrich_paper_node(node))
        else:
            filtered_nodes.append(node)

    filtered_edges = [
        e
        for e in edges
        if (e.get("source") or e.get("source_id")) in keep_ids
        and (e.get("target") or e.get("target_id")) in keep_ids
        and (e.get("type") or "").lower()
        in {"cites", "has_topic", "mentions", "related_to", "uses", "part_of"}
    ]
    return {"nodes": filtered_nodes, "edges": filtered_edges}


def prune_low_degree_nodes(
    subgraph: Dict[str, List], min_degree: int = 2
) -> Dict[str, List]:
    """移除 degree 低于阈值的节点（边数太少，贡献低微）。

    对已通过 prune_disconnected_nodes 过滤的图，进一步裁剪仅有一条弱关联
    的碎片节点。degree 计算使用无向度（source↔target 均计入）。

    Args:
        subgraph: {"nodes": [...], "edges": [...]}
        min_degree: 最小允许的无向度，默认 2（即移除孤悬叶节点）

    Returns:
        剪枝后的 {"nodes": [...], "edges": [...]}
    """
    nodes = subgraph.get("nodes") or []
    edges = subgraph.get("edges") or []
    if not nodes or not edges:
        return {"nodes": [], "edges": []}

    # 统计每个节点 ID 的无向度
    degree: Dict[str, int] = {}
    for edge in edges:
        source = edge.get("source") or edge.get("source_id")
        target = edge.get("target") or edge.get("target_id")
        if source:
            degree[source] = degree.get(source, 0) + 1
        if target:
            degree[target] = degree.get(target, 0) + 1

    keep_ids: Set[str] = {
        node_id
        for node_id in degree
        if degree[node_id] >= min_degree
    }

    # 保护 paper 类型节点不被剪掉（即使 degree 低也保留）
    for node in nodes:
        nid = node.get("entity_id")
        if not nid or nid in keep_ids:
            continue
        entity_type = (
            node.get("entity_type") or node.get("type") or node.get("entityType") or ""
        )
        if entity_type == "paper":
            keep_ids.add(nid)

    filtered_nodes = [n for n in nodes if n.get("entity_id") in keep_ids]
    filtered_edges = [
        e
        for e in edges
        if (e.get("source") or e.get("source_id")) in keep_ids
        and (e.get("target") or e.get("target_id")) in keep_ids
    ]
    return {"nodes": filtered_nodes, "edges": filtered_edges}


def aggregate_duplicate_edges(edges: List[Dict]) -> List[Dict]:
    """合并连接同一对节点的同类型重复边，累加 weight。

    来自不同 chunk 的抽取可能产生连接同一对实体的同类型边，
    这些边语义相同只是来源文本不同，合并后 weight 反映关联强度。

    Args:
        edges: 边列表，每条边含 (source/source_id), (target/target_id), type

    Returns:
        去重合并后的边列表，每条边新增 weight 字段
    """
    if not edges:
        return []

    # key: (source_id, target_id, type) → 合并
    edge_groups: Dict[tuple, Dict] = {}

    for edge in edges:
        src = edge.get("source") or edge.get("source_id") or ""
        tgt = edge.get("target") or edge.get("target_id") or ""
        rel_type = (edge.get("type") or "").lower()
        if not src or not tgt or not rel_type:
            continue

        key = (src, tgt, rel_type)
        if key not in edge_groups:
            merged = dict(edge)
            merged["weight"] = 1
            # 确保 source/target 字段兼容（同时保留 source_id/target_id）
            if "source_id" not in merged and "source" in merged:
                merged["source_id"] = merged["source"]
            if "target_id" not in merged and "target" in merged:
                merged["target_id"] = merged["target"]
            edge_groups[key] = merged
        else:
            edge_groups[key]["weight"] = edge_groups[key].get("weight", 1) + 1

    return list(edge_groups.values())
