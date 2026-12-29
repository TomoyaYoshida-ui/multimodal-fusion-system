"""正文知识层与目录种子测试。

双层图谱入库后需重建才能在界面看到 concept/org 节点：
  POST /knowledge/rebuild?database_id=default
或在后台任务中重新处理 PDF。
"""

import asyncio
from uuid import uuid4

from storage.neo4j_client import MemoryGraphClient
from services.knowledge.entity_extractor import Entity
from services.knowledge.knowledge_service import KnowledgeService
from services.knowledge.paper_citation_utils import (
    PaperMeta,
    build_body_extraction_text,
)


def test_build_body_extraction_text_excludes_references():
    content = (
        "# Abstract\n"
        "We propose FLARE for active retrieval.\n\n"
        "# Method\n"
        "Our pipeline uses GraphRAG components.\n\n"
        "# References\n"
        "Patrick Lewis et al., 2020. Retrieval-Augmented Generation.\n"
        "Edge et al., 2024. GraphRAG: From Local to Global.\n"
    )
    body = build_body_extraction_text(content)
    assert "References" not in body
    assert "Patrick Lewis et al." not in body
    assert "FLARE" in body
    assert "GraphRAG" in body or "pipeline" in body


def test_build_body_extraction_text_prefers_structured_sections():
    content = (
        "Preamble noise may appear before headings.\n\n"
        "# Abstract\n"
        "This paper introduces STAR retriever.\n\n"
        "# Appendix\n"
        "Extra tables here.\n"
    )
    body = build_body_extraction_text(content)
    assert "STAR" in body
    assert "Appendix" not in body
    assert "Extra tables" not in body


async def _test_seed_catalog_creates_flare_concept():
    client = MemoryGraphClient()
    service = KnowledgeService(graph_client=client)

    paper_result = await service.extract_paper_citations_and_store(
        content=(
            "# STAR: Semantic-Tuned Retriever for Graph-Augmented Generation\n\n"
            "Shuai Li\n\n"
            "## Abstract\n"
            "Active retrieval improves RAG.\n\n"
            "References\n"
            "Edge et al., 2024. GraphRAG.\n"
        ),
        file_id="file_flare",
        filename="2605.18765v1.pdf",
    )
    source_id = paper_result.get("source_entity_id")
    assert source_id

    meta = PaperMeta(
        paper_key="li_2026",
        canonical_name="Li et al. 2026",
        aliases=["STAR", "GraphRAG"],
        full_title="STAR: Semantic-Tuned Retriever for Graph-Augmented Generation",
    )
    await service.seed_paper_concepts_from_catalog(
        "file_flare", meta, source_id
    )

    graph = await service.query_full_graph(
        graph_mode="knowledge",
        corpus_paper_keys=["li_2026"],
    )
    concept_names = {
        n["name"]
        for n in graph["nodes"]
        if n.get("entity_type") == "concept"
    }
    assert "GraphRAG" in concept_names
    assert any("STAR" in name for name in concept_names)

    has_topic_edges = [
        e for e in graph["edges"] if (e.get("type") or "").lower() == "has_topic"
    ]
    assert has_topic_edges


def test_seed_catalog_creates_flare_concept():
    asyncio.run(_test_seed_catalog_creates_flare_concept())


async def _test_body_extraction_filters_person():
    client = MemoryGraphClient()
    service = KnowledgeService(graph_client=client)

    paper_result = await service.extract_paper_citations_and_store(
        content=(
            "# STAR: Semantic-Tuned Retriever\n\n"
            "## Abstract\n"
            "STAR improves graph-augmented generation.\n"
        ),
        file_id="file_star",
        filename="2605.18765v1.pdf",
    )
    source_id = paper_result.get("source_entity_id")
    assert source_id

    async def mock_extract_body_entities(text, file_id, **_kwargs):
        return [
            Entity(
                entity_id=str(uuid4()),
                name="Patrick Lewis",
                entity_type="person",
                file_id=file_id,
                properties={"source": "body_extraction"},
            ),
            Entity(
                entity_id=str(uuid4()),
                name="GraphRAG",
                entity_type="concept",
                file_id=file_id,
                properties={"source": "body_extraction"},
            ),
        ]

    async def mock_extract_relations(_text, entities):
        concept = next(e for e in entities if e.entity_type == "concept")
        return []

    service.entity_extractor.extract_body_entities = mock_extract_body_entities
    service.extract_relations = mock_extract_relations

    await service.extract_body_knowledge_and_store(
        content=(
            "# Abstract\n"
            "We compare against GraphRAG and RAGAS.\n"
            "Patrick Lewis proposed RAG.\n"
        ),
        file_id="file_star",
        source_paper_entity_id=source_id,
        source_paper_key="li_2026",
    )

    graph = await service.query_full_graph(
        graph_mode="knowledge",
        corpus_paper_keys=["li_2026"],
    )
    names = {n["name"] for n in graph["nodes"]}
    assert "Patrick Lewis" not in names
    assert "GraphRAG" in names


def test_body_extraction_filters_person():
    asyncio.run(_test_body_extraction_filters_person())
