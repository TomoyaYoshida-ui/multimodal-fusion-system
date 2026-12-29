"""论文引用抽取与路径查询单元测试。"""

import asyncio

from storage.neo4j_client import MemoryGraphClient
from services.knowledge.knowledge_service import KnowledgeService
from services.knowledge.paper_citation_utils import (
    extract_bibliographic_title,
    infer_paper_meta_from_content,
    is_noise_paper_name,
    paper_key_from_name,
    rule_extract_papers_from_references,
    resolve_paper_from_query,
)
from services.qa.retrieval_helpers import (
    detect_target_paper,
    extract_citation_path_endpoints,
    extract_cites_check_endpoints,
)


def test_paper_key_from_name():
    assert paper_key_from_name("Lewis et al. 2020") == "lewis_2020"
    assert paper_key_from_name("STAR") == "li_2026"


def test_resolve_paper_from_query():
    meta = resolve_paper_from_query("RAPTOR 论文的核心思想是什么？")
    assert meta is not None
    assert meta.paper_key == "sarthi_2024"


def test_detect_target_paper():
    assert detect_target_paper("CRAG 论文中 corrective 动作有哪些？") == "yan_2024"


def test_extract_citation_path_endpoints():
    q = "从 Lewis et al. 2020（RAG 奠基论文）到 STAR 论文的引用路径是什么？"
    from_q, to_q = extract_citation_path_endpoints(q)
    assert "Lewis" in from_q
    assert "STAR" in to_q


def test_extract_cites_check_endpoints():
    src, tgt = extract_cites_check_endpoints("HiQA 论文是否引用了 RAPTOR？")
    assert src.lower() == "hiqa"
    assert tgt.lower() == "raptor"


def test_infer_paper_meta_from_content_star():
    content = (
        "# STAR: Semantic-Tuned Retriever for Graph-Augmented Generation\n\n"
        "Shuai Li, Chen Huang, Duanyu Feng\n\n"
        "## Abstract\n"
        "We propose STAR ..."
    )
    meta = infer_paper_meta_from_content(content, "2605.18765v1.pdf")
    assert meta is not None
    assert meta.paper_key == "li_2026"
    assert "star" in meta.aliases
    assert "STAR" in meta.full_title or "Semantic" in meta.full_title


def test_extract_bibliographic_title():
    line = (
        "Patrick Lewis et al., 2020. Retrieval-Augmented Generation for "
        "Knowledge-Intensive NLP Tasks. In NeurIPS."
    )
    title = extract_bibliographic_title(line)
    assert "Retrieval-Augmented Generation" in title


def test_rule_extract_papers_from_references():
    text = (
        "References\n"
        "Patrick Lewis et al., 2020. Retrieval-Augmented Generation.\n"
        "Edge et al., 2024. GraphRAG.\n"
        "[1] Jinheon Baek, Alham Fikri Aji, and Amir Saffari. 2023. Knowledge Graph QA.\n"
        "Bommasani, R.; Hudson, D. A.; Adeli, E.; et al. 2022. Foundation Models.\n"
    )
    papers = rule_extract_papers_from_references(text)
    keys = {p["paper_key"] for p in papers}
    assert "lewis_2020" in keys
    assert "edge_2024" in keys
    lewis = next(p for p in papers if p["paper_key"] == "lewis_2020")
    assert "Retrieval-Augmented Generation" in lewis.get("full_title", "")


def test_noise_paper_filter():
    assert is_noise_paper_name("ACL 2024")
    text = "References\nACL 2024 Proceedings.\nPatrick Lewis et al., 2020. RAG.\n"
    papers = rule_extract_papers_from_references(text)
    keys = {p["paper_key"] for p in papers}
    assert "lewis_2020" in keys
    assert len(keys) == 1


async def _test_citation_path_in_memory_graph():
    client = MemoryGraphClient()
    service = KnowledgeService(graph_client=client)

    await service.extract_paper_citations_and_store(
        content=(
            "# STAR: Semantic-Tuned Retriever\n\n"
            "Shuai Li, Chen Huang\n\n"
            "References\n"
            "Edge et al., 2024. GraphRAG.\n"
        ),
        file_id="file_star",
        filename="2605.18765v1.pdf",
    )
    await service.extract_paper_citations_and_store(
        content=(
            "References\n"
            "Patrick Lewis et al., 2020. Retrieval-Augmented Generation.\n"
        ),
        file_id="file_edge",
        filename="graphrag_edge_2024.pdf",
    )

    cites_star = await service.query_paper_citations("STAR")
    assert cites_star.get("found")

    path = await service.query_citation_path("Lewis et al. 2020", "STAR")
    assert path.get("found")
    assert len(path.get("path") or []) >= 2


def test_citation_path_memory_graph():
    asyncio.run(_test_citation_path_in_memory_graph())
