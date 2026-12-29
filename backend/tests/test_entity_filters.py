"""知识图谱实体过滤测试。"""

import os
import sys

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from services.knowledge.entity_filters import (
    filter_graph_knowledge_layer,
    is_low_quality_entity_name,
    keep_connected_entities,
    prune_disconnected_nodes,
    prune_small_components,
)
from services.knowledge.paper_citation_utils import strip_references_section


class _Entity:
    def __init__(self, entity_id: str, name: str, entity_type: str = "concept"):
        self.entity_id = entity_id
        self.name = name
        self.entity_type = entity_type


class _Relation:
    def __init__(self, source_id: str, target_id: str):
        self.source_id = source_id
        self.target_id = target_id


def test_is_low_quality_entity_name():
    assert is_low_quality_entity_name("QA", "concept")
    assert is_low_quality_entity_name("DKB", "concept")
    assert not is_low_quality_entity_name("BERT", "concept")
    assert is_low_quality_entity_name("contextual text enhancement", "concept") is False
    assert not is_low_quality_entity_name("Lewis et al. 2020", "paper")


def test_keep_connected_entities():
    entities = [
        _Entity("1", "A"),
        _Entity("2", "B"),
        _Entity("3", "QA"),
    ]
    relations = [_Relation("1", "2")]
    kept = keep_connected_entities(entities, relations)
    assert {e.entity_id for e in kept} == {"1", "2"}


def test_prune_disconnected_nodes():
    graph = {
        "nodes": [
            {"entity_id": "a", "name": "A"},
            {"entity_id": "b", "name": "B"},
            {"entity_id": "c", "name": "QA"},
        ],
        "edges": [{"source": "a", "target": "b", "type": "related_to"}],
    }
    pruned = prune_disconnected_nodes(graph)
    assert len(pruned["nodes"]) == 2
    assert pruned["nodes"][0]["entity_id"] in {"a", "b"}


def test_prune_small_author_fragment():
    graph = {
        "nodes": [
            {"entity_id": "p1", "name": "Alice", "entity_type": "person"},
            {"entity_id": "p2", "name": "Bob", "entity_type": "person"},
            {"entity_id": "o1", "name": "MSRA", "entity_type": "organization"},
            {"entity_id": "paper1", "name": "STAR", "entity_type": "paper"},
            {"entity_id": "paper2", "name": "HiQA", "entity_type": "paper"},
        ],
        "edges": [
            {"source": "p1", "target": "o1", "type": "works_for"},
            {"source": "p2", "target": "o1", "type": "works_for"},
            {"source": "paper1", "target": "paper2", "type": "cites"},
        ],
    }
    pruned = prune_small_components(graph, min_nodes=2)
    names = {n["name"] for n in pruned["nodes"]}
    assert "STAR" in names
    assert "HiQA" in names
    assert "Alice" not in names


def test_filter_graph_to_corpus_papers():
    from services.knowledge.entity_filters import filter_graph_to_corpus_papers

    graph = {
        "nodes": [
            {
                "entity_id": "p1",
                "name": "Lewis et al. 2020",
                "entity_type": "paper",
                "properties": {"paper_key": "lewis_2020"},
            },
            {
                "entity_id": "p2",
                "name": "Mullen et al. 2023",
                "entity_type": "paper",
                "properties": {"paper_key": "mullen_2023"},
            },
            {
                "entity_id": "c1",
                "name": "FLARE",
                "entity_type": "concept",
                "properties": {},
            },
        ],
        "edges": [
            {"source": "p1", "target": "p2", "type": "cites"},
            {"source": "c1", "target": "p1", "type": "related_to"},
        ],
    }
    filtered = filter_graph_to_corpus_papers(graph, {"lewis_2020"})
    assert len(filtered["nodes"]) == 1
    assert filtered["nodes"][0]["entity_id"] == "p1"
    assert len(filtered["edges"]) == 0


def test_strip_references_section():
    text = "# Introduction\nBody text here.\n\n# References\n[1] Author et al. 2020."
    body = strip_references_section(text)
    assert "References" not in body
    assert "Body text" in body


def test_filter_graph_knowledge_layer():
    graph = {
        "nodes": [
            {
                "entity_id": "p1",
                "name": "Li et al. 2026",
                "entity_type": "paper",
                "properties": {"paper_key": "li_2026"},
            },
            {
                "entity_id": "p2",
                "name": "Lewis et al. 2020",
                "entity_type": "paper",
                "properties": {"paper_key": "lewis_2020"},
            },
            {
                "entity_id": "c1",
                "name": "FLARE",
                "entity_type": "concept",
                "properties": {},
            },
            {
                "entity_id": "o1",
                "name": "Microsoft",
                "entity_type": "organization",
                "properties": {},
            },
            {
                "entity_id": "c2",
                "name": "OrphanConcept",
                "entity_type": "concept",
                "properties": {},
            },
        ],
        "edges": [
            {"source": "p1", "target": "p2", "type": "cites"},
            {"source": "p1", "target": "c1", "type": "has_topic"},
            {"source": "p1", "target": "o1", "type": "mentions"},
            {"source": "c2", "target": "p2", "type": "related_to"},
        ],
    }
    filtered = filter_graph_knowledge_layer(graph, {"li_2026"})
    ids = {n["entity_id"] for n in filtered["nodes"]}
    assert ids == {"p1", "p2", "c1", "o1"}
    rel_types = {(e["source"], e["target"], e["type"]) for e in filtered["edges"]}
    assert ("p1", "c1", "has_topic") in rel_types
    assert ("p1", "o1", "mentions") in rel_types
    assert ("p1", "p2", "cites") in rel_types
