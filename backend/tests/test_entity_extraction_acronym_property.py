import pytest

from services.knowledge.entity_extractor import EntityExtractor
from services.knowledge.knowledge_service import KnowledgeService
from services.knowledge.relation_extractor import RelationExtractor
from storage.neo4j_client import MemoryGraphClient


@pytest.mark.asyncio
async def test_extract_entities_from_query_acronym_adjacent_to_chinese():
    ks = KnowledgeService(
        entity_extractor=EntityExtractor(llm_client=None),
        graph_client=MemoryGraphClient(),
    )
    names = await ks.extract_entities_from_query("什么是NIPT")
    assert "NIPT" in names


@pytest.mark.asyncio
async def test_extract_entities_from_query_single_chinese_term():
    ks = KnowledgeService(
        entity_extractor=EntityExtractor(llm_client=None),
        graph_client=MemoryGraphClient(),
    )
    names = await ks.extract_entities_from_query("拜克拉姆")
    assert "拜克拉姆" in names


@pytest.mark.asyncio
async def test_extract_entities_from_query_strips_yixia_prefix():
    ks = KnowledgeService(
        entity_extractor=EntityExtractor(llm_client=None),
        graph_client=MemoryGraphClient(),
    )
    names = await ks.extract_entities_from_query("介绍一下拜克拉姆")
    assert "拜克拉姆" in names
    assert "一下拜克拉姆" not in names


@pytest.mark.asyncio
async def test_query_subgraph_hits_for_single_term_query():
    graph = MemoryGraphClient()
    await graph.create_entity(
        entity_id="e1",
        name="拜克拉姆",
        entity_type="person",
        file_id="f1",
        properties={},
    )
    ks = KnowledgeService(
        entity_extractor=EntityExtractor(llm_client=None), graph_client=graph
    )
    names = await ks.extract_entities_from_query("拜克拉姆")
    assert "拜克拉姆" in names
    subgraph = await ks.query_subgraph(entity_name="拜克拉姆", depth=2)
    assert any((n.get("name") == "拜克拉姆") for n in (subgraph.get("nodes") or []))


@pytest.mark.asyncio
async def test_extract_entities_from_query_mixed_terms():
    ks = KnowledgeService(
        entity_extractor=EntityExtractor(llm_client=None),
        graph_client=MemoryGraphClient(),
    )
    names = await ks.extract_entities_from_query("张三和拜克拉姆的关系是什么")
    assert "张三" in names
    assert "拜克拉姆" in names


class _FakeLLMClient:
    def __init__(self, content: str):
        self._content = content
        self.chat = self._Chat(self._content)

    class _Chat:
        def __init__(self, content: str):
            self.completions = _FakeLLMClient._Completions(content)

    class _Completions:
        def __init__(self, content: str):
            self._content = content

        def create(self, *args, **kwargs):
            return _FakeLLMClient._Response(self._content)

    class _Response:
        def __init__(self, content: str):
            self.choices = [_FakeLLMClient._Choice(content)]

    class _Choice:
        def __init__(self, content: str):
            self.message = _FakeLLMClient._Message(content)

    class _Message:
        def __init__(self, content: str):
            self.content = content


@pytest.mark.asyncio
async def test_entity_extractor_falls_back_when_llm_returns_non_json():
    extractor = EntityExtractor(llm_client=_FakeLLMClient("not a json response"))
    entities = await extractor.extract_entities(
        "张三在北京市工作。", file_id="f1", use_llm=True
    )
    assert any(e.name == "张三" for e in entities)


@pytest.mark.asyncio
async def test_relation_extractor_falls_back_when_llm_returns_non_json():
    entity_extractor = EntityExtractor(llm_client=None)
    entities = await entity_extractor.extract_entities(
        "张三在阿里巴巴公司工作。", file_id="f1", use_llm=False
    )
    extractor = RelationExtractor(llm_client=_FakeLLMClient("not a json response"))
    relations = await extractor.extract_relations("张三在阿里巴巴公司工作。", entities)
    assert any(r.relation_type == "works_for" for r in relations)
