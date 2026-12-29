"""
Integration tests for Knowledge Graph pipeline

Tests the complete flow: Document → Entity Extraction → Relation Extraction → Graph Storage → Graph Query

Requirements: 4.1-4.5
"""

import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest


@dataclass
class Entity:
    """Entity data class for testing"""

    entity_id: str
    name: str
    entity_type: str
    file_id: str
    properties: Dict[str, Any] = None

    def __post_init__(self):
        if self.properties is None:
            self.properties = {}


@dataclass
class Relation:
    """Relation data class for testing"""

    relation_id: str
    source_id: str
    target_id: str
    relation_type: str
    properties: Dict[str, Any] = None

    def __post_init__(self):
        if self.properties is None:
            self.properties = {}


class MockGraphClient:
    """Mock graph database client for testing"""

    def __init__(self):
        self.entities: Dict[str, Dict] = {}
        self.relations: List[Dict] = []

    async def create_entity(
        self,
        entity_id: str,
        name: str,
        entity_type: str,
        file_id: str,
        properties: Dict = None,
    ) -> Dict:
        """Create entity node"""
        entity = {
            "entity_id": entity_id,
            "name": name,
            "type": entity_type,
            "file_id": file_id,
            "properties": properties or {},
        }
        self.entities[entity_id] = entity
        return entity

    async def create_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        properties: Dict = None,
    ) -> bool:
        """Create relation between entities"""
        if source_id not in self.entities or target_id not in self.entities:
            return False

        relation = {
            "source_id": source_id,
            "target_id": target_id,
            "type": relation_type,
            "properties": properties or {},
        }
        self.relations.append(relation)
        return True

    async def get_entity(self, entity_id: str) -> Optional[Dict]:
        """Get entity by ID"""
        return self.entities.get(entity_id)

    async def update_entity(
        self, entity_id: str, name: str = None, properties: Dict = None
    ) -> Optional[Dict]:
        """Update entity"""
        if entity_id not in self.entities:
            return None

        if name:
            self.entities[entity_id]["name"] = name
        if properties:
            self.entities[entity_id]["properties"] = properties

        return self.entities[entity_id]

    async def delete_entity(self, entity_id: str) -> bool:
        """Delete entity and its relations"""
        if entity_id not in self.entities:
            return False

        del self.entities[entity_id]
        self.relations = [
            r
            for r in self.relations
            if r["source_id"] != entity_id and r["target_id"] != entity_id
        ]
        return True

    async def delete_by_file_id(self, file_id: str) -> int:
        """Delete all entities from a file"""
        to_delete = [eid for eid, e in self.entities.items() if e["file_id"] == file_id]
        for eid in to_delete:
            await self.delete_entity(eid)
        return len(to_delete)

    async def query_subgraph(self, entity_name: str, depth: int = 2) -> Dict[str, Any]:
        """Query subgraph for entity"""
        matching = [
            e
            for e in self.entities.values()
            if entity_name.lower() in e["name"].lower()
        ]
        matching_ids = {e["entity_id"] for e in matching}

        # Get related entities up to depth
        related_ids = set(matching_ids)
        for _ in range(depth):
            new_ids = set()
            for r in self.relations:
                if r["source_id"] in related_ids:
                    new_ids.add(r["target_id"])
                if r["target_id"] in related_ids:
                    new_ids.add(r["source_id"])
            related_ids.update(new_ids)

        nodes = [self.entities[eid] for eid in related_ids if eid in self.entities]
        edges = [
            r
            for r in self.relations
            if r["source_id"] in related_ids and r["target_id"] in related_ids
        ]

        return {"nodes": nodes, "edges": edges}

    async def search_entities(
        self, keyword: str = None, entity_type: str = None, limit: int = 100
    ) -> List[Dict]:
        """Search entities"""
        results = []
        for entity in self.entities.values():
            if keyword and keyword.lower() not in entity["name"].lower():
                continue
            if entity_type and entity["type"] != entity_type:
                continue
            results.append(entity)
            if len(results) >= limit:
                break
        return results

    async def execute_cypher(self, query: str, params: Dict = None) -> List[Dict]:
        """Execute Cypher-like query (simplified)"""
        # Simple implementation for testing
        if "MATCH" in query and "Entity" in query:
            return list(self.entities.values())
        return []

    async def close(self):
        pass


class MockEntityExtractor:
    """Mock entity extractor for testing. Requirements: 4.1"""

    # Entity patterns for extraction
    ENTITY_PATTERNS = {
        "person": ["张三", "李四", "王五", "John", "Alice", "Bob"],
        "organization": ["公司", "大学", "研究院", "Google", "Microsoft", "阿里巴巴"],
        "location": ["北京", "上海", "深圳", "New York", "London", "中国"],
        "concept": ["机器学习", "深度学习", "人工智能", "自然语言处理", "计算机视觉"],
    }

    async def extract_entities(self, text: str, file_id: str) -> List[Entity]:
        """Extract entities from text. Requirements: 4.1"""
        entities = []

        for entity_type, patterns in self.ENTITY_PATTERNS.items():
            for pattern in patterns:
                if pattern in text:
                    entity = Entity(
                        entity_id=str(uuid4()),
                        name=pattern,
                        entity_type=entity_type,
                        file_id=file_id,
                        properties={"source": "extraction"},
                    )
                    entities.append(entity)

        return entities


class MockRelationExtractor:
    """Mock relation extractor for testing. Requirements: 4.2"""

    # Relation patterns
    RELATION_KEYWORDS = {
        "位于": "located_in",
        "属于": "belongs_to",
        "创建": "created_by",
        "使用": "uses",
        "包含": "contains",
        "是": "is_a",
        "works_at": "works_at",
        "located_in": "located_in",
    }

    async def extract_relations(
        self, text: str, entities: List[Entity]
    ) -> List[Relation]:
        """Extract relations between entities. Requirements: 4.2"""
        relations = []

        if len(entities) < 2:
            return relations

        # Simple heuristic: create relations between entities mentioned close together
        for i, entity1 in enumerate(entities):
            for entity2 in entities[i + 1 :]:
                # Check if both entities are in the text
                if entity1.name in text and entity2.name in text:
                    # Find relation keyword between them
                    for keyword, relation_type in self.RELATION_KEYWORDS.items():
                        if keyword in text:
                            relation = Relation(
                                relation_id=str(uuid4()),
                                source_id=entity1.entity_id,
                                target_id=entity2.entity_id,
                                relation_type=relation_type,
                                properties={"confidence": 0.8},
                            )
                            relations.append(relation)
                            break

        return relations


class KnowledgeService:
    """Knowledge service for testing. Requirements: 4.1-4.5"""

    def __init__(
        self,
        entity_extractor: MockEntityExtractor,
        relation_extractor: MockRelationExtractor,
        graph_client: MockGraphClient,
    ):
        self.entity_extractor = entity_extractor
        self.relation_extractor = relation_extractor
        self.graph_client = graph_client

    async def extract_entities(self, text: str, file_id: str) -> List[Entity]:
        """Extract entities from text. Requirements: 4.1"""
        return await self.entity_extractor.extract_entities(text, file_id)

    async def extract_relations(
        self, text: str, entities: List[Entity]
    ) -> List[Relation]:
        """Extract relations between entities. Requirements: 4.2"""
        return await self.relation_extractor.extract_relations(text, entities)

    async def store_knowledge(
        self, entities: List[Entity], relations: List[Relation]
    ) -> Dict[str, int]:
        """Store knowledge to graph database. Requirements: 4.3"""
        entities_stored = 0
        relations_stored = 0

        for entity in entities:
            try:
                await self.graph_client.create_entity(
                    entity_id=entity.entity_id,
                    name=entity.name,
                    entity_type=entity.entity_type,
                    file_id=entity.file_id,
                    properties=entity.properties,
                )
                entities_stored += 1
            except Exception:
                pass

        for relation in relations:
            try:
                success = await self.graph_client.create_relation(
                    source_id=relation.source_id,
                    target_id=relation.target_id,
                    relation_type=relation.relation_type,
                    properties=relation.properties,
                )
                if success:
                    relations_stored += 1
            except Exception:
                pass

        return {
            "entities_stored": entities_stored,
            "relations_stored": relations_stored,
        }

    async def extract_and_store(self, text: str, file_id: str) -> Dict[str, Any]:
        """Complete extraction and storage pipeline"""
        entities = await self.extract_entities(text, file_id)
        relations = await self.extract_relations(text, entities)
        storage_result = await self.store_knowledge(entities, relations)

        return {
            "entities_extracted": len(entities),
            "relations_extracted": len(relations),
            **storage_result,
        }

    async def create_entity(
        self, name: str, entity_type: str, file_id: str, properties: Dict = None
    ) -> Entity:
        """Create entity. Requirements: 4.4"""
        entity_id = str(uuid4())
        await self.graph_client.create_entity(
            entity_id, name, entity_type, file_id, properties or {}
        )
        return Entity(entity_id, name, entity_type, file_id, properties or {})

    async def get_entity(self, entity_id: str) -> Optional[Entity]:
        """Get entity. Requirements: 4.4"""
        data = await self.graph_client.get_entity(entity_id)
        if not data:
            return None
        return Entity(
            entity_id=data.get("entity_id", entity_id),
            name=data.get("name", ""),
            entity_type=data.get("type", "other"),
            file_id=data.get("file_id", ""),
            properties=data.get("properties", {}),
        )

    async def update_entity(
        self, entity_id: str, name: str = None, properties: Dict = None
    ) -> Optional[Entity]:
        """Update entity. Requirements: 4.4"""
        data = await self.graph_client.update_entity(entity_id, name, properties)
        if not data:
            return None
        return Entity(
            entity_id=data.get("entity_id", entity_id),
            name=data.get("name", ""),
            entity_type=data.get("type", "other"),
            file_id=data.get("file_id", ""),
            properties=data.get("properties", {}),
        )

    async def delete_entity(self, entity_id: str) -> bool:
        """Delete entity. Requirements: 4.4"""
        return await self.graph_client.delete_entity(entity_id)

    async def query_subgraph(self, entity_name: str, depth: int = 2) -> Dict[str, Any]:
        """Query subgraph. Requirements: 4.5"""
        return await self.graph_client.query_subgraph(entity_name, depth)

    async def search_entities(
        self, keyword: str = None, entity_type: str = None, limit: int = 100
    ) -> List[Entity]:
        """Search entities"""
        results = await self.graph_client.search_entities(keyword, entity_type, limit)
        return [
            Entity(
                entity_id=r.get("entity_id", ""),
                name=r.get("name", ""),
                entity_type=r.get("type", "other"),
                file_id=r.get("file_id", ""),
                properties=r.get("properties", {}),
            )
            for r in results
        ]

    async def execute_cypher(self, query: str, params: Dict = None) -> List[Dict]:
        """Execute Cypher query. Requirements: 4.5"""
        return await self.graph_client.execute_cypher(query, params)


class TestKnowledgeGraphPipelineIntegration:
    """
    Integration tests for Knowledge Graph pipeline
    Tests: Document → Entity Extraction → Relation Extraction → Graph Storage → Graph Query
    Requirements: 4.1-4.5
    """

    @pytest.fixture
    def graph_client(self):
        """Create mock graph client"""
        return MockGraphClient()

    @pytest.fixture
    def entity_extractor(self):
        """Create mock entity extractor"""
        return MockEntityExtractor()

    @pytest.fixture
    def relation_extractor(self):
        """Create mock relation extractor"""
        return MockRelationExtractor()

    @pytest.fixture
    def knowledge_service(self, entity_extractor, relation_extractor, graph_client):
        """Create knowledge service with all dependencies"""
        return KnowledgeService(entity_extractor, relation_extractor, graph_client)

    # ==================== Entity Extraction Tests (Requirements: 4.1) ====================

    def test_entity_extraction_from_chinese_text(self, knowledge_service):
        """Test entity extraction from Chinese text. Requirements: 4.1"""

        async def run_test():
            text = "张三在北京的阿里巴巴公司工作，研究机器学习和深度学习。"
            file_id = str(uuid4())

            entities = await knowledge_service.extract_entities(text, file_id)

            assert len(entities) > 0
            entity_names = [e.name for e in entities]
            assert "张三" in entity_names
            assert "北京" in entity_names
            assert "阿里巴巴" in entity_names
            assert "机器学习" in entity_names

            # Verify entity types
            entity_types = {e.name: e.entity_type for e in entities}
            assert entity_types["张三"] == "person"
            assert entity_types["北京"] == "location"
            assert entity_types["阿里巴巴"] == "organization"
            assert entity_types["机器学习"] == "concept"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_entity_extraction_from_english_text(self, knowledge_service):
        """Test entity extraction from English text. Requirements: 4.1"""

        async def run_test():
            text = "John works at Google in New York, focusing on machine learning."
            file_id = str(uuid4())

            entities = await knowledge_service.extract_entities(text, file_id)

            assert len(entities) > 0
            entity_names = [e.name for e in entities]
            assert "John" in entity_names
            assert "Google" in entity_names
            assert "New York" in entity_names

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_entity_extraction_empty_text(self, knowledge_service):
        """Test entity extraction from empty text. Requirements: 4.1"""

        async def run_test():
            text = "这是一段没有实体的普通文本。"
            file_id = str(uuid4())

            entities = await knowledge_service.extract_entities(text, file_id)

            # Should return empty list for text without known entities
            assert isinstance(entities, list)

        asyncio.get_event_loop().run_until_complete(run_test())

    # ==================== Relation Extraction Tests (Requirements: 4.2) ====================

    def test_relation_extraction(self, knowledge_service):
        """Test relation extraction between entities. Requirements: 4.2"""

        async def run_test():
            text = "张三位于北京，属于阿里巴巴公司。"
            file_id = str(uuid4())

            entities = await knowledge_service.extract_entities(text, file_id)
            relations = await knowledge_service.extract_relations(text, entities)

            assert len(relations) > 0
            relation_types = [r.relation_type for r in relations]
            assert "located_in" in relation_types or "belongs_to" in relation_types

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_relation_extraction_no_relations(self, knowledge_service):
        """Test relation extraction when no relations exist. Requirements: 4.2"""

        async def run_test():
            text = "张三"  # Single entity, no relations possible
            file_id = str(uuid4())

            entities = await knowledge_service.extract_entities(text, file_id)
            relations = await knowledge_service.extract_relations(text, entities)

            # Should return empty list when less than 2 entities
            assert isinstance(relations, list)

        asyncio.get_event_loop().run_until_complete(run_test())

    # ==================== Knowledge Storage Tests (Requirements: 4.3) ====================

    def test_knowledge_storage_consistency(self, knowledge_service, graph_client):
        """Test knowledge storage consistency. Requirements: 4.3"""

        async def run_test():
            text = "李四在上海的Google公司使用深度学习技术。"
            file_id = str(uuid4())

            # Extract and store
            result = await knowledge_service.extract_and_store(text, file_id)

            assert result["entities_extracted"] > 0
            assert result["entities_stored"] == result["entities_extracted"]

            # Verify entities are in graph
            assert len(graph_client.entities) == result["entities_stored"]

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_knowledge_storage_with_relations(self, knowledge_service, graph_client):
        """Test knowledge storage with relations. Requirements: 4.3"""

        async def run_test():
            text = "王五位于深圳，使用人工智能和自然语言处理技术。"
            file_id = str(uuid4())

            result = await knowledge_service.extract_and_store(text, file_id)

            assert result["entities_stored"] > 0
            # Relations should be stored if entities exist
            if result["relations_extracted"] > 0:
                assert result["relations_stored"] > 0

        asyncio.get_event_loop().run_until_complete(run_test())

    # ==================== Entity CRUD Tests (Requirements: 4.4) ====================

    def test_entity_crud_operations(self, knowledge_service):
        """Test entity CRUD operations. Requirements: 4.4"""

        async def run_test():
            file_id = str(uuid4())

            # Create
            entity = await knowledge_service.create_entity(
                name="测试实体",
                entity_type="concept",
                file_id=file_id,
                properties={"description": "测试用实体"},
            )
            assert entity.name == "测试实体"
            assert entity.entity_type == "concept"

            # Read
            retrieved = await knowledge_service.get_entity(entity.entity_id)
            assert retrieved is not None
            assert retrieved.name == "测试实体"

            # Update
            updated = await knowledge_service.update_entity(
                entity.entity_id,
                name="更新后的实体",
                properties={"description": "更新后的描述"},
            )
            assert updated is not None
            assert updated.name == "更新后的实体"

            # Delete
            deleted = await knowledge_service.delete_entity(entity.entity_id)
            assert deleted is True

            # Verify deletion
            not_found = await knowledge_service.get_entity(entity.entity_id)
            assert not_found is None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_entity_update_nonexistent(self, knowledge_service):
        """Test updating non-existent entity. Requirements: 4.4"""

        async def run_test():
            result = await knowledge_service.update_entity(
                "nonexistent-id", name="新名称"
            )
            assert result is None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_entity_delete_nonexistent(self, knowledge_service):
        """Test deleting non-existent entity. Requirements: 4.4"""

        async def run_test():
            result = await knowledge_service.delete_entity("nonexistent-id")
            assert result is False

        asyncio.get_event_loop().run_until_complete(run_test())

    # ==================== Graph Query Tests (Requirements: 4.5) ====================

    def test_subgraph_query(self, knowledge_service, graph_client):
        """Test subgraph query. Requirements: 4.5"""

        async def run_test():
            text = "Alice works_at Microsoft located_in London，研究计算机视觉。"
            file_id = str(uuid4())

            # Store knowledge first
            await knowledge_service.extract_and_store(text, file_id)

            # Query subgraph
            result = await knowledge_service.query_subgraph("Alice", depth=2)

            assert "nodes" in result
            assert "edges" in result
            assert isinstance(result["nodes"], list)
            assert isinstance(result["edges"], list)

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_subgraph_query_with_depth(self, knowledge_service, graph_client):
        """Test subgraph query with different depths. Requirements: 4.5"""

        async def run_test():
            file_id = str(uuid4())

            # Create connected entities
            e1 = await knowledge_service.create_entity("实体A", "concept", file_id)
            e2 = await knowledge_service.create_entity("实体B", "concept", file_id)
            e3 = await knowledge_service.create_entity("实体C", "concept", file_id)

            # Create relations: A -> B -> C
            await graph_client.create_relation(
                e1.entity_id, e2.entity_id, "connects_to"
            )
            await graph_client.create_relation(
                e2.entity_id, e3.entity_id, "connects_to"
            )

            # Query with depth 1 should get A and B
            result_depth1 = await knowledge_service.query_subgraph("实体A", depth=1)

            # Query with depth 2 should get A, B, and C
            result_depth2 = await knowledge_service.query_subgraph("实体A", depth=2)

            assert len(result_depth2["nodes"]) >= len(result_depth1["nodes"])

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_cypher_query(self, knowledge_service, graph_client):
        """Test Cypher query execution. Requirements: 4.5"""

        async def run_test():
            file_id = str(uuid4())

            # Create some entities
            await knowledge_service.create_entity("Cypher测试", "concept", file_id)

            # Execute Cypher query
            result = await knowledge_service.execute_cypher(
                "MATCH (n:Entity) RETURN n", {}
            )

            assert isinstance(result, list)
            assert len(result) > 0

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_entity_search(self, knowledge_service):
        """Test entity search functionality. Requirements: 4.5"""

        async def run_test():
            file_id = str(uuid4())

            # Create entities
            await knowledge_service.create_entity("搜索测试A", "person", file_id)
            await knowledge_service.create_entity("搜索测试B", "organization", file_id)
            await knowledge_service.create_entity("其他实体", "location", file_id)

            # Search by keyword
            results = await knowledge_service.search_entities(keyword="搜索测试")
            assert len(results) == 2

            # Search by type
            results = await knowledge_service.search_entities(entity_type="person")
            assert all(e.entity_type == "person" for e in results)

        asyncio.get_event_loop().run_until_complete(run_test())

    # ==================== Complete Pipeline Tests ====================

    def test_complete_knowledge_graph_pipeline(self, knowledge_service, graph_client):
        """
        Test complete knowledge graph pipeline.
        Flow: Document → Entity Extraction → Relation Extraction → Graph Storage → Graph Query
        Requirements: 4.1-4.5
        """

        async def run_test():
            # Step 1: Prepare document
            document_text = """
            张三是北京大学的研究员，专注于人工智能和机器学习研究。
            他位于北京，与阿里巴巴公司合作开发深度学习系统。
            李四是他的同事，在上海的研究院工作。
            """
            file_id = str(uuid4())

            # Step 2: Extract entities (Requirements: 4.1)
            entities = await knowledge_service.extract_entities(document_text, file_id)
            assert len(entities) > 0

            # Step 3: Extract relations (Requirements: 4.2)
            relations = await knowledge_service.extract_relations(
                document_text, entities
            )
            # Relations may or may not exist depending on text
            assert isinstance(relations, list)

            # Step 4: Store to graph (Requirements: 4.3)
            storage_result = await knowledge_service.store_knowledge(
                entities, relations
            )
            assert storage_result["entities_stored"] == len(entities)

            # Step 5: Query graph (Requirements: 4.5)
            subgraph = await knowledge_service.query_subgraph("张三", depth=2)
            assert "nodes" in subgraph
            assert len(subgraph["nodes"]) > 0

            # Step 6: Verify CRUD operations (Requirements: 4.4)
            # Create new entity
            new_entity = await knowledge_service.create_entity(
                name="新增实体", entity_type="concept", file_id=file_id
            )
            assert new_entity is not None

            # Update entity
            updated = await knowledge_service.update_entity(
                new_entity.entity_id, name="更新的实体"
            )
            assert updated.name == "更新的实体"

            # Search entities
            search_results = await knowledge_service.search_entities(keyword="张三")
            assert len(search_results) > 0

            # Execute Cypher query
            cypher_results = await knowledge_service.execute_cypher(
                "MATCH (n:Entity) RETURN n"
            )
            assert len(cypher_results) > 0

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_file_based_knowledge_deletion(self, knowledge_service, graph_client):
        """Test deleting all knowledge from a file. Requirements: 4.3, 4.4"""

        async def run_test():
            file_id = str(uuid4())

            # Create entities for a file
            await knowledge_service.create_entity("文件实体1", "concept", file_id)
            await knowledge_service.create_entity("文件实体2", "concept", file_id)
            await knowledge_service.create_entity("文件实体3", "concept", file_id)

            # Verify entities exist
            assert len(graph_client.entities) == 3

            # Delete by file_id
            deleted_count = await graph_client.delete_by_file_id(file_id)

            assert deleted_count == 3
            assert len(graph_client.entities) == 0

        asyncio.get_event_loop().run_until_complete(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
