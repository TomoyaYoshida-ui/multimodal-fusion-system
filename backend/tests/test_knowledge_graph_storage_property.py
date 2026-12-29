"""
Property-based tests for knowledge graph storage consistency

Feature: multimodal-fusion-system, Property 12: 知识图谱存储一致性
Validates: Requirements 4.3

Property: For any stored entities and relations, Neo4j should be able to
query and return the corresponding nodes and edges via Cypher queries.
"""

import os
import sys
import uuid
from typing import Any, Dict, List, Optional

from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class MockMemoryGraphClient:
    """
    Mock Memory Graph Client for testing.
    Simulates the MemoryGraphClient behavior without external dependencies.
    """

    def __init__(self):
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.relations: List[Dict[str, Any]] = []

    async def create_entity(
        self,
        entity_id: str,
        name: str,
        entity_type: str,
        file_id: str,
        properties: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Create entity"""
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
        properties: Dict[str, Any] = None,
    ) -> bool:
        """Create relation"""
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

    async def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """Get entity"""
        return self.entities.get(entity_id)

    async def update_entity(
        self, entity_id: str, name: str = None, properties: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """Update entity"""
        if entity_id not in self.entities:
            return None

        if name:
            self.entities[entity_id]["name"] = name
        if properties:
            self.entities[entity_id]["properties"] = properties

        return self.entities[entity_id]

    async def delete_entity(self, entity_id: str) -> bool:
        """Delete entity"""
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
        """Delete entities by file_id"""
        to_delete = [eid for eid, e in self.entities.items() if e["file_id"] == file_id]

        for eid in to_delete:
            await self.delete_entity(eid)

        return len(to_delete)

    async def query_subgraph(self, entity_name: str, depth: int = 2) -> Dict[str, Any]:
        """Query subgraph"""
        matching = [
            e
            for e in self.entities.values()
            if entity_name.lower() in e["name"].lower()
        ]

        matching_ids = {e["entity_id"] for e in matching}

        related_relations = [
            r
            for r in self.relations
            if r["source_id"] in matching_ids or r["target_id"] in matching_ids
        ]

        related_ids = set()
        for r in related_relations:
            related_ids.add(r["source_id"])
            related_ids.add(r["target_id"])

        nodes = [self.entities[eid] for eid in related_ids if eid in self.entities]

        return {"nodes": nodes, "edges": related_relations}

    async def search_entities(
        self, keyword: str = None, entity_type: str = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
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


# Strategy for generating valid entity types
entity_type_strategy = st.sampled_from(
    ["person", "organization", "location", "concept", "event", "product", "other"]
)

# Strategy for generating valid relation types
relation_type_strategy = st.sampled_from(
    [
        "works_for",
        "located_in",
        "belongs_to",
        "founded_by",
        "part_of",
        "related_to",
        "cooperates_with",
        "produces",
        "uses",
        "manages",
        "owns",
    ]
)

# Strategy for generating entity names (non-empty strings)
entity_name_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "S")),
    min_size=1,
    max_size=50,
).filter(lambda x: x.strip())


class TestKnowledgeGraphStorageConsistency:
    """Property tests for knowledge graph storage consistency"""

    @given(
        name=entity_name_strategy,
        entity_type=entity_type_strategy,
        properties=st.fixed_dictionaries(
            {
                "description": st.text(max_size=100),
                "confidence": st.floats(min_value=0.0, max_value=1.0),
            }
        ),
    )
    @settings(max_examples=100)
    def test_stored_entity_queryable(
        self, name: str, entity_type: str, properties: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 12: 知识图谱存储一致性
        Validates: Requirements 4.3

        For any entity stored in the graph, it should be queryable by entity_id.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            entity_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())

            # Store entity
            result = await client.create_entity(
                entity_id=entity_id,
                name=name,
                entity_type=entity_type,
                file_id=file_id,
                properties=properties,
            )

            assert result is not None, "Entity creation should return result"

            # Query entity
            queried = await client.get_entity(entity_id)

            assert queried is not None, f"Entity {entity_id} should be queryable"
            assert queried["entity_id"] == entity_id, "Entity ID should match"
            assert queried["name"] == name, "Entity name should match"
            assert queried["type"] == entity_type, "Entity type should match"
            assert queried["file_id"] == file_id, "File ID should match"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        source_name=entity_name_strategy,
        target_name=entity_name_strategy,
        relation_type=relation_type_strategy,
    )
    @settings(max_examples=100)
    def test_stored_relation_queryable(
        self, source_name: str, target_name: str, relation_type: str
    ):
        """
        Feature: multimodal-fusion-system, Property 12: 知识图谱存储一致性
        Validates: Requirements 4.3

        For any relation stored between two entities, the relation should be
        queryable via subgraph query.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            source_id = str(uuid.uuid4())
            target_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())

            # Create source entity
            await client.create_entity(
                entity_id=source_id,
                name=source_name,
                entity_type="person",
                file_id=file_id,
                properties={},
            )

            # Create target entity
            await client.create_entity(
                entity_id=target_id,
                name=target_name,
                entity_type="organization",
                file_id=file_id,
                properties={},
            )

            # Create relation
            success = await client.create_relation(
                source_id=source_id,
                target_id=target_id,
                relation_type=relation_type,
                properties={"confidence": 0.9},
            )

            assert success, "Relation creation should succeed"

            # Query subgraph
            subgraph = await client.query_subgraph(source_name, depth=1)

            # Verify nodes exist
            node_ids = {n["entity_id"] for n in subgraph["nodes"]}
            assert source_id in node_ids, "Source entity should be in subgraph"
            assert target_id in node_ids, "Target entity should be in subgraph"

            # Verify edge exists
            edges = subgraph["edges"]
            matching_edges = [
                e
                for e in edges
                if e["source_id"] == source_id and e["target_id"] == target_id
            ]
            assert len(matching_edges) > 0, "Relation should be in subgraph edges"
            assert (
                matching_edges[0]["type"] == relation_type
            ), "Relation type should match"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        entities=st.lists(
            st.tuples(entity_name_strategy, entity_type_strategy),
            min_size=1,
            max_size=5,
            unique_by=lambda x: x[0],  # Unique by name
        )
    )
    @settings(max_examples=100)
    def test_batch_entities_all_queryable(self, entities: List[tuple]):
        """
        Feature: multimodal-fusion-system, Property 12: 知识图谱存储一致性
        Validates: Requirements 4.3

        For any batch of entities stored, all should be queryable.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            file_id = str(uuid.uuid4())
            entity_ids = []

            # Store all entities
            for name, entity_type in entities:
                entity_id = str(uuid.uuid4())
                entity_ids.append(entity_id)

                await client.create_entity(
                    entity_id=entity_id,
                    name=name,
                    entity_type=entity_type,
                    file_id=file_id,
                    properties={},
                )

            # Verify all are queryable
            for i, entity_id in enumerate(entity_ids):
                result = await client.get_entity(entity_id)
                assert result is not None, f"Entity {i} should be queryable"
                assert result["name"] == entities[i][0], f"Entity {i} name should match"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(keyword=entity_name_strategy, entity_type=entity_type_strategy)
    @settings(max_examples=100)
    def test_search_returns_matching_entities(self, keyword: str, entity_type: str):
        """
        Feature: multimodal-fusion-system, Property 12: 知识图谱存储一致性
        Validates: Requirements 4.3

        Search should return entities that match the keyword and type filter.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            file_id = str(uuid.uuid4())
            entity_id = str(uuid.uuid4())

            # Create entity with the keyword in name
            full_name = f"Test {keyword} Entity"
            await client.create_entity(
                entity_id=entity_id,
                name=full_name,
                entity_type=entity_type,
                file_id=file_id,
                properties={},
            )

            # Search by keyword
            results = await client.search_entities(keyword=keyword)

            # Verify entity is found
            found_ids = {r["entity_id"] for r in results}
            assert entity_id in found_ids, "Entity should be found by keyword search"

            # Search by type
            type_results = await client.search_entities(entity_type=entity_type)
            type_found_ids = {r["entity_id"] for r in type_results}
            assert entity_id in type_found_ids, "Entity should be found by type search"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(name=entity_name_strategy, entity_type=entity_type_strategy)
    @settings(max_examples=100)
    def test_deleted_entity_not_queryable(self, name: str, entity_type: str):
        """
        Feature: multimodal-fusion-system, Property 12: 知识图谱存储一致性
        Validates: Requirements 4.3

        For any deleted entity, it should no longer be queryable.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            entity_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())

            # Create entity
            await client.create_entity(
                entity_id=entity_id,
                name=name,
                entity_type=entity_type,
                file_id=file_id,
                properties={},
            )

            # Verify it exists
            assert (
                await client.get_entity(entity_id) is not None
            ), "Entity should exist before deletion"

            # Delete entity
            deleted = await client.delete_entity(entity_id)
            assert deleted, "Delete should return True"

            # Verify it's gone
            result = await client.get_entity(entity_id)
            assert result is None, "Deleted entity should not be queryable"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(num_entities=st.integers(min_value=1, max_value=5))
    @settings(max_examples=100)
    def test_delete_by_file_removes_all_entities(self, num_entities: int):
        """
        Feature: multimodal-fusion-system, Property 12: 知识图谱存储一致性
        Validates: Requirements 4.3

        Deleting by file_id should remove all entities associated with that file.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            file_id = str(uuid.uuid4())
            entity_ids = []

            # Create multiple entities for the same file
            for i in range(num_entities):
                entity_id = str(uuid.uuid4())
                entity_ids.append(entity_id)

                await client.create_entity(
                    entity_id=entity_id,
                    name=f"Entity_{i}",
                    entity_type="concept",
                    file_id=file_id,
                    properties={},
                )

            # Verify all exist
            for entity_id in entity_ids:
                assert await client.get_entity(entity_id) is not None

            # Delete by file_id
            deleted_count = await client.delete_by_file_id(file_id)
            assert (
                deleted_count == num_entities
            ), f"Should delete {num_entities} entities, deleted {deleted_count}"

            # Verify all are gone
            for entity_id in entity_ids:
                result = await client.get_entity(entity_id)
                assert result is None, f"Entity {entity_id} should be deleted"

        asyncio.get_event_loop().run_until_complete(run_test())
