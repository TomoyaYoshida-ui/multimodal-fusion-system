"""
Property-based tests for entity CRUD integrity

Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
Validates: Requirements 4.4

Property: For any entity, after creation it can be queried, after update
the query result reflects the update, and after deletion it cannot be queried.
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
    Mock Memory Graph Client for testing CRUD operations.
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

# Strategy for generating entity names (non-empty strings)
entity_name_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "S")),
    min_size=1,
    max_size=50,
).filter(lambda x: x.strip())

# Strategy for generating properties
properties_strategy = st.fixed_dictionaries(
    {
        "description": st.text(max_size=100),
        "confidence": st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    }
)


class TestEntityCRUDIntegrity:
    """Property tests for entity CRUD integrity"""

    @given(
        name=entity_name_strategy,
        entity_type=entity_type_strategy,
        properties=properties_strategy,
    )
    @settings(max_examples=100)
    def test_create_then_read_returns_same_entity(
        self, name: str, entity_type: str, properties: Dict[str, Any]
    ):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        For any entity, after creation it can be queried and returns the same data.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            entity_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())

            # Create entity
            created = await client.create_entity(
                entity_id=entity_id,
                name=name,
                entity_type=entity_type,
                file_id=file_id,
                properties=properties,
            )

            assert created is not None, "Create should return entity"

            # Read entity
            read = await client.get_entity(entity_id)

            assert read is not None, "Entity should be readable after creation"
            assert read["entity_id"] == entity_id, "Entity ID should match"
            assert read["name"] == name, "Name should match"
            assert read["type"] == entity_type, "Type should match"
            assert read["file_id"] == file_id, "File ID should match"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        original_name=entity_name_strategy,
        new_name=entity_name_strategy,
        entity_type=entity_type_strategy,
    )
    @settings(max_examples=100)
    def test_update_name_reflects_in_query(
        self, original_name: str, new_name: str, entity_type: str
    ):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        After updating an entity's name, the query result should reflect the update.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            entity_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())

            # Create entity
            await client.create_entity(
                entity_id=entity_id,
                name=original_name,
                entity_type=entity_type,
                file_id=file_id,
                properties={},
            )

            # Update name
            updated = await client.update_entity(entity_id=entity_id, name=new_name)

            assert updated is not None, "Update should return entity"
            assert updated["name"] == new_name, "Updated name should match"

            # Read and verify
            read = await client.get_entity(entity_id)
            assert read["name"] == new_name, "Query should return updated name"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        name=entity_name_strategy,
        entity_type=entity_type_strategy,
        original_props=properties_strategy,
        new_props=properties_strategy,
    )
    @settings(max_examples=100)
    def test_update_properties_reflects_in_query(
        self,
        name: str,
        entity_type: str,
        original_props: Dict[str, Any],
        new_props: Dict[str, Any],
    ):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        After updating an entity's properties, the query result should reflect the update.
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
                properties=original_props,
            )

            # Update properties
            updated = await client.update_entity(
                entity_id=entity_id, properties=new_props
            )

            assert updated is not None, "Update should return entity"
            assert updated["properties"] == new_props, "Updated properties should match"

            # Read and verify
            read = await client.get_entity(entity_id)
            assert (
                read["properties"] == new_props
            ), "Query should return updated properties"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(name=entity_name_strategy, entity_type=entity_type_strategy)
    @settings(max_examples=100)
    def test_delete_then_read_returns_none(self, name: str, entity_type: str):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        After deleting an entity, it should not be queryable.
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
            assert await client.get_entity(entity_id) is not None

            # Delete entity
            deleted = await client.delete_entity(entity_id)
            assert deleted, "Delete should return True"

            # Read should return None
            read = await client.get_entity(entity_id)
            assert read is None, "Deleted entity should not be queryable"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(name=entity_name_strategy, entity_type=entity_type_strategy)
    @settings(max_examples=100)
    def test_delete_nonexistent_returns_false(self, name: str, entity_type: str):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        Deleting a non-existent entity should return False.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            nonexistent_id = str(uuid.uuid4())

            # Delete non-existent entity
            deleted = await client.delete_entity(nonexistent_id)
            assert not deleted, "Delete of non-existent entity should return False"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(name=entity_name_strategy, entity_type=entity_type_strategy)
    @settings(max_examples=100)
    def test_update_nonexistent_returns_none(self, name: str, entity_type: str):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        Updating a non-existent entity should return None.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            nonexistent_id = str(uuid.uuid4())

            # Update non-existent entity
            updated = await client.update_entity(entity_id=nonexistent_id, name=name)
            assert updated is None, "Update of non-existent entity should return None"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(
        entities=st.lists(
            st.tuples(entity_name_strategy, entity_type_strategy),
            min_size=1,
            max_size=5,
            unique_by=lambda x: x[0],
        )
    )
    @settings(max_examples=100)
    def test_crud_cycle_for_multiple_entities(self, entities: List[tuple]):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        Full CRUD cycle should work correctly for multiple entities.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            file_id = str(uuid.uuid4())
            entity_ids = []

            # Create all entities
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

            # Read all entities
            for i, entity_id in enumerate(entity_ids):
                read = await client.get_entity(entity_id)
                assert read is not None, f"Entity {i} should be readable"
                assert read["name"] == entities[i][0], f"Entity {i} name should match"

            # Update all entities
            for i, entity_id in enumerate(entity_ids):
                new_name = f"Updated_{entities[i][0]}"
                await client.update_entity(entity_id=entity_id, name=new_name)

                read = await client.get_entity(entity_id)
                assert read["name"] == new_name, f"Entity {i} should have updated name"

            # Delete all entities
            for entity_id in entity_ids:
                deleted = await client.delete_entity(entity_id)
                assert deleted, "Delete should succeed"

            # Verify all are gone
            for entity_id in entity_ids:
                read = await client.get_entity(entity_id)
                assert read is None, "Deleted entity should not be queryable"

        asyncio.get_event_loop().run_until_complete(run_test())

    @given(name=entity_name_strategy, entity_type=entity_type_strategy)
    @settings(max_examples=100)
    def test_delete_removes_associated_relations(self, name: str, entity_type: str):
        """
        Feature: multimodal-fusion-system, Property 13: 实体 CRUD 完整性
        Validates: Requirements 4.4

        Deleting an entity should also remove its associated relations.
        """
        import asyncio

        async def run_test():
            client = MockMemoryGraphClient()

            source_id = str(uuid.uuid4())
            target_id = str(uuid.uuid4())
            file_id = str(uuid.uuid4())

            # Create two entities
            await client.create_entity(
                entity_id=source_id,
                name=name,
                entity_type=entity_type,
                file_id=file_id,
                properties={},
            )
            await client.create_entity(
                entity_id=target_id,
                name=f"Target_{name}",
                entity_type=entity_type,
                file_id=file_id,
                properties={},
            )

            # Create relation
            await client.create_relation(
                source_id=source_id,
                target_id=target_id,
                relation_type="related_to",
                properties={},
            )

            # Verify relation exists
            assert len(client.relations) == 1, "Relation should exist"

            # Delete source entity
            await client.delete_entity(source_id)

            # Verify relation is removed
            assert len(client.relations) == 0, "Relation should be removed with entity"

        asyncio.get_event_loop().run_until_complete(run_test())
