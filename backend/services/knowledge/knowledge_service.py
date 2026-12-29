"""
知识图谱服务
整合实体抽取、关系抽取和图存储功能
"""

import json
import re
from typing import Any, Dict, List, Optional
from uuid import uuid4

from config.settings import settings
from storage.neo4j_client import Neo4jClient, get_graph_client

from .entity_extractor import Entity, EntityExtractor
from .entity_filters import (
    enrich_paper_node,
    filter_entities_by_name,
    filter_graph_knowledge_layer,
    filter_graph_to_corpus_papers,
    is_low_quality_entity_name,
    keep_connected_entities,
    prune_disconnected_nodes,
    prune_small_components,
)
from .relation_extractor import Relation, RelationExtractor
from .paper_citation_utils import (
    PaperMeta,
    ET_AL_YEAR_RE,
    build_body_extraction_text,
    chunk_references,
    extract_references_section,
    infer_source_paper,
    paper_key_from_name,
    is_valid_cite_paper_key,
    resolve_paper_query,
    rule_extract_papers_from_references,
)


class KnowledgeService:
    """
    知识图谱服务
    提供实体抽取、关系抽取、知识存储和查询功能
    """

    def __init__(
        self,
        entity_extractor: EntityExtractor = None,
        relation_extractor: RelationExtractor = None,
        graph_client=None,
    ):
        """
        初始化知识图谱服务

        Args:
            entity_extractor: 实体抽取器
            relation_extractor: 关系抽取器
            graph_client: 图数据库客户端
        """
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.relation_extractor = relation_extractor or RelationExtractor()
        self.graph_client = graph_client or get_graph_client()

    # ==================== 实体抽取 ====================

    async def extract_entities(self, text: str, file_id: str) -> List[Entity]:
        """
        从文本中抽取实体

        Args:
            text: 输入文本
            file_id: 来源文件ID

        Returns:
            抽取的实体列表
        """
        return await self.entity_extractor.extract_entities(text, file_id)

    # ==================== 关系抽取 ====================

    async def extract_relations(
        self, text: str, entities: List[Entity]
    ) -> List[Relation]:
        """
        从文本中抽取实体间的关系

        Args:
            text: 输入文本
            entities: 已识别的实体列表

        Returns:
            抽取的关系列表
        """
        return await self.relation_extractor.extract_relations(text, entities)

    # ==================== 知识存储 ====================

    async def store_knowledge(
        self, entities: List[Entity], relations: List[Relation]
    ) -> Dict[str, int]:
        """
        存储知识到图数据库

        Args:
            entities: 实体列表
            relations: 关系列表

        Returns:
            存储统计 {"entities_stored": n, "relations_stored": m}
        """
        entities_stored = 0
        relations_stored = 0
        entity_id_map: Dict[str, str] = {}

        # 存储实体
        for entity in entities:
            try:
                stored = await self.graph_client.create_entity(
                    entity_id=entity.entity_id,
                    name=entity.name,
                    entity_type=entity.entity_type,
                    file_id=entity.file_id,
                    properties=entity.properties,
                )
                entities_stored += 1
                if (
                    stored
                    and stored.get("entity_id")
                    and stored.get("entity_id") != entity.entity_id
                ):
                    entity_id_map[entity.entity_id] = stored["entity_id"]
            except Exception as e:
                # 记录错误但继续处理
                print(f"Failed to store entity {entity.name}: {e}")

        # 存储关系
        seen_edges = set()
        for relation in relations:
            try:
                source_id = entity_id_map.get(relation.source_id, relation.source_id)
                target_id = entity_id_map.get(relation.target_id, relation.target_id)
                edge_key = (source_id, target_id, relation.relation_type)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)

                success = await self.graph_client.create_relation(
                    source_id=source_id,
                    target_id=target_id,
                    relation_type=relation.relation_type,
                    properties=relation.properties,
                )
                if success:
                    relations_stored += 1
            except Exception as e:
                print(f"Failed to store relation: {e}")

        return {
            "entities_stored": entities_stored,
            "relations_stored": relations_stored,
            "entity_id_map": entity_id_map,
        }

    async def extract_and_store(self, text: str, file_id: str) -> Dict[str, Any]:
        """
        完整的知识抽取和存储流程

        Args:
            text: 输入文本
            file_id: 来源文件ID

        Returns:
            处理结果统计
        """
        # 1. 抽取实体
        entities = await self.extract_entities(text, file_id)
        entities = filter_entities_by_name(entities)

        # 2. 抽取关系
        relations = await self.extract_relations(text, entities)

        # 3. 仅保留有关系的实体，避免孤立 LLM 噪声
        entities = keep_connected_entities(entities, relations)
        entity_ids = {e.entity_id for e in entities}
        relations = [
            r
            for r in relations
            if r.source_id in entity_ids and r.target_id in entity_ids
        ]

        # 4. 存储知识
        storage_result = await self.store_knowledge(entities, relations)

        return {
            "entities_extracted": len(entities),
            "relations_extracted": len(relations),
            **storage_result,
        }

    async def extract_paper_citations_and_store(
        self,
        content: str,
        file_id: str,
        filename: str = "",
    ) -> Dict[str, Any]:
        """从 References 与正文引用规则抽取论文 cites 关系并入库。"""
        content = (content or "").strip()
        if not content:
            return {
                "paper_entities_extracted": 0,
                "paper_relations_extracted": 0,
                "entities_stored": 0,
                "relations_stored": 0,
            }

        source_info = infer_source_paper(content, filename)
        refs_text = extract_references_section(content)

        paper_data: List[Dict[str, Any]] = []
        if refs_text:
            for chunk in chunk_references(refs_text):
                paper_data.extend(rule_extract_papers_from_references(chunk))

        entities: List[Entity] = []
        relations: List[Relation] = []
        entity_by_key: Dict[str, Entity] = {}

        def add_paper_entity(paper_dict: Dict[str, Any]) -> Entity:
            key = paper_dict.get("paper_key") or paper_key_from_name(paper_dict.get("name", ""))
            if key in entity_by_key:
                return entity_by_key[key]
            props: Dict[str, Any] = {
                "paper_key": key,
                "description": paper_dict.get("description", ""),
                "source": "paper_citation_extraction",
            }
            full_title = (paper_dict.get("full_title") or "").strip()
            if full_title:
                props["full_title"] = full_title
            entity = Entity(
                entity_id=str(uuid4()),
                name=paper_dict.get("name", ""),
                entity_type="paper",
                file_id=file_id,
                properties=props,
            )
            entity_by_key[key] = entity
            entities.append(entity)
            return entity

        source_entity: Optional[Entity] = None
        if source_info:
            source_entity = add_paper_entity(source_info)

        seen_cite_pairs: set[tuple[str, str]] = set()
        for paper_dict in paper_data:
            cited_key = paper_dict.get("paper_key") or paper_key_from_name(
                paper_dict.get("name", "")
            )
            if not is_valid_cite_paper_key(cited_key, paper_dict.get("name", "")):
                continue
            cited = add_paper_entity(paper_dict)
            if source_entity and source_entity.entity_id != cited.entity_id:
                pair = (source_entity.entity_id, cited.entity_id)
                if pair not in seen_cite_pairs:
                    seen_cite_pairs.add(pair)
                    relations.append(
                        Relation(
                            relation_id=str(uuid4()),
                            source_id=source_entity.entity_id,
                            target_id=cited.entity_id,
                            relation_type="cites",
                            properties={
                                "source_name": source_entity.name,
                                "target_name": cited.name,
                                "description": "References 规则抽取",
                                "contributor_file_id": file_id,
                            },
                        )
                    )

        storage_result = await self.store_knowledge(entities, relations)
        id_map = storage_result.get("entity_id_map") or {}
        source_entity_id = None
        if source_entity:
            source_entity_id = id_map.get(
                source_entity.entity_id, source_entity.entity_id
            )
        return {
            "paper_entities_extracted": len(entities),
            "paper_relations_extracted": len(relations),
            "source_paper": source_entity.name if source_entity else None,
            "source_entity_id": source_entity_id,
            "source_paper_key": source_info.get("paper_key") if source_info else None,
            **storage_result,
        }

    async def seed_paper_concepts_from_catalog(
        self,
        file_id: str,
        paper_meta: Optional[PaperMeta],
        source_paper_entity_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """从论文目录别名种子化 concept 节点，并 has_topic 连到库内论文。"""
        if not paper_meta or not source_paper_entity_id:
            return {
                "entities_extracted": 0,
                "relations_extracted": 0,
                "entities_stored": 0,
                "relations_stored": 0,
            }

        entities: List[Entity] = []
        relations: List[Relation] = []
        seen_names: set[str] = set()

        candidates: List[str] = []
        if paper_meta.full_title:
            candidates.append(paper_meta.full_title.strip())
        candidates.append(paper_meta.canonical_name)
        candidates.extend(paper_meta.aliases or [])

        for raw in candidates:
            name = (raw or "").strip()
            if not name or len(name) < 2:
                continue
            key = name.lower()
            if key in seen_names:
                continue
            if ET_AL_YEAR_RE.search(name):
                continue
            if is_low_quality_entity_name(name, "concept"):
                continue
            seen_names.add(key)

            concept = Entity(
                entity_id=str(uuid4()),
                name=name,
                entity_type="concept",
                file_id=file_id,
                properties={
                    "source": "paper_registry",
                    "paper_key": paper_meta.paper_key,
                    "description": f"论文 {paper_meta.canonical_name} 的方法/别名",
                },
            )
            entities.append(concept)
            relations.append(
                Relation(
                    relation_id=str(uuid4()),
                    source_id=source_paper_entity_id,
                    target_id=concept.entity_id,
                    relation_type="has_topic",
                    properties={
                        "source_name": paper_meta.canonical_name,
                        "target_name": name,
                        "description": "目录别名种子",
                        "contributor_file_id": file_id,
                    },
                )
            )

        storage_result = await self.store_knowledge(entities, relations)
        return {
            "entities_extracted": len(entities),
            "relations_extracted": len(relations),
            **storage_result,
        }

    async def extract_body_knowledge_and_store(
        self,
        content: str,
        file_id: str,
        source_paper_entity_id: Optional[str] = None,
        source_paper_key: str = "",
    ) -> Dict[str, Any]:
        """从正文抽取 concept/org/product，并挂接到源论文。"""
        text = build_body_extraction_text(content)
        if not text.strip():
            return {
                "entities_extracted": 0,
                "relations_extracted": 0,
                "entities_stored": 0,
                "relations_stored": 0,
            }

        entities = await self.entity_extractor.extract_body_entities(text, file_id)
        entities = filter_entities_by_name(entities)
        entities = [e for e in entities if e.entity_type != "person"]

        relations = await self.extract_relations(text, entities)
        entity_ids = {e.entity_id for e in entities}
        relations = [
            r
            for r in relations
            if r.source_id in entity_ids and r.target_id in entity_ids
        ]

        if source_paper_entity_id:
            for entity in entities:
                rel_type = (
                    "has_topic" if entity.entity_type == "concept" else "mentions"
                )
                relations.append(
                    Relation(
                        relation_id=str(uuid4()),
                        source_id=source_paper_entity_id,
                        target_id=entity.entity_id,
                        relation_type=rel_type,
                        properties={
                            "target_name": entity.name,
                            "description": "正文抽取挂接",
                            "contributor_file_id": file_id,
                            "paper_key": source_paper_key or None,
                        },
                    )
                )

        connected_ids: set[str] = set()
        for relation in relations:
            connected_ids.add(relation.source_id)
            connected_ids.add(relation.target_id)

        entities = [e for e in entities if e.entity_id in connected_ids]
        entity_ids = {e.entity_id for e in entities}
        relations = [
            r
            for r in relations
            if r.source_id in entity_ids or r.source_id == source_paper_entity_id
        ]
        relations = [
            r
            for r in relations
            if r.target_id in entity_ids or r.source_id == source_paper_entity_id
        ]

        storage_result = await self.store_knowledge(entities, relations)
        return {
            "entities_extracted": len(entities),
            "relations_extracted": len(relations),
            **storage_result,
        }

    async def query_paper_citations(self, paper_query: str) -> Dict[str, Any]:
        name, key = resolve_paper_query(paper_query)
        if hasattr(self.graph_client, "query_paper_citations"):
            return await self.graph_client.query_paper_citations(name, key)
        return {"found": False, "citations": [], "paper": None}

    async def query_paper_cites_target(
        self, source_query: str, target_query: str
    ) -> Dict[str, Any]:
        src_name, src_key = resolve_paper_query(source_query)
        tgt_name, tgt_key = resolve_paper_query(target_query)
        if hasattr(self.graph_client, "query_paper_cites_target"):
            return await self.graph_client.query_paper_cites_target(
                src_name, tgt_name, src_key, tgt_key
            )
        return {"found": False, "cites": False}

    async def query_citation_path(
        self, from_query: str, to_query: str
    ) -> Dict[str, Any]:
        from_name, from_key = resolve_paper_query(from_query)
        to_name, to_key = resolve_paper_query(to_query)
        if hasattr(self.graph_client, "query_citation_path"):
            return await self.graph_client.query_citation_path(
                from_name, to_name, from_key, to_key
            )
        return {"found": False, "path": [], "message": "图查询不可用"}

    # ==================== 实体 CRUD ====================

    async def create_entity(
        self,
        name: str,
        entity_type: str,
        file_id: str,
        properties: Dict[str, Any] = None,
    ) -> Entity:
        """
        创建实体

        Args:
            name: 实体名称
            entity_type: 实体类型
            file_id: 来源文件ID
            properties: 附加属性

        Returns:
            创建的实体
        """
        entity_id = str(uuid4())

        await self.graph_client.create_entity(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
            file_id=file_id,
            properties=properties or {},
        )

        return Entity(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
            file_id=file_id,
            properties=properties or {},
        )

    async def get_entity(self, entity_id: str) -> Optional[Entity]:
        """
        获取实体

        Args:
            entity_id: 实体ID

        Returns:
            实体对象，不存在则返回 None
        """
        data = await self.graph_client.get_entity(entity_id)

        if data is None:
            return None

        properties = data.get("properties", {}) or {}
        file_ids = data.get("file_ids")
        if file_ids:
            properties = dict(properties)
            properties["__file_ids"] = file_ids

        return Entity(
            entity_id=data.get("entity_id", entity_id),
            name=data.get("name", ""),
            entity_type=data.get("type")
            or data.get("entity_type")
            or data.get("entityType")
            or "other",
            file_id=data.get("file_id", ""),
            properties=properties,
        )

    async def update_entity(
        self, entity_id: str, name: str = None, properties: Dict[str, Any] = None
    ) -> Optional[Entity]:
        """
        更新实体

        Args:
            entity_id: 实体ID
            name: 新名称
            properties: 新属性

        Returns:
            更新后的实体，不存在则返回 None
        """
        data = await self.graph_client.update_entity(
            entity_id=entity_id, name=name, properties=properties
        )

        if data is None:
            return None

        return Entity(
            entity_id=data.get("entity_id", entity_id),
            name=data.get("name", ""),
            entity_type=data.get("type")
            or data.get("entity_type")
            or data.get("entityType")
            or "other",
            file_id=data.get("file_id", ""),
            properties=data.get("properties", {}),
        )

    async def delete_entity(self, entity_id: str) -> bool:
        """
        删除实体

        Args:
            entity_id: 实体ID

        Returns:
            是否删除成功
        """
        return await self.graph_client.delete_entity(entity_id)

    async def delete_by_file_id(self, file_id: str) -> int:
        """
        删除指定文件的所有实体和关系

        Args:
            file_id: 文件ID

        Returns:
            删除的实体数量
        """
        return await self.graph_client.delete_by_file_id(file_id)

    async def delete_cites_by_file_id(self, file_id: str) -> int:
        """删除指定文件贡献的 cites 边（保留共享论文实体）。"""
        if hasattr(self.graph_client, "delete_cites_by_file_id"):
            return await self.graph_client.delete_cites_by_file_id(file_id)
        return 0

    async def create_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        properties: Dict[str, Any] = None,
    ) -> Relation:
        """
        创建实体间关系

        Args:
            source_id: 源实体ID
            target_id: 目标实体ID
            relation_type: 关系类型
            properties: 关系属性

        Returns:
            创建的关系对象
        """
        from uuid import uuid4

        success = await self.graph_client.create_relation(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            properties=properties or {},
        )

        if not success:
            raise ValueError(
                f"Failed to create relation: source or target entity not found"
            )

        return Relation(
            relation_id=str(uuid4()),
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            properties=properties or {},
        )

    async def list_entities(
        self,
        file_id: str = None,
        file_ids: List[str] = None,
        entity_type: str = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Entity]:
        """
        列出实体（支持分页）

        Args:
            file_id: 按文件ID过滤
            file_ids: 按文件ID列表过滤（下推到图数据库）
            entity_type: 按实体类型过滤
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            实体列表
        """
        scoped_file_ids = list(file_ids) if file_ids else None
        if file_id:
            scoped_file_ids = [file_id]

        results = await self.graph_client.search_entities(
            entity_type=entity_type,
            limit=limit,
            offset=offset,
            file_ids=scoped_file_ids,
        )

        return [
            Entity(
                entity_id=r.get("entity_id", ""),
                name=r.get("name", ""),
                entity_type=r.get("type")
                or r.get("entity_type")
                or r.get("entityType")
                or "other",
                file_id=r.get("file_id", ""),
                properties={
                    **(r.get("properties", {}) or {}),
                    **({"__file_ids": r.get("file_ids")} if r.get("file_ids") else {}),
                },
            )
            for r in results
        ]

    # ==================== 图查询 ====================

    async def query_subgraph_by_id(
        self, entity_id: str, depth: int = 2
    ) -> Dict[str, Any]:
        if hasattr(self.graph_client, "query_subgraph_by_id"):
            return await self.graph_client.query_subgraph_by_id(entity_id, depth)

        entity = await self.get_entity(entity_id)
        if not entity:
            return {"nodes": [], "edges": []}
        return await self.query_subgraph(entity.name, depth)

    async def query_subgraph(
        self, entity_name: str, depth: int = 2, file_ids: List[str] = None
    ) -> Dict[str, Any]:
        """
        查询实体相关子图

        Args:
            entity_name: 实体名称
            depth: 查询深度
            file_ids: 限定文件范围

        Returns:
            子图数据 {"nodes": [...], "edges": [...]}
        """
        return await self.graph_client.query_subgraph(
            entity_name, depth, file_ids=file_ids
        )

    async def query_subgraph_by_file_id(
        self, file_id: str, limit: int = 100
    ) -> Dict[str, Any]:
        """查询指定文件下的实体子图。"""
        if hasattr(self.graph_client, "query_subgraph_by_file_id"):
            graph = await self.graph_client.query_subgraph_by_file_id(
                file_id, limit=limit
            )
            return self._clean_graph_for_display(graph)
        entities = await self.list_entities(file_id=file_id, limit=limit)
        nodes = [
            {
                "entity_id": e.entity_id,
                "name": e.name,
                "type": e.entity_type,
                "file_id": e.file_id,
                "properties": e.properties,
            }
            for e in entities
        ]
        return {"nodes": nodes, "edges": []}

    async def delete_orphan_entities(self, valid_file_ids: List[str]) -> int:
        """删除不在有效文件列表中的孤儿实体。"""
        if hasattr(self.graph_client, "delete_orphan_entities"):
            return await self.graph_client.delete_orphan_entities(valid_file_ids)
        return 0

    async def delete_disconnected_entities(self, file_id: Optional[str] = None) -> int:
        """删除没有任何关系的实体（历史 LLM 噪声清理）。"""
        if hasattr(self.graph_client, "delete_disconnected_entities"):
            return await self.graph_client.delete_disconnected_entities(file_id=file_id)
        return 0

    async def query_full_graph(
        self,
        file_ids: Optional[List[str]] = None,
        corpus_paper_keys: Optional[List[str]] = None,
        graph_mode: str = "full",
    ) -> Dict[str, Any]:
        """
        查询全量图谱（可选按 file_id 范围过滤）

        Returns:
            图谱数据 {"nodes": [...], "edges": [...]}
        """
        # Neo4j 路径
        if isinstance(self.graph_client, Neo4jClient):
            node_rows = await self.graph_client.execute_cypher(
                """
                MATCH (e:Entity)
                WHERE $file_ids IS NULL OR e.file_id IN $file_ids
                RETURN
                  e.entity_id AS entity_id,
                  e.name AS name,
                  e.file_id AS file_id,
                  CASE
                    WHEN e.type IS NOT NULL THEN e.type
                    WHEN e.entity_type IS NOT NULL THEN e.entity_type
                    ELSE 'other'
                  END AS entity_type,
                  e.properties AS properties
                """,
                {"file_ids": file_ids or None},
            )
            edge_rows = await self.graph_client.execute_cypher(
                """
                MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)
                WHERE ($file_ids IS NULL OR a.file_id IN $file_ids)
                  AND ($file_ids IS NULL OR b.file_id IN $file_ids)
                RETURN
                  a.entity_id AS source,
                  b.entity_id AS target,
                  coalesce(r.type, 'related') AS type,
                  r.properties AS properties
                """,
                {"file_ids": file_ids or None},
            )

            # Neo4j 历史数据里 properties 可能是 JSON 字符串，这里统一解码为字典，
            # 避免在 API 模型校验时触发 dict_type 错误。
            for row in node_rows:
                props = row.get("properties")
                if isinstance(props, dict):
                    continue
                if isinstance(props, str) and props.strip():
                    try:
                        parsed = json.loads(props)
                        row["properties"] = parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        row["properties"] = {}
                else:
                    row["properties"] = {}

            for row in edge_rows:
                props = row.get("properties")
                if isinstance(props, dict):
                    continue
                if isinstance(props, str) and props.strip():
                    try:
                        parsed = json.loads(props)
                        row["properties"] = parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        row["properties"] = {}
                else:
                    row["properties"] = {}

            return self._finalize_graph(
                {"nodes": node_rows, "edges": edge_rows},
                graph_mode=graph_mode,
                corpus_paper_keys=corpus_paper_keys,
            )

        # 内存图路径
        entities = getattr(self.graph_client, "entities", {}) or {}
        relations = getattr(self.graph_client, "relations", []) or []
        allowed_files = set(file_ids) if file_ids else None

        nodes = []
        for entity in entities.values():
            if allowed_files is not None and entity.get("file_id") not in allowed_files:
                continue
            nodes.append(
                {
                    "entity_id": entity.get("entity_id", ""),
                    "name": entity.get("name", ""),
                    "file_id": entity.get("file_id"),
                    "entity_type": entity.get("type")
                    or entity.get("entity_type")
                    or entity.get("entityType")
                    or "other",
                    "properties": entity.get("properties", {}) or {},
                }
            )

        node_ids = {n["entity_id"] for n in nodes}
        edges = []
        for relation in relations:
            source_id = relation.get("source_id", "")
            target_id = relation.get("target_id", "")
            if source_id not in node_ids or target_id not in node_ids:
                continue
            edges.append(
                {
                    "source": source_id,
                    "target": target_id,
                    "type": relation.get("type", "related"),
                    "properties": relation.get("properties", {}) or {},
                }
            )

        return self._finalize_graph(
            {"nodes": nodes, "edges": edges},
            graph_mode=graph_mode,
            corpus_paper_keys=corpus_paper_keys,
        )

    def _finalize_graph(
        self,
        graph: Dict[str, Any],
        graph_mode: str = "full",
        corpus_paper_keys: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        cleaned = self._clean_graph_for_display(graph)
        enriched_nodes: List[Dict[str, Any]] = []
        for node in cleaned.get("nodes", []):
            entity_type = (
                node.get("entity_type") or node.get("type") or node.get("entityType") or "other"
            )
            if entity_type == "paper":
                enriched_nodes.append(enrich_paper_node(node))
            else:
                enriched_nodes.append(node)
        result = {"nodes": enriched_nodes, "edges": cleaned.get("edges", [])}

        keys = set(corpus_paper_keys or [])
        mode = (graph_mode or "full").lower()
        if mode == "citation" and keys:
            result = filter_graph_to_corpus_papers(result, keys)
        elif mode == "knowledge" and keys:
            result = filter_graph_knowledge_layer(result, keys)
        return result

    @staticmethod
    def _clean_graph_for_display(graph: Dict[str, Any]) -> Dict[str, Any]:
        """可视化前去掉孤立节点与小碎片连通分量。"""
        pruned = prune_disconnected_nodes(graph)
        return prune_small_components(pruned, min_nodes=2)

    async def query_subgraph_filtered(
        self, entity_name: str, depth: int = 2, relation_types: List[str] = None
    ) -> Dict[str, Any]:
        """
        查询实体相关子图（支持关系类型过滤）
        """
        subgraph = await self.query_subgraph(entity_name, depth)
        if not subgraph or not relation_types:
            return subgraph
        allowed = set([t.lower() for t in relation_types])
        edges = subgraph.get("edges", [])
        filtered = [e for e in edges if (e.get("type", "related").lower() in allowed)]
        return {"nodes": subgraph.get("nodes", []), "edges": filtered}

    async def search_entities(
        self,
        keyword: str = None,
        entity_type: str = None,
        limit: int = 100,
        file_ids: List[str] = None,
    ) -> List[Entity]:
        """
        搜索实体

        Args:
            keyword: 关键词
            entity_type: 实体类型
            limit: 返回数量限制
            file_ids: 按文件 ID 列表过滤

        Returns:
            实体列表
        """
        results = await self.graph_client.search_entities(
            keyword=keyword,
            entity_type=entity_type,
            limit=limit,
            file_ids=file_ids,
        )

        return [
            Entity(
                entity_id=r.get("entity_id", ""),
                name=r.get("name", ""),
                entity_type=r.get("type")
                or r.get("entity_type")
                or r.get("entityType")
                or "other",
                file_id=r.get("file_id", ""),
                properties={
                    **(r.get("properties", {}) or {}),
                    **({"__file_ids": r.get("file_ids")} if r.get("file_ids") else {}),
                },
            )
            for r in results
        ]

    async def execute_cypher(
        self, query: str, params: Dict[str, Any] = None
    ) -> List[Dict]:
        """
        执行自定义 Cypher 查询

        Args:
            query: Cypher 查询语句
            params: 查询参数

        Returns:
            查询结果
        """
        # 只有 Neo4jClient 支持 Cypher 查询
        if isinstance(self.graph_client, Neo4jClient):
            return await self.graph_client.execute_cypher(query, params)
        else:
            # MemoryGraphClient 不支持 Cypher
            raise NotImplementedError(
                "Cypher queries are only supported with Neo4j backend"
            )

    # ==================== 辅助方法 ====================

    async def extract_entities_from_query(self, query: str) -> List[str]:
        """
        从查询文本中提取实体名称（用于图谱增强问答）

        Args:
            query: 查询文本

        Returns:
            实体名称列表
        """
        query = (query or "").strip()
        if not query:
            return []

        # 使用实体抽取器，但只返回名称
        entities = await self.entity_extractor.extract_entities(
            query, file_id="query", max_text_length=500, use_llm=False
        )
        extracted_names = [e.name for e in entities if e.name and e.name.strip()]

        def clean_term(term: str) -> str:
            term = (term or "").strip().strip('“”"《》')
            if not term:
                return ""
            term = re.sub(
                r"^(?:请问|请|帮我|给我|麻烦|能否|可以|想了解一下|想了解|了解一下|简单介绍一下|简单介绍下|介绍一下|介绍下|解释一下|解释下|定义一下|定义下|概述一下|概述下|讲一下|讲下|讲讲|说一下|说下|说说|聊一下|聊下|聊聊|科普一下|科普下|一下)\s*",
                "",
                term,
            ).strip()
            term = re.sub(
                r"(?:是什么|是谁|是什么意思|指什么|什么意思|有哪些|有什么|怎么理解|如何理解|怎么回事|怎么样)\s*$",
                "",
                term,
            ).strip()
            term = re.sub(r"(?:的关系|之间的关系|之间关系|关系)\s*$", "", term).strip()
            return term

        primary: List[str] = []
        for quote_match in re.finditer(r'[“"《](.+?)[”"》]', query):
            term = clean_term(quote_match.group(1) or "")
            if term:
                primary.append(term)

        m: re.Match[str] | None = re.search(
            r"(?:什么是|什么叫|解释|介绍|定义|概述|如何理解|如何看待)\s*([A-Za-z0-9\u4e00-\u9fa5\-_+]{2,40})",
            query,
        )
        if m:
            term = clean_term(m.group(1) or "")
            if term:
                primary.append(term)

        m = re.search(
            r"([A-Za-z0-9\u4e00-\u9fa5\-_+]{2,40})\s*(?:是什么|指什么|什么意思)",
            query,
        )
        if m:
            term = clean_term(m.group(1) or "")
            if term:
                primary.append(term)

        mixed_m = re.search(
            r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9+\-]{1,40}[\u4e00-\u9fa5]{1,12})(?![A-Za-z0-9])",
            query,
        )
        if mixed_m:
            term = clean_term(mixed_m.group(1) or "")
            if term:
                primary.append(term)

        cleaned_query = re.sub(
            r"^[\s,，。！？?!；;：:、】【（）()《》“”\"']+", "", query
        )
        cleaned_query = re.sub(
            r"[\s,，。！？?!；;：:、】【（）()《》“”\"']+$", "", cleaned_query
        ).strip()
        cleaned_single = clean_term(cleaned_query)
        if cleaned_single:
            if re.fullmatch(r"[\u4e00-\u9fa5]{2,40}", cleaned_single) or re.fullmatch(
                r"[A-Za-z0-9\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5\-_+]{1,39}",
                cleaned_single,
            ):
                primary.append(cleaned_single)

        for a, b in re.findall(
            r"([A-Za-z0-9\u4e00-\u9fa5\-_+]{2,40})\s*(?:和|与|及|、|,|，)\s*([A-Za-z0-9\u4e00-\u9fa5\-_+]{2,40})",
            query,
        ):
            ta = clean_term(a or "")
            tb = clean_term(b or "")
            if ta:
                primary.append(ta)
            if tb:
                primary.append(tb)

        cn_terms = []
        for t in re.findall(r"[\u4e00-\u9fa5]{2,40}", query):
            t = clean_term(t)
            if 2 <= len(t) <= 20:
                cn_terms.append(t)
        cn_terms.sort(key=lambda x: len(x), reverse=True)

        merged: List[str] = []
        seen = set()
        for term in primary + extracted_names + cn_terms:
            term = clean_term(term)
            if not term:
                continue
            if term in seen:
                continue
            seen.add(term)
            merged.append(term)

        names = merged

        stopwords = {
            "什么",
            "什么是",
            "什么叫",
            "解释",
            "介绍",
            "定义",
            "概述",
            "一下",
            "如何",
            "如何理解",
            "如何看待",
            "怎么",
            "怎么理解",
            "请问",
            "可以",
            "帮我",
            "给我",
            "麻烦",
            "讲讲",
            "说说",
            "聊聊",
        }
        english_stopwords = {
            "what",
            "who",
            "which",
            "when",
            "where",
            "why",
            "how",
            "the",
            "this",
            "that",
            "these",
            "those",
            "does",
            "do",
            "did",
            "is",
            "are",
            "was",
            "were",
            "have",
            "has",
            "had",
            "paper",
            "references",
            "reference",
            "bibliography",
            "cite",
            "citation",
            "citations",
            "article",
            "document",
            "list",
            "tell",
            "about",
            "from",
            "with",
            "for",
            "and",
            "or",
        }
        filtered: List[str] = []
        seen_out = set()
        for n in names:
            n = (n or "").strip()
            if not n or n in stopwords or n.lower() in english_stopwords:
                continue
            if n in seen_out:
                continue
            seen_out.add(n)
            filtered.append(n)
            if len(filtered) >= 5:
                break

        return filtered

    async def link_entities(
        self, query: str, limit: int = 5, file_ids: List[str] = None
    ) -> List[Entity]:
        """
        实体链接：将查询中的实体对齐到图谱节点
        通过搜索接口进行名称匹配，返回候选实体列表
        """
        names = await self.extract_entities_from_query(query)
        candidates: List[Entity] = []
        seen = set()
        for name in names:
            results = await self.search_entities(
                keyword=name, limit=limit, file_ids=file_ids
            )
            for r in results:
                key = r.entity_id or (r.name, r.entity_type)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(r)
        return candidates

    async def close(self):
        """关闭连接"""
        if self.graph_client:
            await self.graph_client.close()


# 全局服务实例
_knowledge_service = None


def get_knowledge_service() -> KnowledgeService:
    """获取知识图谱服务单例"""
    global _knowledge_service

    if _knowledge_service is None:
        _knowledge_service = KnowledgeService()

    return _knowledge_service
