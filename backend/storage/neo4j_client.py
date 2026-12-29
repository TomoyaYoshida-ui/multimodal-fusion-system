"""
Neo4j 图数据库客户端
用于存储和查询知识图谱
"""

import json
import re
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from config.settings import settings


class Neo4jClient:
    """Neo4j 图数据库客户端"""

    # 关系类型到 Neo4j 边标签的映射
    # Neo4j 标签只能用大写字母、数字、下划线
    REL_TYPE_MAP = {
        "works_for": "WORKS_FOR",
        "located_in": "LOCATED_IN",
        "belongs_to": "BELONGS_TO",
        "founded_by": "FOUNDED_BY",
        "part_of": "PART_OF",
        "related_to": "RELATED_TO",
        "cooperates_with": "COOPERATES_WITH",
        "competes_with": "COMPETES_WITH",
        "produces": "PRODUCES",
        "uses": "USES",
        "manages": "MANAGES",
        "owns": "OWNS",
        "participates_in": "PARTICIPATES_IN",
        "causes": "CAUSES",
        "affects": "AFFECTS",
        "cites": "CITES",
        "has_topic": "HAS_TOPIC",
        "mentions": "MENTIONS",
        "proposes": "PROPOSES",
        "improves": "IMPROVES",
        "compares_with": "COMPARES_WITH",
        "evaluates": "EVALUATES",
        "outperforms": "OUTPERFORMS",
        "builds_on": "BUILDS_ON",
        "parent_of": "PARENT_OF",
        "belongs_to": "BELONGS_TO",
        "other": "RELATED_TO",
    }

    @staticmethod
    def sanitize_rel_type(relation_type: str) -> str:
        """将字符串关系类型转换为有效的 Neo4j 边标签。"""
        rel_lower = (relation_type or "related_to").strip().lower()
        return Neo4jClient.REL_TYPE_MAP.get(rel_lower, "RELATED_TO")

    # 所有可能的边标签列表（用于子图遍历等需要匹配所有类型边的场景）
    ALL_REL_LABELS = list(set(REL_TYPE_MAP.values()))

    def __init__(self, uri: str = None, user: str = None, password: str = None):
        """
        初始化 Neo4j 客户端

        Args:
            uri: Neo4j 连接 URI
            user: 用户名
            password: 密码
        """
        self.uri = uri or settings.NEO4J_URI
        self.user = user or settings.NEO4J_USER
        self.password = password or settings.NEO4J_PASSWORD
        self._driver = None

    def _get_driver(self):
        """获取 Neo4j 驱动（懒加载，带连接池配置）"""
        if self._driver is None:
            from neo4j import GraphDatabase

            # 配置连接池参数
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                max_connection_lifetime=3600,  # 连接最大生命周期（秒）
                max_connection_pool_size=50,  # 连接池最大连接数
                connection_timeout=3,
                connection_acquisition_timeout=3,
            )
        return self._driver

    @property
    def driver(self):
        """Neo4j 驱动"""
        return self._get_driver()

    async def close(self):
        """关闭连接"""
        if self._driver:
            self._driver.close()
            self._driver = None

    async def create_entity(
        self,
        entity_id: str,
        name: str,
        entity_type: str,
        file_id: str,
        properties: Dict[str, Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        创建实体节点

        Args:
            entity_id: 实体ID
            name: 实体名称
            entity_type: 实体类型
            file_id: 来源文件ID
            properties: 附加属性

        Returns:
            创建的实体
        """
        properties = properties or {}
        properties_json = json.dumps(properties, ensure_ascii=False)
        name_norm = self._normalize_name(name)
        paper_key = str(properties.get("paper_key") or "").strip()

        with self.driver.session() as session:
            if entity_type == "paper" and paper_key:
                result = session.run(
                    """
                    MERGE (e:Entity {paper_key: $paper_key, entity_type: 'paper'})
                    ON CREATE SET
                        e.entity_id = $entity_id,
                        e.name = $name,
                        e.type = $entity_type,
                        e.file_id = $file_id,
                        e.file_ids = [$file_id],
                        e.name_norm = $name_norm,
                        e.properties = $properties
                    ON MATCH SET
                        e.name = coalesce(e.name, $name),
                        e.name_norm = coalesce(e.name_norm, $name_norm),
                        e.file_id = coalesce(e.file_id, $file_id),
                        e.file_ids = CASE
                            WHEN e.file_ids IS NULL THEN
                                CASE
                                    WHEN e.file_id IS NULL THEN [$file_id]
                                    WHEN e.file_id = $file_id THEN [e.file_id]
                                    ELSE [e.file_id, $file_id]
                                END
                            WHEN $file_id IN e.file_ids THEN e.file_ids
                            ELSE e.file_ids + [$file_id]
                        END,
                        e.properties = CASE
                            WHEN e.properties IS NULL OR e.properties = '' THEN $properties
                            ELSE e.properties
                        END
                    RETURN e
                    """,
                    entity_id=entity_id,
                    name=name,
                    entity_type=entity_type,
                    file_id=file_id,
                    properties=properties_json,
                    name_norm=name_norm,
                    paper_key=paper_key,
                )
            else:
                result = session.run(
                    """
                    MERGE (e:Entity {name_norm: $name_norm, type: $entity_type})
                    ON CREATE SET
                        e.entity_id = $entity_id,
                        e.name = $name,
                        e.entity_type = $entity_type,
                        e.file_id = $file_id,
                        e.file_ids = [$file_id],
                        e.properties = $properties
                    ON MATCH SET
                        e.name = coalesce(e.name, $name),
                        e.entity_type = coalesce(e.entity_type, $entity_type),
                        e.file_id = coalesce(e.file_id, $file_id),
                        e.file_ids = CASE
                            WHEN e.file_ids IS NULL THEN
                                CASE
                                    WHEN e.file_id IS NULL THEN [$file_id]
                                    WHEN e.file_id = $file_id THEN [e.file_id]
                                    ELSE [e.file_id, $file_id]
                                END
                            WHEN $file_id IN e.file_ids THEN e.file_ids
                            ELSE e.file_ids + [$file_id]
                        END,
                        e.properties = CASE
                            WHEN e.properties IS NULL OR e.properties = '' THEN $properties
                            ELSE e.properties
                        END
                    RETURN e
                    """,
                    entity_id=entity_id,
                    name=name,
                    entity_type=entity_type,
                    file_id=file_id,
                    properties=properties_json,
                    name_norm=name_norm,
                )
            record = result.single()
            if not record:
                return None
            entity = dict(record["e"])
            entity["properties"] = self._decode_properties(entity.get("properties"))
            return entity

    async def create_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        properties: Dict[str, Any] = None,
    ) -> bool:
        """
        创建实体间关系

        使用动态关系类型标签（如 CITES, USES 等）而不是统一的 RELATED_TO 边。
        同时保留 type 属性以兼容旧查询。

        Args:
            source_id: 源实体ID
            target_id: 目标实体ID
            relation_type: 关系类型（如 cites, uses 等）
            properties: 关系属性

        Returns:
            是否创建成功
        """
        properties = properties or {}
        properties_json = json.dumps(properties, ensure_ascii=False)
        contributor_file_id = str(
            properties.get("contributor_file_id") or properties.get("file_id") or ""
        ).strip()
        # 转换为有效的 Neo4j 边标签
        rel_label = self.sanitize_rel_type(relation_type)

        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH (a:Entity {{entity_id: $source_id}})
                MATCH (b:Entity {{entity_id: $target_id}})
                MERGE (a)-[r:{rel_label}]->(b)
                ON CREATE SET r.type = $relation_type,
                    r.properties = $properties,
                    r.contributor_file_id = $contributor_file_id
                ON MATCH SET r.type = coalesce(r.type, $relation_type),
                    r.properties = CASE
                        WHEN r.properties IS NULL OR r.properties = '' THEN $properties
                        ELSE r.properties
                    END,
                    r.contributor_file_id = CASE
                        WHEN $contributor_file_id <> '' THEN $contributor_file_id
                        ELSE r.contributor_file_id
                    END
                RETURN r
                """,
                source_id=source_id,
                target_id=target_id,
                relation_type=relation_type,
                properties=properties_json,
                contributor_file_id=contributor_file_id,
            )
            return result.single() is not None

    async def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """
        获取实体

        Args:
            entity_id: 实体ID

        Returns:
            实体数据
        """
        with self.driver.session() as session:
            result = session.run(
                "MATCH (e:Entity {entity_id: $entity_id}) RETURN e", entity_id=entity_id
            )
            record = result.single()
            if not record:
                return None
            entity = dict(record["e"])
            entity["properties"] = self._decode_properties(entity.get("properties"))
            return entity

    async def update_entity(
        self, entity_id: str, name: str = None, properties: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """
        更新实体

        Args:
            entity_id: 实体ID
            name: 新名称
            properties: 新属性

        Returns:
            更新后的实体
        """
        set_clauses = []
        params = {"entity_id": entity_id}

        if name:
            set_clauses.append("e.name = $name")
            params["name"] = name

        if properties:
            set_clauses.append("e.properties = $properties")
            params["properties"] = json.dumps(properties, ensure_ascii=False)

        if not set_clauses:
            return await self.get_entity(entity_id)

        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH (e:Entity {{entity_id: $entity_id}})
                SET {', '.join(set_clauses)}
                RETURN e
                """,
                **params,
            )
            record = result.single()
            if not record:
                return None
            entity = dict(record["e"])
            entity["properties"] = self._decode_properties(entity.get("properties"))
            return entity

    async def delete_entity(self, entity_id: str) -> bool:
        """
        删除实体及其关系

        Args:
            entity_id: 实体ID

        Returns:
            是否删除成功
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity {entity_id: $entity_id})
                DETACH DELETE e
                RETURN count(e) as deleted
                """,
                entity_id=entity_id,
            )
            record = result.single()
            return record["deleted"] > 0 if record else False

    async def delete_by_file_id(self, file_id: str) -> int:
        """
        删除指定文件的所有实体和关系

        Args:
            file_id: 文件ID

        Returns:
            删除的实体数量
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE e.file_id = $file_id OR ($file_id IN coalesce(e.file_ids, []))
                WITH e,
                    CASE
                        WHEN e.file_ids IS NULL THEN []
                        ELSE [x IN e.file_ids WHERE x <> $file_id]
                    END AS remaining
                FOREACH (_ IN CASE WHEN size(remaining) = 0 THEN [1] ELSE [] END | DETACH DELETE e)
                FOREACH (_ IN CASE WHEN size(remaining) > 0 THEN [1] ELSE [] END | SET e.file_ids = remaining)
                RETURN count(e) as affected
                """,
                file_id=file_id,
            )
            record = result.single()
            return record["affected"] if record else 0

    async def delete_cites_by_file_id(self, file_id: str) -> int:
        """删除指定文件贡献的 cites 关系边。使用 CITES 标签直接匹配。"""
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH ()-[r:CITES]->()
                WHERE r.contributor_file_id = $file_id
                WITH r
                DELETE r
                RETURN count(r) AS deleted
                """,
                file_id=file_id,
            )
            record = result.single()
            return int(record["deleted"]) if record else 0

    async def query_subgraph_by_id(
        self, entity_id: str, depth: int = 2
    ) -> Dict[str, Any]:
        """查询指定实体的子图，使用所有关系类型遍历。"""
        # 构建所有关系类型的匹配模式：()-[R1|R2|R3|...]-()
        rel_types_str = "|".join(self.ALL_REL_LABELS)
        with self.driver.session() as session:
            try:
                result = session.run(
                    f"""
                    MATCH (e:Entity {{entity_id: $entity_id}})
                    CALL apoc.path.subgraphAll(e, {{
                        maxLevel: $depth,
                        relationshipFilter: '{rel_types_str}'
                    }})
                    YIELD nodes, relationships
                    RETURN nodes, relationships
                    """,
                    entity_id=entity_id,
                    depth=depth,
                )
                record = result.single()
                if not record:
                    return {"nodes": [], "edges": []}
                nodes = []
                edges = []
                for node in record["nodes"]:
                    node_dict = dict(node)
                    node_dict["properties"] = self._decode_properties(
                        node_dict.get("properties")
                    )
                    nodes.append(node_dict)
                for rel in record["relationships"]:
                    edges.append(
                        {
                            "source": rel.start_node["entity_id"],
                            "target": rel.end_node["entity_id"],
                            "type": rel["type"],
                        }
                    )
                return self._dedupe_subgraph(nodes, edges)
            except Exception:
                safe_depth = max(1, min(int(depth), 5))
                result = session.run(
                    f"""
                    MATCH (e:Entity {{entity_id: $entity_id}})
                    MATCH p=(e)-[{rel_types_str}*1..{safe_depth}]-(n:Entity)
                    WITH collect(DISTINCT e) + collect(DISTINCT n) AS ns, collect(DISTINCT relationships(p)) AS rels
                    RETURN ns AS nodes, rels AS relGroups
                    """,
                    entity_id=entity_id,
                )
                nodes = []
                edges = []
                for record in result:
                    for node in record.get("nodes", []):
                        node_dict = dict(node)
                        node_dict["properties"] = self._decode_properties(
                            node_dict.get("properties")
                        )
                        nodes.append(node_dict)
                    for rel_group in record.get("relGroups", []):
                        for rel in rel_group:
                            rel_type = "related"
                            try:
                                rel_type = rel["type"]
                            except Exception:
                                rel_type = "related"
                            edges.append(
                                {
                                    "source": rel.start_node["entity_id"],
                                    "target": rel.end_node["entity_id"],
                                    "type": rel_type,
                                }
                            )
                return self._dedupe_subgraph(nodes, edges)

    async def query_subgraph_by_file_id(
        self, file_id: str, limit: int = 100
    ) -> Dict[str, Any]:
        """查询指定文件下的实体子图。使用所有关系标签遍历。"""
        rel_types_str = "|".join(self.ALL_REL_LABELS)
        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH (e:Entity)
                WHERE e.file_id = $file_id
                WITH collect(e) AS entity_nodes
                OPTIONAL MATCH (a:Entity)-[{rel_types_str}]-(b:Entity)
                WHERE a.file_id = $file_id AND b.file_id = $file_id
                RETURN entity_nodes AS nodes, collect(DISTINCT r) AS rels
                """,
                file_id=file_id,
            )
            record = result.single()
            if not record:
                return {"nodes": [], "edges": []}

            nodes = []
            for node in record.get("nodes") or []:
                node_dict = dict(node)
                node_dict["properties"] = self._decode_properties(
                    node_dict.get("properties")
                )
                nodes.append(node_dict)

            edges = []
            for rel in record.get("rels") or []:
                if rel is None:
                    continue
                rel_type = rel.type if hasattr(rel, "type") else "RELATED_TO"
                edges.append(
                    {
                        "source": rel.start_node["entity_id"],
                        "target": rel.end_node["entity_id"],
                        "type": rel_type,
                    }
                )

            if len(nodes) > limit:
                allowed_ids = {n.get("entity_id") for n in nodes[:limit]}
                nodes = [n for n in nodes if n.get("entity_id") in allowed_ids]
                edges = [
                    e
                    for e in edges
                    if e.get("source") in allowed_ids and e.get("target") in allowed_ids
                ]

            return self._dedupe_subgraph(nodes, edges)

    async def delete_orphan_entities(self, valid_file_ids: List[str]) -> int:
        """删除 file_id 不在有效列表中的孤儿实体及其关系。"""
        if not valid_file_ids:
            return 0
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE NOT e.file_id IN $valid_file_ids
                WITH collect(e) AS orphans
                FOREACH (o IN orphans | DETACH DELETE o)
                RETURN size(orphans) AS deleted
                """,
                valid_file_ids=valid_file_ids,
            )
            record = result.single()
            return int((record or {}).get("deleted") or 0)

    async def delete_disconnected_entities(self, file_id: Optional[str] = None) -> int:
        """删除没有任何关系边的实体。使用所有关系标签检测。"""
        rel_types_str = "|".join(self.ALL_REL_LABELS)
        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH (e:Entity)
                WHERE ($file_id IS NULL OR e.file_id = $file_id)
                  AND NOT (e)-[{rel_types_str}]-()
                WITH collect(e) AS disconnected
                FOREACH (d IN disconnected | DETACH DELETE d)
                RETURN size(disconnected) AS deleted
                """,
                file_id=file_id,
            )
            record = result.single()
            return int((record or {}).get("deleted") or 0)

    def _filter_subgraph_by_file_ids(
        self, subgraph: Dict[str, Any], file_ids: List[str]
    ) -> Dict[str, Any]:
        if not file_ids:
            return subgraph
        allowed = set(file_ids)
        nodes = [
            n for n in subgraph.get("nodes", []) if n.get("file_id") in allowed
        ]
        node_ids = {n.get("entity_id") for n in nodes}
        edges = [
            e
            for e in subgraph.get("edges", [])
            if e.get("source") in node_ids and e.get("target") in node_ids
        ]
        return self._dedupe_subgraph(nodes, edges)

    async def query_subgraph(
        self, entity_name: str, depth: int = 2, file_ids: List[str] = None
    ) -> Dict[str, Any]:
        """
        查询实体相关子图

        Args:
            entity_name: 实体名称
            depth: 查询深度

        Returns:
            子图数据（节点和边）
        """
        entity_name_norm = self._normalize_name(entity_name)
        rel_types_str = "|".join(self.ALL_REL_LABELS)
        with self.driver.session() as session:
            try:
                result = session.run(
                    f"""
                    MATCH (e:Entity)
                    WHERE (e.name CONTAINS $entity_name OR e.name_norm CONTAINS $entity_name_norm)
                    CALL apoc.path.subgraphAll(e, {{
                        maxLevel: $depth,
                        relationshipFilter: '{rel_types_str}'
                    }})
                    YIELD nodes, relationships
                    RETURN nodes, relationships
                    """,
                    entity_name=entity_name,
                    entity_name_norm=entity_name_norm,
                    depth=depth,
                )
                records = list(result)
                nodes = []
                edges = []
                for record in records:
                    for node in record["nodes"]:
                        node_dict = dict(node)
                        node_dict["properties"] = self._decode_properties(
                            node_dict.get("properties")
                        )
                        nodes.append(node_dict)
                    for rel in record["relationships"]:
                        edges.append(
                            {
                                "source": rel.start_node["entity_id"],
                                "target": rel.end_node["entity_id"],
                                "type": rel["type"],
                            }
                        )
                subgraph = self._dedupe_subgraph(nodes, edges)
                return self._filter_subgraph_by_file_ids(subgraph, file_ids)
            except Exception:
                safe_depth = max(1, min(int(depth), 5))
                result = session.run(
                    f"""
                    MATCH (e:Entity)
                    WHERE (e.name CONTAINS $entity_name OR e.name_norm CONTAINS $entity_name_norm)
                    MATCH p=(e)-[{rel_types_str}*1..{safe_depth}]-(n:Entity)
                    WITH collect(DISTINCT e) + collect(DISTINCT n) AS ns, collect(DISTINCT relationships(p)) AS rels
                    RETURN ns AS nodes, rels AS relGroups
                    """,
                    entity_name=entity_name,
                    entity_name_norm=entity_name_norm,
                )

            nodes = []
            edges = []
            for record in result:
                for node in record.get("nodes", []):
                    node_dict = dict(node)
                    node_dict["properties"] = self._decode_properties(
                        node_dict.get("properties")
                    )
                    nodes.append(node_dict)
                for rel_group in record.get("relGroups", []):
                    for rel in rel_group:
                        rel_type = "related"
                        try:
                            rel_type = rel["type"]
                        except Exception:
                            rel_type = "related"
                        edges.append(
                            {
                                "source": rel.start_node["entity_id"],
                                "target": rel.end_node["entity_id"],
                                "type": rel_type,
                            }
                        )
            subgraph = self._dedupe_subgraph(nodes, edges)
            return self._filter_subgraph_by_file_ids(subgraph, file_ids)

    async def search_entities(
        self,
        keyword: str = None,
        entity_type: str = None,
        limit: int = 100,
        file_ids: List[str] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        搜索实体

        Args:
            keyword: 关键词
            entity_type: 实体类型
            limit: 返回数量限制
            file_ids: 按文件 ID 列表过滤（下推到数据库）
            offset: 分页偏移

        Returns:
            实体列表
        """
        where_parts = []
        params: Dict[str, Any] = {
            "keyword": keyword,
            "keyword_norm": self._normalize_name(keyword) if keyword else None,
            "entity_type": entity_type,
            "limit": limit,
            "offset": max(0, int(offset)),
            "file_ids": file_ids or None,
            "type_key_1": "type",
            "type_key_2": "entity_type",
            "type_key_3": "entityType",
        }

        where_parts.append(
            "($keyword IS NULL OR e.name CONTAINS $keyword OR e.name_norm CONTAINS $keyword_norm)"
        )
        where_parts.append(
            "($entity_type IS NULL OR coalesce(e[$type_key_1], e[$type_key_2], e[$type_key_3]) = $entity_type)"
        )
        if file_ids:
            where_parts.append("e.file_id IN $file_ids")

        where_clause = f"WHERE {' AND '.join(where_parts)}"

        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH (e:Entity)
                {where_clause}
                RETURN e
                ORDER BY e.name
                SKIP $offset
                LIMIT $limit
                """,
                **params,
            )
            entities = []
            for record in result:
                entity = dict(record["e"])
                entity["properties"] = self._decode_properties(entity.get("properties"))
                entities.append(entity)
            return entities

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
        params = params or {}

        with self.driver.session() as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    def _decode_properties(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return value
        if isinstance(value, str) and value.strip():
            try:
                parsed = json.loads(value)
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}
        return {}

    def _dedupe_subgraph(
        self, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        node_by_id: Dict[str, Dict[str, Any]] = {}
        for node in nodes:
            entity_id = node.get("entity_id")
            if entity_id and entity_id not in node_by_id:
                node_by_id[entity_id] = node
        seen_edges = set()
        unique_edges: List[Dict[str, Any]] = []
        for edge in edges:
            key = (edge.get("source"), edge.get("target"), edge.get("type"))
            if key in seen_edges:
                continue
            seen_edges.add(key)
            unique_edges.append(edge)
        return {"nodes": list(node_by_id.values()), "edges": unique_edges}

    async def find_paper_entities(
        self, paper_query: str, paper_key: str = ""
    ) -> List[Dict[str, Any]]:
        """按名称或 paper_key 查找论文实体。"""
        paper_query = (paper_query or "").strip()
        paper_key = (paper_key or "").strip()
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE coalesce(e.entity_type, e.type) = 'paper'
                  AND (
                    ($paper_key <> '' AND e.paper_key = $paper_key)
                    OR ($paper_query <> '' AND e.name CONTAINS $paper_query)
                    OR ($paper_query <> '' AND e.name_norm CONTAINS $query_norm)
                  )
                RETURN e
                ORDER BY e.name
                LIMIT 5
                """,
                paper_query=paper_query,
                query_norm=self._normalize_name(paper_query),
                paper_key=paper_key,
            )
            entities = []
            for record in result:
                entity = dict(record["e"])
                entity["properties"] = self._decode_properties(entity.get("properties"))
                entities.append(entity)
            return entities

    async def query_paper_citations(self, paper_query: str, paper_key: str = "") -> Dict[str, Any]:
        """查询论文引用了哪些文献（CITES 出边）。"""
        papers = await self.find_paper_entities(paper_query, paper_key)
        if not papers:
            return {"found": False, "citations": [], "paper": None}
        paper = papers[0]
        entity_id = paper.get("entity_id")
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (src:Entity {entity_id: $entity_id})-[r:CITES]->(dst:Entity)
                RETURN dst.name AS name, dst.paper_key AS paper_key,
                       dst.entity_id AS entity_id, dst.properties AS properties
                ORDER BY dst.name
                """,
                entity_id=entity_id,
            )
            citations = []
            for row in result:
                item = dict(row)
                item["properties"] = self._decode_properties(item.get("properties"))
                citations.append(item)
        return {"found": True, "paper": paper, "citations": citations}

    async def query_paper_cites_target(
        self, source_query: str, target_query: str,
        source_key: str = "", target_key: str = "",
    ) -> Dict[str, Any]:
        """检查 source 是否引用 target。"""
        sources = await self.find_paper_entities(source_query, source_key)
        targets = await self.find_paper_entities(target_query, target_key)
        if not sources or not targets:
            return {"found": False, "cites": False, "source": None, "target": None}
        source = sources[0]
        target = targets[0]
        with self.driver.session() as session:
            record = session.run(
                """
                MATCH (src:Entity {entity_id: $source_id})-[r:CITES]->(dst:Entity {entity_id: $target_id})
                RETURN count(r) AS cnt
                """,
                source_id=source.get("entity_id"),
                target_id=target.get("entity_id"),
            ).single()
            cites = bool(record and record["cnt"] > 0)
        return {
            "found": True,
            "cites": cites,
            "source": source,
            "target": target,
        }

    async def query_citation_path(
        self, from_query: str, to_query: str,
        from_key: str = "", to_key: str = "",
        max_depth: int = 12,
    ) -> Dict[str, Any]:
        """
        查询从 from（被引论文）到 to（引用论文）的引用传播路径。
        边方向：(citing)-[:cites]->(cited)，路径为 cited -> citing 链。
        """
        start_papers = await self.find_paper_entities(from_query, from_key)
        end_papers = await self.find_paper_entities(to_query, to_key)
        if not start_papers or not end_papers:
            return {
                "found": False,
                "path": [],
                "message": "未找到匹配的论文节点",
            }
        start_id = start_papers[0].get("entity_id")
        end_id = end_papers[0].get("entity_id")
        if start_id == end_id:
            return {
                "found": True,
                "path": [start_papers[0].get("name")],
                "nodes": [start_papers[0]],
            }

        safe_depth = max(1, min(int(max_depth), 15))
        with self.driver.session() as session:
            record = session.run(
                f"""
                MATCH (start:Entity {{entity_id: $start_id}}), (end:Entity {{entity_id: $end_id}})
                MATCH p = shortestPath((start)<-[rels:CITES*1..{safe_depth}]-(end))
                RETURN [n IN nodes(p) | n.name] AS names,
                       [n IN nodes(p) | n] AS node_objs
                """,
                start_id=start_id,
                end_id=end_id,
            ).single()

        if not record:
            return {
                "found": False,
                "path": [],
                "message": "抽取图中未找到引用路径",
                "start": start_papers[0],
                "end": end_papers[0],
            }

        nodes = []
        for n in record.get("node_objs") or []:
            node_dict = dict(n)
            node_dict["properties"] = self._decode_properties(node_dict.get("properties"))
            nodes.append(node_dict)

        return {
            "found": True,
            "path": record.get("names") or [],
            "nodes": nodes,
            "start": start_papers[0],
            "end": end_papers[0],
        }

    def _normalize_name(self, name: str) -> str:
        name = (name or "").strip()
        name = re.sub(r"\s+", " ", name)
        return name.lower()


class MemoryGraphClient:
    """
    内存图客户端（开发/单机环境使用）
    简化版的图存储，不依赖 Neo4j。
    自动持久化到 JSON 文件，重启不丢数据。

    优化：使用邻接表索引替代 O(n) 遍历。
    """

    _PERSIST_DIR = "data"
    _PERSIST_FILE = "memory_graph.json"

    def __init__(self, persist_path: str = ""):
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.relations: List[Dict[str, Any]] = []
        # 邻接表索引：entity_id -> [(target_id, rel_type, relation_dict), ...]
        self._adjacency: Dict[str, List[tuple]] = {}
        # 按关系类型索引：rel_type -> [(source_id, target_id, relation_dict), ...]
        self._type_index: Dict[str, List[tuple]] = {}
        # 名称倒排索引：normalized_name -> [entity_id, ...]
        self._name_index: Dict[str, List[str]] = {}

        # 持久化路径
        import os
        if persist_path:
            self._persist_path = persist_path
        else:
            from pathlib import Path
            persist_dir = Path(__file__).resolve().parent.parent / self._PERSIST_DIR
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._persist_path = str(persist_dir / self._PERSIST_FILE)

        # 启动时尝试加载已有数据
        self._load_from_disk()

    # ── 持久化 ──────────────────────────────────────────────

    def _load_from_disk(self):
        """启动时从 JSON 文件恢复图谱数据"""
        import json
        import os
        try:
            if os.path.exists(self._persist_path):
                with open(self._persist_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.entities = data.get("entities", {})
                self.relations = data.get("relations", [])
                # 重建索引
                self._rebuild_indexes()
                import logging
                logger = logging.getLogger(__name__)
                logger.info(
                    f"MemoryGraph 已从磁盘加载: {len(self.entities)} 实体, "
                    f"{len(self.relations)} 关系"
                )
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"MemoryGraph 磁盘加载失败, 使用空图谱: {e}")

    def _save_to_disk(self):
        """将当前图谱序列化到 JSON 文件"""
        import json
        try:
            data = {
                "entities": self.entities,
                "relations": self.relations,
            }
            with open(self._persist_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"MemoryGraph 持久化失败: {e}")

    def _schedule_save(self):
        """每次变更后触发保存（直接写入，对当前规模足够）"""
        self._save_to_disk()

    def _rebuild_indexes(self):
        """从 entities/relations 重建所有索引"""
        self._adjacency.clear()
        self._type_index.clear()
        self._name_index.clear()
        for eid, entity in self.entities.items():
            name_norm = self._normalize_name(entity.get("name") or "")
            if name_norm:
                if name_norm not in self._name_index:
                    self._name_index[name_norm] = []
                if eid not in self._name_index[name_norm]:
                    self._name_index[name_norm].append(eid)
        for rel in self.relations:
            sid = rel.get("source_id", "")
            tid = rel.get("target_id", "")
            rtype = rel.get("type", "")
            if sid and tid:
                if sid not in self._adjacency:
                    self._adjacency[sid] = []
                self._adjacency[sid].append((tid, rtype, rel))
                if rtype not in self._type_index:
                    self._type_index[rtype] = []
                self._type_index[rtype].append((sid, tid, rel))

    # ── CRUD ────────────────────────────────────────────────

    async def create_entity(
        self,
        entity_id: str,
        name: str,
        entity_type: str,
        file_id: str,
        properties: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """创建实体"""
        properties = properties or {}
        paper_key = str(properties.get("paper_key") or "").strip()
        name_norm = self._normalize_name(name)

        if entity_type == "paper" and paper_key:
            for existing in self.entities.values():
                if existing.get("paper_key") == paper_key and existing.get("type") == "paper":
                    file_ids = existing.get("file_ids") or (
                        [existing.get("file_id")] if existing.get("file_id") else []
                    )
                    if file_id and file_id not in file_ids:
                        file_ids.append(file_id)
                    existing["file_ids"] = file_ids
                    if not existing.get("file_id"):
                        existing["file_id"] = file_id
                    if not existing.get("name"):
                        existing["name"] = name
                    if not existing.get("properties") and properties:
                        existing["properties"] = properties
                    self._schedule_save()
                    return existing

        for existing in self.entities.values():
            if (
                self._normalize_name(str(existing.get("name") or "")) == name_norm
                and existing.get("type") == entity_type
            ):
                file_ids = existing.get("file_ids") or (
                    [existing.get("file_id")] if existing.get("file_id") else []
                )
                if file_id and file_id not in file_ids:
                    file_ids.append(file_id)
                existing["file_ids"] = file_ids
                if not existing.get("file_id"):
                    existing["file_id"] = file_id
                if (
                    existing.get("properties") is None
                    or existing.get("properties") == {}
                ) and properties:
                    existing["properties"] = properties
                self._schedule_save()
                return existing

        entity = {
            "entity_id": entity_id,
            "name": name,
            "type": entity_type,
            "entity_type": entity_type,
            "file_id": file_id,
            "file_ids": [file_id] if file_id else [],
            "properties": properties or {},
        }
        if paper_key:
            entity["paper_key"] = paper_key
        self.entities[entity_id] = entity
        # 更新名称倒排索引
        if name_norm:
            if name_norm not in self._name_index:
                self._name_index[name_norm] = []
            if entity_id not in self._name_index[name_norm]:
                self._name_index[name_norm].append(entity_id)
        self._schedule_save()
        return entity

    async def create_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        properties: Dict[str, Any] = None,
    ) -> bool:
        """创建关系"""
        if source_id not in self.entities or target_id not in self.entities:
            return False

        for r in self.relations:
            if (
                r.get("source_id") == source_id
                and r.get("target_id") == target_id
                and r.get("type") == relation_type
            ):
                if (
                    r.get("properties") is None or r.get("properties") == {}
                ) and properties:
                    r["properties"] = properties
                self._schedule_save()
                return True

        relation = {
            "source_id": source_id,
            "target_id": target_id,
            "type": relation_type,
            "properties": properties or {},
        }
        contributor_file_id = str(
            (properties or {}).get("contributor_file_id")
            or (properties or {}).get("file_id")
            or ""
        ).strip()
        if contributor_file_id:
            relation["contributor_file_id"] = contributor_file_id
        self.relations.append(relation)

        # 维护邻接表索引
        if source_id not in self._adjacency:
            self._adjacency[source_id] = []
        self._adjacency[source_id].append((target_id, relation_type, relation))

        # 维护类型索引
        if relation_type not in self._type_index:
            self._type_index[relation_type] = []
        self._type_index[relation_type].append((source_id, target_id, relation))

        self._schedule_save()
        return True

    async def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """获取实体"""
        return self.entities.get(entity_id)

    async def update_entity(
        self, entity_id: str, name: str = None, properties: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """更新实体"""
        if entity_id not in self.entities:
            return None

        if name:
            self.entities[entity_id]["name"] = name
        if properties:
            self.entities[entity_id]["properties"] = properties

        return self.entities[entity_id]

    async def delete_entity(self, entity_id: str) -> bool:
        """删除实体及其索引条目"""
        if entity_id not in self.entities:
            return False

        entity = self.entities[entity_id]
        # 清理名称索引
        name_norm = self._normalize_name(entity.get("name") or "")
        if name_norm and name_norm in self._name_index:
            self._name_index[name_norm] = [
                eid for eid in self._name_index[name_norm] if eid != entity_id
            ]

        del self.entities[entity_id]

        # 清理关系及索引
        old_relations = [
            r for r in self.relations
            if r["source_id"] == entity_id or r["target_id"] == entity_id
        ]
        for r in old_relations:
            self._remove_from_indexes(r["source_id"], r["target_id"], r.get("type", ""))

        self.relations = [
            r for r in self.relations
            if r["source_id"] != entity_id and r["target_id"] != entity_id
        ]

        # 清理邻接表
        if entity_id in self._adjacency:
            del self._adjacency[entity_id]
        for adj in list(self._adjacency.values()):
            adj[:] = [t for t in adj if t[0] != entity_id]

        self._schedule_save()
        return True

    def _remove_from_indexes(self, source_id: str, target_id: str, rel_type: str):
        """从邻接表和类型索引中移除指定关系"""
        if source_id in self._adjacency:
            self._adjacency[source_id] = [
                t for t in self._adjacency[source_id]
                if not (t[0] == target_id and t[1] == rel_type)
            ]
        if rel_type in self._type_index:
            self._type_index[rel_type] = [
                t for t in self._type_index[rel_type]
                if not (t[0] == source_id and t[1] == target_id)
            ]

    async def delete_by_file_id(self, file_id: str) -> int:
        """删除文件相关实体"""
        affected = 0
        to_delete: List[str] = []

        for eid, e in self.entities.items():
            file_ids = e.get("file_ids") or (
                [e.get("file_id")] if e.get("file_id") else []
            )
            if file_id in file_ids or e.get("file_id") == file_id:
                remaining = [x for x in file_ids if x != file_id]
                if remaining:
                    e["file_ids"] = remaining
                    if e.get("file_id") == file_id:
                        e["file_id"] = remaining[0]
                    affected += 1
                else:
                    to_delete.append(eid)

        for eid in to_delete:
            await self.delete_entity(eid)
            affected += 1

        self._schedule_save()
        return affected

    async def delete_cites_by_file_id(self, file_id: str) -> int:
        """删除指定文件贡献的 cites 边。使用类型索引快速定位。"""
        deleted = 0
        # 通过类型索引快速定位 cites 关系
        cites_relations = self._type_index.get("cites", [])
        indices_to_remove = []
        for idx in range(len(self.relations) - 1, -1, -1):
            r = self.relations[idx]
            if r.get("type") != "cites":
                continue
            cid = r.get("contributor_file_id") or ""
            props = r.get("properties") or {}
            if cid == file_id or props.get("contributor_file_id") == file_id:
                self._remove_from_indexes(r["source_id"], r["target_id"], "cites")
                indices_to_remove.append(idx)
                deleted += 1
        for idx in reversed(indices_to_remove):
            self.relations.pop(idx)
        self._schedule_save()
        return deleted

    async def query_subgraph_by_file_id(
        self, file_id: str, limit: int = 100
    ) -> Dict[str, Any]:
        nodes = [
            e for e in self.entities.values() if e.get("file_id") == file_id
        ][:limit]
        node_ids = {n.get("entity_id") for n in nodes}
        edges = [
            r
            for r in self.relations
            if r.get("source_id") in node_ids and r.get("target_id") in node_ids
        ]
        return {"nodes": nodes, "edges": edges}

    async def delete_orphan_entities(self, valid_file_ids: List[str]) -> int:
        if not valid_file_ids:
            return 0
        allowed = set(valid_file_ids)
        to_delete = [
            eid
            for eid, e in self.entities.items()
            if e.get("file_id") not in allowed
        ]
        for eid in to_delete:
            await self.delete_entity(eid)
        return len(to_delete)

    async def delete_disconnected_entities(self, file_id: Optional[str] = None) -> int:
        linked: set[str] = set()
        for rel in self.relations:
            source_id = rel.get("source_id")
            target_id = rel.get("target_id")
            if source_id:
                linked.add(source_id)
            if target_id:
                linked.add(target_id)

        to_delete = []
        for eid, entity in self.entities.items():
            if file_id and entity.get("file_id") != file_id:
                continue
            if eid not in linked:
                to_delete.append(eid)

        for eid in to_delete:
            await self.delete_entity(eid)
        return len(to_delete)

    async def query_subgraph(
        self, entity_name: str, depth: int = 2, file_ids: List[str] = None
    ) -> Dict[str, Any]:
        """查询子图"""
        # 简化实现：返回名称匹配的实体及其直接关系
        name_norm = self._normalize_name(entity_name)
        matching = [
            e
            for e in self.entities.values()
            if name_norm and name_norm in self._normalize_name(e.get("name") or "")
        ]

        matching_ids = {e["entity_id"] for e in matching}

        related_relations = [
            r
            for r in self.relations
            if r["source_id"] in matching_ids or r["target_id"] in matching_ids
        ]

        # 获取关联的实体
        related_ids = set(matching_ids)
        for r in related_relations:
            related_ids.add(r["source_id"])
            related_ids.add(r["target_id"])

        nodes = [self.entities[eid] for eid in related_ids if eid in self.entities]

        if file_ids:
            allowed = set(file_ids)
            nodes = [n for n in nodes if n.get("file_id") in allowed]
            node_ids = {n.get("entity_id") for n in nodes}
            related_relations = [
                r
                for r in related_relations
                if r.get("source_id") in node_ids and r.get("target_id") in node_ids
            ]

        return {"nodes": nodes, "edges": related_relations}

    async def query_subgraph_by_id(
        self, entity_id: str, depth: int = 2
    ) -> Dict[str, Any]:
        """使用邻接表 BFS 查询子图（O(V+E) 替换 O(n*depth)）"""
        if entity_id not in self.entities:
            return {"nodes": [], "edges": []}

        visited: set[str] = {entity_id}
        collected_edges: List[Dict[str, Any]] = []
        frontier = {entity_id}

        for _ in range(max(0, int(depth))):
            next_frontier: set[str] = set()
            for node_id in frontier:
                for target_id, rel_type, rel in self._adjacency.get(node_id, []):
                    collected_edges.append(rel)
                    if target_id not in visited:
                        visited.add(target_id)
                        next_frontier.add(target_id)
            frontier = next_frontier
            if not frontier:
                break

        # 也要收集反向关系（其他实体指向已访问节点的边）
        for node_id in list(visited):
            for target_id, rel_type, rel in self._adjacency.get(node_id, []):
                if target_id in visited and rel not in collected_edges:
                    collected_edges.append(rel)

        nodes = [self.entities[eid] for eid in visited if eid in self.entities]
        return {"nodes": nodes, "edges": collected_edges}

    async def search_entities(
        self,
        keyword: str = None,
        entity_type: str = None,
        limit: int = 100,
        file_ids: List[str] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """搜索实体"""
        results = []
        keyword_norm = self._normalize_name(keyword) if keyword else None
        allowed_files = set(file_ids) if file_ids else None
        skipped = 0

        for entity in sorted(
            self.entities.values(), key=lambda e: (e.get("name") or "").lower()
        ):
            if allowed_files is not None and entity.get("file_id") not in allowed_files:
                continue
            if keyword_norm and keyword_norm not in self._normalize_name(
                entity.get("name") or ""
            ):
                continue
            if entity_type and entity["type"] != entity_type:
                continue
            if skipped < offset:
                skipped += 1
                continue
            results.append(entity)

            if len(results) >= limit:
                break

        return results

    async def find_paper_entities(
        self, query: str, paper_key: str = ""
    ) -> List[Dict[str, Any]]:
        query_norm = self._normalize_name(query)
        paper_key = (paper_key or "").strip()
        matches = []
        for entity in self.entities.values():
            if entity.get("type") != "paper" and entity.get("entity_type") != "paper":
                continue
            name_norm = self._normalize_name(entity.get("name") or "")
            if paper_key and entity.get("paper_key") == paper_key:
                matches.append(entity)
            elif query_norm and query_norm in name_norm:
                matches.append(entity)
        return matches[:5]

    async def query_paper_citations(self, paper_query: str, paper_key: str = "") -> Dict[str, Any]:
        papers = await self.find_paper_entities(paper_query, paper_key)
        if not papers:
            return {"found": False, "citations": [], "paper": None}
        paper = papers[0]
        entity_id = paper.get("entity_id")
        citations = []
        for rel in self.relations:
            if rel.get("source_id") == entity_id and rel.get("type") == "cites":
                target = self.entities.get(rel.get("target_id"))
                if target:
                    citations.append(
                        {
                            "name": target.get("name"),
                            "paper_key": target.get("paper_key"),
                            "entity_id": target.get("entity_id"),
                            "properties": target.get("properties") or {},
                        }
                    )
        return {"found": True, "paper": paper, "citations": citations}

    async def query_paper_cites_target(
        self, source_query: str, target_query: str,
        source_key: str = "", target_key: str = "",
    ) -> Dict[str, Any]:
        sources = await self.find_paper_entities(source_query, source_key)
        targets = await self.find_paper_entities(target_query, target_key)
        if not sources or not targets:
            return {"found": False, "cites": False, "source": None, "target": None}
        source = sources[0]
        target = targets[0]
        cites = any(
            r.get("source_id") == source.get("entity_id")
            and r.get("target_id") == target.get("entity_id")
            and r.get("type") == "cites"
            for r in self.relations
        )
        return {"found": True, "cites": cites, "source": source, "target": target}

    async def query_citation_path(
        self, from_query: str, to_query: str,
        from_key: str = "", to_key: str = "",
        max_depth: int = 12,
    ) -> Dict[str, Any]:
        start_papers = await self.find_paper_entities(from_query, from_key)
        end_papers = await self.find_paper_entities(to_query, to_key)
        if not start_papers or not end_papers:
            return {"found": False, "path": [], "message": "未找到匹配的论文节点"}
        start_id = start_papers[0].get("entity_id")
        end_id = end_papers[0].get("entity_id")
        if start_id == end_id:
            return {
                "found": True,
                "path": [start_papers[0].get("name")],
                "nodes": [start_papers[0]],
            }

        cites_rels = [r for r in self.relations if r.get("type") == "cites"]
        from collections import deque

        queue = deque([(end_id, [end_id])])
        visited = {end_id}
        max_depth = max(1, min(int(max_depth), 15))
        while queue:
            current_id, path_ids = queue.popleft()
            if len(path_ids) > max_depth:
                continue
            if current_id == start_id:
                names = [
                    self.entities[pid].get("name")
                    for pid in reversed(path_ids)
                    if pid in self.entities
                ]
                nodes = [
                    self.entities[pid] for pid in reversed(path_ids) if pid in self.entities
                ]
                return {
                    "found": True,
                    "path": names,
                    "nodes": nodes,
                    "start": start_papers[0],
                    "end": end_papers[0],
                }
            for rel in cites_rels:
                if rel.get("source_id") == current_id:
                    cited_id = rel.get("target_id")
                    if cited_id and cited_id not in visited:
                        visited.add(cited_id)
                        queue.append((cited_id, path_ids + [cited_id]))

        return {
            "found": True,
            "path": [],
            "message": "抽取图中未找到引用路径",
            "start": start_papers[0],
            "end": end_papers[0],
        }

    async def close(self):
        """关闭（内存图无需关闭）"""
        pass

    def _normalize_name(self, name: str) -> str:
        name = (name or "").strip()
        name = re.sub(r"\s+", " ", name)
        return name.lower()


# 全局客户端实例
_graph_client = None


def get_graph_client():
    """获取图数据库客户端"""
    global _graph_client

    if settings.USE_MEMORY_GRAPH:
        if _graph_client is None or not isinstance(_graph_client, MemoryGraphClient):
            _graph_client = MemoryGraphClient()
        return _graph_client

    if _graph_client is None or isinstance(_graph_client, MemoryGraphClient):
        client = Neo4jClient()
        try:
            client.driver.verify_connectivity()
            _graph_client = client
        except Exception:
            try:
                client._driver.close()
            except Exception:
                pass
            if _graph_client is None:
                _graph_client = MemoryGraphClient()

    return _graph_client
