"""
层次化 Leiden 社区检测

参考 Microsoft GraphRAG 的 create_communities workflow:
- 递归地对每个社区再次检测子社区，形成多层级结构
- 使用 leidenalg 库（C++ 优化实现，比 networkx Louvain 更快更准）
- 固定 seed 保证可复现性
- 将社区层级写入 Neo4j
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

try:
    import igraph as ig
    import leidenalg
    HAS_LEIDEN = True
except ImportError:
    HAS_LEIDEN = False
    logger.warning(
        "leidenalg/igraph not installed. "
        "Run: pip install leidenalg igraph python-igraph"
    )


@dataclass
class CommunityNode:
    """社区节点（层次结构中的一个社区）。"""
    community_id: str          # e.g. "0", "0-1", "0-1-2"
    level: int                 # 0 = 顶层, 1 = 子社区...
    parent_id: Optional[str] = None
    member_ids: List[str] = field(default_factory=list)
    member_count: int = 0
    title: str = ""            # 暂留空，阶段 3 社区报告生成时填充
    summary: str = ""          # 暂留空


@dataclass
class CommunityLevel:
    """一个层级的所有社区。"""
    level: int
    communities: List[CommunityNode]


class HierarchicalCommunityDetector:
    """层次化 Leiden 社区检测器。

    调用流程：
    1. 从 Neo4j 拉取完整实体+关系图
    2. 构建 igraph.Graph
    3. 递归执行 Leiden 算法逐层聚类
    4. 将社区层级写回 Neo4j
    """

    # 最小成员数：节点少于此数的社区不再细分
    MIN_COMMUNITY_SIZE = 3

    def __init__(
        self,
        resolution: float = 1.0,
        seed: int = 42,
        max_levels: int = 3,
    ):
        if not HAS_LEIDEN:
            raise ImportError(
                "leidenalg and igraph are required. "
                "Run: pip install leidenalg igraph python-igraph"
            )
        self.resolution = resolution
        self.seed = seed
        self.max_levels = max_levels

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def detect_hierarchy(
        self,
        graph_client,
        file_ids: Optional[List[str]] = None,
    ) -> List[CommunityLevel]:
        """执行层次化社区检测，返回所有层级。

        Args:
            graph_client: Neo4jClient 或 MemoryGraphClient 实例
            file_ids: 可选，限定文件范围

        Returns:
            List[CommunityLevel]，从 Level 0（顶层）开始排序
        """
        # 1. 从图数据库拉取图数据
        nodes, edges = await self._fetch_graph_data(graph_client, file_ids)
        if len(nodes) < self.MIN_COMMUNITY_SIZE:
            logger.info("Graph too small for community detection (%d nodes)", len(nodes))
            return []

        logger.info(
            "Starting hierarchical community detection: %d nodes, %d edges",
            len(nodes), len(edges),
        )

        # 2. 构建 igraph 图
        ig_graph = self._build_igraph(nodes, edges)
        logger.info("igraph built: %d vertices, %d edges", ig_graph.vcount(), ig_graph.ecount())

        # 3. 递归层次化聚类
        levels = self._recursive_partition(ig_graph, nodes)
        logger.info("Community detection complete: %d levels", len(levels))

        return levels

    async def store_hierarchy(
        self,
        levels: List[CommunityLevel],
        graph_client,
    ) -> int:
        """将层次化社区结构写入图数据库。

        Returns:
            创建的社区节点总数
        """
        total = 0
        for level in levels:
            for comm in level.communities:
                await self._store_community_node(graph_client, comm)
                total += 1
                # 建立实体 → 社区的 BELONGS_TO 关系（仅最细粒度层级）
                if level.level == len(levels) - 1:  # 最细粒度
                    for entity_id in comm.member_ids:
                        await self._link_entity_to_community(
                            graph_client, entity_id, comm.community_id
                        )

        # 建立社区间的 PARENT_OF 关系
        for level in levels[1:]:
            for comm in level.communities:
                if comm.parent_id:
                    await self._link_parent_community(
                        graph_client, comm.parent_id, comm.community_id
                    )

        logger.info("Stored %d community nodes (%d levels)", total, len(levels))
        return total

    # ------------------------------------------------------------------
    # 图数据拉取
    # ------------------------------------------------------------------

    async def _fetch_graph_data(self, graph_client, file_ids: Optional[List[str]]):
        """从数据库拉取实体和关系。支持 Neo4jClient 和 MemoryGraphClient。"""
        try:
            # 尝试 Neo4j 直接查询
            result = await graph_client.query_subgraph(
                entity_types=None,
                relation_types=None,
                max_depth=1,
                limit=5000,
            )
            return result.get("nodes", []), result.get("edges", [])
        except Exception:
            logger.warning("query_subgraph failed, trying alternative methods")
            # fallback：尝试按文件拉取然后合并
            all_nodes: Dict[str, Dict] = {}
            all_edges: List[Dict] = []

            # 如果没有指定 file_ids，先尝试扫描已有实体
            try:
                batch1, batch2 = await graph_client.query_subgraph_by_id("__all__", max_depth=0)
                all_nodes.update({n.get("entity_id"): n for n in (batch1 or []) if n.get("entity_id")})
            except Exception:
                pass

            return list(all_nodes.values()), all_edges

    # ------------------------------------------------------------------
    # igraph 图构建
    # ------------------------------------------------------------------

    def _build_igraph(self, nodes: List[Dict], edges: List[Dict]) -> ig.Graph:
        """将实体+关系列表转换为 igraph.Graph（无向图，用于社区检测）。

        边权重：取自 edges 的 weight 字段，默认 1。
        """
        # 建立 entity_id → vertex index 映射
        id_to_idx: Dict[str, int] = {}
        for i, node in enumerate(nodes):
            nid = node.get("entity_id") or ""
            if nid:
                id_to_idx[nid] = i

        graph = ig.Graph(n=len(nodes), directed=False)

        # 添加顶点标签（entity_id）
        graph.vs["name"] = [
            n.get("entity_id") or "" for n in nodes
        ]
        graph.vs["entity_type"] = [
            n.get("entity_type") or n.get("type") or n.get("entityType") or "other"
            for n in nodes
        ]

        # 添加边
        edge_list: List[Tuple[int, int]] = []
        edge_weights: List[float] = []
        for edge in edges:
            src = edge.get("source") or edge.get("source_id") or ""
            tgt = edge.get("target") or edge.get("target_id") or ""
            if src not in id_to_idx or tgt not in id_to_idx:
                continue
            if src == tgt:
                continue  # 跳过自环
            weight = float(edge.get("weight", 1))
            edge_list.append((id_to_idx[src], id_to_idx[tgt]))
            edge_weights.append(weight)

        if edge_list:
            graph.add_edges(edge_list)
            graph.es["weight"] = edge_weights

        return graph

    # ------------------------------------------------------------------
    # 递归 Leiden 分区
    # ------------------------------------------------------------------

    def _recursive_partition(
        self,
        graph: ig.Graph,
        nodes: List[Dict],
        parent_id: Optional[str] = None,
        level: int = 0,
        id_prefix: str = "",
    ) -> List[CommunityLevel]:
        """递归地对图执行 Leiden 分区，构建层次结构。"""
        if level >= self.max_levels:
            return []

        if graph.vcount() < self.MIN_COMMUNITY_SIZE:
            return []

        # 执行 Leiden 算法
        partition = leidenalg.find_partition(
            graph,
            leidenalg.ModularityVertexPartition,
            weights=graph.es["weight"] if "weight" in graph.edge_attributes() else None,
            resolution_parameter=self.resolution,
            n_iterations=10,
            seed=self.seed + level,
        )

        # 构建本层社区列表
        communities: List[CommunityNode] = []
        sub_partitions = {}  # subgraph index → subgraph + sub_nodes

        for i, cluster in enumerate(partition):
            member_indices = list(cluster)
            if len(member_indices) < self.MIN_COMMUNITY_SIZE:
                # 小簇不再细分，直接记录
                comm_id = f"{id_prefix}{i}" if id_prefix else str(i)
                member_ids = [graph.vs[idx]["name"] for idx in member_indices]
                communities.append(CommunityNode(
                    community_id=comm_id,
                    level=level,
                    parent_id=parent_id,
                    member_ids=member_ids,
                    member_count=len(member_ids),
                ))
                continue

            comm_id = f"{id_prefix}{i}" if id_prefix else str(i)
            member_ids = [graph.vs[idx]["name"] for idx in member_indices]
            communities.append(CommunityNode(
                community_id=comm_id,
                level=level,
                parent_id=parent_id,
                member_ids=member_ids,
                member_count=len(member_ids),
            ))

            # 准备下一层：构建该社区的子图
            subgraph = graph.subgraph(member_indices)
            sub_nodes = [nodes[idx] for idx in member_indices
                         if idx < len(nodes)]
            sub_partitions[i] = (subgraph, sub_nodes, comm_id)

        result = [CommunityLevel(level=level, communities=communities)]

        # 向下递归
        child_levels: Dict[int, List[CommunityLevel]] = {}
        for i, (subgraph, sub_nodes, comm_id) in sub_partitions.items():
            child = self._recursive_partition(
                subgraph,
                sub_nodes,
                parent_id=comm_id,
                level=level + 1,
                id_prefix=f"{comm_id}-",
            )
            child_levels[i] = child

        # 合并所有孩子层级（按 level 聚合）
        max_child_level = max(
            (len(cl) for cl in child_levels.values()), default=0
        )
        for lvl_offset in range(max_child_level):
            merged_communities: List[CommunityNode] = []
            for child_list in child_levels.values():
                if lvl_offset < len(child_list):
                    merged_communities.extend(child_list[lvl_offset].communities)
            if merged_communities:
                result.append(CommunityLevel(
                    level=level + 1 + lvl_offset,
                    communities=merged_communities,
                ))

        return result

    # ------------------------------------------------------------------
    # Neo4j 写入
    # ------------------------------------------------------------------

    async def _store_community_node(self, graph_client, comm: CommunityNode):
        """将单个社区节点写入图数据库。"""
        try:
            await graph_client.create_entity(
                entity_id=comm.community_id,
                name=f"Community_{comm.community_id}",
                entity_type="community",
                properties={
                    "community_id": comm.community_id,
                    "level": comm.level,
                    "parent_id": comm.parent_id or "",
                    "member_count": comm.member_count,
                    "title": comm.title,
                    "summary": comm.summary,
                },
            )
        except Exception as e:
            logger.warning("Store community %s failed: %s", comm.community_id, e)

    async def _link_entity_to_community(
        self, graph_client, entity_id: str, community_id: str
    ):
        """建立实体 → 社区的 BELONGS_TO 关系。"""
        try:
            await graph_client.create_relation(
                source_id=entity_id,
                target_id=community_id,
                relation_type="belongs_to",
                properties={"source": "community_detection"},
            )
        except Exception as e:
            logger.debug("Link entity->community failed (%s->%s): %s",
                         entity_id, community_id, e)

    async def _link_parent_community(
        self, graph_client, parent_id: str, child_id: str
    ):
        """建立社区 → 子社区的 PARENT_OF 关系。"""
        try:
            await graph_client.create_relation(
                source_id=parent_id,
                target_id=child_id,
                relation_type="parent_of",
                properties={"source": "community_detection"},
            )
        except Exception as e:
            logger.debug("Link parent->child failed (%s->%s): %s",
                         parent_id, child_id, e)
