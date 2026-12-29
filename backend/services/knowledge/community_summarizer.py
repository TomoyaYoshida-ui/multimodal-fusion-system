"""
社区报告生成

参考 Microsoft GraphRAG 的 create_community_reports workflow:
- 为每个社区生成结构化的报告文档
- 自底向上生成：最细粒度 → 逐层汇总到父社区
- 报告包含：title, summary, rating, findings
- 分级模型策略：社区报告用强模型，层级越高越重要
- 支持按需生成 (LazyGraphRAG 模式)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services.knowledge.community_detector import CommunityLevel, CommunityNode

logger = logging.getLogger(__name__)


class CommunitySummarizer:
    """社区报告生成器。

    调用流程：
    1. 输入层次化社区结构 (List[CommunityLevel])
    2. 从图数据库拉取每个社区的实体/关系详情
    3. LLM 自底向上生成结构化报告
    4. 写回 Neo4j 社区节点 + 可选 ChromaDB 向量化
    """

    # 报告 JSON Schema（在 prompt 中指导 LLM 输出此格式）
    REPORT_SCHEMA = {
        "title": "社区主题标题（1句话，概括该社区的研究方向）",
        "summary": "2-3段的综合描述，说明该社区的核心关注点、研究方法、关键发现",
        "rating": "重要性评分 1-10（整数），基于研究创新性、影响力、内部关联紧密度",
        "rating_explanation": "评分理由（1-2句话）",
        "findings": [
            {
                "summary": "单个发现的简要描述",
                "explanation": "详细解释，含支撑证据"
            }
        ]
    }

    def __init__(
        self,
        llm_client=None,
        embedding_client=None,
        prompts_dir: str = "",
        max_child_reports: int = 5,
    ):
        """
        Args:
            llm_client: OpenAI-compatible LLM 客户端
            embedding_client: 向量嵌入客户端（可选，用于 ChromaDB）
            prompts_dir: 调优后的 prompt 目录
            max_child_reports: 父社区汇总时最多引用多少子报告
        """
        self.llm_client = llm_client
        self.embedding_client = embedding_client
        self.prompts_dir = Path(prompts_dir) if prompts_dir else (
            Path(__file__).resolve().parent / "prompts"
        )
        self.max_child_reports = max_child_reports

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate_community_reports(
        self,
        levels: List[CommunityLevel],
        graph_client,
    ) -> Dict[str, Dict]:
        """自底向上为所有社区生成报告。

        Args:
            levels: 社区层级列表（从 Level 0 到 Level N）
            graph_client: 图数据库客户端

        Returns:
            {community_id: report_dict} 所有社区的报告
        """
        all_reports: Dict[str, Dict] = {}

        if not levels:
            return all_reports

        # 自底向上：从最细粒度 (level_max) 到顶层 (level_0)
        for level in reversed(levels):
            for comm in level.communities:
                if comm.member_count < 2:
                    continue

                # 收集该社区的实体和关系
                entities, relations = await self._fetch_community_context(
                    graph_client, comm
                )

                # 收集子社区报告（如果有）
                child_reports = await self._fetch_child_reports(
                    graph_client, comm.community_id, all_reports
                )

                # LLM 生成报告
                report = await self._generate_single_report(
                    comm, entities, relations, child_reports
                )
                if report:
                    all_reports[comm.community_id] = report

                    # 写回社区节点
                    await self._persist_report(graph_client, comm.community_id, report)

        logger.info(
            "Generated reports for %d/%d communities",
            len(all_reports),
            sum(len(l.communities) for l in levels),
        )
        return all_reports

    async def generate_report_on_demand(
        self,
        community_id: str,
        graph_client,
        community_levels: Optional[List[CommunityLevel]] = None,
    ) -> Optional[Dict]:
        """按需生成单个社区报告（LazyGraphRAG 模式）。

        查询时才生成，避免预生成所有社区报告的 token 消耗。
        """
        # 1. 查找该社区的信息
        comm = await self._find_community(graph_client, community_id, community_levels)
        if not comm:
            return None

        # 2. 拉取上下文
        entities, relations = await self._fetch_community_context(graph_client, comm)
        child_reports = await self._fetch_child_reports(
            graph_client, community_id
        )

        # 3. 生成并持久化
        report = await self._generate_single_report(
            comm, entities, relations, child_reports
        )
        if report:
            await self._persist_report(graph_client, community_id, report)
        return report

    # ------------------------------------------------------------------
    # 数据拉取
    # ------------------------------------------------------------------

    async def _fetch_community_context(
        self, graph_client, comm: CommunityNode
    ) -> Tuple[List[Dict], List[Dict]]:
        """拉取社区的实体列表和关系列表。"""
        entities: List[Dict] = []
        relations: List[Dict] = []

        try:
            # 尝试按社区 ID 查询子图
            result = await graph_client.query_subgraph_by_id(
                comm.community_id, max_depth=1
            )
            if isinstance(result, tuple):
                entities, relations = result
            elif isinstance(result, dict):
                entities = result.get("nodes", [])
                relations = result.get("edges", [])
        except Exception:
            # Fallback: 按实体 ID 逐个查询
            for entity_id in comm.member_ids:
                try:
                    nodes, edges = await graph_client.query_subgraph_by_id(
                        entity_id, max_depth=1
                    )
                    if isinstance(nodes, list):
                        entities.extend(nodes)
                    if isinstance(edges, list):
                        relations.extend(edges)
                except Exception:
                    pass

        # 去重
        seen_entity: set[str] = set()
        unique_entities: List[Dict] = []
        for e in entities:
            eid = e.get("entity_id") or ""
            if eid not in seen_entity:
                seen_entity.add(eid)
                unique_entities.append(e)
        entities = unique_entities

        seen_rel: set[str] = set()
        unique_rels: List[Dict] = []
        for r in relations:
            key = (
                r.get("source") or r.get("source_id") or "",
                r.get("target") or r.get("target_id") or "",
                r.get("type") or "",
            )
            if key not in seen_rel:
                seen_rel.add(key)
                unique_rels.append(r)
        relations = unique_rels

        return entities, relations

    async def _fetch_child_reports(
        self,
        graph_client,
        community_id: str,
        existing_reports: Optional[Dict[str, Dict]] = None,
    ) -> List[Dict]:
        """拉取子社区已生成的报告。"""
        child_reports: List[Dict] = []

        # 先从内存缓存（existing_reports）中找
        try:
            # 查询子社区节点
            result = await graph_client.query_paper_cites_target(
                community_id, ""
            ) or []
            # 简单尝试：按 ID 前缀匹配
        except Exception:
            pass

        # 查询 Neo4j 中已有报告的子社区
        prefix = community_id + "-"
        if existing_reports:
            for cid, report in existing_reports.items():
                if cid.startswith(prefix):
                    child_reports.append(report)
                    if len(child_reports) >= self.max_child_reports:
                        break

        return child_reports[:self.max_child_reports]

    async def _find_community(
        self,
        graph_client,
        community_id: str,
        community_levels: Optional[List[CommunityLevel]] = None,
    ) -> Optional[CommunityNode]:
        """查找社区节点。"""
        # 从内存层级中查找
        if community_levels:
            for level in community_levels:
                for comm in level.communities:
                    if comm.community_id == community_id:
                        return comm

        # 从图数据库查找
        try:
            nodes, _ = await graph_client.query_subgraph_by_id(
                community_id, max_depth=0
            )
            if nodes:
                node = nodes[0] if isinstance(nodes, list) else nodes
                props = node.get("properties") or {}
                return CommunityNode(
                    community_id=community_id,
                    level=props.get("level", 0),
                    parent_id=props.get("parent_id") or None,
                    member_count=props.get("member_count", 0),
                )
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # 报告生成
    # ------------------------------------------------------------------

    async def _generate_single_report(
        self,
        comm: CommunityNode,
        entities: List[Dict],
        relations: List[Dict],
        child_reports: Optional[List[Dict]] = None,
    ) -> Optional[Dict]:
        """为单个社区生成结构化报告。"""
        prompt = self._build_report_prompt(comm, entities, relations, child_reports)

        try:
            response = await self._call_llm(prompt)
            report = self._parse_report_json(response)
            return report
        except Exception as e:
            logger.warning(
                "Report generation failed for community %s: %s",
                comm.community_id, e,
            )
            # Fallback：生成一个简单摘要
            return {
                "title": f"Community {comm.community_id}",
                "summary": f"包含 {comm.member_count} 个实体的研究社区。",
                "rating": 5,
                "rating_explanation": "无法通过 LLM 生成详细报告。",
                "findings": [],
            }

    def _build_report_prompt(
        self,
        comm: CommunityNode,
        entities: List[Dict],
        relations: List[Dict],
        child_reports: Optional[List[Dict]] = None,
    ) -> str:
        """构建社区报告生成的 prompt。"""
        # 加载调优后的 prompt 模板
        base_prompt = self._load_tuned_prompt()

        # 构建实体列表摘要
        entity_lines: List[str] = []
        for e in entities[:80]:  # 限制数量防止 prompt 过长
            name = e.get("name") or e.get("entity_id") or "unknown"
            etype = e.get("entity_type") or e.get("type") or "other"
            desc = (e.get("properties") or {}).get("description", "") or e.get("description", "")
            if desc:
                entity_lines.append(f"- [{etype}] {name}: {desc[:200]}")
            else:
                entity_lines.append(f"- [{etype}] {name}")

        # 构建关系列表摘要
        relation_lines: List[str] = []
        for r in relations[:100]:
            src = (r.get("source") or r.get("source_id") or "").split("/")[-1][:60]
            tgt = (r.get("target") or r.get("target_id") or "").split("/")[-1][:60]
            rtype = r.get("type") or "related_to"
            relation_lines.append(f"- {src} --[{rtype}]--> {tgt}")

        # 子社区报告摘要
        child_report_text = ""
        if child_reports:
            child_summaries = []
            for cr in child_reports[:self.max_child_reports]:
                child_summaries.append(
                    f"  - {cr.get('title', '')}: {cr.get('summary', '')[:150]}"
                )
            if child_summaries:
                child_report_text = (
                    "子社区报告摘要（本社区是以下子社区的父社区，需要综合它们的信息）：\n"
                    + "\n".join(child_summaries)
                )

        prompt = base_prompt.format(
            community_id=comm.community_id,
            level=comm.level,
            member_count=comm.member_count,
            entity_list="\n".join(entity_lines) if entity_lines else "(无实体)",
            relationship_list="\n".join(relation_lines) if relation_lines else "(无关系)",
            child_reports=child_report_text or "(无子社区报告)",
        )
        return prompt

    def _parse_report_json(self, response_text: str) -> Dict:
        """解析 LLM 返回的 JSON 报告。"""
        # 提取 JSON 块
        text = response_text.strip()

        # 尝试提取 ```json ... ``` 代码块
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start) if "```" in text[start:] else len(text)
            text = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start) if "```" in text[start:] else len(text)
            text = text[start:end].strip()

        try:
            report = json.loads(text)
        except json.JSONDecodeError:
            # 尝试用正则提取
            import re
            title_match = re.search(r'"title"\s*:\s*"([^"]*)"', text)
            summary_match = re.search(r'"summary"\s*:\s*"([^"]*)"', text)
            rating_match = re.search(r'"rating"\s*:\s*(\d+)', text)
            report = {
                "title": title_match.group(1) if title_match else f"Community Report",
                "summary": summary_match.group(1) if summary_match else text[:500],
                "rating": int(rating_match.group(1)) if rating_match else 5,
                "rating_explanation": "自动提取（JSON 解析回退）。",
                "findings": [],
            }

        # 确保必要字段存在
        report.setdefault("title", "Community Report")
        report.setdefault("summary", "")
        report.setdefault("rating", 5)
        report.setdefault("rating_explanation", "")
        report.setdefault("findings", [])

        return report

    def _load_tuned_prompt(self) -> str:
        """加载调优后的社区报告 prompt 模板。"""
        prompt_path = self.prompts_dir / "community_report.txt"
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")

        # Fallback: 默认 prompt
        return (
            "你是一个学术研究领域的分析专家。请基于以下社区内的实体和关系，"
            "生成一份结构化的社区报告。\n\n"
            "社区 ID: {community_id}\n"
            "层级: {level}\n"
            "实体数量: {member_count}\n\n"
            "社区实体:\n{entity_list}\n\n"
            "社区关系:\n{relationship_list}\n\n"
            "{child_reports}\n\n"
            "请生成以下 JSON 结构的报告:\n"
            "{{\n"
            '  "title": "社区主题标题（1句话）",\n'
            '  "summary": "2-3段的综合描述",\n'
            '  "rating": 1-10 (重要性评分),\n'
            '  "rating_explanation": "评分理由",\n'
            '  "findings": [\n'
            '    {{"summary": "...", "explanation": "..."}}\n'
            '  ]\n'
            "}}\n\n"
            "只输出 JSON，不要其他内容。"
        )

    # ------------------------------------------------------------------
    # LLM 调用
    # ------------------------------------------------------------------

    async def _call_llm(self, prompt: str) -> str:
        """调用 LLM API 生成报告。"""
        if self.llm_client is None:
            raise RuntimeError("LLM client not initialized")

        try:
            from config.settings import settings
            response = await self.llm_client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个学术研究领域的分析专家，擅长归纳总结研究社区的核心方向和发现。"
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=4000,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"LLM API call failed: {str(e)}")

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    async def _persist_report(
        self, graph_client, community_id: str, report: Dict
    ):
        """将报告写回图数据库的社区节点。"""
        try:
            # Neo4j: 更新社区节点的 title 和 summary 属性
            await graph_client.create_entity(
                entity_id=community_id,
                name=f"Community_{community_id}",
                entity_type="community",
                properties={
                    "community_id": community_id,
                    "title": report.get("title", ""),
                    "summary": report.get("summary", ""),
                    "rating": report.get("rating", 5),
                    "rating_explanation": report.get("rating_explanation", ""),
                    "findings": json.dumps(
                        report.get("findings", []), ensure_ascii=False
                    ),
                },
            )
        except Exception as e:
            logger.warning("Persist report for %s failed: %s", community_id, e)

    async def index_reports_to_vector(
        self,
        reports: Dict[str, Dict],
        vector_store=None,
    ) -> int:
        """将社区报告的 summary 向量化存入 ChromaDB。

        Returns:
            成功索引的报告数
        """
        if not self.embedding_client or not vector_store:
            logger.warning("embedding_client or vector_store not available, skip indexing")
            return 0

        indexed = 0
        for community_id, report in reports.items():
            summary = report.get("summary", "")
            if not summary:
                continue
            try:
                embedding = await self.embedding_client.embed_documents([summary])
                await vector_store.add_vectors(
                    embeddings=embedding,
                    documents=[summary],
                    metadatas=[{
                        "source": "community_report",
                        "community_id": community_id,
                        "title": report.get("title", ""),
                        "rating": report.get("rating", 5),
                    }],
                )
                indexed += 1
            except Exception as e:
                logger.warning("Index report %s failed: %s", community_id, e)

        return indexed
