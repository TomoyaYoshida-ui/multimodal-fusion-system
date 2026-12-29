"""
Global Search & DRIFT Search

参考 Microsoft GraphRAG 的三种查询模式:
- Global Search: map-reduce 模式，对匹配的社区报告并行生成部分答案后汇总
- DRIFT Search: 结合 Local Search 的实体细节和 Global Search 的社区报告背景

两者共享"社区报告作为中间层"的设计理念。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.qa.retrieval import UnifiedSearchResult
from services.qa.intent_classifier import IntentType

logger = logging.getLogger(__name__)


class GlobalSearchService:
    """全局搜索服务：基于社区报告的 map-reduce 问答。

    流程:
    1. Vector search 匹配 top-K 社区报告
    2. Map: 对每个匹配社区，LLM 生成"部分答案"
    3. Reduce: LLM 汇总所有部分答案为最终答案
    """

    def __init__(
        self,
        llm_client=None,
        vector_store=None,
        embedding_client=None,
        max_communities: int = 5,
        map_max_tokens: int = 1500,
        reduce_max_tokens: int = 3000,
    ):
        self.llm_client = llm_client
        self.vector_store = vector_store
        self.embedding_client = embedding_client
        self.max_communities = max_communities
        self.map_max_tokens = map_max_tokens
        self.reduce_max_tokens = reduce_max_tokens

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def global_search(
        self,
        query: str,
        community_reports: Optional[List[Dict]] = None,
    ) -> List[UnifiedSearchResult]:
        """执行全局搜索并返回结果。

        Args:
            query: 用户问题
            community_reports: 社区报告列表。如果为 None，从 vector_store 检索。

        Returns:
            UnifiedSearchResult 列表（通常 1 条，包含综合答案）
        """
        # 1. 获取社区报告
        if community_reports is None:
            community_reports = await self._retrieve_community_reports(query)

        if not community_reports:
            return [UnifiedSearchResult(
                content="未找到匹配的社区报告，无法执行全局搜索。",
                source_type="global_search",
                score=0.0,
                metadata={"mode": "global_search", "communities": 0},
            )]

        logger.info(
            "Global search: %d communities matched for query '%s'",
            len(community_reports), query[:80],
        )

        # 2. Map: 每个社区生成部分答案
        partial_answers = await self._map_reduce(
            query, community_reports
        )

        # 3. 返回结果
        return [UnifiedSearchResult(
            content=partial_answers,
            source_type="global_search",
            score=0.9,
            metadata={
                "mode": "global_search",
                "communities": len(community_reports),
                "community_ids": [
                    r.get("community_id", "")
                    for r in community_reports
                ],
            },
        )]

    # ------------------------------------------------------------------
    # Map-Reduce
    # ------------------------------------------------------------------

    async def _map_reduce(
        self,
        query: str,
        community_reports: List[Dict],
    ) -> str:
        """Map-reduce: 每个社区生成部分答案然后汇总。"""
        # Map phase: 对每个社区生成部分答案
        partial_answers: List[str] = []
        for report in community_reports[:self.max_communities]:
            answer = await self._generate_partial_answer(query, report)
            if answer:
                partial_answers.append(answer)

        if not partial_answers:
            return "无法生成全局搜索答案。"

        # Reduce phase: 汇总
        if len(partial_answers) == 1:
            return partial_answers[0]

        return await self._reduce_answers(query, partial_answers)

    async def _generate_partial_answer(
        self, query: str, report: Dict
    ) -> str:
        """Map 阶段：让 LLM 针对一个社区报告生成部分答案。"""
        if not self.llm_client:
            return self._simple_partial_answer(query, report)

        title = report.get("title", "")
        summary = report.get("summary", "")
        findings = report.get("findings", [])

        findings_text = ""
        if findings:
            if isinstance(findings, str):
                findings_text = findings
            elif isinstance(findings, list):
                findings_text = "\n".join(
                    f"- {f.get('summary', '')}: {f.get('explanation', '')}"
                    for f in findings[:5]
                )

        prompt = (
            f"你是一个学术研究分析专家。请基于以下社区报告，"
            f"回答用户的问题。只需使用报告中的信息，不要编造。\n\n"
            f"用户问题: {query}\n\n"
            f"社区主题: {title}\n"
            f"社区摘要: {summary}\n"
            f"发现: {findings_text}\n\n"
            f"请用 1-2 段话回答，聚焦于该社区内容与问题的相关性。"
        )

        try:
            response = await self._call_llm(prompt, self.map_max_tokens)
            return f"[{title}]\n{response.strip()}"
        except Exception as e:
            logger.warning("Map phase failed for community: %s", e)
            return self._simple_partial_answer(query, report)

    async def _reduce_answers(
        self, query: str, partial_answers: List[str]
    ) -> str:
        """Reduce 阶段：汇总所有部分答案为综合答案。"""
        if not self.llm_client:
            return "\n\n".join(partial_answers)

        combined = "\n\n---\n\n".join(partial_answers)
        prompt = (
            f"你是一个学术研究综合专家。请基于以下多个社区的部分答案，"
            f"为用户提供一个综合性的全局答案。\n\n"
            f"用户问题: {query}\n\n"
            f"各部分答案:\n{combined}\n\n"
            f"要求:\n"
            f"1. 综合所有部分答案的核心观点\n"
            f"2. 指出各社区之间的共性和差异\n"
            f"3. 给出总结性的全局结论\n"
            f"4. 用 2-4 段话组织"
        )

        try:
            response = await self._call_llm(prompt, self.reduce_max_tokens)
            return response.strip()
        except Exception as e:
            logger.warning("Reduce phase failed: %s", e)
            return "\n\n".join(partial_answers)

    def _simple_partial_answer(self, query: str, report: Dict) -> str:
        """无 LLM 时的 fallback: 直接返回报告摘要。"""
        title = report.get("title", "")
        summary = report.get("summary", "")
        return f"[{title}]\n{summary}"

    # ------------------------------------------------------------------
    # 社区报告检索
    # ------------------------------------------------------------------

    async def _retrieve_community_reports(
        self, query: str
    ) -> List[Dict]:
        """从 vector store 检索匹配的社区报告。"""
        reports: List[Dict] = []

        # 方法1: 通过 vector store 语义搜索
        if self.vector_store and self.embedding_client:
            try:
                query_embedding = await self.embedding_client.embed_documents([query])
                results = await self.vector_store.search(
                    query_embedding=query_embedding[0],
                    top_k=self.max_communities,
                    filters={"source": "community_report"},
                )
                for r in results:
                    metadata = r.metadata or {}
                    reports.append({
                        "community_id": metadata.get("community_id", ""),
                        "title": metadata.get("title", ""),
                        "summary": r.content or "",
                        "rating": metadata.get("rating", 5),
                        "findings": [],
                    })
            except Exception as e:
                logger.warning("Vector search for community reports failed: %s", e)

        return reports

    # ------------------------------------------------------------------
    # LLM 调用
    # ------------------------------------------------------------------

    async def _call_llm(self, prompt: str, max_tokens: int = 2000) -> str:
        """调用 LLM API。"""
        if self.llm_client is None:
            raise RuntimeError("LLM client not initialized")

        from config.settings import settings

        response = await self.llm_client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个学术研究分析专家，擅长基于社区报告进行综合性分析。"
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


class DRIFTSearchService:
    """DRIFT (Dynamic Retrieval of Information via Fusion and Transformation) 搜索。

    结合 Local Search 的实体细节和 Global Search 的社区报告背景。
    流程:
    1. Local Search 找到初始实体 + 邻居
    2. 扩展找到实体所属的社区报告
    3. 合并实体上下文和社区报告送入 LLM
    """

    def __init__(
        self,
        llm_client=None,
        vector_store=None,
        embedding_client=None,
        max_entities: int = 5,
        max_communities: int = 3,
    ):
        self.llm_client = llm_client
        self.vector_store = vector_store
        self.embedding_client = embedding_client
        self.max_entities = max_entities
        self.max_communities = max_communities

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def drift_search(
        self,
        query: str,
        local_context: Optional[List[UnifiedSearchResult]] = None,
        graph_context: Optional[Dict] = None,
    ) -> List[UnifiedSearchResult]:
        """执行 DRIFT 混合搜索。

        Args:
            query: 用户问题
            local_context: Local Search 已获取的实体/文档上下文
            graph_context: 图检索获取的实体/关系数据

        Returns:
            UnifiedSearchResult 列表
        """
        # 1. 收集实体信息
        entities = await self._extract_entities_from_context(
            local_context, graph_context
        )

        # 2. 找到这些实体所属的社区
        community_reports = await self._find_entity_communities(entities)

        # 3. 合并上下文：实体细节 + 社区报告
        if community_reports:
            enriched = await self._enrich_with_community_reports(
                query, local_context or [], community_reports
            )
            return [enriched]

        # Fallback: 有实体无社区
        if local_context:
            return local_context

        return [UnifiedSearchResult(
            content="未找到匹配的实体和社区报告。",
            source_type="drift_search",
            score=0.0,
            metadata={"mode": "drift_search"},
        )]

    # ------------------------------------------------------------------
    # 实体 + 社区发现
    # ------------------------------------------------------------------

    async def _extract_entities_from_context(
        self,
        local_context: Optional[List[UnifiedSearchResult]],
        graph_context: Optional[Dict],
    ) -> List[Dict]:
        """从 local/graph context 中提取实体列表。"""
        entities: List[Dict] = []

        if graph_context:
            nodes = graph_context.get("nodes", []) or graph_context.get("entities", [])
            for node in nodes[:self.max_entities]:
                entities.append({
                    "name": node.get("name") or node.get("entity_id") or "",
                    "entity_id": node.get("entity_id") or "",
                    "entity_type": node.get("entity_type") or node.get("type") or "other",
                    "description": (
                        node.get("properties", {}).get("description", "")
                        if isinstance(node.get("properties"), dict)
                        else ""
                    ),
                })

        return entities

    async def _find_entity_communities(
        self, entities: List[Dict]
    ) -> List[Dict]:
        """找到实体所属的社区报告。"""
        # 从 vector store 中搜索实体名称相关的社区报告
        reports: List[Dict] = []
        seen_ids: set = set()

        if self.vector_store and self.embedding_client:
            for entity in entities[:3]:  # 只搜前几个实体
                entity_name = entity.get("name", "")
                if not entity_name:
                    continue
                try:
                    embedding = await self.embedding_client.embed_documents([entity_name])
                    results = await self.vector_store.search(
                        query_embedding=embedding[0],
                        top_k=2,
                        filters={"source": "community_report"},
                    )
                    for r in results:
                        cid = r.metadata.get("community_id", "") if r.metadata else ""
                        if cid and cid not in seen_ids:
                            seen_ids.add(cid)
                            reports.append({
                                "community_id": cid,
                                "title": r.metadata.get("title", "") if r.metadata else "",
                                "summary": r.content or "",
                                "rating": r.metadata.get("rating", 5) if r.metadata else 5,
                            })
                except Exception:
                    pass

        return reports[:self.max_communities]

    async def _enrich_with_community_reports(
        self,
        query: str,
        local_context: List[UnifiedSearchResult],
        community_reports: List[Dict],
    ) -> UnifiedSearchResult:
        """将社区报告与局部上下文合并，用 LLM 生成综合答案。"""
        # 构建局部上下文文本
        local_texts: List[str] = []
        for ctx in local_context[:5]:
            label = ctx.source_type or "document"
            local_texts.append(f"[{label}]\n{ctx.content[:800]}")

        # 构建社区报告文本
        community_texts: List[str] = []
        for r in community_reports:
            community_texts.append(
                f"[社区: {r.get('title', '')}]\n{r.get('summary', '')[:500]}"
            )

        local_block = "\n\n---\n\n".join(local_texts) if local_texts else "(无)"
        community_block = "\n\n---\n\n".join(community_texts) if community_texts else "(无)"

        if self.llm_client:
            prompt = (
                f"你是一个学术研究分析专家。请综合以下信息回答用户问题。\n\n"
                f"用户问题: {query}\n\n"
                f"=== 局部实体/文档上下文 ===\n{local_block}\n\n"
                f"=== 所属研究社区背景 ===\n{community_block}\n\n"
                f"请结合具体的实体细节和广度社区背景，给出一个既有细节又具全局视角的综合答案。"
                f"用 2-4 段话组织。"
            )
            try:
                from config.settings import settings
                response = await self.llm_client.chat.completions.create(
                    model=settings.LLM_MODEL,
                    messages=[
                        {"role": "system",
                         "content": "你是一个学术研究分析专家，擅长综合局部细节和全局背景进行分析。"},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3,
                    max_tokens=2000,
                )
                content = response.choices[0].message.content
            except Exception:
                content = f"{local_block}\n\n[社区背景]\n{community_block}"
        else:
            content = f"{local_block}\n\n[社区背景]\n{community_block}"

        return UnifiedSearchResult(
            content=content,
            source_type="drift_search",
            score=0.9,
            metadata={
                "mode": "drift_search",
                "entities": len(local_texts),
                "communities": len(community_reports),
            },
        )
