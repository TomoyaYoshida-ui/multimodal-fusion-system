"""
实体摘要服务 (Entity Summarization)

参考 Microsoft GraphRAG 设计：将同一实体在不同 chunk 中的碎片描述合并为统一摘要。
这一步占索引成本的 ~75%，但对社区报告质量和检索精度至关重要。

工作流程：
1. 扫描 Neo4j，按 name_norm 或 paper_key 分组找出重复实体
2. 收集每组实体的所有 description 字段
3. 调用 LLM 将这些碎片描述合并为连贯摘要
4. 将摘要写回 Neo4j 实体的 summary 属性
"""

import json
import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

# 实体摘要 Prompt
SUMMARY_PROMPT = """你是一个学术论文知识图谱的实体摘要专家。请将以下关于同一实体的多条碎片描述合并为一段连贯的摘要。

实体名称: {entity_name}
实体类型: {entity_type}

各来源对该实体的描述:
{descriptions}

请生成 JSON 格式的输出：
```json
{{
  "summary": "一段连贯的实体描述，2-4句话，综合所有碎片信息",
  "key_attributes": ["关键属性1", "关键属性2", ...],
  "category": "实体的高层分类"
}}
```

注意：
1. 去除重复信息
2. 如果不同的描述有冲突，以出现次数多的为准
3. 保持学术化的描述风格"""


class EntitySummarizer:
    """
    实体摘要生成器

    将同一实体在多个 chunk 中的碎片描述合并为统一的摘要文本。
    """

    def __init__(self, llm_client):
        """
        Args:
            llm_client: LLM 客户端（需支持 chat 方法）
        """
        self.llm_client = llm_client

    async def summarize_duplicate_entities(
        self, graph_client, entity_type: Optional[str] = None, batch_size: int = 10
    ) -> Dict[str, Any]:
        """
        扫描图中重复实体并生成摘要。

        策略：
        - 按 name_norm 或 paper_key 分组
        - 收集每组内的所有 description
        - 用 LLM 合并为摘要

        Args:
            graph_client: 图数据库客户端
            entity_type: 可选，限制处理的实体类型
            batch_size: 每批处理的实体组数

        Returns:
            {"total_groups": N, "summarized": N, "skipped": N}
        """
        # Step 1: 查找需要摘要的实体组
        groups = await self._find_entity_groups(graph_client, entity_type)
        logger.info(f"Found {len(groups)} entity groups needing summarization")

        total_groups = len(groups)
        summarized = 0
        skipped = 0

        # Step 2: 逐组生成摘要
        for i in range(0, len(groups), batch_size):
            batch = groups[i : i + batch_size]
            for group in batch:
                try:
                    summary_data = await self._generate_summary_for_group(
                        group, graph_client
                    )
                    if summary_data:
                        await self._store_summary(group, summary_data, graph_client)
                        summarized += 1
                    else:
                        skipped += 1
                except Exception as e:
                    logger.warning(f"Summary generation failed for group {group.get('name')}: {e}")
                    skipped += 1

        logger.info(f"Entity summarization complete: {summarized} summarized, {skipped} skipped")
        return {"total_groups": total_groups, "summarized": summarized, "skipped": skipped}

    async def _find_entity_groups(
        self, graph_client, entity_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        查找需要摘要的实体组。

        返回结构：
        [
            {
                "name": "归一化名称",
                "entity_type": "类型",
                "entity_ids": ["id1", "id2", ...],
                "descriptions": ["desc1", "desc2", ...]
            }
        ]
        """
        # 如果有 get_duplicate_entity_groups 方法则使用（Neo4j）
        if hasattr(graph_client, "get_duplicate_entity_groups"):
            return await graph_client.get_duplicate_entity_groups(entity_type)

        # MemoryGraphClient fallback
        name_groups: Dict[str, Dict[str, Any]] = {}

        for eid, entity in graph_client.entities.items():
            name = entity.get("name", "")
            name_norm = (name or "").strip().lower()
            if not name_norm:
                continue

            key = name_norm
            if key not in name_groups:
                name_groups[key] = {
                    "name": name,
                    "entity_type": entity.get("type") or entity.get("entity_type") or "unknown",
                    "entity_ids": [],
                    "descriptions": [],
                }
            name_groups[key]["entity_ids"].append(eid)

            props = entity.get("properties") or {}
            desc = props.get("description", "")
            if desc and desc not in name_groups[key]["descriptions"]:
                name_groups[key]["descriptions"].append(desc)

        # 只返回有多个实体的组或至少有一个有效描述的组
        return [
            g for g in name_groups.values()
            if len(g["entity_ids"]) > 1 or (len(g["descriptions"]) == 1)
        ]

    async def _generate_summary_for_group(
        self, group: Dict[str, Any], graph_client
    ) -> Optional[Dict[str, Any]]:
        """为单个实体组生成摘要"""
        descriptions = group.get("descriptions", [])

        # 如果没有碎片描述需要合并，跳过
        if len(descriptions) <= 1:
            # 单描述的情况：直接使用该描述作为 summary
            return {"summary": descriptions[0] if descriptions else ""}

        # 碎片描述去重并拼接
        unique_descs = list(dict.fromkeys(descriptions))
        desc_text = "\n".join(f"- {d}" for d in unique_descs[:20])  # 限制描述数量

        prompt = SUMMARY_PROMPT.format(
            entity_name=group.get("name", "Unknown"),
            entity_type=group.get("entity_type", "unknown"),
            descriptions=desc_text,
        )

        try:
            response = await self.llm_client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个学术论文知识图谱的实体摘要专家。请严格按 JSON 格式输出。",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            summary_data = self._parse_json_response(response)
            return summary_data
        except Exception as e:
            logger.warning(f"LLM summary generation failed: {e}")
            # 降级：直接拼接前几个描述
            return {"summary": "; ".join(unique_descs[:3])}

    async def _store_summary(
        self,
        group: Dict[str, Any],
        summary_data: Dict[str, Any],
        graph_client,
    ):
        """将摘要写回图数据库"""
        summary = summary_data.get("summary", "")
        key_attrs = summary_data.get("key_attributes", [])
        category = summary_data.get("category", "")

        # 更新主要实体（第一个 entity_id）
        entity_ids = group.get("entity_ids", [])
        if not entity_ids:
            return

        primary_id = entity_ids[0]

        # 通过 update_entity 或直接操作
        if hasattr(graph_client, "update_entity"):
            await graph_client.update_entity(
                primary_id,
                properties={
                    "summary": summary,
                    "key_attributes": json.dumps(key_attrs, ensure_ascii=False),
                    "category": category,
                },
            )
        elif hasattr(graph_client, "entities"):
            # MemoryGraphClient
            if primary_id in graph_client.entities:
                entity = graph_client.entities[primary_id]
                props = entity.get("properties") or {}
                props["summary"] = summary
                props["key_attributes"] = json.dumps(key_attrs, ensure_ascii=False)
                props["category"] = category
                entity["properties"] = props

        logger.debug(f"Stored summary for entity: {group.get('name')} ({primary_id})")

    @staticmethod
    def _parse_json_response(response_text: str) -> Optional[Dict[str, Any]]:
        """解析 LLM JSON 响应"""
        import re
        if not response_text:
            return None
        json_match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        json_str = json_match.group(1) if json_match else response_text
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            try:
                cleaned = re.sub(r",\s*}", "}", json_str)
                cleaned = re.sub(r",\s*]", "]", cleaned)
                return json.loads(cleaned)
            except json.JSONDecodeError:
                return None
