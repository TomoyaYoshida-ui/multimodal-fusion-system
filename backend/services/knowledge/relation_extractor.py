"""
关系抽取服务
使用 LLM 从文本中抽取实体间的关系
"""

import json
import re
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel

from config.settings import settings

from .entity_extractor import Entity


class Relation(BaseModel):
    """关系数据模型"""

    relation_id: str
    source_id: str  # 源实体ID
    target_id: str  # 目标实体ID
    relation_type: str  # 关系类型
    properties: Dict[str, Any] = {}


class RelationExtractor:
    """
    关系抽取器
    使用 LLM 从文本中抽取实体间的关系
    """

    # 常见关系类型
    RELATION_TYPES = [
        "works_for",  # 工作于
        "located_in",  # 位于
        "belongs_to",  # 属于
        "founded_by",  # 创立于
        "part_of",  # 是...的一部分
        "related_to",  # 相关于
        "cooperates_with",  # 合作
        "competes_with",  # 竞争
        "produces",  # 生产
        "uses",  # 使用
        "manages",  # 管理
        "owns",  # 拥有
        "participates_in",  # 参与
        "causes",  # 导致
        "affects",  # 影响
        "cites",  # 学术论文引用（citing -> cited）
        "other",  # 其他
    ]

    # 关系抽取 Prompt 模板
    EXTRACTION_PROMPT = """你是一个专业的关系抽取专家。请根据以下文本和已识别的实体，抽取实体之间的关系。

已识别的实体：
{entities_text}

支持的关系类型：
- works_for: 工作于（人 -> 组织）
- located_in: 位于（实体 -> 地点）
- belongs_to: 属于（实体 -> 类别/组织）
- founded_by: 创立于（组织 -> 人/时间）
- part_of: 是...的一部分
- related_to: 相关于
- cooperates_with: 合作
- competes_with: 竞争
- produces: 生产
- uses: 使用
- manages: 管理
- owns: 拥有
- participates_in: 参与
- causes: 导致
- affects: 影响
- cites: 引用（论文 -> 被引论文，当前文献引用参考文献）
- other: 其他关系

请以 JSON 格式输出抽取结果，格式如下：
```json
{{
  "relations": [
    {{"source": "源实体名称", "target": "目标实体名称", "type": "关系类型", "description": "关系描述（可选）"}}
  ]
}}
```

注意：
1. 只抽取文本中明确表达的关系
2. source 和 target 必须是上面列出的实体名称
3. 关系应该有明确的方向性
4. 避免抽取过于模糊的关系

文本内容：
{text}

请输出 JSON 格式的关系列表："""

    def __init__(self, llm_client=None):
        """
        初始化关系抽取器

        Args:
            llm_client: LLM 客户端
        """
        self.llm_client = llm_client
        self._init_llm_client()

    def _init_llm_client(self):
        """初始化 LLM 客户端"""
        if self.llm_client is None:
            try:
                from openai import AsyncOpenAI

                self.llm_client = AsyncOpenAI(
                    api_key=settings.LLM_API_KEY, base_url=settings.LLM_API_URL
                )
            except ImportError:
                self.llm_client = None

    async def extract_relations(
        self, text: str, entities: List[Entity], max_text_length: int = 4000
    ) -> List[Relation]:
        """
        从文本中抽取实体间的关系（支持 Gleanings 多轮补充）

        Args:
            text: 输入文本
            entities: 已识别的实体列表
            max_text_length: 最大文本长度

        Returns:
            抽取的关系列表
        """
        if not text or not text.strip() or not entities:
            return []

        # 使用 overlap 分块
        chunks = self._split_text_with_overlap(text, chunk_size=max_text_length, overlap=200)
        all_relations: List[Dict[str, Any]] = []

        # 构建实体名称到ID的映射（含 paper_key 别名）
        entity_name_to_id = {e.name: e.entity_id for e in entities}
        for e in entities:
            pk = (e.properties or {}).get("paper_key")
            if pk:
                entity_name_to_id[pk] = e.entity_id

        # 尝试加载调优后的 prompt
        prompt_template = self._load_tuned_prompt("relation_extraction.txt") or self.EXTRACTION_PROMPT

        for chunk in chunks:
            # 只对包含至少 2 个实体的 chunk 进行关系抽取
            chunk_entity_names = [e.name for e in entities if e.name in chunk]
            if len(chunk_entity_names) < 2:
                continue

            entities_text = "\n".join(
                [f"- {e.name} ({e.entity_type})" for e in entities if e.name in chunk]
            )
            prompt = prompt_template.replace("{entities_text}", entities_text).replace("{text}", chunk)

            try:
                chunk_relations = await self._extract_relations_with_gleanings(
                    chunk, chunk, entities, entity_name_to_id, prompt
                )
                all_relations.extend(chunk_relations)
            except Exception:
                chunk_relations = self._rule_based_extraction(chunk, entities)
                all_relations.extend(chunk_relations)

        # 转换为 Relation 对象并去重
        relations = []
        seen_pairs: set = set()

        for rel_data in all_relations:
            source_name = rel_data.get("source", "").strip()
            target_name = rel_data.get("target", "").strip()
            relation_type = rel_data.get("type", "related_to").lower()

            if source_name not in entity_name_to_id or target_name not in entity_name_to_id:
                continue

            pair_key = (source_name, target_name, relation_type)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            if relation_type not in self.RELATION_TYPES:
                relation_type = "related_to"

            relations.append(
                Relation(
                    relation_id=str(uuid4()),
                    source_id=entity_name_to_id[source_name],
                    target_id=entity_name_to_id[target_name],
                    relation_type=relation_type,
                    properties={
                        "source_name": source_name,
                        "target_name": target_name,
                        "description": rel_data.get("description", ""),
                        "confidence": rel_data.get("confidence", 0.8),
                    },
                )
            )

        return relations

    async def _extract_relations_with_gleanings(
        self,
        text: str,
        chunk: str,
        entities: List[Entity],
        entity_name_to_id: Dict[str, str],
        base_prompt: str,
        max_gleanings: int = 2,
    ) -> List[Dict[str, Any]]:
        """带 Gleanings 的关系抽取"""
        all_rels: List[Dict[str, Any]] = []

        for round_num in range(max_gleanings + 1):
            if round_num == 0:
                prompt = base_prompt
            else:
                already_found = json.dumps(
                    [{"source": r["source"], "target": r["target"], "type": r.get("type")}
                     for r in all_rels],
                    ensure_ascii=False,
                )
                prompt = base_prompt + (
                    f"\n\n=== 补充抽取 ===\n"
                    f"以下关系已被识别：\n{already_found}\n"
                    f"请检查是否还有遗漏的实体间关系（特别是引用关系、使用关系、对比关系等），"
                    f"如有遗漏请补充输出。如果没有遗漏，请输出空列表：{{\"relations\": []}}\n"
                )

            try:
                response_text = await self._call_llm(prompt)
                rels_data = self._parse_response(response_text)
            except Exception:
                if round_num == 0:
                    return self._rule_based_extraction(text, entities)
                break

            if not rels_data:
                break

            existing_pairs = {
                (r["source"], r["target"], r.get("type", "")) for r in all_rels
            }
            new_rels = [
                r for r in rels_data
                if (r.get("source"), r.get("target"), r.get("type", "")) not in existing_pairs
            ]
            if not new_rels:
                break
            all_rels.extend(new_rels)

        return all_rels

    @staticmethod
    def _split_text_with_overlap(text: str, chunk_size: int = 4000, overlap: int = 200) -> List[str]:
        """将长文本按指定大小和重叠切分。"""
        if len(text) <= chunk_size:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - overlap
        return chunks

    @staticmethod
    def _load_tuned_prompt(filename: str) -> Optional[str]:
        """尝试加载调优后的 prompt 文件"""
        try:
            from pathlib import Path
            prompt_path = Path(__file__).parent / "prompts" / filename
            if prompt_path.exists():
                return prompt_path.read_text(encoding="utf-8")
        except Exception:
            pass
        return None

    async def _call_llm(self, prompt: str) -> str:
        """
        调用 LLM API

        Args:
            prompt: 输入提示

        Returns:
            LLM 响应文本
        """
        if self.llm_client is None:
            raise RuntimeError("LLM client not initialized")

        try:
            response = await self.llm_client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业的关系抽取专家。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=2000,
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"LLM API call failed: {str(e)}")

    def _parse_response(self, response_text: str) -> List[Dict[str, Any]]:
        """
        解析 LLM 响应

        Args:
            response_text: LLM 响应文本

        Returns:
            关系数据列表
        """
        # 尝试提取 JSON 块
        json_match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_str = response_text

        try:
            data = json.loads(json_str)
            if isinstance(data, dict) and "relations" in data:
                return data["relations"]
            elif isinstance(data, list):
                return data
            else:
                return []
        except json.JSONDecodeError:
            return []

    def _rule_based_extraction(
        self, text: str, entities: List[Entity]
    ) -> List[Dict[str, Any]]:
        """
        基于规则的关系抽取（后备方案）

        Args:
            text: 输入文本
            entities: 实体列表

        Returns:
            关系数据列表
        """
        relations = []

        # 构建实体类型映射
        entity_by_type: Dict[str, List[Entity]] = {}
        for e in entities:
            if e.entity_type not in entity_by_type:
                entity_by_type[e.entity_type] = []
            entity_by_type[e.entity_type].append(e)

        # 规则1: 人名 + 组织 -> works_for
        persons = entity_by_type.get("person", [])
        orgs = entity_by_type.get("organization", [])

        for person in persons:
            for org in orgs:
                # 检查是否在同一句话中出现
                if self._entities_in_same_sentence(text, person.name, org.name):
                    relations.append(
                        {
                            "source": person.name,
                            "target": org.name,
                            "type": "works_for",
                            "description": "通过规则抽取",
                        }
                    )

        # 规则2: 组织 + 地点 -> located_in
        locations = entity_by_type.get("location", [])

        for org in orgs:
            for loc in locations:
                if self._entities_in_same_sentence(text, org.name, loc.name):
                    relations.append(
                        {
                            "source": org.name,
                            "target": loc.name,
                            "type": "located_in",
                            "description": "通过规则抽取",
                        }
                    )

        # 规则3: 同类型实体 -> related_to
        for entity_type, type_entities in entity_by_type.items():
            if entity_type == "paper":
                continue
            if len(type_entities) >= 2:
                for i, e1 in enumerate(type_entities):
                    for e2 in type_entities[i + 1 :]:
                        if self._entities_in_same_sentence(text, e1.name, e2.name):
                            relations.append(
                                {
                                    "source": e1.name,
                                    "target": e2.name,
                                    "type": "related_to",
                                    "description": "通过规则抽取",
                                }
                            )

        # 规则4: 论文引用 cites
        papers = entity_by_type.get("paper", [])
        for paper in papers:
            for cited in papers:
                if paper.entity_id == cited.entity_id:
                    continue
                if self._entities_in_same_sentence(text, paper.name, cited.name):
                    relations.append(
                        {
                            "source": paper.name,
                            "target": cited.name,
                            "type": "cites",
                            "description": "通过规则抽取论文引用",
                        }
                    )

        return relations

    def _entities_in_same_sentence(self, text: str, entity1: str, entity2: str) -> bool:
        """
        检查两个实体是否在同一句话中

        Args:
            text: 文本
            entity1: 实体1名称
            entity2: 实体2名称

        Returns:
            是否在同一句话中
        """
        # 简单的句子分割
        sentences = re.split(r"[。！？.!?]", text)

        for sentence in sentences:
            if entity1 in sentence and entity2 in sentence:
                return True

        return False

    def extract_relations_sync(
        self, text: str, entities: List[Entity], max_text_length: int = 4000
    ) -> List[Relation]:
        """
        同步版本的关系抽取（用于测试）
        """
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self.extract_relations(text, entities, max_text_length)
        )
