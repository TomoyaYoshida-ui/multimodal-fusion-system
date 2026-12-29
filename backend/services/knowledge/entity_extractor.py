"""
实体抽取服务
使用 LLM 从文本中抽取实体（人名、地名、机构等）
"""

import json
import re
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel

from config.settings import settings

from .entity_filters import is_low_quality_entity_name


class Entity(BaseModel):
    """实体数据模型"""

    entity_id: str
    name: str
    entity_type: str  # person, organization, location, concept, event, etc.
    file_id: str
    properties: Dict[str, Any] = {}


class EntityExtractor:
    """
    实体抽取器
    使用 LLM 从文本中抽取命名实体
    """

    # 支持的实体类型
    ENTITY_TYPES = [
        "person",  # 人名
        "organization",  # 机构/组织
        "location",  # 地点
        "concept",  # 概念/术语
        "event",  # 事件
        "time",  # 时间
        "product",  # 产品
        "paper",  # 学术论文
        "other",  # 其他
    ]

    # 实体抽取 Prompt 模板
    EXTRACTION_PROMPT = """你是一个专业的命名实体识别专家。请从以下文本中抽取所有重要的命名实体。

支持的实体类型：
- person: 人名（如：张三、李四、马云）
- organization: 机构/组织（如：阿里巴巴、清华大学、国务院）
- location: 地点（如：北京、上海、中国）
- concept: 概念/术语（如：人工智能、机器学习、深度学习）
- event: 事件（如：世界杯、双十一、春节）
- time: 时间（如：2024年、上个月、明天）
- product: 产品（如：iPhone、ChatGPT、微信）
- paper: 学术论文（如：Lewis et al. 2020、RAPTOR、STAR、GraphRAG）
- other: 其他重要实体

请以 JSON 格式输出抽取结果，格式如下：
```json
{{
  "entities": [
    {{"name": "实体名称", "type": "实体类型", "description": "简短描述（可选）"}}
  ]
}}
```

注意：
1. 只抽取文本中明确提到的实体
2. 实体名称应该是原文中的表述
3. 每个实体只出现一次（去重）
4. 忽略过于通用的词汇（如 QA、AI、data、method 等单独出现时）
5. 不要抽取 2-5 个字母的未知缩写（如 DKB、ACL），除非是 BERT/GPT/RAG 等公认方法名
6. 学术论文场景：不要抽取 References/参考文献中的作者名单
7. 优先抽取方法名、模型名、数据集、机构等多词专有名词

文本内容：
{text}

请输出 JSON 格式的实体列表："""

    BODY_ENTITY_TYPES = frozenset({"concept", "organization", "product"})

    BODY_EXTRACTION_PROMPT = """你是学术论文正文知识抽取专家。请从以下**正文**（非参考文献）中抽取方法与机构类实体。

只允许以下类型：
- concept: 方法名、模型名、框架名、任务名（如 FLARE、GraphRAG、Retrieval-Augmented Generation）
- organization: 机构/公司/实验室（如 Microsoft、OpenAI）
- product: 具体产品或系统名（如 ChatGPT）

禁止抽取：
- person / 作者人名
- paper / Author et al. YYYY 格式的论文引用
- 2-5 字母未知缩写（DKB、ACL 等）
- 过于通用的词（data、method、system 等）

输出 JSON：
```json
{{
  "entities": [
    {{"name": "实体名称", "type": "concept|organization|product", "description": "简短描述"}}
  ]
}}
```

文本内容：
{text}

请输出 JSON："""

    def __init__(self, llm_client=None):
        """
        初始化实体抽取器

        Args:
            llm_client: LLM 客户端，如果为 None 则使用默认配置
        """
        self.llm_client = llm_client
        self._init_llm_client()

    def _init_llm_client(self):
        """初始化 LLM 客户端"""
        if self.llm_client is None:
            # 使用 OpenAI 兼容的 API 客户端
            try:
                from openai import AsyncOpenAI

                self.llm_client = AsyncOpenAI(
                    api_key=settings.LLM_API_KEY, base_url=settings.LLM_API_URL
                )
            except ImportError:
                # 如果没有安装 openai，使用简单的 HTTP 客户端
                self.llm_client = None

    async def extract_entities(
        self, text: str, file_id: str, max_text_length: int = 4000, use_llm: bool = True
    ) -> List[Entity]:
        """
        从文本中抽取实体（支持 Gleanings 多轮补充）

        Args:
            text: 输入文本
            file_id: 来源文件ID
            max_text_length: 单次最大文本长度
            use_llm: 是否使用 LLM

        Returns:
            抽取的实体列表
        """
        if not text or not text.strip():
            return []

        # 使用 overlap 分块策略，替代简单截断
        chunks = self._split_text_with_overlap(text, chunk_size=max_text_length, overlap=200)
        all_entities: List[Dict[str, Any]] = []

        # 尝试加载调优后的 prompt
        prompt_template = self._load_tuned_prompt("entity_extraction.txt") or self.EXTRACTION_PROMPT

        for chunk in chunks:
            prompt = prompt_template.replace("{text}", chunk)
            try:
                if use_llm:
                    chunk_entities = await self._extract_with_gleanings(chunk, file_id, prompt)
                else:
                    chunk_entities = self._rule_based_extraction(chunk)
            except Exception:
                chunk_entities = self._rule_based_extraction(chunk)

            all_entities.extend(chunk_entities)

        # 跨 chunk 去重
        seen_names: set[str] = set()
        entities: List[Entity] = []

        for entity_data in all_entities:
            name = entity_data.get("name", "").strip()
            entity_type = entity_data.get("type", "other").lower()

            if not name or name in seen_names:
                continue
            if is_low_quality_entity_name(name, entity_type):
                continue
            seen_names.add(name)
            if entity_type not in self.ENTITY_TYPES:
                entity_type = "other"

            entities.append(
                Entity(
                    entity_id=str(uuid4()),
                    name=name,
                    entity_type=entity_type,
                    file_id=file_id,
                    properties={
                        "description": entity_data.get("description", ""),
                        "source": "llm_extraction",
                        **(
                            {"paper_key": entity_data.get("paper_key")}
                            if entity_data.get("paper_key")
                            else {}
                        ),
                    },
                )
            )

        return entities

    async def _extract_with_gleanings(
        self, text: str, file_id: str, base_prompt: str, max_gleanings: int = 3
    ) -> List[Dict[str, Any]]:
        """
        带 Gleanings 的实体抽取（参考 Microsoft GraphRAG）
        
        第一轮：正常抽取
        后续轮：列出已抽取实体，让 LLM 检查遗漏
        """
        all_entities: List[Dict[str, Any]] = []

        for round_num in range(max_gleanings + 1):
            if round_num == 0:
                prompt = base_prompt
            else:
                # gleaning prompt: 列出已有实体，要求补充遗漏
                already_found = json.dumps(
                    [{"name": e["name"], "type": e["type"]} for e in all_entities],
                    ensure_ascii=False,
                )
                prompt = base_prompt + (
                    f"\n\n=== 补充抽取 ===\n"
                    f"以上文本中，以下实体已被识别：\n{already_found}\n"
                    f"请检查是否还有遗漏的重要实体（特别是被引用论文、方法名、数据集、评估指标等），"
                    f"如有遗漏请补充输出。如果没有遗漏，请输出空列表：{{\"entities\": []}}\n"
                )

            try:
                response_text = await self._call_llm(prompt)
                entities_data = self._parse_response(response_text)
            except Exception:
                if round_num == 0:
                    return self._rule_based_extraction(text)
                break  # gleaning 轮失败则停止

            if not entities_data:
                break  # 没有新实体，停止 gleaning

            # 过滤已存在的实体
            existing_names = {e["name"] for e in all_entities}
            new_entities = [e for e in entities_data if e.get("name") not in existing_names]
            if not new_entities:
                break

            all_entities.extend(new_entities)

        return all_entities

    @staticmethod
    def _split_text_with_overlap(text: str, chunk_size: int = 4000, overlap: int = 200) -> List[str]:
        """将长文本按指定大小和重叠切分为多个块。"""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - overlap  # 重叠区域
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

    async def extract_body_entities(
        self,
        text: str,
        file_id: str,
        max_text_length: int = 6000,
        use_llm: bool = True,
    ) -> List[Entity]:
        """从论文正文抽取 concept / organization / product（不含 person / 引用）。"""
        from .paper_citation_utils import ET_AL_YEAR_RE

        if not text or not text.strip():
            return []

        if len(text) > max_text_length:
            text = text[:max_text_length] + "..."

        entities_data: List[Dict[str, Any]] = []
        try:
            if use_llm:
                prompt = self.BODY_EXTRACTION_PROMPT.replace("{text}", text)
                response_text = await self._call_llm(prompt)
                entities_data = self._parse_response(response_text)
        except Exception:
            entities_data = []

        entities: List[Entity] = []
        seen_names: set[str] = set()

        for entity_data in entities_data:
            name = entity_data.get("name", "").strip()
            entity_type = entity_data.get("type", "concept").lower()

            if not name or name in seen_names:
                continue
            if entity_type not in self.BODY_ENTITY_TYPES:
                continue
            if ET_AL_YEAR_RE.search(name):
                continue
            if is_low_quality_entity_name(name, entity_type):
                continue
            seen_names.add(name)

            entities.append(
                Entity(
                    entity_id=str(uuid4()),
                    name=name,
                    entity_type=entity_type,
                    file_id=file_id,
                    properties={
                        "description": entity_data.get("description", ""),
                        "source": "body_extraction",
                    },
                )
            )

        return entities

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
                    {"role": "system", "content": "你是一个专业的命名实体识别专家。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,  # 低温度以获得更稳定的输出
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
            实体数据列表
        """
        # 尝试提取 JSON 块
        json_match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # 尝试直接解析整个响应
            json_str = response_text

        try:
            data = json.loads(json_str)
            if isinstance(data, dict) and "entities" in data:
                return data["entities"]
            elif isinstance(data, list):
                return data
            else:
                return []
        except json.JSONDecodeError:
            # JSON 解析失败，返回空列表
            return []

    def _rule_based_extraction(self, text: str) -> List[Dict[str, Any]]:
        """
        基于规则的实体抽取（后备方案）
        使用简单的正则表达式和模式匹配

        Args:
            text: 输入文本

        Returns:
            实体数据列表
        """
        entities = []
        seen_names = set()

        def add_entity(name: str, entity_type: str, desc: str = "通过规则抽取"):
            name = name.strip()
            if (
                name
                and name not in seen_names
                and len(name) >= 2
                and not is_low_quality_entity_name(name, entity_type)
            ):
                seen_names.add(name)
                entities.append(
                    {"name": name, "type": entity_type, "description": desc}
                )

        # 中文人名模式（简化版）
        # 常见姓氏 + 1-2个字
        chinese_surnames = (
            "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜"
        )
        name_pattern = (
            f"[{chinese_surnames}][\\u4e00-\\u9fa5]{{1,2}}"
            r"(?=$|[\s，。！？,.!?、；;：:（）()\[\]{}“”‘’\"'在是和与及的了到为把被于对向从给跟让将])"
        )

        for match in re.finditer(name_pattern, text):
            add_entity(match.group(), "person")

        # 机构名称模式（以"公司"、"大学"、"研究院"等结尾）
        org_suffixes = [
            "公司",
            "集团",
            "大学",
            "学院",
            "研究院",
            "研究所",
            "中心",
            "协会",
            "委员会",
            "医院",
            "银行",
        ]
        for suffix in org_suffixes:
            pattern = f"[\\u4e00-\\u9fa5]{{2,10}}{suffix}"
            for match in re.finditer(pattern, text):
                add_entity(match.group(), "organization")

        # 地点模式（以"省"、"市"、"区"、"县"等结尾）
        loc_suffixes = ["省", "市", "区", "县", "镇", "村", "街道", "路", "国"]
        for suffix in loc_suffixes:
            pattern = f"[\\u4e00-\\u9fa5]{{2,6}}{suffix}"
            for match in re.finditer(pattern, text):
                add_entity(match.group(), "location")

        # 英文/混合术语（支持紧贴中文的情况，如“Logistic回归”）
        mixed_term_pattern = r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9+\-]{1,40}[\u4e00-\u9fa5]{1,12}(?![A-Za-z0-9])"
        for match in re.finditer(mixed_term_pattern, text):
            name = match.group().strip()
            if len(name) >= 3:
                add_entity(name, "concept", "英文-中文混合术语")

        # 英文专有名词（首字母大写的单词序列，避免 \b 在中文环境下失效）
        proper_noun_pattern = (
            r"(?<![A-Za-z0-9])[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?![A-Za-z0-9])"
        )
        for match in re.finditer(proper_noun_pattern, text):
            name = match.group().strip()
            if len(name) > 3:
                add_entity(name, "concept", "英文专有名词")

        # 中文专业术语（带有"技术"、"系统"、"方法"等后缀）
        tech_suffixes = [
            "技术",
            "系统",
            "方法",
            "算法",
            "模型",
            "理论",
            "检测",
            "分析",
            "诊断",
            "治疗",
            "回归",
        ]
        for suffix in tech_suffixes:
            pattern = f"[\\u4e00-\\u9fa5]{{2,8}}{suffix}"
            for match in re.finditer(pattern, text):
                add_entity(match.group(), "concept")

        # 学术论文 Author et al. YYYY
        from .paper_citation_utils import rule_extract_papers_from_text

        for paper in rule_extract_papers_from_text(text):
            add_entity(paper["name"], "paper", paper.get("description", "规则抽取论文"))

        return entities

    def extract_entities_sync(
        self, text: str, file_id: str, max_text_length: int = 4000
    ) -> List[Entity]:
        """
        同步版本的实体抽取（用于测试）

        Args:
            text: 输入文本
            file_id: 来源文件ID
            max_text_length: 最大文本长度

        Returns:
            抽取的实体列表
        """
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self.extract_entities(text, file_id, max_text_length)
        )
