"""
领域 Prompt 自调优服务 (Auto-tuning)

参考 Microsoft GraphRAG 的 auto-tuning 机制：
- 采样代表性文档
- 用 LLM 分析领域高频的实体类型和关系类型
- 自动生成领域特定的 few-shot 示例
- 输出调优后的 prompt 模板文件

设计原则：
- 不阻塞主流程，作为离线预处理步骤
- 调优结果可缓存，仅文档分布变化时重新调优
- 支持人工审核和微调调优结果
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# prompts 目录路径
PROMPTS_DIR = Path(__file__).parent / "prompts"


class PromptTuner:
    """
    领域 Prompt 自调优器

    工作流程：
    1. 采样代表性文档片段
    2. 让 LLM 分析文档中的实体/关系特征
    3. 生成领域特定的 entity_types、relation_types 和 few-shot 示例
    4. 拼装调优后的 prompt 文件
    """

    # === 分析文档领域的 prompt ===
    DOMAIN_ANALYSIS_PROMPT = """你是一个学术论文知识工程的领域专家。请分析以下论文片段，总结该学术领域的特征。

论文样本：
{samples}

请分析并输出以下内容的 JSON：
```json
{{
  "domain_name": "领域名称（如 NLP, Computer Vision, 生物医学 等）",
  "common_entity_types": [
    {{"type": "实体类型名", "description": "该类型在领域中的含义", "priority": "high/medium/low"}}
  ],
  "common_relation_types": [
    {{"type": "关系类型名", "description": "该关系在领域中的含义", "direction_example": "A -> B 示例"}}
  ],
  "key_terminology": ["领域高频术语1", "术语2", ...],
  "recommended_filters": ["应过滤的通用词或模式"]
}}
```"""

    # === 生成 few-shot 示例的 prompt ===
    FEWSHOT_GENERATION_PROMPT = """你是一个学术论文实体关系抽取专家。基于给定的领域特征和论文片段，生成 few-shot 示例。

领域信息：
{domain_info}

论文片段：
{samples}

请从以上片段中，人工标注 3-5 个高质量的实体抽取示例（每个示例展示正确的实体识别和分类），格式如下：
```json
{{
  "entity_examples": [
    {{
      "text": "原始文本片段（1-3句话）",
      "entities": [
        {{"name": "实体名", "type": "类型", "description": "为什么这样分类"}}
      ]
    }}
  ],
  "relation_examples": [
    {{
      "text": "原始文本片段（1-3句话）",
      "entities": ["实体1", "实体2", ...],
      "relations": [
        {{"source": "实体1", "target": "实体2", "type": "关系类型", "rationale": "判断依据"}}
      ]
    }}
  ]
}}
```"""

    def __init__(self, llm_client):
        """
        Args:
            llm_client: LLM 客户端实例（需支持 chat 方法）
        """
        self.llm_client = llm_client
        PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

    async def tune(
        self, sample_texts: List[str], domain_hint: Optional[str] = None
    ) -> Dict[str, str]:
        """
        执行完整的 prompt 调优流程。

        Args:
            sample_texts: 采样文本列表（建议 5-10 个代表性文档片段）
            domain_hint: 领域提示（如 "NLP"、"生物医学"），可选

        Returns:
            {
                "entity_extraction": "调优后的实体抽取 prompt",
                "relation_extraction": "调优后的关系抽取 prompt",
                "community_report": "调优后的社区报告 prompt",
                "domain_info": {...}  # 分析出的领域特征
            }
        """
        logger.info(f"Starting prompt auto-tuning with {len(sample_texts)} samples")

        # Step 1: 分析领域特征
        domain_info = await self._analyze_domain(sample_texts, domain_hint)
        logger.info(f"Domain analysis complete: {domain_info.get('domain_name')}")

        # Step 2: 生成 few-shot 示例
        fewshot_data = await self._generate_fewshot(sample_texts, domain_info)
        logger.info(
            f"Few-shot generation complete: "
            f"{len(fewshot_data.get('entity_examples', []))} entity examples, "
            f"{len(fewshot_data.get('relation_examples', []))} relation examples"
        )

        # Step 3: 拼装并保存各 prompt
        entity_prompt = self._build_entity_extraction_prompt(domain_info, fewshot_data)
        relation_prompt = self._build_relation_extraction_prompt(domain_info, fewshot_data)
        community_prompt = self._build_community_report_prompt(domain_info)

        self._save_prompt("entity_extraction.txt", entity_prompt)
        self._save_prompt("relation_extraction.txt", relation_prompt)
        self._save_prompt("community_report.txt", community_prompt)

        logger.info("Prompt tuning complete. Saved to prompts/ directory.")

        return {
            "entity_extraction": entity_prompt,
            "relation_extraction": relation_prompt,
            "community_report": community_prompt,
            "domain_info": domain_info,
        }

    async def _analyze_domain(
        self, sample_texts: List[str], domain_hint: Optional[str]
    ) -> Dict[str, Any]:
        """分析文档领域特征"""
        # 截断每个样本到 2000 字符
        truncated = [t[:2000] for t in sample_texts]
        samples_text = "\n\n---\n\n".join(
            f"[样本 {i+1}]\n{t}" for i, t in enumerate(truncated)
        )

        prompt = self.DOMAIN_ANALYSIS_PROMPT.format(samples=samples_text)
        if domain_hint:
            prompt = f"提示：这是一个 {domain_hint} 领域的论文。\n\n{prompt}"

        try:
            response = await self.llm_client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个学术论文知识工程的领域分析专家。请严格按JSON格式输出。",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            domain_info = self._parse_json_response(response)
            if not domain_info:
                domain_info = self._default_domain_info()
            return domain_info
        except Exception as e:
            logger.warning(f"Domain analysis failed: {e}, using defaults")
            return self._default_domain_info()

    async def _generate_fewshot(
        self, sample_texts: List[str], domain_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """生成 few-shot 示例"""
        truncated = [t[:1500] for t in sample_texts[:5]]
        samples_text = "\n\n---\n\n".join(
            f"[片段 {i+1}]\n{t}" for i, t in enumerate(truncated)
        )

        prompt = self.FEWSHOT_GENERATION_PROMPT.format(
            domain_info=json.dumps(domain_info, ensure_ascii=False, indent=2),
            samples=samples_text,
        )

        try:
            response = await self.llm_client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个学术论文知识图谱标注专家。请严格按JSON格式输出高质量的few-shot标注。",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            fewshot_data = self._parse_json_response(response)
            if not fewshot_data:
                fewshot_data = {}
            return fewshot_data
        except Exception as e:
            logger.warning(f"Few-shot generation failed: {e}, using empty examples")
            return {}

    def _build_entity_extraction_prompt(
        self, domain_info: Dict[str, Any], fewshot_data: Dict[str, Any]
    ) -> str:
        """构建调优后的实体抽取 prompt"""
        # 构建实体类型描述
        entity_types = domain_info.get("common_entity_types", [])
        types_text = "\n".join(
            f"- {t['type']}: {t.get('description', t['type'])}"
            for t in entity_types[:12]
        )
        if not types_text:
            types_text = (
                "- concept: 方法名、模型名、框架名、技术术语\n"
                "- organization: 机构/公司/实验室\n"
                "- paper: 学术论文 (Author et al. YYYY)\n"
                "- person: 研究者\n"
                "- product: 具体产品或系统\n"
                "- other: 其他重要实体"
            )

        # 构建 few-shot 示例
        fewshot_text = ""
        examples = fewshot_data.get("entity_examples", [])
        if examples:
            fewshot_text = "\n\nFew-shot 示例：\n"
            for i, ex in enumerate(examples[:4]):
                ents = ex.get("entities", [])
                entities_json = json.dumps(
                    [
                        {
                            "name": e["name"],
                            "type": e["type"],
                            "description": e.get("description", ""),
                        }
                        for e in ents
                    ],
                    ensure_ascii=False,
                )
                fewshot_text += (
                    f"\n示例 {i+1}:\n文本: {ex['text']}\n输出: {entities_json}\n"
                )

        # 过滤建议
        filters = domain_info.get("recommended_filters", [])
        filter_text = ""
        if filters:
            filter_text = "\n".join(f"- {f}" for f in filters)
            filter_text = f"\n\n额外过滤规则：\n{filter_text}"

        prompt = f"""你是一个学术论文领域的命名实体识别专家。请从以下文本中抽取所有重要的命名实体。

支持的实体类型：
{types_text}

请以 JSON 格式输出抽取结果：
```json
{{{{
  "entities": [
    {{{{ "name": "实体名称", "type": "实体类型", "description": "简短描述" }}}}
  ]
}}}}
```

注意：
1. 只抽取文本中明确提到的实体
2. 实体名称使用原文表述
3. 每个实体只出现一次
4. 忽略过于通用的词汇
5. 优先抽取方法名、模型名、数据集、机构等多词专有名词
{fewshot_text}{filter_text}

文本内容：
{{text}}

请输出 JSON 格式的实体列表："""
        return prompt

    def _build_relation_extraction_prompt(
        self, domain_info: Dict[str, Any], fewshot_data: Dict[str, Any]
    ) -> str:
        """构建调优后的关系抽取 prompt"""
        # 构建关系类型描述
        relation_types = domain_info.get("common_relation_types", [])
        types_text = "\n".join(
            f"- {r['type']}: {r.get('description', r['type'])} (如: {r.get('direction_example', '')})"
            for r in relation_types[:14]
        )
        if not types_text:
            types_text = (
                "- cites: 学术引用\n- uses: 使用方法/工具\n"
                "- proposes: 提出/引入\n- compares_with: 对比\n"
                "- improves: 改进/扩展\n- related_to: 相关"
            )

        # 构建 few-shot 示例
        fewshot_text = ""
        examples = fewshot_data.get("relation_examples", [])
        if examples:
            fewshot_text = "\n\nFew-shot 示例：\n"
            for i, ex in enumerate(examples[:4]):
                rels = ex.get("relations", [])
                rels_json = json.dumps(
                    [
                        {
                            "source": r["source"],
                            "target": r["target"],
                            "type": r["type"],
                            "description": r.get("rationale", ""),
                        }
                        for r in rels
                    ],
                    ensure_ascii=False,
                )
                fewshot_text += (
                    f"\n示例 {i+1}:\n"
                    f"文本: {ex['text']}\n"
                    f"实体: {ex.get('entities', [])}\n"
                    f"输出: {rels_json}\n"
                )

        prompt = f"""你是一个学术论文关系抽取专家。请根据以下文本和已识别的实体，抽取实体之间的关系。

支持的关系类型：
{types_text}

已识别的实体：
{{entities_text}}

请以 JSON 格式输出：
```json
{{{{
  "relations": [
    {{{{"source": "源实体名称", "target": "目标实体名称", "type": "关系类型", "description": "关系描述"}}}}
  ]
}}}}
```

注意：
1. 只抽取文本中明确表达的关系
2. source 和 target 必须是已列出的实体名称
3. 关系应有明确的方向性
4. 避免抽取过于模糊的关系
{fewshot_text}

文本内容：
{{text}}

请输出 JSON 格式的关系列表："""
        return prompt

    def _build_community_report_prompt(self, domain_info: Dict[str, Any]) -> str:
        """构建调优后的社区报告 prompt"""
        domain_name = domain_info.get("domain_name", "学术研究")

        return f"""你是一个{domain_name}领域的学术研究分析专家。请基于以下社区内的实体和关系，生成一份结构化的社区报告。

社区实体:
{{entity_list}}

社区关系:
{{relationship_list}}

请生成以下 JSON 结构的报告：
```json
{{{{
  "title": "社区主题标题（简洁但具有描述性）",
  "summary": "社区的综合描述，2-3段，涵盖关键实体、关系和发现",
  "rating": 1-10,
  "rating_explanation": "评分理由",
  "findings": [
    {{{{"summary": "关键发现1", "explanation": "详细解释"}}}},
    {{{{"summary": "关键发现2", "explanation": "详细解释"}}}}
  ]
}}}}
```

注意：
1. title 应反映社区的核心主题
2. summary 应综合社区内实体和关系的整体图景
3. rating 基于社区的规模、内部密度和主题一致性
4. findings 应列出 2-5 个关键洞察"""

    def _save_prompt(self, filename: str, content: str):
        """保存 prompt 到文件"""
        filepath = PROMPTS_DIR / filename
        filepath.write_text(content, encoding="utf-8")
        logger.info(f"Saved prompt: {filepath}")

    def load_prompt(self, filename: str) -> Optional[str]:
        """加载已调优的 prompt 文件"""
        filepath = PROMPTS_DIR / filename
        if filepath.exists():
            return filepath.read_text(encoding="utf-8")
        return None

    @staticmethod
    def _parse_json_response(response_text: str) -> Optional[Dict[str, Any]]:
        """从 LLM 响应中解析 JSON"""
        import re

        if not response_text:
            return None
        # 尝试提取 JSON 块
        json_match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        json_str = json_match.group(1) if json_match else response_text
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            # 尝试修复常见问题
            try:
                # 去掉可能的尾部逗号
                cleaned = re.sub(r",\s*}", "}", json_str)
                cleaned = re.sub(r",\s*]", "]", cleaned)
                return json.loads(cleaned)
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON response")
                return None

    @staticmethod
    def _default_domain_info() -> Dict[str, Any]:
        """默认的学术论文领域特征（fallback）"""
        return {
            "domain_name": "学术论文",
            "common_entity_types": [
                {"type": "concept", "description": "方法名、模型名、框架名、技术术语", "priority": "high"},
                {"type": "organization", "description": "大学、研究所、公司等机构", "priority": "high"},
                {"type": "paper", "description": "被引用的学术论文 (Author et al. YYYY)", "priority": "high"},
                {"type": "product", "description": "具体产品或系统名", "priority": "medium"},
                {"type": "dataset", "description": "数据集或基准", "priority": "medium"},
                {"type": "metric", "description": "评估指标", "priority": "low"},
                {"type": "other", "description": "其他重要实体", "priority": "low"},
            ],
            "common_relation_types": [
                {"type": "cites", "description": "引用", "direction_example": "论文A cites 论文B"},
                {"type": "uses", "description": "使用/采用", "direction_example": "模型A uses 数据集B"},
                {"type": "proposes", "description": "提出/引入", "direction_example": "论文A proposes 方法B"},
                {"type": "improves", "description": "改进/扩展", "direction_example": "方法A improves 方法B"},
                {"type": "compares_with", "description": "对比/比较", "direction_example": "方法A compares_with 方法B"},
                {"type": "part_of", "description": "组成部分", "direction_example": "模块A part_of 系统B"},
                {"type": "related_to", "description": "相关", "direction_example": "实体A related_to 实体B"},
            ],
            "key_terminology": [],
            "recommended_filters": [
                "过滤通用词: approach, method, result, data, system, model (单独出现时)",
                "过滤 2-4 字母未知缩写",
                "过滤 References 章节作者名单",
            ],
        }


async def tune_prompts_for_project(
    llm_client, sample_texts: List[str], domain_hint: Optional[str] = None
) -> Dict[str, str]:
    """
    便捷函数：为项目执行 prompt 自调优

    Args:
        llm_client: LLM 客户端
        sample_texts: 采样文本
        domain_hint: 领域提示

    Returns:
        调优结果字典
    """
    tuner = PromptTuner(llm_client)
    return await tuner.tune(sample_texts, domain_hint)
