"""
Mind Map Service

Generating markdown for mind maps using LLM.
"""

from typing import Optional

from services.llm.client import LLMClient

MINDMAP_SYSTEM_PROMPT = """你是一个专业的思维导图生成助手。你的任务是将用户提供的内容（文本或文档）转化为 Markdown 格式的思维导图。

请遵循以下规则：
1. **结构清晰**：使用 Markdown 的列表语法（- 和缩进）来表示层级关系。
2. **根节点**：第一行必须是思维导图的主题（根节点），使用 `#` 标记。
3. **分支节点**：
   - 一级分支使用 `##` 或 `-`（推荐用 Markdown 列表）。
   - 子分支使用缩进（2个或4个空格）和 `-`。
4. **简洁明了**：节点内容要简练，提取关键词或短语，不要大段文字。
5. **不要代码块**：直接输出 Markdown 内容，**不要**包含 ```markdown ``` 代码块标记。
6. **语言一致**：保持与输入内容相同的语言（如果是中文就用中文）。

示例输出格式：
# 主题
## 分支1
- 子点1
  - 细节A
  - 细节B
- 子点2
## 分支2
- 子点3
"""

MINDMAP_USER_PROMPT_TEMPLATE = """请根据以下内容生成一个思维导图：

{content}

请直接输出 Markdown 格式的思维导图内容。"""


class MindMapService:
    """思维导图生成服务"""

    def __init__(self, llm_client: LLMClient = None):
        self.llm_client = llm_client or LLMClient()

    async def generate_mindmap(self, content: str) -> str:
        """
        生成思维导图 Markdown

        Args:
            content: 需要转换的文本内容

        Returns:
            Markdown 格式的思维导图字符串
        """
        if not content or not content.strip():
            raise ValueError("内容不能为空")

        # 构建 Prompt
        messages = [
            {"role": "system", "content": MINDMAP_SYSTEM_PROMPT},
            {"role": "user", "content": MINDMAP_USER_PROMPT_TEMPLATE.format(content=content)},
        ]

        # 调用 LLM
        response = await self.llm_client.chat(messages)

        # 清洗输出（去除可能的代码块标记）
        return self._clean_markdown(response)

    def _clean_markdown(self, text: str) -> str:
        """清洗 Markdown 输出"""
        # 去除代码块标记
        text = text.replace("```markdown", "").replace("```", "")
        # 去除首尾空白
        return text.strip()


# 单例模式
_mindmap_service: Optional[MindMapService] = None


def get_mindmap_service() -> MindMapService:
    """获取思维导图服务实例"""
    global _mindmap_service
    if _mindmap_service is None:
        _mindmap_service = MindMapService()
    return _mindmap_service
