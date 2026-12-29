"""
LLM Client Service

Provides a client for interacting with Large Language Models.
"""

import json
import logging
from typing import AsyncGenerator, Dict, List, Optional

import httpx

from config.settings import settings


logger = logging.getLogger(__name__)


class LLMError(Exception):
    """大模型调用错误"""
    pass


class LLMClient:
    """大语言模型客户端"""

    def __init__(
        self,
        provider: str = None,
        api_key: str = None,
        api_url: str = None,
        model: str = None,
        max_tokens: int = None,
        temperature: float = None,
    ):
        self.provider = provider or settings.LLM_PROVIDER
        self.api_key = api_key or settings.LLM_API_KEY
        self.api_url = api_url or settings.LLM_API_URL
        self.model = model or settings.LLM_MODEL
        self.max_tokens = max_tokens or settings.LLM_MAX_TOKENS
        self.temperature = temperature or settings.LLM_TEMPERATURE

    async def chat(self, messages: List[Dict[str, str]], stream: bool = False) -> str:
        """
        调用 LLM 进行对话

        Args:
            messages: 消息列表
            stream: 是否流式输出

        Returns:
            LLM 响应文本
        """
        if not self.api_key:
            logger.warning("LLM API Key not configured, returning mock response")
            return self._mock_response(messages)

        try:
            logger.info(f"Calling LLM API: {self.api_url}/chat/completions")
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{self.api_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": messages,
                        "max_tokens": self.max_tokens,
                        "temperature": self.temperature,
                        "stream": stream,
                    },
                )

                if response.status_code != 200:
                    error_msg = (
                        f"LLM API call failed: {response.status_code}"
                    )
                    logger.error(f"{error_msg}")
                    raise LLMError(error_msg)

                result = response.json()
                logger.info("LLM API call succeeded")
                return result["choices"][0]["message"]["content"]

        except httpx.TimeoutException:
            logger.error("LLM API call timeout")
            raise LLMError("LLM API 调用超时")
        except LLMError:
            raise
        except Exception as e:
            logger.error(f"LLM API error: {str(e)}")
            raise LLMError(f"LLM API 调用错误: {str(e)}")

    async def chat_stream(
        self, messages: List[Dict[str, str]]
    ) -> AsyncGenerator[str, None]:
        """
        流式调用 LLM

        Args:
            messages: 消息列表

        Yields:
            LLM 响应文本片段
        """
        if not self.api_key:
            # 模拟流式响应
            mock_response = self._mock_response(messages)
            for char in mock_response:
                yield char
            return

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST",
                    f"{self.api_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": messages,
                        "max_tokens": self.max_tokens,
                        "temperature": self.temperature,
                        "stream": True,
                    },
                ) as response:
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data = line[6:]
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                if "choices" in chunk and len(chunk["choices"]) > 0:
                                    delta = chunk["choices"][0].get("delta", {})
                                    if "content" in delta:
                                        yield delta["content"]
                            except json.JSONDecodeError:
                                continue

        except Exception as e:
            raise LLMError(f"LLM 流式调用错误: {str(e)}")

    def _mock_response(self, messages: List[Dict[str, str]]) -> str:
        """生成模拟响应（用于测试或未配置 API Key 时）"""
        user_message = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                user_message = msg["content"]
                break

        return f"这是一个模拟响应。您的问题是关于：{user_message[:100]}..."
