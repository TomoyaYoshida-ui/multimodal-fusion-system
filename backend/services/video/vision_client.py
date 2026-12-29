import base64
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

import httpx

from config.settings import settings


class VisionError(Exception):
    pass


@dataclass
class VisionResult:
    description: str
    confidence: Optional[float] = None
    raw: Optional[Dict[str, Any]] = None


class VisionClient:
    async def understand_video_frames(
        self, frames: List[bytes], timestamps: List[float]
    ) -> List[VisionResult]:
        raise NotImplementedError()


class _NoopVisionClient(VisionClient):
    async def understand_video_frames(
        self, frames: List[bytes], timestamps: List[float]
    ) -> List[VisionResult]:
        return []


class QwenVLClient(VisionClient):
    def __init__(self, api_key: str, api_url: str):
        self.api_key = api_key
        self.api_url = api_url

    async def understand_video_frames(
        self, frames: List[bytes], timestamps: List[float]
    ) -> List[VisionResult]:
        if not self.api_key:
            return []

        prompt = "请用中文简要描述这张图片的内容。"
        results: List[VisionResult] = []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=120) as client:
            for frame in frames:
                image_b64 = base64.b64encode(frame).decode("utf-8")
                payload = {
                    "model": "qwen-vl-plus",
                    "input": {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"image": f"data:image/jpeg;base64,{image_b64}"},
                                    {"text": prompt},
                                ],
                            }
                        ]
                    },
                    "parameters": {"result_format": "message"},
                }
                try:
                    resp = await client.post(
                        self.api_url, headers=headers, json=payload
                    )
                    try:
                        resp.raise_for_status()
                    except httpx.HTTPStatusError:
                        raise VisionError(
                            f"Qwen VL request failed: {resp.status_code} {resp.text}"
                        )
                    data = resp.json()
                except Exception as e:
                    raise VisionError(f"Qwen VL request failed: {e}")

                text = _extract_text_from_qwen_response(data)
                results.append(
                    VisionResult(description=text, confidence=None, raw=data)
                )

        return results


class GLM4VClient(VisionClient):
    def __init__(self, api_key: str, api_url: str):
        self.api_key = api_key
        self.api_url = api_url

    async def understand_video_frames(
        self, frames: List[bytes], timestamps: List[float]
    ) -> List[VisionResult]:
        if not self.api_key:
            return []

        prompt = "请用中文简要描述这张图片的内容。"
        results: List[VisionResult] = []
        endpoint = urljoin(self.api_url.rstrip("/") + "/", "chat/completions")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=120) as client:
            for frame in frames:
                image_b64 = base64.b64encode(frame).decode("utf-8")
                payload = {
                    "model": "glm-4v",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_b64}"
                                    },
                                },
                            ],
                        }
                    ],
                }
                try:
                    resp = await client.post(endpoint, headers=headers, json=payload)
                    try:
                        resp.raise_for_status()
                    except httpx.HTTPStatusError:
                        raise VisionError(
                            f"GLM4V request failed: {resp.status_code} {resp.text}"
                        )
                    data = resp.json()
                except Exception as e:
                    raise VisionError(f"GLM4V request failed: {e}")

                text = _extract_text_from_glm4v_response(data)
                results.append(
                    VisionResult(description=text, confidence=None, raw=data)
                )

        return results


def _extract_text_from_qwen_response(data: Dict[str, Any]) -> str:
    output = data.get("output") or {}
    choices = output.get("choices") or []
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            texts: List[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    texts.append(item["text"])
            if texts:
                return "\n".join(t.strip() for t in texts if t and t.strip())

    results = output.get("results") or []
    if results and isinstance(results[0], dict):
        sentence = results[0].get("sentence") or {}
        if isinstance(sentence, dict):
            text = sentence.get("text")
            if isinstance(text, str):
                return text.strip()
    return ""


def _extract_text_from_glm4v_response(data: Dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            texts: List[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    texts.append(item["text"])
            if texts:
                return "\n".join(t.strip() for t in texts if t and t.strip())
    return ""


_vision_client_instance: Optional[VisionClient] = None


def get_vision_client() -> VisionClient:
    global _vision_client_instance
    if _vision_client_instance is not None:
        return _vision_client_instance

    provider = (settings.VISION_PROVIDER or "").lower().strip()
    if provider == "glm4v":
        _vision_client_instance = GLM4VClient(
            api_key=settings.GLM4V_API_KEY,
            api_url=settings.GLM4V_API_URL,
        )
    elif provider == "qwen":
        _vision_client_instance = QwenVLClient(
            api_key=settings.QWEN_VL_API_KEY,
            api_url=settings.QWEN_VL_API_URL,
        )
    else:
        _vision_client_instance = _NoopVisionClient()

    return _vision_client_instance
