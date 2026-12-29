"""
Image Embedding Service - 基于 CLIP 的图文向量服务（如果可用）
在环境未安装 transformers/torch 时自动降级为不可用状态
"""

import os
from typing import List, Optional

from config.settings import settings


class ImageEmbeddingNotAvailable(Exception):
    pass


class ImageEmbeddingService:
    """
    提供图像与文本的多模态嵌入（CLIP）
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or "openai/clip-vit-base-patch32"
        self._available = False
        self._init_models()

    def _init_models(self):
        if settings.MODEL_OFFLINE:
            os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

        try:
            import torch  # noqa
            from transformers import CLIPModel, CLIPProcessor  # noqa

            self._available = True
        except Exception:
            self._available = False
            self._model = None
            self._processor = None
            return

        from transformers import CLIPModel, CLIPProcessor

        self._model = CLIPModel.from_pretrained(self.model_name)
        self._processor = CLIPProcessor.from_pretrained(self.model_name)

    @property
    def available(self) -> bool:
        return self._available

    def embed_image(self, image_path: str) -> List[float]:
        """
        将图片文件转为向量
        """
        if not self.available:
            raise ImageEmbeddingNotAvailable("CLIP not available")
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            image_features = self._model.get_image_features(**inputs)
        vec = image_features.squeeze().detach().cpu().numpy().tolist()
        return vec

    def embed_text(self, text: str) -> List[float]:
        """
        将文本转为 CLIP 文本向量
        """
        if not self.available:
            raise ImageEmbeddingNotAvailable("CLIP not available")
        import torch

        inputs = self._processor(text=[text], return_tensors="pt", padding=True)
        with torch.no_grad():
            text_features = self._model.get_text_features(**inputs)
        vec = text_features.squeeze().detach().cpu().numpy().tolist()
        return vec


_image_embedding_service: Optional[ImageEmbeddingService] = None


def get_image_embedding_service() -> ImageEmbeddingService:
    global _image_embedding_service
    if _image_embedding_service is None:
        _image_embedding_service = ImageEmbeddingService()
    return _image_embedding_service
