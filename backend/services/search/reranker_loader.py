"""
BGE Reranker 加载工具

transformers>=5 移除了部分 Tokenizer.prepare_for_model，FlagReranker 会因此失败；
sentence-transformers CrossEncoder 仍可正常工作。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Tuple

from config.settings import settings


def _transformers_major_version() -> int:
    try:
        import transformers

        return int(transformers.__version__.split(".", 1)[0])
    except Exception:
        return 0


def _configure_offline_env() -> None:
    if not settings.MODEL_OFFLINE:
        return
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _resolve_model_path(model_name: str) -> str:
    return model_name or settings.RERANKER_MODEL_PATH or settings.RERANKER_MODEL


def load_reranker_model(model_name: str | None = None) -> Tuple[Any, str]:
    """
    加载 Reranker 模型。

    Returns:
        (model, backend) backend 为 ``flag`` 或 ``cross_encoder``
    """
    resolved = _resolve_model_path(model_name or "")
    _configure_offline_env()

    if settings.MODEL_OFFLINE and not Path(resolved).exists():
        raise FileNotFoundError(f"离线模式未找到本地 Reranker 模型: {resolved}")

    errors: list[str] = []

    if _transformers_major_version() < 5:
        try:
            from FlagEmbedding import FlagReranker

            model = FlagReranker(resolved, use_fp16=False)
            model.compute_score([("ping", "pong")])
            return model, "flag"
        except Exception as exc:
            errors.append(f"FlagReranker: {exc}")

    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(resolved)
        model.predict([("ping", "pong")])
        return model, "cross_encoder"
    except Exception as exc:
        errors.append(f"CrossEncoder: {exc}")
        raise RuntimeError("无法加载 Reranker 模型 — " + "; ".join(errors)) from exc
