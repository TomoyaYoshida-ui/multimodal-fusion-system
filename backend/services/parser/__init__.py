"""
文档解析服务模块
提供 OCR、文档解析、文本切分等功能
"""


# Lazy imports to avoid circular dependencies
def __getattr__(name):
    if name == "PaddleOCRService":
        from .ocr_service import PaddleOCRService

        return PaddleOCRService
    elif name == "DocumentParser":
        from .document_parser import DocumentParser

        return DocumentParser
    elif name == "TextSplitter":
        from .text_splitter import TextSplitter

        return TextSplitter
    elif name == "ParseTaskManager":
        from .task_manager import ParseTaskManager

        return ParseTaskManager
    elif name == "ParseTaskError":
        from .task_manager import ParseTaskError

        return ParseTaskError
    elif name == "TaskNotFoundError":
        from .task_manager import TaskNotFoundError

        return TaskNotFoundError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PaddleOCRService",
    "DocumentParser",
    "TextSplitter",
    "ParseTaskManager",
    "ParseTaskError",
    "TaskNotFoundError",
]
