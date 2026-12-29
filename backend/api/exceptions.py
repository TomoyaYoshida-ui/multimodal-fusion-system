"""
API 异常定义

定义标准化的 API 异常类，用于统一错误处理

Requirements: 7.5, 7.6
"""

from typing import Any, Optional


class APIException(Exception):
    """API 基础异常类"""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        error_code: str = "internal_error",
        detail: Optional[Any] = None,
    ):
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail
        super().__init__(message)


class ValidationError(APIException):
    """参数校验错误"""

    def __init__(self, message: str, detail: Optional[Any] = None):
        super().__init__(
            message=message,
            status_code=400,
            error_code="validation_error",
            detail=detail,
        )


class NotFoundError(APIException):
    """资源不存在错误"""

    def __init__(self, message: str, detail: Optional[Any] = None):
        super().__init__(
            message=message, status_code=404, error_code="not_found", detail=detail
        )


class UnauthorizedError(APIException):
    """未授权错误"""

    def __init__(self, message: str = "Unauthorized", detail: Optional[Any] = None):
        super().__init__(
            message=message, status_code=401, error_code="unauthorized", detail=detail
        )


class ForbiddenError(APIException):
    """禁止访问错误"""

    def __init__(self, message: str = "Forbidden", detail: Optional[Any] = None):
        super().__init__(
            message=message, status_code=403, error_code="forbidden", detail=detail
        )


class ConflictError(APIException):
    """资源冲突错误"""

    def __init__(self, message: str, detail: Optional[Any] = None):
        super().__init__(
            message=message, status_code=409, error_code="conflict", detail=detail
        )


# 从服务层导入的异常（重新导出以便统一使用）
from services.file_service import (
    DuplicateFileError,
    FileUploadError,
    StorageError,
    UnsupportedFileTypeError,
)
from services.qa.qa_service import ContextTooLongError, LLMError, QAError
from services.search.search_service import RerankError, SearchError, VectorSearchError


# 定义解析任务异常（避免循环导入）
class ParseTaskError(Exception):
    """解析任务错误"""

    pass


class TaskNotFoundError(ParseTaskError):
    """任务不存在错误"""

    def __init__(self, task_id: str):
        self.task_id = task_id
        super().__init__(f"Task not found: {task_id}")


__all__ = [
    "APIException",
    "ValidationError",
    "NotFoundError",
    "UnauthorizedError",
    "ForbiddenError",
    "ConflictError",
    "FileUploadError",
    "DuplicateFileError",
    "UnsupportedFileTypeError",
    "StorageError",
    "SearchError",
    "VectorSearchError",
    "RerankError",
    "QAError",
    "LLMError",
    "ContextTooLongError",
    "ParseTaskError",
    "TaskNotFoundError",
]
