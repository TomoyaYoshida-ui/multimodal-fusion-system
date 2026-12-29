import os
import shutil
from dataclasses import dataclass

from config.settings import settings


@dataclass
class MemPalaceStatus:
    enabled: bool
    available: bool
    mode: str
    command: str
    workspace: str
    message: str


class MemPalaceService:
    def __init__(self) -> None:
        self._enabled = settings.MEMPALACE_ENABLED
        self._command = settings.MEMPALACE_COMMAND
        self._workspace = settings.MEMPALACE_WORKSPACE
        self._mode = settings.MEMPALACE_MODE

    def _is_command_available(self) -> bool:
        if os.path.isfile(self._command):
            return True
        return shutil.which(self._command) is not None

    def get_status(self) -> MemPalaceStatus:
        if not self._enabled:
            return MemPalaceStatus(
                enabled=False,
                available=False,
                mode=self._mode,
                command=self._command,
                workspace=self._workspace,
                message="MemPalace 未启用，请设置 MEMPALACE_ENABLED=true",
            )

        command_available = self._is_command_available()
        workspace_exists = os.path.isdir(self._workspace)

        if self._mode == "proxy":
            available = workspace_exists
            if available:
                message = "MemPalace 可用（代理模式，检索走内置服务）"
            else:
                message = f"未找到工作区目录: {self._workspace}"
        else:
            available = command_available and workspace_exists
            if available:
                message = "MemPalace 可用"
            elif not command_available:
                message = f"未找到命令: {self._command}"
            else:
                message = f"未找到工作区目录: {self._workspace}"

        return MemPalaceStatus(
            enabled=True,
            available=available,
            mode=self._mode,
            command=self._command,
            workspace=self._workspace,
            message=message,
        )


_mempalace_service: MemPalaceService | None = None


def get_mempalace_service() -> MemPalaceService:
    global _mempalace_service
    if _mempalace_service is None:
        _mempalace_service = MemPalaceService()
    return _mempalace_service
