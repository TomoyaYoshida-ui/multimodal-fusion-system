# Storage module
"""
存储模块
包含文件存储、向量数据库、图数据库客户端
"""
from config.settings import settings

from .base import BaseStorage
from .chroma_client import ChromaDBClient, get_chroma_client
from .local_storage import LocalFileStorage
from .minio_storage import MinIOStorage
from .neo4j_client import MemoryGraphClient, Neo4jClient, get_graph_client


def get_storage() -> BaseStorage:
    """
    获取存储服务实例
    根据配置自动选择 MinIO 或本地文件存储

    Returns:
        存储服务实例
    """
    if settings.USE_LOCAL_STORAGE:
        return LocalFileStorage()
    else:
        return MinIOStorage()


__all__ = [
    # 文件存储
    "BaseStorage",
    "MinIOStorage",
    "LocalFileStorage",
    "get_storage",
    # 向量数据库
    "ChromaDBClient",
    "get_chroma_client",
    # 图数据库
    "Neo4jClient",
    "MemoryGraphClient",
    "get_graph_client",
]
