"""
数据库连接配置
支持 MySQL（生产）和 SQLite（开发）
"""

from typing import AsyncGenerator

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from config.settings import settings

# 创建 Base 类
Base = declarative_base()


def get_database_url() -> str:
    """获取数据库连接URL"""
    if settings.USE_SQLITE:
        # SQLite 开发环境
        return f"sqlite+aiosqlite:///{settings.SQLITE_PATH}"
    else:
        # MySQL 生产环境
        return (
            f"mysql+aiomysql://{settings.MYSQL_USER}:{settings.MYSQL_PASSWORD}"
            f"@{settings.MYSQL_HOST}:{settings.MYSQL_PORT}/{settings.MYSQL_DATABASE}"
        )


def get_sync_database_url() -> str:
    """获取同步数据库连接URL（用于迁移等）"""
    if settings.USE_SQLITE:
        return f"sqlite:///{settings.SQLITE_PATH}"
    else:
        return (
            f"mysql+pymysql://{settings.MYSQL_USER}:{settings.MYSQL_PASSWORD}"
            f"@{settings.MYSQL_HOST}:{settings.MYSQL_PORT}/{settings.MYSQL_DATABASE}"
        )


# 创建异步引擎
async_engine = create_async_engine(get_database_url(), echo=settings.DEBUG, future=True)

# 创建异步会话工厂
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """获取数据库会话（依赖注入）"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    """初始化数据库（创建表）"""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    """关闭数据库连接"""
    await async_engine.dispose()
