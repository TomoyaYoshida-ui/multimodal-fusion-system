"""API Key 认证中间件"""

from fastapi import HTTPException, Request

from config.settings import settings


async def api_key_middleware(request: Request, call_next):
    """
    API Key 认证中间件
    
    支持通过以下方式传递 API Key：
    - X-API-Key 请求头
    - api_key 查询参数
    
    以下路径不需要认证：
    - /health 健康检查
    - / 根路径
    - /api/v1/docs Swagger 文档
    - /api/v1/redoc ReDoc 文档
    - /api/v1/openapi.json OpenAPI 规范
    """
    # 不需要认证的路径白名单
    whitelist = [
        "/health",
        "/",
        f"{settings.API_PREFIX}/docs",
        f"{settings.API_PREFIX}/redoc",
        f"{settings.API_PREFIX}/openapi.json",
    ]
    
    # 检查是否在白名单中
    if request.url.path in whitelist or any(
        request.url.path.startswith(path) for path in whitelist
    ):
        return await call_next(request)
    
    # 获取 API Key
    api_key = request.headers.get("X-API-Key") or request.query_params.get("api_key")
    
    # 如果配置了 API Key，则验证
    if settings.API_KEY:
        if not api_key or api_key != settings.API_KEY:
            raise HTTPException(status_code=401, detail="Unauthorized")
    
    return await call_next(request)