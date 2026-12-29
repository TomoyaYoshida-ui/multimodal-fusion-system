from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse

from services.visualization.mindmap_service import MindMapService, get_mindmap_service

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MINDMAP_PAGE_PATH = PROJECT_ROOT / "mindmap_generator.html"


class MindMapRequest(BaseModel):
    content: str = Field(..., min_length=1, description="需要生成思维导图的文本内容")


class MindMapResponse(BaseModel):
    markdown: str = Field(..., description="生成的思维导图 Markdown 内容")


@router.post("/mindmap", response_model=MindMapResponse, summary="生成思维导图")
async def generate_mindmap(
    request: MindMapRequest,
    service: MindMapService = Depends(get_mindmap_service),
):
    """
    根据输入的文本内容生成 Markdown 格式的思维导图。
    """
    try:
        markdown = await service.generate_mindmap(request.content)
        return MindMapResponse(markdown=markdown)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"思维导图生成失败: {str(e)}")


@router.get("/mindmap/page", include_in_schema=False)
async def mindmap_page():
    if not MINDMAP_PAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="mindmap_generator.html 不存在")
    return FileResponse(str(MINDMAP_PAGE_PATH), media_type="text/html")
