from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
from urllib.parse import urlparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import requests


def _get_youtubedl():
    try:
        from yt_dlp import YoutubeDL
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("缺少依赖 yt-dlp，请先安装 backend/requirements.txt") from exc
    return YoutubeDL


@dataclass
class VideoCandidate:
    title: str
    url: str
    platform: str
    video_id: Optional[str] = None
    duration: Optional[float] = None
    author: Optional[str] = None
    thumbnail: Optional[str] = None


def _clean_title(raw_title: str) -> str:
    title = re.sub(r"<[^>]+>", "", raw_title or "").strip()
    title = re.sub(r"\s+", " ", title)
    return title or "untitled_video"


def _canonical_video_key(item: VideoCandidate) -> str:
    if item.video_id:
        return f"{item.platform}:{item.video_id.lower()}"

    if item.url:
        parsed = urlparse(item.url)
        # URL fallback dedupe: ignore query/fragment.
        canonical_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".lower()
        return f"{item.platform}:{canonical_url}"

    return f"{item.platform}:{(item.title or '').strip().lower()}"


class VideoCrawlerService:
    async def search_videos(
        self, keyword: str, platform: str = "auto", max_results: int = 5
    ) -> List[VideoCandidate]:
        return await asyncio.to_thread(
            self._search_videos_sync, keyword, platform, max_results
        )

    def _search_videos_sync(
        self, keyword: str, platform: str = "auto", max_results: int = 5
    ) -> List[VideoCandidate]:
        keyword = (keyword or "").strip()
        if not keyword:
            return []

        max_results = max(1, min(max_results, 20))
        platform = (platform or "auto").lower()

        all_items: List[VideoCandidate] = []
        if platform in {"auto", "bilibili"}:
            all_items.extend(self._search_bilibili(keyword, max_results))
        if platform in {"auto", "youtube"}:
            all_items.extend(self._search_youtube(keyword, max_results))

        seen = set()
        unique_items: List[VideoCandidate] = []
        for item in all_items:
            if not item.url:
                continue
            dedupe_key = _canonical_video_key(item)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            unique_items.append(item)
            if len(unique_items) >= max_results:
                break

        return unique_items

    def _search_bilibili(self, keyword: str, max_results: int) -> List[VideoCandidate]:
        api_url = "https://api.bilibili.com/x/web-interface/search/type"
        params = {
            "search_type": "video",
            "keyword": keyword,
            "page": 1,
            "order": "totalrank",
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://www.bilibili.com/",
        }

        try:
            resp = requests.get(api_url, params=params, headers=headers, timeout=10)
            resp.raise_for_status()
            payload = resp.json()
            result_list = (
                payload.get("data", {}).get("result", [])
                if isinstance(payload, dict)
                else []
            )
        except Exception:
            # Fallback: use yt-dlp search extractor when B 站公开检索接口受限
            return self._search_bilibili_with_ytdlp(keyword, max_results)

        items: List[VideoCandidate] = []
        for row in result_list:
            bvid = row.get("bvid")
            arcurl = row.get("arcurl") or (f"https://www.bilibili.com/video/{bvid}" if bvid else None)
            if not arcurl:
                continue
            items.append(
                VideoCandidate(
                    title=_clean_title(str(row.get("title", ""))),
                    url=arcurl,
                    platform="bilibili",
                    video_id=bvid,
                    author=row.get("author"),
                    thumbnail=row.get("pic"),
                )
            )
            if len(items) >= max_results:
                break
        if items:
            return items
        # Fallback: some environments return empty result due anti-bot/rate-limit
        return self._search_bilibili_with_ytdlp(keyword, max_results)

    def _search_bilibili_with_ytdlp(
        self, keyword: str, max_results: int
    ) -> List[VideoCandidate]:
        query = f"bilisearch{max_results}:{keyword}"
        opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": True,
            "noplaylist": True,
        }
        try:
            YoutubeDL = _get_youtubedl()
            with YoutubeDL(opts) as ydl:
                info = ydl.extract_info(query, download=False)
        except Exception:
            return []

        entries = info.get("entries", []) if isinstance(info, dict) else []
        items: List[VideoCandidate] = []
        for row in entries:
            if not isinstance(row, dict):
                continue
            url = row.get("webpage_url") or row.get("url")
            video_id = row.get("id")
            if not url and video_id:
                # bilibili id from extractor is usually AID numeric string
                if str(video_id).isdigit():
                    url = f"https://www.bilibili.com/video/av{video_id}"
                else:
                    url = f"https://www.bilibili.com/video/{video_id}"
            if not url:
                continue
            items.append(
                VideoCandidate(
                    title=_clean_title(str(row.get("title") or f"bilibili_{video_id or 'video'}")),
                    url=url,
                    platform="bilibili",
                    video_id=video_id,
                    duration=row.get("duration"),
                    author=row.get("uploader"),
                    thumbnail=row.get("thumbnail"),
                )
            )
            if len(items) >= max_results:
                break
        return items

    def _search_youtube(self, keyword: str, max_results: int) -> List[VideoCandidate]:
        query = f"ytsearch{max_results}:{keyword}"
        opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": True,
            "noplaylist": True,
        }

        try:
            YoutubeDL = _get_youtubedl()
            with YoutubeDL(opts) as ydl:
                info = ydl.extract_info(query, download=False)
        except Exception:
            return []

        entries = info.get("entries", []) if isinstance(info, dict) else []
        items: List[VideoCandidate] = []
        for row in entries:
            if not isinstance(row, dict):
                continue
            url = row.get("webpage_url")
            if not url:
                video_id = row.get("id")
                if video_id:
                    url = f"https://www.youtube.com/watch?v={video_id}"
            if not url:
                continue
            items.append(
                VideoCandidate(
                    title=_clean_title(str(row.get("title", ""))),
                    url=url,
                    platform="youtube",
                    video_id=row.get("id"),
                    duration=row.get("duration"),
                    author=row.get("uploader"),
                    thumbnail=row.get("thumbnail"),
                )
            )
            if len(items) >= max_results:
                break
        return items

    async def download_video(self, url: str) -> Tuple[str, bytes]:
        return await asyncio.to_thread(self._download_video_sync, url)

    def _download_video_sync(self, url: str) -> Tuple[str, bytes]:
        tmp_dir = tempfile.mkdtemp(prefix="video_crawl_")
        outtmpl = os.path.join(tmp_dir, "%(id)s.%(ext)s")
        opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "outtmpl": outtmpl,
            "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
            "merge_output_format": "mp4",
            "nocheckcertificate": True,
        }

        try:
            YoutubeDL = _get_youtubedl()
            with YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                title = _clean_title(str(info.get("title", "video")))

            files = [
                os.path.join(tmp_dir, f)
                for f in os.listdir(tmp_dir)
                if os.path.isfile(os.path.join(tmp_dir, f))
            ]
            if not files:
                raise RuntimeError("下载后未找到视频文件")

            file_path = max(files, key=os.path.getmtime)
            with open(file_path, "rb") as f:
                content = f.read()
            return f"{title}.mp4", content
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


_video_crawler_service: VideoCrawlerService | None = None


def get_video_crawler_service() -> VideoCrawlerService:
    global _video_crawler_service
    if _video_crawler_service is None:
        _video_crawler_service = VideoCrawlerService()
    return _video_crawler_service
