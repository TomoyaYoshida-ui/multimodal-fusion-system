"""
PaddleOCR 服务
实现图片和 PDF 的 OCR 识别功能

Requirements: 2.2, 2.3, 2.7
"""

import base64
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config.settings import settings

try:
    from paddleocr import PaddleOCRVL

    PADDLEOCR_VL_AVAILABLE = True
except ImportError:
    PaddleOCRVL = None
    PADDLEOCR_VL_AVAILABLE = False


class OCRError(Exception):
    """OCR 识别错误"""

    pass


class PaddleOCRService:
    """
    PaddleOCR-VL 服务类

    支持中英文等多语言文档的文档级 OCR 识别
    """

    def __init__(
        self,
        use_doc_orientation_classify: bool = False,
        use_doc_unwarping: bool = False,
        use_layout_detection: bool = True,
        use_queues: bool = False,
        device: Optional[str] = None,
        cpu_threads: Optional[int] = None,
        enable_mkldnn: Optional[bool] = None,
        api_url: Optional[str] = None,
        api_token: Optional[str] = None,
        api_timeout_seconds: Optional[int] = None,
    ):
        """
        初始化 PaddleOCR-VL 服务

        Args:
            use_doc_orientation_classify: 是否使用文档方向分类模块
            use_doc_unwarping: 是否使用文档纠偏模块
            use_layout_detection: 是否启用版面分析
        """
        self.use_doc_orientation_classify = use_doc_orientation_classify
        self.use_doc_unwarping = use_doc_unwarping
        self.use_layout_detection = use_layout_detection
        self.use_queues = use_queues
        self.device = device
        self.cpu_threads = cpu_threads
        self.enable_mkldnn = enable_mkldnn
        self.api_url = (
            (api_url or settings.PADDLEOCR_VL_API_URL or "").strip().strip("`").strip()
        )
        self.api_token = (api_token or settings.PADDLEOCR_VL_API_TOKEN or "").strip()
        self.api_timeout_seconds = (
            api_timeout_seconds
            if api_timeout_seconds is not None
            else settings.PADDLEOCR_VL_API_TIMEOUT_SECONDS
        )
        self._ocr_engine: Optional["PaddleOCRVL"] = None
        self._backend_logged = False

    def _log_backend_once(self, operation: str):
        if self._backend_logged:
            return
        self._backend_logged = True
        if self.api_enabled:
            print(
                "[OCR] backend=paddleocr-vl-api"
                f" operation={operation}"
                f" url={self.api_url}"
                f" timeout_seconds={self.api_timeout_seconds}"
            )
            return
        print(
            "[OCR] backend=paddleocr-vl-local"
            f" operation={operation}"
            f" available={PADDLEOCR_VL_AVAILABLE}"
            f" device={self.device}"
            f" use_layout_detection={self.use_layout_detection}"
        )

    @property
    def api_enabled(self) -> bool:
        return bool(self.api_url and self.api_token)

    def is_usable(self) -> bool:
        """本地引擎或 API 至少一种可用时为 True。"""
        return self.api_enabled or PADDLEOCR_VL_AVAILABLE

    def _api_parse(self, file_bytes: bytes, file_type: int) -> List[dict]:
        try:
            file_data = base64.b64encode(file_bytes).decode("ascii")
        except Exception as e:
            raise OCRError(f"Failed to encode file: {e}")

        headers = {
            "Authorization": f"token {self.api_token}",
            "Content-Type": "application/json",
        }

        payload = {
            "file": file_data,
            "fileType": int(file_type),
            "useDocOrientationClassify": bool(self.use_doc_orientation_classify),
            "useDocUnwarping": bool(self.use_doc_unwarping),
            "useChartRecognition": False,
        }

        timeout = httpx.Timeout(timeout=float(self.api_timeout_seconds))
        try:
            resp = httpx.post(
                self.api_url, json=payload, headers=headers, timeout=timeout
            )
        except Exception as e:
            raise OCRError(f"PaddleOCR-VL API request failed: {e}")

        if resp.status_code != 200:
            raise OCRError(f"PaddleOCR-VL API error: status={resp.status_code}")

        try:
            data = resp.json()
        except Exception as e:
            raise OCRError(f"PaddleOCR-VL API invalid JSON: {e}")

        result = data.get("result") or {}
        layout_results = result.get("layoutParsingResults") or []
        if not isinstance(layout_results, list):
            return []
        return layout_results

    def _get_ocr_engine(self) -> "PaddleOCRVL":
        """
        获取 OCR 引擎（延迟初始化）

        Returns:
            PaddleOCR-VL 实例

        Raises:
            OCRError: 如果 PaddleOCR-VL 未安装
        """
        self._log_backend_once("init_engine")
        if self.api_enabled:
            raise OCRError("Local PaddleOCR-VL is not used when API is enabled")

        if not PADDLEOCR_VL_AVAILABLE:
            raise OCRError(
                "PaddleOCR-VL is not installed. "
                'Please install it with: pip install "paddleocr[doc-parser]" safetensors'
            )

        if self._ocr_engine is None:
            try:
                import torch  # type: ignore
            except Exception:
                pass

            if self.device:
                try:
                    import paddle  # type: ignore

                    paddle.device.set_device(self.device)
                except Exception:
                    pass

            common_kwargs: Dict[str, Any] = {}
            if self.device is not None:
                common_kwargs["device"] = self.device
            if self.cpu_threads is not None:
                common_kwargs["cpu_threads"] = self.cpu_threads
            if self.enable_mkldnn is not None:
                common_kwargs["enable_mkldnn"] = self.enable_mkldnn
            self._ocr_engine = PaddleOCRVL(
                use_doc_orientation_classify=self.use_doc_orientation_classify,
                use_doc_unwarping=self.use_doc_unwarping,
                use_layout_detection=self.use_layout_detection,
                **common_kwargs,
            )

        return self._ocr_engine

    def parse_image(self, image_path: str) -> str:
        """
        解析图片中的文字

        Args:
            image_path: 图片文件路径

        Returns:
            识别出的文本内容

        Raises:
            OCRError: OCR 识别失败
        """
        if not os.path.exists(image_path):
            raise OCRError(f"Image file not found: {image_path}")

        try:
            self._log_backend_once("parse_image")
            if self.api_enabled:
                with open(image_path, "rb") as f:
                    file_bytes = f.read()
                layout_results = self._api_parse(file_bytes=file_bytes, file_type=1)
                text_blocks: List[str] = []
                for res in layout_results:
                    md = res.get("markdown") or {}
                    text = md.get("text")
                    if not text:
                        continue
                    images = md.get("images") or {}
                    if isinstance(images, dict):
                        for p, u in images.items():
                            try:
                                text = str(text).replace(str(p), str(u))
                            except Exception:
                                continue
                    text_blocks.append(str(text))
                return "\n\n".join(text_blocks)

            ocr = self._get_ocr_engine()
            results = ocr.predict(image_path, use_queues=self.use_queues)

            if not results:
                return ""

            text_blocks = []
            for res in results:
                markdown = getattr(res, "markdown", None)
                if isinstance(markdown, dict):
                    text = markdown.get("text")
                    if text:
                        text_blocks.append(str(text))

            return "\n\n".join(text_blocks)

        except Exception as e:
            raise OCRError(f"Failed to parse image: {e}")

    def parse_image_bytes(self, image_bytes: bytes) -> str:
        """
        解析图片字节数据中的文字

        Args:
            image_bytes: 图片字节数据

        Returns:
            识别出的文本内容

        Raises:
            OCRError: OCR 识别失败
        """
        if self.api_enabled:
            try:
                layout_results = self._api_parse(file_bytes=image_bytes, file_type=1)
                text_blocks: List[str] = []
                for res in layout_results:
                    md = res.get("markdown") or {}
                    text = md.get("text")
                    if not text:
                        continue
                    images = md.get("images") or {}
                    if isinstance(images, dict):
                        for p, u in images.items():
                            try:
                                text = str(text).replace(str(p), str(u))
                            except Exception:
                                continue
                    text_blocks.append(str(text))
                return "\n\n".join(text_blocks)
            except Exception as e:
                raise OCRError(f"Failed to parse image: {e}")

        # 创建临时文件
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            tmp_file.write(image_bytes)
            tmp_path = tmp_file.name

        try:
            return self.parse_image(tmp_path)
        finally:
            # 清理临时文件
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def parse_pdf(self, pdf_path: str) -> str:
        """
        解析 PDF 文档中的文字（使用 OCR）

        Args:
            pdf_path: PDF 文件路径

        Returns:
            识别出的文本内容（Markdown 格式）

        Raises:
            OCRError: OCR 识别失败
        """
        if not os.path.exists(pdf_path):
            raise OCRError(f"PDF file not found: {pdf_path}")

        try:
            self._log_backend_once("parse_pdf")
            if self.api_enabled:
                with open(pdf_path, "rb") as f:
                    file_bytes = f.read()
                layout_results = self._api_parse(file_bytes=file_bytes, file_type=0)
                pages_text: List[str] = []
                for page_idx, res in enumerate(layout_results):
                    md = res.get("markdown") or {}
                    text = md.get("text")
                    if not text:
                        continue
                    images = md.get("images") or {}
                    if isinstance(images, dict):
                        for p, u in images.items():
                            try:
                                text = str(text).replace(str(p), str(u))
                            except Exception:
                                continue
                    pages_text.append(f"## Page {page_idx + 1}\n\n{str(text)}")
                return "\n\n".join(pages_text)

            ocr = self._get_ocr_engine()
            results = ocr.predict(pdf_path, use_queues=self.use_queues)

            if not results:
                return ""

            pages_text = []
            for page_idx, res in enumerate(results):
                markdown = getattr(res, "markdown", None)
                if isinstance(markdown, dict):
                    text = markdown.get("text")
                    if text:
                        page_text = f"## Page {page_idx + 1}\n\n{text}"
                        pages_text.append(page_text)

            return "\n\n".join(pages_text)

        except Exception as e:
            raise OCRError(f"Failed to parse PDF: {e}")

    def parse_pdf_bytes(self, pdf_bytes: bytes) -> str:
        """
        解析 PDF 字节数据中的文字

        Args:
            pdf_bytes: PDF 字节数据

        Returns:
            识别出的文本内容

        Raises:
            OCRError: OCR 识别失败
        """
        if self.api_enabled:
            try:
                layout_results = self._api_parse(file_bytes=pdf_bytes, file_type=0)
                pages_text: List[str] = []
                for page_idx, res in enumerate(layout_results):
                    md = res.get("markdown") or {}
                    text = md.get("text")
                    if not text:
                        continue
                    images = md.get("images") or {}
                    if isinstance(images, dict):
                        for p, u in images.items():
                            try:
                                text = str(text).replace(str(p), str(u))
                            except Exception:
                                continue
                    pages_text.append(f"## Page {page_idx + 1}\n\n{str(text)}")
                return "\n\n".join(pages_text)
            except Exception as e:
                raise OCRError(f"Failed to parse PDF: {e}")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
            tmp_file.write(pdf_bytes)
            tmp_path = tmp_file.name

        try:
            return self.parse_pdf(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def get_ocr_result_with_positions(
        self, image_path: str
    ) -> List[Tuple[List[List[float]], Tuple[str, float]]]:
        """
        获取带位置信息的 OCR 结果

        Args:
            image_path: 图片文件路径

        Returns:
            OCR 结果列表，每项包含 (边界框坐标, (文本, 置信度))

        Raises:
            OCRError: OCR 识别失败
        """
        if not os.path.exists(image_path):
            raise OCRError(f"Image file not found: {image_path}")

        raise OCRError(
            "Position-based OCR results are not supported with PaddleOCR-VL backend yet"
        )
