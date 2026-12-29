"""
文档解析服务
支持 PDF、图片、Word、Excel、Markdown 格式的解析

Requirements: 2.1, 2.4
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

# 可选依赖导入 - pdfplumber（保留供日后扩展，PDF 主流程不再使用）
pdfplumber: Any
try:
    import pdfplumber as _pdfplumber

    pdfplumber = _pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    pdfplumber = None

# 可选依赖导入 - PyMuPDF（PDF fallback 解析引擎）
fitz: Any = None
FITZ_AVAILABLE = False
try:
    import fitz as _fitz
    fitz = _fitz
    FITZ_AVAILABLE = True
except ImportError:
    pass

# 可选依赖导入 - PaddleOCR-VL（PDF 默认解析引擎）
PaddleOCRService: Any
OCRError: Any
PADDLEOCR_VL_INSTALLED: bool = False
try:
    from .ocr_service import OCRError as _OCRError
    from .ocr_service import PaddleOCRService as _PaddleOCRService
    from .ocr_service import PADDLEOCR_VL_AVAILABLE as _PADDLEOCR_VL_AVAILABLE

    PaddleOCRService = _PaddleOCRService
    OCRError = _OCRError
    PADDLEOCR_VL_INSTALLED = _PADDLEOCR_VL_AVAILABLE
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    PaddleOCRService = None
    OCRError = Exception

PDF_OCR_UNAVAILABLE_MSG = (
    "PDF 解析需要 PaddleOCR-VL。请配置 PADDLEOCR_VL_API_URL 与 PADDLEOCR_VL_API_TOKEN，"
    '或安装本地引擎：pip install "paddleocr[doc-parser]" safetensors'
)

DocxDocument: Any
try:
    from docx import Document as _DocxDocument

    DocxDocument = _DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    DocxDocument = None

openpyxl: Any
try:
    import openpyxl as _openpyxl

    openpyxl = _openpyxl
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    openpyxl = None

pd: Any
try:
    import pandas as _pd

    pd = _pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    pd = None


class ParseError(Exception):
    """文档解析错误"""

    pass


class UnsupportedFormatError(ParseError):
    """不支持的文件格式"""

    def __init__(self, file_type: str):
        self.file_type = file_type
        super().__init__(f"Unsupported file format: {file_type}")


@dataclass
class ParseResult:
    """解析结果"""

    content: str  # Markdown 格式的文本内容
    file_type: str  # 原始文件类型
    page_count: int  # 页数（如适用）
    metadata: dict  # 额外元数据


class DocumentParser:
    """
    文档解析器

    支持多种文档格式的解析，输出标准化的 Markdown 格式
    """

    # 支持的文件类型
    SUPPORTED_TYPES = {
        "pdf": "parse_pdf",
        "png": "parse_image",
        "jpg": "parse_image",
        "jpeg": "parse_image",
        "docx": "parse_docx",
        "xlsx": "parse_xlsx",
        "md": "parse_markdown",
    }

    def __init__(self, ocr_service: Optional["PaddleOCRService"] = None):
        """
        初始化文档解析器

        Args:
            ocr_service: OCR 服务实例（可选，默认创建新实例）
        """
        self.ocr_service = ocr_service
        if self.ocr_service is None and PADDLEOCR_AVAILABLE:
            try:
                candidate = PaddleOCRService()
                if candidate.is_usable():
                    self.ocr_service = candidate
                else:
                    print(
                        "[DocumentParser] PaddleOCR-VL unavailable: "
                        "neither API credentials nor local engine is ready"
                    )
            except Exception as exc:
                print(f"[DocumentParser] PaddleOCR-VL init failed: {exc}")
        elif self.ocr_service is not None and not self._ocr_is_usable():
            print(
                "[DocumentParser] Injected OCR service is not usable "
                "(configure API or install local PaddleOCR-VL)"
            )
            self.ocr_service = None

    def _ocr_is_usable(self) -> bool:
        return bool(self.ocr_service and self.ocr_service.is_usable())

    def parse(self, file_path: str, file_type: Optional[str] = None) -> ParseResult:
        """
        解析文档

        Args:
            file_path: 文件路径
            file_type: 文件类型（可选，默认从扩展名推断）

        Returns:
            解析结果

        Raises:
            ParseError: 解析失败
            UnsupportedFormatError: 不支持的文件格式
        """
        if not os.path.exists(file_path):
            raise ParseError(f"File not found: {file_path}")

        # 推断文件类型
        if file_type is None:
            file_type = Path(file_path).suffix.lower().lstrip(".")

        file_type = file_type.lower()

        if file_type not in self.SUPPORTED_TYPES:
            raise UnsupportedFormatError(file_type)

        # 调用对应的解析方法
        method_name = self.SUPPORTED_TYPES[file_type]
        parse_method = getattr(self, method_name)

        return parse_method(file_path, file_type)

    def parse_bytes(
        self, content: bytes, file_type: str, filename: Optional[str] = None
    ) -> ParseResult:
        """
        解析字节数据

        Args:
            content: 文件字节内容
            file_type: 文件类型
            filename: 原始文件名（可选）

        Returns:
            解析结果
        """
        file_type = file_type.lower()

        if file_type not in self.SUPPORTED_TYPES:
            raise UnsupportedFormatError(file_type)

        # 创建临时文件
        suffix = f".{file_type}"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name

        try:
            return self.parse(tmp_path, file_type)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def parse_pdf(self, file_path: str, file_type: str = "pdf") -> ParseResult:
        """
        解析 PDF 文档（PaddleOCR-VL 优先，PyMuPDF 兜底）

        Args:
            file_path: PDF 文件路径
            file_type: 文件类型

        Returns:
            解析结果
        """
        # 优先：PaddleOCR-VL
        if self._ocr_is_usable():
            try:
                return self._parse_pdf_with_ocr(file_path, file_type)
            except ParseError:
                pass
            except Exception:
                pass

        # 兜底：PyMuPDF (fitz)
        if FITZ_AVAILABLE:
            try:
                return self._parse_pdf_with_fitz(file_path, file_type)
            except ParseError:
                raise
            except Exception as e:
                raise ParseError(f"Failed to parse PDF with PyMuPDF: {e}") from e

        # 最后：pdfplumber
        if PDFPLUMBER_AVAILABLE:
            try:
                return self._parse_pdf_with_pdfplumber(file_path, file_type)
            except ParseError:
                raise
            except Exception as e:
                raise ParseError(f"Failed to parse PDF with pdfplumber: {e}") from e

        raise ParseError(PDF_OCR_UNAVAILABLE_MSG)

    def _parse_pdf_with_pdfplumber(self, file_path: str, file_type: str) -> ParseResult:
        """使用 pdfplumber 解析 PDF"""
        pages_text = []
        page_count = 0

        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():
                    page_text = f"## Page {i + 1}\n\n{text}"
                    pages_text.append(page_text)

                # 提取表格
                tables = page.extract_tables()
                for table in tables:
                    if table:
                        table_md = self._table_list_to_markdown(table)
                        if table_md:
                            pages_text.append(table_md)

        content = "\n\n".join(pages_text)

        # 如果没有提取到文本，可能是扫描版 PDF
        if not content.strip():
            raise ParseError("No text extracted, PDF might be scanned")

        return ParseResult(
            content=content,
            file_type=file_type,
            page_count=page_count,
            metadata={"source": "pdfplumber"},
        )

    def _parse_pdf_with_ocr(self, file_path: str, file_type: str) -> ParseResult:
        """使用 PaddleOCR-VL 解析 PDF"""
        ocr_service = self.ocr_service
        if ocr_service is None:
            raise ParseError("OCR service is not available")

        content = ocr_service.parse_pdf(file_path)

        if not content or not str(content).strip():
            raise ParseError("No text extracted by OCR")

        page_count = content.count("## Page ")
        if page_count == 0 and content:
            page_count = 1

        return ParseResult(
            content=content,
            file_type=file_type,
            page_count=page_count,
            metadata={"source": "paddleocr-vl"},
        )

    def _parse_pdf_with_fitz(self, file_path: str, file_type: str) -> ParseResult:
        """使用 PyMuPDF (fitz) 解析 PDF（纯文本提取，无 OCR）"""
        doc = fitz.open(file_path)
        pages_text = []
        try:
            for i, page in enumerate(doc):
                text = page.get_text()
                if text and text.strip():
                    pages_text.append(f"## Page {i + 1}\n\n{text.strip()}")
        finally:
            doc.close()

        content = "\n\n".join(pages_text)
        if not content.strip():
            raise ParseError("No text extracted by PyMuPDF")

        return ParseResult(
            content=content,
            file_type=file_type,
            page_count=len(pages_text),
            metadata={"source": "pymupdf-fitz"},
        )

    def _table_list_to_markdown(self, table: List[List]) -> str:
        """将表格列表转换为 Markdown 格式"""
        if not table or not table[0]:
            return ""

        rows = []
        for row in table:
            cells = [str(cell or "").strip().replace("\n", " ") for cell in row]
            rows.append("| " + " | ".join(cells) + " |")

        if len(rows) > 0:
            # 添加表头分隔行
            header_sep = "| " + " | ".join(["---"] * len(table[0])) + " |"
            rows.insert(1, header_sep)

        return "\n".join(rows)

    def parse_image(self, file_path: str, file_type: str = "image") -> ParseResult:
        """
        解析图片文件

        Args:
            file_path: 图片文件路径
            file_type: 文件类型

        Returns:
            解析结果
        """
        try:
            ocr_service = self.ocr_service
            if ocr_service is None:
                raise ParseError("OCR service is not available")

            content = ocr_service.parse_image(file_path)

            return ParseResult(
                content=content,
                file_type=file_type,
                page_count=1,
                metadata={"source": "paddleocr-vl"},
            )
        except OCRError as e:
            raise ParseError(f"Failed to parse image: {e}")

    def parse_docx(self, file_path: str, file_type: str = "docx") -> ParseResult:
        """
        解析 Word 文档

        Args:
            file_path: Word 文件路径
            file_type: 文件类型

        Returns:
            解析结果
        """
        if not DOCX_AVAILABLE:
            raise ParseError(
                "python-docx is not installed. "
                "Please install it with: pip install python-docx"
            )

        try:
            doc = DocxDocument(file_path)

            # 提取段落
            paragraphs = []
            for para in doc.paragraphs:
                text = para.text.strip()
                if text:
                    # 检测标题样式
                    if para.style and para.style.name.startswith("Heading"):
                        level = para.style.name.replace("Heading ", "")
                        try:
                            level = int(level)
                            text = "#" * level + " " + text
                        except ValueError:
                            pass
                    paragraphs.append(text)

            # 提取表格
            for table in doc.tables:
                table_md = self._table_to_markdown(table)
                if table_md:
                    paragraphs.append(table_md)

            content = "\n\n".join(paragraphs)

            return ParseResult(
                content=content,
                file_type=file_type,
                page_count=1,  # Word 文档不易获取页数
                metadata={"source": "python-docx"},
            )
        except Exception as e:
            raise ParseError(f"Failed to parse Word document: {e}")

    def _table_to_markdown(self, table) -> str:
        """将 Word 表格转换为 Markdown 格式"""
        if not table.rows:
            return ""

        rows = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            rows.append("| " + " | ".join(cells) + " |")

        if len(rows) > 0:
            # 添加表头分隔行
            header_sep = "| " + " | ".join(["---"] * len(table.rows[0].cells)) + " |"
            rows.insert(1, header_sep)

        return "\n".join(rows)

    def parse_xlsx(self, file_path: str, file_type: str = "xlsx") -> ParseResult:
        """
        解析 Excel 文档

        Args:
            file_path: Excel 文件路径
            file_type: 文件类型

        Returns:
            解析结果
        """
        if not PANDAS_AVAILABLE:
            raise ParseError(
                "pandas is not installed. "
                "Please install it with: pip install pandas openpyxl"
            )

        try:
            # 读取所有工作表
            xlsx = pd.ExcelFile(file_path)
            sheets_content = []

            for sheet_name in xlsx.sheet_names:
                df = pd.read_excel(xlsx, sheet_name=sheet_name)

                if df.empty:
                    continue

                # 转换为 Markdown 表格
                sheet_md = f"## {sheet_name}\n\n"
                sheet_md += df.to_markdown(index=False)
                sheets_content.append(sheet_md)

            content = "\n\n".join(sheets_content)

            return ParseResult(
                content=content,
                file_type=file_type,
                page_count=len(xlsx.sheet_names),
                metadata={"source": "pandas", "sheets": xlsx.sheet_names},
            )
        except Exception as e:
            raise ParseError(f"Failed to parse Excel document: {e}")

    def parse_markdown(self, file_path: str, file_type: str = "md") -> ParseResult:
        """
        解析 Markdown 文档（直接读取）

        Args:
            file_path: Markdown 文件路径
            file_type: 文件类型

        Returns:
            解析结果
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            return ParseResult(
                content=content,
                file_type=file_type,
                page_count=1,
                metadata={"source": "direct"},
            )
        except UnicodeDecodeError:
            # 尝试其他编码
            try:
                with open(file_path, "r", encoding="gbk") as f:
                    content = f.read()

                return ParseResult(
                    content=content,
                    file_type=file_type,
                    page_count=1,
                    metadata={"source": "direct", "encoding": "gbk"},
                )
            except Exception as e:
                raise ParseError(f"Failed to read Markdown file: {e}")
        except Exception as e:
            raise ParseError(f"Failed to parse Markdown document: {e}")

    def parse_and_chunk(
        self,
        file_path: str,
        file_type: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> tuple[ParseResult, List[str]]:
        """
        解析文档并切分为块

        Args:
            file_path: 文件路径
            file_type: 文件类型
            chunk_size: 块大小
            chunk_overlap: 块重叠大小

        Returns:
            (解析结果, 文本块列表)
        """
        # 先解析文档
        result = self.parse(file_path, file_type)

        # 导入文本切分器
        from .text_splitter import TextSplitter

        resolved_size, resolved_overlap = TextSplitter.get_chunk_profile(file_type)
        splitter = TextSplitter(
            chunk_size=chunk_size if chunk_size is not None else resolved_size,
            chunk_overlap=(
                chunk_overlap if chunk_overlap is not None else resolved_overlap
            ),
        )

        chunks = splitter.split_text(result.content)

        return result, chunks

    @staticmethod
    def is_supported(file_type: str) -> bool:
        """
        检查文件类型是否支持

        Args:
            file_type: 文件类型

        Returns:
            是否支持
        """
        return file_type.lower() in DocumentParser.SUPPORTED_TYPES
