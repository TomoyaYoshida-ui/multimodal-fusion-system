"""测试夹具：论文元数据仅用于单元测试，不进入生产注册表。"""

import pytest

from services.knowledge.paper_citation_utils import PaperMeta, merge_runtime_registry

# 最小测试集（非考试题业务硬编码，仅供 pytest 断言）
_TEST_REGISTRY = {
    "lewis_2020": PaperMeta(
        paper_key="lewis_2020",
        canonical_name="Lewis et al. 2020",
        aliases=["lewis"],
        arxiv_ids=["2005.11401"],
    ),
    "edge_2024": PaperMeta(
        paper_key="edge_2024",
        canonical_name="Edge et al. 2024",
        aliases=["graphrag", "edge"],
        arxiv_ids=["2409.14924"],
    ),
    "sarthi_2024": PaperMeta(
        paper_key="sarthi_2024",
        canonical_name="Sarthi et al. 2024",
        aliases=["raptor", "sarthi"],
        arxiv_ids=["2401.18059"],
    ),
    "yan_2024": PaperMeta(
        paper_key="yan_2024",
        canonical_name="Yan et al. 2024",
        aliases=["crag", "yan"],
        arxiv_ids=["2401.15884"],
    ),
    "li_2026": PaperMeta(
        paper_key="li_2026",
        canonical_name="Li et al. 2026",
        aliases=["star", "li"],
        arxiv_ids=["2605.18765"],
    ),
}


@pytest.fixture(autouse=True)
def _load_test_paper_registry():
    merge_runtime_registry(_TEST_REGISTRY)
    yield
    merge_runtime_registry({})
