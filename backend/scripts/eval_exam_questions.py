#!/usr/bin/env python3
"""批量评测考试 6 题（含变体问法），输出 JSON 报告。"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from config.settings import settings  # noqa: E402
from services.qa.agent_qa_service import get_agent_qa_service  # noqa: E402
from services.qa.qa_service import get_qa_service  # noqa: E402
from services.qa.retrieval_helpers import detect_target_paper  # noqa: E402

EXAM_QUESTIONS = [
    {
        "id": 1,
        "type": "RAG",
        "question": "RAPTOR 论文的核心思想是什么？",
        "variants": ["RAPTOR 怎么做层次摘要？", "What is the core idea of RAPTOR?"],
        "expected_tools": ["semantic_search"],
    },
    {
        "id": 2,
        "type": "RAG",
        "question": "CRAG 论文中 corrective 动作有哪些？",
        "variants": ["CRAG corrective actions", "CRAG 有哪些纠正动作？"],
        "expected_tools": ["semantic_search"],
    },
    {
        "id": 3,
        "type": "RAG",
        "question": "FLARE 论文的主动检索触发条件是什么？",
        "variants": ["FLARE when does active retrieval trigger?"],
        "expected_tools": ["semantic_search"],
    },
    {
        "id": 4,
        "type": "GraphRAG",
        "question": "STAR 论文引用了哪些论文？（列出标题）",
        "variants": ["STAR 的 references 有哪些？", "Which papers does STAR cite?"],
        "expected_tools": ["graph_list_citations"],
    },
    {
        "id": 5,
        "type": "GraphRAG",
        "question": "HiQA 论文是否引用了 RAPTOR？",
        "variants": ["Does HiQA cite RAPTOR?"],
        "expected_tools": ["graph_cites_check"],
    },
    {
        "id": 6,
        "type": "GraphRAG",
        "question": "从 Lewis et al. 2020（RAG 奠基论文）到 STAR 论文的引用路径是什么？（列出路径上的论文标题）",
        "variants": [
            "citation path from Lewis 2020 to STAR",
            "Lewis 2020 到 STAR 的引用路径",
        ],
        "expected_tools": ["graph_citation_path"],
    },
]


def _trace_actions(trace: list | None) -> list[str]:
    if not trace:
        return []
    actions: list[str] = []
    for step in trace:
        action = step.get("action")
        if action:
            actions.append(str(action))
        topology = step.get("topology")
        if topology:
            actions.append(f"router:{topology}")
    return actions


def _check_expected(actions: list[str], expected: list[str]) -> bool:
    if not expected:
        return True
    joined = " ".join(actions).lower()
    return any(tool.lower() in joined for tool in expected)


async def evaluate_question(
    database_id: str, item: dict, use_agent: bool, use_legacy: bool
) -> dict:
    question = item["question"]
    paper_key = detect_target_paper(question)

    if use_legacy:
        qa_service = get_qa_service()
        if item["type"] == "GraphRAG":
            response = await qa_service.graph_qa(question, database_id)
        else:
            response = await qa_service.chat(question, database_id)
    else:
        response = await get_agent_qa_service().answer(
            question=question,
            database_id=database_id,
            use_mempalace=False,
        )

    source_file_ids = list({s.file_id for s in response.sources if s.file_id})
    chunk_previews = []
    for source in response.sources[:5]:
        chunk_previews.append(
            {
                "file_id": source.file_id,
                "chunk_id": source.chunk_id,
                "paper_title": (
                    source.metadata.paper_title if source.metadata else None
                ),
                "preview": (source.content or "")[:240],
            }
        )

    graph_meta = None
    if response.graph_context and isinstance(response.graph_context, dict):
        graph_meta = response.graph_context.get("meta")

    actions = _trace_actions(response.agent_trace)
    expected_ok = _check_expected(actions, item.get("expected_tools") or [])

    return {
        "id": item["id"],
        "type": item["type"],
        "question": question,
        "detected_paper_key": paper_key,
        "router_topology": response.router_topology,
        "agent_trace_actions": actions,
        "expected_tools_ok": expected_ok,
        "answer": response.answer,
        "source_file_ids": source_file_ids,
        "chunk_previews": chunk_previews,
        "graph_context_meta": graph_meta,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Exam question evaluation")
    parser.add_argument("database_id", nargs="?", default="default")
    parser.add_argument("--legacy", action="store_true", help="使用旧 graph_qa/chat 路径")
    parser.add_argument("--variants", action="store_true", help="同时评测变体问法")
    args = parser.parse_args()

    database_id = args.database_id
    use_agent = not args.legacy
    questions: list[dict] = []
    for item in EXAM_QUESTIONS:
        questions.append(item)
        if args.variants:
            for v in item.get("variants") or []:
                questions.append(
                    {
                        **item,
                        "id": f"{item['id']}-v",
                        "question": v,
                    }
                )

    results = []
    for item in questions:
        print(f"Evaluating Q{item['id']}: {item['question'][:40]}...")
        try:
            result = await evaluate_question(
                database_id, item, use_agent=use_agent, use_legacy=args.legacy
            )
            results.append(result)
        except Exception as exc:
            results.append(
                {
                    "id": item["id"],
                    "type": item["type"],
                    "question": item["question"],
                    "error": str(exc),
                }
            )

    report = {
        "database_id": database_id,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "llm_model": settings.LLM_MODEL,
        "mode": "legacy" if args.legacy else "agent",
        "questions": results,
    }

    out_dir = BACKEND_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"exam_eval_{database_id}_{datetime.utcnow():%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report saved: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
