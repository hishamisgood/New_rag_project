"""Retrieval-only evaluation: Hit@k, Recall@k, MRR, nDCG@5.

Zero LLM generation calls. Runs against the existing ChromaDB + BM25 corpus.

Usage
-----
# BM25-only (fast, no API calls):
    python scripts/eval_retrieval.py --bm25-only

# Hybrid (uses GOOGLE_API_KEY for embedding queries):
    python scripts/eval_retrieval.py

# Custom k:
    python scripts/eval_retrieval.py --k 5 --bm25-only

# Save reports to a custom directory:
    python scripts/eval_retrieval.py --output-dir reports/my_run

Outputs
-------
  reports/baseline_retrieval.json   – full per-question detail
  reports/baseline_retrieval.md     – human-readable summary with breakdown tables
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Evaluation dataset
# Each entry has:
#   question        – the retrieval query
#   expected_source – filename (or company_guide:<title>) that MUST appear
#   expected_page   – (optional) 0-based page index for exact-page scoring
#   access_level    – "employee" | "hr"
#   q_type          – for breakdown reporting
#   extraction_method – "text" | "ocr" | "seed"  (what we expect the winning chunk to be)
# ---------------------------------------------------------------------------
EVAL_CASES: list[dict[str, Any]] = [
    # ── PDF policy questions ──────────────────────────────────────────────
    {
        "question": "What are the core conduct expectations?",
        "expected_source": "employee_handbook.pdf",
        "access_level": "employee",
        "q_type": "policy",
        "extraction_method": "text",
    },
    {
        "question": "What should I complete during my first 30 days?",
        "expected_source": "onboarding_policy.pdf",
        "access_level": "employee",
        "q_type": "policy",
        "extraction_method": "text",
    },
    {
        "question": "How often am I expected to work from the office?",
        "expected_source": "return_to_office_policy.pdf",
        "access_level": "employee",
        "q_type": "policy",
        "extraction_method": "text",
    },
    {
        "question": "What salary band applies to a senior engineer?",
        "expected_source": "salary_bands_report.pdf",
        "access_level": "hr",
        "q_type": "policy",
        "extraction_method": "text",
    },
    {
        "question": "What health plan benefits and copays are available?",
        "expected_source": "benefits_guide.pdf",
        "access_level": "employee",
        "q_type": "policy",
        "extraction_method": "text",
    },
    {
        "question": "How much paid leave can employees take?",
        "expected_source": "leave_policy_report.pdf",
        "access_level": "employee",
        "q_type": "policy",
        "extraction_method": "text",
    },
    # ── Exact-ID lookups ─────────────────────────────────────────────────
    {
        "question": "What does benefits matrix row BEN-063 say about emergency authorization?",
        "expected_source": "benefits_guide.pdf",
        "access_level": "employee",
        "q_type": "exact_id",
        "extraction_method": "text",
        "required_text": "BEN-063",
    },
    {
        "question": "What is the emergency out-of-network pre-authorization exception?",
        "expected_source": "benefits_guide.pdf",
        "access_level": "employee",
        "q_type": "exact_id",
        "extraction_method": "text",
        "required_text": "48 hours",
    },
    {
        "question": "What destination and lodging cap are listed for schedule TRV-068?",
        "expected_source": "employee_handbook.pdf",
        "access_level": "employee",
        "q_type": "exact_id",
        "extraction_method": "text",
        "required_text": "TRV-068",
    },
    {
        "question": "What role and band minimum are listed for role NC-087?",
        "expected_source": "salary_bands_report.pdf",
        "access_level": "hr",
        "q_type": "exact_id",
        "extraction_method": "text",
        "required_text": "NC-087",
    },
    # ── OCR-scanned document questions ───────────────────────────────────
    {
        "question": "What does the signed 2026 international remote-work addendum allow?",
        "expected_source": "scanned_remote_work_addendum_2026.pdf",
        "access_level": "employee",
        "q_type": "ocr",
        "extraction_method": "ocr",
    },
    {
        "question": "What ergonomic chair amount supersedes the older allowance?",
        "expected_source": "scanned_remote_work_addendum_2026.pdf",
        "access_level": "employee",
        "q_type": "ocr",
        "extraction_method": "ocr",
        "required_text": "$150",
    },
    {
        "question": "How many paid bereavement days does the 2026 appendix grant for immediate family?",
        "expected_source": "leave_policy_report.pdf",
        "access_level": "employee",
        "q_type": "ocr",
        "extraction_method": "ocr",
    },
    {
        "question": "What is the Q4 2026 merit pool and executive approval threshold?",
        "expected_source": "scanned_hr_audit_memo_2026.pdf",
        "access_level": "hr",
        "q_type": "ocr",
        "extraction_method": "ocr",
        "required_text": "4.5%",
    },
    # ── Knowledge-seed / guide questions ─────────────────────────────────
    {
        "question": "When is payroll processed?",
        "expected_source": "company_guide:Payroll schedule",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "Where can I get IT support?",
        "expected_source": "company_guide:IT support",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "What is the HR service-level agreement?",
        "expected_source": "company_guide:HR service-level agreement",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "What is the remote-work stipend?",
        "expected_source": "company_guide:Remote-work stipend",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "How many company holidays do we get?",
        "expected_source": "company_guide:Company holidays",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    # ── Additional policy variants ────────────────────────────────────────
    {
        "question": "What is the expense reimbursement process?",
        "expected_source": "company_guide:Expense reimbursement",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "How does the learning and development budget work?",
        "expected_source": "company_guide:Learning and development",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "What is the travel per-diem policy?",
        "expected_source": "company_guide:Travel per-diem",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "How do I report a security incident?",
        "expected_source": "company_guide:Security incident reporting",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
    {
        "question": "What is the return to office schedule?",
        "expected_source": "return_to_office_policy.pdf",
        "access_level": "employee",
        "q_type": "policy",
        "extraction_method": "text",
    },
    {
        "question": "What are the laptop refresh cycle guidelines?",
        "expected_source": "company_guide:Laptop refresh cycle",
        "access_level": "employee",
        "q_type": "seed",
        "extraction_method": "seed",
    },
]


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _source_matches(doc_source: str, expected: str) -> bool:
    """True if doc's source metadata matches the expected source."""
    if doc_source == expected:
        return True
    # Allow "filename.pdf (p. N)" to match "filename.pdf"
    if expected.endswith(".pdf") and doc_source.startswith(expected):
        return True
    return False


def _doc_matches(doc: Any, case: dict) -> bool:
    """True if the doc satisfies this case's expected_source (and optional required_text)."""
    source = doc.metadata.get("source", "")
    if not _source_matches(source, case["expected_source"]):
        return False
    required = case.get("required_text", "")
    if required and required.lower() not in doc.page_content.lower():
        return False
    return True


def _first_hit(docs: list[Any], case: dict) -> int | None:
    """Return 0-based rank of first matching doc, or None."""
    for i, doc in enumerate(docs):
        if _doc_matches(doc, case):
            return i
    return None


def compute_metrics(results: list[dict], k: int = 5) -> dict:
    """Aggregate Hit@1, Hit@3, Hit@k, Recall@k, MRR, nDCG@k over a results list."""
    total = len(results)
    if total == 0:
        return {}

    hit1 = hit3 = hitk = 0
    recall_sum = mrr_sum = ndcg_sum = 0.0

    for r in results:
        rank = r["first_hit_rank"]  # 0-based, or None
        retrieved = r["retrieved_count"]

        if rank is not None:
            if rank == 0:
                hit1 += 1
            if rank < 3:
                hit3 += 1
            if rank < k:
                hitk += 1
            recall_sum += 1.0  # We only have 1 relevant doc per query
            mrr_sum += 1.0 / (rank + 1)
            ndcg_sum += 1.0 / math.log2(rank + 2)  # log2(1+1)..log2(k+1)

    # nDCG ideal = 1/log2(2) = 1.0 (relevant doc at rank 0)
    return {
        "n": total,
        "Hit@1": round(hit1 / total, 4),
        "Hit@3": round(hit3 / total, 4),
        f"Hit@{k}": round(hitk / total, 4),
        f"Recall@{k}": round(recall_sum / total, 4),
        "MRR": round(mrr_sum / total, 4),
        f"nDCG@{k}": round(ndcg_sum / total, 4),
    }


def _breakdown(results: list[dict], key: str, k: int) -> dict:
    """Return per-value metric dicts for results grouped by results[key]."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        g = str(r.get(key, "unknown"))
        groups.setdefault(g, []).append(r)
    return {g: compute_metrics(rows, k) for g, rows in sorted(groups.items())}


# ---------------------------------------------------------------------------
# Retrieval runner
# ---------------------------------------------------------------------------

def _run_bm25_only(cases: list[dict], k: int) -> list[dict]:
    """Retrieve using BM25 only — no API calls."""
    from src.retriever import load_vectorstore, create_hybrid_retriever
    import os

    # Temporarily remove API key to force BM25-only path
    saved = os.environ.pop("GOOGLE_API_KEY", None)
    try:
        vectorstore = load_vectorstore()
        results = []
        for case in cases:
            retriever = create_hybrid_retriever(
                vectorstore, k=k, access_level=case["access_level"]
            )
            docs = list(retriever.invoke(case["question"]))
            rank = _first_hit(docs, case)
            results.append({
                **case,
                "first_hit_rank": rank,
                "retrieved_count": len(docs),
                "top_sources": [d.metadata.get("source", "") for d in docs[:k]],
            })
    finally:
        if saved is not None:
            os.environ["GOOGLE_API_KEY"] = saved
    return results


def _run_hybrid(cases: list[dict], k: int) -> list[dict]:
    """Retrieve using hybrid RRF (semantic + BM25) — requires GOOGLE_API_KEY."""
    from src.retriever import load_vectorstore, create_hybrid_retriever

    vectorstore = load_vectorstore()
    results = []
    for case in cases:
        retriever = create_hybrid_retriever(
            vectorstore, k=k, access_level=case["access_level"]
        )
        docs = list(retriever.invoke(case["question"]))
        rank = _first_hit(docs, case)
        results.append({
            **case,
            "first_hit_rank": rank,
            "retrieved_count": len(docs),
            "top_sources": [d.metadata.get("source", "") for d in docs[:k]],
        })
    return results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _md_table(rows: list[list[str]], headers: list[str]) -> str:
    col_widths = [max(len(h), max((len(str(r[i])) for r in rows), default=0))
                  for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in col_widths) + " |"
    head = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    body = "\n".join(
        "| " + " | ".join(str(r[i]).ljust(col_widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    )
    return "\n".join([head, sep, body])


def _metrics_to_row(label: str, m: dict, k: int) -> list[str]:
    return [
        label,
        str(m.get("n", "")),
        f"{m.get('Hit@1', 0):.4f}",
        f"{m.get('Hit@3', 0):.4f}",
        f"{m.get(f'Hit@{k}', 0):.4f}",
        f"{m.get(f'Recall@{k}', 0):.4f}",
        f"{m.get('MRR', 0):.4f}",
        f"{m.get(f'nDCG@{k}', 0):.4f}",
    ]


def build_report(results: list[dict], mode: str, k: int) -> tuple[dict, str]:
    overall = compute_metrics(results, k)
    by_extraction = _breakdown(results, "extraction_method", k)
    by_doc = _breakdown(results, "expected_source", k)
    by_access = _breakdown(results, "access_level", k)
    by_qtype = _breakdown(results, "q_type", k)

    json_report = {
        "mode": mode,
        "k": k,
        "n": len(results),
        "overall": overall,
        "by_extraction_method": by_extraction,
        "by_document": by_doc,
        "by_access_level": by_access,
        "by_question_type": by_qtype,
        "cases": [
            {
                "question": r["question"],
                "expected_source": r["expected_source"],
                "access_level": r["access_level"],
                "q_type": r["q_type"],
                "extraction_method": r["extraction_method"],
                "first_hit_rank": r["first_hit_rank"],
                "retrieved_count": r["retrieved_count"],
                "top_sources": r.get("top_sources", []),
                "hit": r["first_hit_rank"] is not None and r["first_hit_rank"] < k,
            }
            for r in results
        ],
    }

    # ── Markdown ─────────────────────────────────────────────────────────
    headers = ["Group", "N", "Hit@1", "Hit@3", f"Hit@{k}", f"Recall@{k}", "MRR", f"nDCG@{k}"]
    md_lines = [
        f"# Retrieval Evaluation Report — Phase 0 Baseline",
        f"",
        f"**Mode:** `{mode}`  |  **k = {k}**  |  **Questions: {len(results)}**",
        f"",
        f"## Overall Metrics",
        f"",
        _md_table([_metrics_to_row("All questions", overall, k)], headers),
        f"",
        f"## Breakdown by Extraction Method",
        f"",
        _md_table(
            [_metrics_to_row(label, m, k) for label, m in by_extraction.items()], headers
        ),
        f"",
        f"## Breakdown by Question Type",
        f"",
        _md_table(
            [_metrics_to_row(label, m, k) for label, m in by_qtype.items()], headers
        ),
        f"",
        f"## Breakdown by Access Level",
        f"",
        _md_table(
            [_metrics_to_row(label, m, k) for label, m in by_access.items()], headers
        ),
        f"",
        f"## Breakdown by Document",
        f"",
        _md_table(
            [_metrics_to_row(label, m, k) for label, m in by_doc.items()], headers
        ),
        f"",
        f"## Per-Question Detail",
        f"",
    ]

    q_headers = ["#", "Q", "Expected Source", "Type", "Rank", "Hit?"]
    q_rows = []
    for i, r in enumerate(results, 1):
        rank = r["first_hit_rank"]
        hit_flag = "✓" if (rank is not None and rank < k) else "✗"
        rank_str = str(rank + 1) if rank is not None else "—"
        q_rows.append([
            str(i),
            r["question"][:70] + ("…" if len(r["question"]) > 70 else ""),
            r["expected_source"][:45],
            r["q_type"],
            rank_str,
            hit_flag,
        ])
    md_lines.append(_md_table(q_rows, q_headers))
    md_lines.append("")

    # Missed queries
    missed = [r for r in results if r["first_hit_rank"] is None or r["first_hit_rank"] >= k]
    if missed:
        md_lines += [f"## Missed Queries ({len(missed)})", ""]
        for r in missed:
            md_lines.append(f"- **Q:** {r['question']}")
            md_lines.append(f"  - Expected: `{r['expected_source']}`")
            md_lines.append(f"  - Top retrieved: {r.get('top_sources', [])[:3]}")
            md_lines.append("")

    return json_report, "\n".join(md_lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval-only evaluation (no LLM generation).")
    parser.add_argument(
        "--bm25-only", action="store_true",
        help="Use BM25 only (fast, zero API calls).",
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="Retrieve top-k docs per query (default 5).",
    )
    parser.add_argument(
        "--output-dir", default="reports",
        help="Directory to write JSON + Markdown reports (default: reports/).",
    )
    args = parser.parse_args()

    mode = "bm25-only" if args.bm25_only else "hybrid"
    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running retrieval evaluation — mode={mode}, k={args.k}, n={len(EVAL_CASES)} questions")

    if args.bm25_only:
        results = _run_bm25_only(EVAL_CASES, args.k)
    else:
        results = _run_hybrid(EVAL_CASES, args.k)

    json_report, md_report = build_report(results, mode, args.k)

    json_path = out_dir / "baseline_retrieval.json"
    md_path = out_dir / "baseline_retrieval.md"
    json_path.write_text(json.dumps(json_report, indent=2), encoding="utf-8")
    md_path.write_text(md_report, encoding="utf-8")

    print(f"\nReports saved to:")
    print(f"  {json_path}")
    print(f"  {md_path}")
    print()

    # Print summary table
    ov = json_report["overall"]
    k = args.k
    print("=" * 55)
    print(f"  OVERALL (n={ov['n']}, mode={mode}, k={k})")
    print("=" * 55)
    print(f"  Hit@1      : {ov['Hit@1']:.4f}")
    print(f"  Hit@3      : {ov['Hit@3']:.4f}")
    print(f"  Hit@{k:<3}    : {ov.get(f'Hit@{k}', 0):.4f}")
    print(f"  Recall@{k:<3} : {ov.get(f'Recall@{k}', 0):.4f}")
    print(f"  MRR        : {ov['MRR']:.4f}")
    print(f"  nDCG@{k:<3}   : {ov.get(f'nDCG@{k}', 0):.4f}")
    print()
    print("By extraction method:")
    for label, m in json_report["by_extraction_method"].items():
        print(f"  [{label}] n={m['n']}  Hit@1={m['Hit@1']:.4f}  MRR={m['MRR']:.4f}")
    print()
    print("By question type:")
    for label, m in json_report["by_question_type"].items():
        print(f"  [{label}] n={m['n']}  Hit@1={m['Hit@1']:.4f}  MRR={m['MRR']:.4f}")
    print()

    missed = sum(1 for r in results if r["first_hit_rank"] is None or r["first_hit_rank"] >= k)
    print(f"Missed: {missed}/{len(EVAL_CASES)}")
    raise SystemExit(0 if missed == 0 else 1)


if __name__ == "__main__":
    main()
