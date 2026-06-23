#!/usr/bin/env python3
"""Summarize polyhedral evidence readiness from baseline JSON sidecars."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def schedule_class(doc: dict) -> str:
    orig = doc.get("original_schedule") or {}
    if isinstance(orig, dict):
        return orig.get("schedule_semantics_class", "unknown")
    return doc.get("schedule_semantics_class", "unknown")


def summarize(path: Path) -> dict:
    doc = json.loads(path.read_text())
    ev = doc.get("isl_evidence_summary", {})
    r = doc.get("polyhedral_evidence_readiness", {})
    waw = doc.get("waw_diagnostics_summary", {})
    pdfg = doc.get("polyhedral_dataflow_graph", {})
    edges = pdfg.get("edges", []) if pdfg.get("enabled", True) else []
    red = doc.get("reductions", {})
    bank = doc.get("array_banking_diagnostics", {})
    return {
        "kernel": path.stem,
        "schedule_class": schedule_class(doc),
        "core_fallback": ev.get("text_reparse_fallback_count", -1),
        "dependence_facts": len(doc.get("dependence_facts", [])),
        "waw_exists": waw.get("waw_relation_exists_count", 0),
        "reductions": len(red.get("candidates", [])) if isinstance(red, dict) else 0,
        "banking": len(bank.get("candidates", [])) if isinstance(bank, dict) else 0,
        "pdfg_edges": len(edges),
        "ready_schema": r.get("ready_for_schema_graph"),
        "ready_pc": r.get("ready_for_producer_consumer_proof"),
        "ready_memory": r.get("ready_for_memory_plan"),
        "ready_hls": r.get("ready_for_hls_emit_bridge"),
        "ready_pdfg_v2": r.get("ready_for_pdfg_v2"),
        "pc_blockers": "; ".join(r.get("producer_consumer_blockers", [])),
        "hls_blockers": "; ".join(r.get("hls_emit_blockers", [])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "json_dir",
        type=Path,
        help="Directory containing *.json baseline sidecars",
    )
    parser.add_argument(
        "--kernels",
        nargs="*",
        default=[
            "gesummv",
            "gemm",
            "atax",
            "bicg",
            "mvt",
            "k2mm",
            "k3mm",
        ],
    )
    args = parser.parse_args()
    fields = [
        "kernel",
        "schedule_class",
        "core_fallback",
        "dependence_facts",
        "waw_exists",
        "reductions",
        "banking",
        "pdfg_edges",
        "ready_schema",
        "ready_pc",
        "ready_memory",
        "ready_hls",
        "ready_pdfg_v2",
        "pc_blockers",
        "hls_blockers",
    ]
    print(",".join(fields))
    for name in args.kernels:
        path = args.json_dir / f"{name}.json"
        if not path.exists():
            print(f"{name},missing,,,,,,,,,,,,,", file=sys.stderr)
            continue
        row = summarize(path)
        print(",".join(str(row.get(f, "")) for f in fields))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
