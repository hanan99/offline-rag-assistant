#!/usr/bin/env python3
"""
Aggregate and compare evaluation results across multiple LLM models.

Usage:
    python aggregate_eval_results.py results/sweep_*.jsonl --output comparison.csv

This reads summary records from all JSONL files and creates a comparison table.
"""

import argparse
import csv
import glob
import json
import sys
from typing import Any, Dict, List, Optional
from pathlib import Path


def extract_summary(jsonl_path: str) -> Optional[Dict[str, Any]]:
    """
    Read a JSONL file and extract the final summary record.
    """
    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                if record.get('record_type') == 'summary':
                    return record
    except Exception as e:
        print(f"Error reading {jsonl_path}: {e}", file=sys.stderr)
    return None


def model_name_from_path(path: str) -> str:
    """
    Try to infer model name from file path.
    E.g., results/sweep_gemma2_9b.jsonl -> gemma2:9b
    """
    stem = Path(path).stem
    # Remove 'sweep_' prefix if present
    if stem.startswith('sweep_'):
        stem = stem[6:]
    # Replace underscores with colons in model names (gemma2_9b -> gemma2:9b)
    # This is heuristic; may need manual override
    return stem


def build_comparison_row(
    model_name: str,
    summary: Dict[str, Any],
    jsonl_path: str,
) -> Dict[str, Any]:
    """
    Build a single row of the comparison table from a summary record.
    """
    def safe_pct(numerator, denominator):
        if denominator and denominator > 0:
            return round(100 * numerator / denominator, 1)
        return None

    answer_correct_data = summary.get('answer_correctness') or {}
    citation_data = summary.get('citation_grounding') or {}
    judge_data = summary.get('judge') or {}
    italian_data = summary.get('italian_quality') or {}
    determinism_data = summary.get('determinism') or {}
    timing_data = summary.get('timing') or {}

    correct = answer_correct_data.get('correct', 0)
    checked = answer_correct_data.get('checked', 0)
    citations_match = citation_data.get('matches_gold', 0)
    citations_checked = citation_data.get('checked', 0)
    judge_supported = judge_data.get('supported', 0)
    judge_checked = judge_data.get('checked', 0)
    italian_natural = italian_data.get('natural', 0)
    italian_checked = italian_data.get('checked', 0)
    determinism_consistent = determinism_data.get('consistent', 0)
    determinism_checked = determinism_data.get('checked', 0)

    timing_avg = (timing_data.get('average') or {})
    client_e2e = timing_avg.get('client_e2e_ms')
    api_total = timing_avg.get('api_total_ms')
    gen_ms = timing_avg.get('generation_ms')
    rerank_ms = timing_avg.get('rerank_ms')
    retrieval_ms = timing_avg.get('retrieval_ms')

    row = {
        'model': model_name,
        'file': jsonl_path,
        'queries': summary.get('queries', 0),
        'errors': summary.get('errors', 0),

        # Answer correctness
        'correct_count': correct,
        'correct_checked': checked,
        'correct_pct': safe_pct(correct, checked),

        # Citation grounding
        'citation_match_count': citations_match,
        'citation_match_checked': citations_checked,
        'citation_match_pct': safe_pct(citations_match, citations_checked),

        # Judge faithfulness
        'judge_supported_count': judge_supported,
        'judge_checked': judge_checked,
        'judge_supported_pct': safe_pct(judge_supported, judge_checked),

        # Italian quality
        'italian_natural_count': italian_natural,
        'italian_checked': italian_checked,
        'italian_natural_pct': safe_pct(italian_natural, italian_checked),

        # Determinism
        'determinism_consistent_count': determinism_consistent,
        'determinism_checked': determinism_checked,
        'determinism_consistent_pct': safe_pct(determinism_consistent, determinism_checked),

        # Timing (milliseconds)
        'client_e2e_ms': client_e2e,
        'api_total_ms': api_total,
        'generation_ms': gen_ms,
        'rerank_ms': rerank_ms,
        'retrieval_ms': retrieval_ms,
    }

    # Per-category breakdown
    by_category = summary.get('by_category') or {}
    for cat_name, cat_stats in sorted(by_category.items()):
        cat_correct = cat_stats.get('correct', 0)
        cat_total = cat_stats.get('total', 0)
        cat_pct = safe_pct(cat_correct, cat_total)
        row[f'cat_{cat_name}_correct'] = cat_pct

    return row


def main() -> None:
    p = argparse.ArgumentParser(
        description="Aggregate evaluation results across multiple LLM models"
    )
    p.add_argument(
        'files',
        nargs='*',
        help='JSONL files or glob patterns (e.g., results/sweep_*.jsonl)'
    )
    p.add_argument(
        '--output', '-o',
        default='llm_comparison.csv',
        help='Output CSV file (default: llm_comparison.csv)'
    )
    p.add_argument(
        '--model-names',
        type=str,
        help='Comma-separated model names to override auto-detection (e.g., "gemma2:9b,qwen3:8b")'
    )
    args = p.parse_args()

    if not args.files:
        print("Usage: python aggregate_eval_results.py results/sweep_*.jsonl --output comparison.csv", file=sys.stderr)
        sys.exit(1)

    # Resolve glob patterns and collect files
    all_files = []
    for pattern in args.files:
        expanded = glob.glob(pattern)
        if expanded:
            all_files.extend(expanded)
        else:
            # Not a glob, try as direct path
            all_files.append(pattern)

    all_files = sorted(set(all_files))  # Deduplicate and sort

    if not all_files:
        print(f"No files found matching: {args.files}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(all_files)} eval file(s):")
    for f in all_files:
        print(f"  - {f}")

    # Override model names if provided
    model_names_list = []
    if args.model_names:
        model_names_list = [m.strip() for m in args.model_names.split(',')]

    # Extract summaries and build comparison rows
    rows = []
    for idx, jsonl_path in enumerate(all_files):
        summary = extract_summary(jsonl_path)
        if not summary:
            print(f"⚠️  No summary found in {jsonl_path}, skipping", file=sys.stderr)
            continue

        # Get model name
        if model_names_list and idx < len(model_names_list):
            model_name = model_names_list[idx]
        else:
            model_name = model_name_from_path(jsonl_path)

        print(f"✓ Extracted summary for {model_name} from {jsonl_path}")

        row = build_comparison_row(model_name, summary, jsonl_path)
        rows.append(row)

    if not rows:
        print("No summaries extracted from any files.", file=sys.stderr)
        sys.exit(1)

    # Write CSV
    if rows:
        # Determine all keys (for dynamic column set, including per-category)
        all_keys = set()
        for row in rows:
            all_keys.update(row.keys())

        fieldnames = [
            'model', 'queries', 'errors',
            'correct_pct', 'correct_count', 'correct_checked',
            'citation_match_pct', 'citation_match_count', 'citation_match_checked',
            'judge_supported_pct', 'judge_supported_count', 'judge_checked',
            'italian_natural_pct', 'italian_natural_count', 'italian_checked',
            'determinism_consistent_pct', 'determinism_consistent_count', 'determinism_checked',
            'client_e2e_ms', 'api_total_ms', 'generation_ms', 'rerank_ms', 'retrieval_ms',
        ]

        # Add category columns
        for key in sorted(all_keys):
            if key.startswith('cat_') and key not in fieldnames:
                fieldnames.append(key)

        # Ensure file path is in there but at the end
        fieldnames.append('file')

        with open(args.output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval='')
            writer.writeheader()
            writer.writerows(rows)

        print(f"\n✅ Comparison table written to: {args.output}")

        # Print summary to stdout
        print("\n" + "="*100)
        print("QUICK COMPARISON")
        print("="*100)
        print(f"{'Model':<20} {'Correct':<10} {'Judge':<10} {'Italian':<10} {'E2E (ms)':<12} {'Gen (ms)':<10}")
        print("-"*100)
        for row in rows:
            model = row['model']
            correct = row.get('correct_pct')
            judge = row.get('judge_supported_pct')
            italian = row.get('italian_natural_pct')
            e2e = row.get('client_e2e_ms')
            gen = row.get('generation_ms')

            correct_str = f"{correct:.0f}%" if correct is not None else "—"
            judge_str = f"{judge:.0f}%" if judge is not None else "—"
            italian_str = f"{italian:.0f}%" if italian is not None else "—"
            e2e_str = f"{e2e:.0f}" if e2e is not None else "—"
            gen_str = f"{gen:.0f}" if gen is not None else "—"

            print(f"{model:<20} {correct_str:<10} {judge_str:<10} {italian_str:<10} {e2e_str:<12} {gen_str:<10}")

        print("="*100)

    else:
        print("No valid data to write.", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()