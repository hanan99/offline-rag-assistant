#!/usr/bin/env python3
"""
ts=$(date +%F)
python3 scripts/tools/merge_jsonl_files.py \
  --in data/export/Chunked/wiki_all_merged_2026-08-24.chunked.jsonl \
       data/export/Chunked/znuny_chunked_2026-08-24.jsonl \
  --out data/export/All_combined_$ts.jsonl \
  --dedup-key id
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Iterable, Optional, Set


def log(msg: str) -> None:
    """
    Prints progress and warning messages to stderr immediately.

    Using stderr keeps log messages separate from normal program output
    and makes them visible in terminal sessions, nohup logs, and debugging runs.
    """
    print(msg, file=sys.stderr, flush=True)


def iter_jsonl(path: str) -> Iterable[Dict]:
    """
    Reads a JSONL file line by line and yields one parsed JSON object at a time.

    Behavior:
    - skips empty lines
    - skips invalid JSON lines with a warning
    - skips JSON values that are not dictionaries
    - yields only valid JSON objects (dicts)

    This is memory-efficient because it does not load the full file at once.
    """
    # Open the input file in text mode using UTF-8 encoding
    with open(path, "r", encoding="utf-8") as f:
        # Read one line at a time and keep track of the line number for warnings
        for line_no, line in enumerate(f, start=1):
            # Remove surrounding whitespace and newline characters
            line = line.strip()

            # Ignore completely empty lines
            if not line:
                continue

            try:
                # Parse the current line as JSON
                obj = json.loads(line)
            except Exception as e:
                # If the line is not valid JSON, log a warning and skip it
                log(f"[WARN] Skipping invalid JSON in {path}:{line_no} -> {e}")
                continue

            # JSONL rows should normally be JSON objects (Python dicts)
            if not isinstance(obj, dict):
                log(f"[WARN] Skipping non-object JSON in {path}:{line_no}")
                continue

            # Return one valid JSON object to the caller
            yield obj


def ensure_parent_dir(path: str) -> None:
    """
    Ensures that the parent directory of the given file path exists.

    Example:
    If the output path is 'data/export/merged.jsonl',
    this function creates 'data/export' if it does not already exist.
    """
    # Extract the directory part of the path
    parent = os.path.dirname(path)

    # Only create directories if a parent directory is present
    if parent:
        os.makedirs(parent, exist_ok=True)


def merge_files(
    inputs: list[str],
    output: str,
    dedup_key: Optional[str] = "id",
) -> None:
    """
    Merges multiple JSONL files into a single JSONL output file.

    Args:
        inputs: List of input JSONL file paths.
        output: Path of the merged JSONL file to write.
        dedup_key: Field name used to detect duplicates.
                   If None, deduplication is disabled.

    Behavior:
    - reads input files one by one
    - parses each JSONL row safely
    - optionally removes duplicates using the selected key
    - writes valid rows into the output JSONL file
    - logs per-file and final summary statistics
    """
    # Make sure the output folder exists before opening the file
    ensure_parent_dir(output)

    # Stores already-seen deduplication values, e.g. ids
    seen: Set[str] = set()

    # Global counters across all files
    total_read = 0
    total_written = 0
    total_skipped_dupes = 0

    # Open the merged output file in write mode
    with open(output, "w", encoding="utf-8") as out_f:
        # Process each input file in the given order
        for path in inputs:
            log(f"[INFO] Reading: {path}")

            # Skip missing files but do not stop the whole merge
            if not os.path.exists(path):
                log(f"[WARN] File does not exist, skipping: {path}")
                continue

            # Per-file counters for logging
            file_read = 0
            file_written = 0
            file_dupes = 0

            # Read the current input file object by object
            for obj in iter_jsonl(path):
                total_read += 1
                file_read += 1

                # Run duplicate detection only if a dedup key is configured
                if dedup_key:
                    # Read the chosen deduplication field from the object
                    key_val = obj.get(dedup_key)

                    # If the object has no such key, keep it but warn the user
                    if key_val is None:
                        log(f"[WARN] Missing dedup key '{dedup_key}', writing anyway.")
                    else:
                        # Convert the key to string so comparison is consistent
                        key_str = str(key_val)

                        # If we already wrote this key before, skip this row
                        if key_str in seen:
                            total_skipped_dupes += 1
                            file_dupes += 1
                            continue

                        # Mark this key as already written
                        seen.add(key_str)

                # Write the object as one JSON line in the output file
                out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")

                file_written += 1
                total_written += 1

            # Log a summary for the current file
            log(
                f"[INFO] Done {path} | read={file_read} written={file_written} dupes_skipped={file_dupes}"
            )

    # Log a final summary after all files are processed
    log(
        f"[DONE] Merge complete | total_read={total_read} total_written={total_written} "
        f"dupes_skipped={total_skipped_dupes} output={output}"
    )


def main() -> None:
    """
    Parses command-line arguments and starts the JSONL merge process.

    Expected usage example:
        python3 scripts/tools/merge_jsonl_files.py \
          --in file1.jsonl file2.jsonl file3.jsonl \
          --out merged.jsonl \
          --dedup-key id
    """
    # Create the CLI argument parser
    ap = argparse.ArgumentParser(
        description="Merge multiple JSONL files into one JSONL file."
    )

    # Input files: one or more JSONL files to merge
    ap.add_argument(
        "--in",
        dest="inputs",
        nargs="+",
        required=True,
        help="Input JSONL files to merge",
    )

    # Output file: merged JSONL result
    ap.add_argument(
        "--out",
        required=True,
        help="Output merged JSONL file",
    )

    # Optional deduplication field; default is 'id'
    ap.add_argument(
        "--dedup-key",
        default="id",
        help="Field used for deduplication (default: id). Use '' to disable.",
    )

    # Read the CLI values
    args = ap.parse_args()

    # If user passes an empty string, disable deduplication
    dedup_key = args.dedup_key if args.dedup_key else None

    # Run the merge operation
    merge_files(inputs=args.inputs, output=args.out, dedup_key=dedup_key)


# Run the script only when executed directly from the command line
if __name__ == "__main__":
    main()