#!/usr/bin/env python3
#scripts/tools/json_array_to_jsonl.py
"""

python3 scripts/tools/json_array_to_jsonl.py \
  --in data/export/wiki2_api_export_2026-08-24.jsonl \
  --out data/export/wiki2_api_export_2026-08-24.converted.jsonl

cd ~/company-chatbot

python3 scripts/tools/json_array_to_jsonl.py \
  --in data/export/wiki39_api_export_2026-08-24_151902.jsonl\
  --out data/export//wiki39_api_export_2026-08-24_151902.converted.jsonl
  
"""
import argparse
import json
import os
import sys

def log(msg):
    print(msg, file=sys.stderr, flush=True)

def convert(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array at top level, got {type(data)}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as out:
        for record in data:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    log(f"[DONE] Converted {len(data)} records -> {output_path}")

def main():
    ap = argparse.ArgumentParser(description="Convert JSON array file to JSONL.")
    ap.add_argument("--in", dest="input_path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    convert(args.input_path, args.out)

if __name__ == "__main__":
    main()