#!/usr/bin/env python3
import json
import sys
from collections import Counter

def validate_chunks(filepath):
    stats = {
        "total": 0,
        "valid_json": 0,
        "invalid_json": 0,
        "missing_id": 0,
        "missing_text": 0,
        "empty_text": 0,
        "content_types": Counter(),
    }
    
    print(f"Validating {filepath}...\n")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            stats["total"] += 1
            
            try:
                record = json.loads(line)
                stats["valid_json"] += 1
                
                if not record.get("id"):
                    stats["missing_id"] += 1
                
                if not record.get("text"):
                    stats["missing_text"] += 1
                
                if not (record.get("text") or "").strip():
                    stats["empty_text"] += 1
                
                ct = record.get("content_type", "unknown")
                stats["content_types"][ct] += 1
                
            except json.JSONDecodeError as e:
                stats["invalid_json"] += 1
                if stats["invalid_json"] <= 3:
                    print(f"❌ Line {line_no}: {e}")
    
    # Print results
    print(f"Total lines: {stats['total']}")
    print(f"✅ Valid JSON: {stats['valid_json']}")
    print(f"❌ Invalid JSON: {stats['invalid_json']}")
    print(f"Missing id: {stats['missing_id']}")
    print(f"Missing text: {stats['missing_text']}")
    print(f"Empty text: {stats['empty_text']}")
    
    print(f"\nContent Types:")
    for ct, count in stats["content_types"].most_common():
        pct = (count / stats["total"] * 100) if stats["total"] > 0 else 0
        print(f"  {ct}: {count} ({pct:.1f}%)")
    
    # Overall verdict
    print(f"\n{'='*50}")
    if stats["invalid_json"] == 0 and stats["empty_text"] == 0:
        print("✅ CHUNKS ARE WELL-STRUCTURED!")
        return True
    else:
        print("⚠️  Some issues detected - review above")
        return False

if __name__ == "__main__":
    filepath = "data/export/Chunked/wiki_all_merged_2026-08-24.chunked.jsonl"
    validate_chunks(filepath)

