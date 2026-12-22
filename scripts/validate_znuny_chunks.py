#!/usr/bin/env python3
"""
Validate Znuny chunked JSONL quality.
Usage:
  python3 scripts/validate_znuny_chunks.py data/export/Chunked/znuny_chunked_2026-08-24.jsonl
"""
import json
import sys
import re
from collections import defaultdict
from pathlib import Path

def validate_file(path: str):
    """Validate Znuny chunked JSONL quality."""
    
    stats = {
        "total_chunks": 0,
        "valid_json": 0,
        "invalid_json": 0,
        "missing_fields": defaultdict(int),
        "empty_text": 0,
        "text_lengths": [],
        "chunk_types": defaultdict(int),
        "sources": defaultdict(int),
        "statuses": defaultdict(int),
        "queues": defaultdict(int),
        "tickets_with_multiple_chunks": 0,
        "issues": [],
    }
    
    # Issues to track
    privacy_notice_count = 0
    broken_word_boundary_count = 0
    repeated_content_count = 0
    duplicates_seen = defaultdict(int)
    
    records_by_ticket = defaultdict(list)
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    record = json.loads(line)
                    stats["valid_json"] += 1
                except json.JSONDecodeError as e:
                    stats["invalid_json"] += 1
                    stats["issues"].append(f"Line {line_no}: Invalid JSON - {e}")
                    continue
                
                stats["total_chunks"] += 1
                
                # Check required fields
                required_fields = ["id", "source", "text", "content_type", "ticket_id", "title"]
                for field in required_fields:
                    if field not in record or record[field] is None:
                        stats["missing_fields"][field] += 1
                
                # Track by ticket
                ticket_id = record.get("ticket_id")
                records_by_ticket[ticket_id].append(record.get("id"))
                
                # Text quality
                text = record.get("text", "")
                if not text or not text.strip():
                    stats["empty_text"] += 1
                else:
                    text_len = len(text)
                    stats["text_lengths"].append(text_len)
                
                # Metadata quality
                chunk_type = record.get("ticket_chunk_type", "unknown")
                stats["chunk_types"][chunk_type] += 1
                
                source = record.get("source")
                stats["sources"][source] += 1
                
                status = record.get("status")
                if status:
                    stats["statuses"][status] += 1
                
                queue = record.get("queue")
                if queue:
                    stats["queues"][queue] += 1
                
                # Issue detection
                text_lower = text.lower()
                
                # Privacy notices
                if "nota informativa" in text_lower or "gdpr" in text_lower or "confidential" in text_lower:
                    privacy_notice_count += 1
                
                # Broken word boundaries (mid-word like "ggio per")
                if re.search(r'\b[a-z]{1,3}io\b|\bgg', text):
                    broken_word_boundary_count += 1
                
                # Check for duplicate content within same ticket
                text_key = re.sub(r'\s+', ' ', text_lower).strip()[:100]
                duplicates_seen[text_key] += 1
                
                if duplicates_seen[text_key] > 1:
                    repeated_content_count += 1
    
    except FileNotFoundError:
        print(f"[ERROR] File not found: {path}")
        return
    
    # Calculate statistics
    print("\n" + "="*70)
    print("ZNUNY CHUNK VALIDATION REPORT")
    print("="*70)
    
    print(f"\n[BASIC STATS]")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Valid JSON: {stats['valid_json']}")
    print(f"  Invalid JSON: {stats['invalid_json']}")
    print(f"  Empty text: {stats['empty_text']}")
    
    print(f"\n[TEXT LENGTH DISTRIBUTION]")
    if stats["text_lengths"]:
        lengths = sorted(stats["text_lengths"])
        print(f"  Min: {min(lengths)} chars")
        print(f"  Max: {max(lengths)} chars")
        print(f"  Median: {lengths[len(lengths)//2]} chars")
        print(f"  Average: {sum(lengths)/len(lengths):.0f} chars")
        print(f"  <100 chars: {sum(1 for l in lengths if l < 100)} ({100*sum(1 for l in lengths if l < 100)//len(lengths)}%)")
        print(f"  100-500 chars: {sum(1 for l in lengths if 100 <= l < 500)} ({100*sum(1 for l in lengths if 100 <= l < 500)//len(lengths)}%)")
        print(f"  500-2000 chars: {sum(1 for l in lengths if 500 <= l < 2000)} ({100*sum(1 for l in lengths if 500 <= l < 2000)//len(lengths)}%)")
        print(f"  >2000 chars: {sum(1 for l in lengths if l >= 2000)} ({100*sum(1 for l in lengths if l >= 2000)//len(lengths)}%)")
    
    print(f"\n[CHUNK TYPES]")
    for chunk_type, count in sorted(stats["chunk_types"].items(), key=lambda x: -x[1]):
        pct = 100 * count / stats["total_chunks"]
        print(f"  {chunk_type}: {count} ({pct:.1f}%)")
    
    print(f"\n[QUEUES]")
    for queue, count in sorted(stats["queues"].items(), key=lambda x: -x[1])[:10]:
        pct = 100 * count / stats["total_chunks"]
        print(f"  {queue}: {count} ({pct:.1f}%)")
    
    print(f"\n[STATUSES]")
    for status, count in sorted(stats["statuses"].items(), key=lambda x: -x[1]):
        pct = 100 * count / stats["total_chunks"]
        print(f"  {status}: {count} ({pct:.1f}%)")
    
    print(f"\n[TICKETS WITH MULTIPLE CHUNKS]")
    multi_chunk_tickets = sum(1 for chunks in records_by_ticket.values() if len(chunks) > 1)
    print(f"  Total tickets: {len(records_by_ticket)}")
    print(f"  Multi-chunk tickets: {multi_chunk_tickets} ({100*multi_chunk_tickets//len(records_by_ticket)}%)")
    
    print(f"\n[MISSING FIELDS]")
    if stats["missing_fields"]:
        for field, count in sorted(stats["missing_fields"].items(), key=lambda x: -x[1]):
            pct = 100 * count / stats["total_chunks"]
            print(f"  {field}: {count} ({pct:.1f}%)")
    else:
        print("  ✅ None - All fields present!")
    
    print(f"\n[QUALITY ISSUES DETECTED]")
    print(f"  Privacy notices remaining: {privacy_notice_count} ({100*privacy_notice_count//stats['total_chunks']}%)")
    print(f"  Broken word boundaries: {broken_word_boundary_count} ({100*broken_word_boundary_count//stats['total_chunks']}%)")
    print(f"  Repeated content: {repeated_content_count}")
    
    print(f"\n[SAMPLE ISSUE LOG] (First 5 issues)")
    for issue in stats["issues"][:5]:
        print(f"  - {issue}")
    
    print(f"\n[METADATA EXTRACTION QUALITY]")
    with open(path, 'r', encoding='utf-8') as f:
        ips_found = 0
        hostnames_found = 0
        versions_found = 0
        count = 0
        
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                count += 1
                if record.get("mentioned_ips"):
                    ips_found += 1
                if record.get("mentioned_hostnames"):
                    hostnames_found += 1
                if record.get("mentioned_software_versions"):
                    versions_found += 1
            except:
                pass
        
        print(f"  Chunks with IPs extracted: {ips_found}/{count} ({100*ips_found//count}%)")
        print(f"  Chunks with hostnames extracted: {hostnames_found}/{count} ({100*hostnames_found//count}%)")
        print(f"  Chunks with versions extracted: {versions_found}/{count} ({100*versions_found//count}%)")
    
    print(f"\n[VERDICT]")
    issues_score = (
        (stats["invalid_json"] == 0) * 25 +
        (stats["empty_text"] == 0) * 20 +
        (privacy_notice_count < stats["total_chunks"] * 0.1) * 15 +
        (broken_word_boundary_count < stats["total_chunks"] * 0.05) * 15 +
        (len(stats["missing_fields"]) == 0) * 25
    )
    
    print(f"  Quality score: {issues_score}/100")
    
    if issues_score >= 80:
        print("  ✅ EXCELLENT - Ready for embedding")
    elif issues_score >= 60:
        print("  ✅ GOOD - Ready for embedding (minor cleanup recommended)")
    else:
        print("  ⚠️ ACCEPTABLE - Can proceed, but cleanup recommended")
    
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 znuny_chunk_validator.py <path_to_jsonl>")
        sys.exit(1)
    
    validate_file(sys.argv[1])
