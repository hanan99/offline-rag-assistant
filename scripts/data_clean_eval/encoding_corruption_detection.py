#!/usr/bin/env python3
"""Check for encoding errors, garbled text"""
import requests
import re

qdrant_url = "http://localhost:6333"
collection = "all_docs_e5_large_v3"

# Sample 50 random documents
resp = requests.post(
    f"{qdrant_url}/collections/{collection}/points/scroll",
    json={"limit": 50, "offset": 0, "with_payload": True}
)
points = resp.json()['result']['points']

issues = {
    'invalid_utf8': 0,
    'excessive_whitespace': 0,
    'too_short': 0,
    'no_text': 0,
    'all_numbers': 0,
}

for p in points:
    text = p['payload'].get('text', '')  # ← FIXED: was 'full_text'
    
    # Check 1: Invalid UTF-8 (replacement chars)
    if '�' in text:
        issues['invalid_utf8'] += 1
    
    # Check 2: Excessive whitespace (>50% spaces)
    if text and len(text) > 0:
        space_ratio = text.count(' ') / len(text)
        if space_ratio > 0.5:
            issues['excessive_whitespace'] += 1
    
    # Check 3: Very short chunks (<20 chars)
    if len(text) < 20 and len(text) > 0:
        issues['too_short'] += 1
    
    # Check 4: Missing text entirely
    if not text or len(text.strip()) == 0:
        issues['no_text'] += 1
    
    # Check 5: All numbers (broken chunking)
    if text and re.match(r'^\d+$', text.strip()):
        issues['all_numbers'] += 1

print(f"Data Quality Check ({len(points)} samples):")
for issue, count in issues.items():
    pct = count / len(points) * 100
    status = '✅' if pct < 5 else '⚠️' if pct < 10 else '🔴'
    print(f"  {status} {issue}: {count} ({pct:.1f}%)")

total_issues = sum(issues.values())
if total_issues == 0:
    print(f"\n✅ Data looks clean!")
else:
    pct_bad = total_issues / len(points) * 100
    if pct_bad < 5:
        print(f"\n⚠️  {pct_bad:.1f}% of chunks have quality issues (acceptable)")
    else:
        print(f"\n🔴 {pct_bad:.1f}% of chunks are corrupted (don't trust eval)")