#!/usr/bin/env python3
"""Check if metadata matches actual content"""
import requests

qdrant_url = "http://localhost:6333"
collection = "all_docs_e5_large_v3"

# Sample 100 docs
resp = requests.post(
    f"{qdrant_url}/collections/{collection}/points/scroll",
    json={"limit": 100, "offset": 0, "with_payload": True}
)
points = resp.json()['result']['points']

metadata_mismatches = 0
mismatches_detail = []

for p in points:
    payload = p['payload']
    metadata_scope = payload.get('scope', 'unknown')  # 'italian', 'english', 'mixed'
    text = payload.get('text', '')  # ← FIXED: was 'full_text'
    
    # Simple language detection (Italian has common words like "il", "che", "e")
    italian_words = {'il', 'della', 'che', 'di', 'da', 'per', 'con', 'sono', 'e', 'è'}
    english_words = {'the', 'of', 'and', 'to', 'in', 'is', 'was', 'for', 'that', 'a'}
    
    italian_count = sum(1 for word in text.lower().split() if word in italian_words)
    english_count = sum(1 for word in text.lower().split() if word in english_words)
    
    detected_lang = 'italian' if italian_count > english_count else 'english'
    
    if detected_lang != metadata_scope and metadata_scope != 'mixed':
        metadata_mismatches += 1
        mismatches_detail.append({
            'id': payload.get('id', 'unknown'),
            'metadata': metadata_scope,
            'detected': detected_lang,
            'text_preview': text[:80]
        })

print(f"\n{'='*70}")
print(f"SCOPE/LANGUAGE METADATA ALIGNMENT CHECK")
print(f"{'='*70}")
print(f"\nScope Metadata Check ({len(points)} samples):")

mismatch_pct = metadata_mismatches / len(points) * 100
if mismatch_pct < 5:
    print(f"✅ Metadata aligns with content ({mismatch_pct:.1f}% mismatches, acceptable)")
else:
    print(f"⚠️  {mismatch_pct:.1f}% of docs have scope/language mismatches")

if mismatches_detail:
    print(f"\nExamples of mismatches (first 5):")
    for i, m in enumerate(mismatches_detail[:5], 1):
        print(f"  {i}. {m['id']}")
        print(f"     Metadata says: {m['metadata']}, but detected: {m['detected']}")
        print(f"     Text: '{m['text_preview']}...'")

print(f"{'='*70}\n")