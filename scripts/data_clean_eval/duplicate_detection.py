#!/usr/bin/env python3
"""
Real duplicate detection - check for same source document embedded multiple times
"""
import requests
from collections import Counter

QDRANT_URL = "http://localhost:6333"
COLLECTION = "all_docs_e5_large_v3"

print(f"🔍 Checking for REAL duplicates in {COLLECTION}")
print(f"   (same source document embedded multiple times)")
print(f"   Qdrant: {QDRANT_URL}")

# Get collection info
info_resp = requests.get(f"{QDRANT_URL}/collections/{COLLECTION}")
points_count = info_resp.json()['result']['points_count']
print(f"   Total points: {points_count}")

# Fetch ALL points and track parent_ids
print(f"\n📥 Fetching all {points_count} documents...")
parent_ids = []
chunk_info = []
offset = 0
limit = 1000

while offset < points_count:
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll",
        json={"limit": limit, "offset": offset, "with_payload": True}
    )
    points = resp.json()['result']['points']
    
    if not points:
        break
    
    for p in points:
        payload = p['payload']
        parent_id = payload.get('parent_id', 'unknown')
        source = payload.get('source', 'unknown')
        chunk_index = payload.get('meta', {}).get('chunk_index', 1)
        chunk_total = payload.get('meta', {}).get('chunk_total', 1)
        
        parent_ids.append(parent_id)
        chunk_info.append({
            'parent_id': parent_id,
            'source': source,
            'chunk_index': chunk_index,
            'chunk_total': chunk_total
        })
    
    offset += limit
    print(f"   Fetched {min(offset, points_count)} / {points_count}", end='\r')

print(f"\n\n🔎 Analyzing {len(parent_ids)} documents for duplicates...")

# Count parent_ids (source documents)
parent_counts = Counter(parent_ids)

# Find actual duplicates: same parent_id appearing more than it should
# For a chunked document: parent_id should appear exactly chunk_total times
# If it appears more, something's wrong

duplicates = {}
for parent_id, count in parent_counts.items():
    # Find the chunk_total for this parent
    matching_chunks = [c for c in chunk_info if c['parent_id'] == parent_id]
    if matching_chunks:
        expected_count = matching_chunks[0]['chunk_total']
        if count > expected_count:
            duplicates[parent_id] = {
                'actual': count,
                'expected': expected_count,
                'excess': count - expected_count
            }

print(f"\n{'='*70}")
print(f"DOCUMENT-LEVEL DUPLICATE DETECTION")
print(f"{'='*70}")

if duplicates:
    total_excess = sum(d['excess'] for d in duplicates.values())
    excess_rate = total_excess / len(parent_ids) * 100
    
    print(f"\n🚨 FOUND {len(duplicates)} source documents with EXCESS embeddings:")
    print(f"    Total excess points: {total_excess} / {len(parent_ids)} ({excess_rate:.2f}%)")
    
    print(f"\n    Top 10 worst offenders:")
    sorted_dups = sorted(duplicates.items(), key=lambda x: x[1]['excess'], reverse=True)
    for i, (parent_id, info) in enumerate(sorted_dups[:10], 1):
        print(f"    {i}. {parent_id}")
        print(f"       Expected: {info['expected']} chunks, Got: {info['actual']} (excess: +{info['excess']})")
    
    if excess_rate < 1:
        print(f"\n✅ PASS: <1% excess duplicates")
    elif excess_rate < 5:
        print(f"\n⚠️  CAUTION: {excess_rate:.2f}% excess duplicates (minor issue)")
    else:
        print(f"\n🔴 FAIL: {excess_rate:.2f}% excess duplicates (serious problem)")
else:
    print(f"\n✅ PASS: No document-level duplicates found!")
    print(f"    Each source document embedded exactly as many times as its chunk_total")
    print(f"    Total unique source documents: {len(parent_counts)}")

print(f"{'='*70}\n")