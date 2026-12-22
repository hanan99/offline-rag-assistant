#!/usr/bin/env python3
"""
qdrant_count.py — print the vector count for a Qdrant collection.

Works inside the api container (no curl needed).
Respects env vars: QDRANT_URL and QDRANT_COLLECTION, with CLI overrides.
"""

import os, sys, argparse, requests

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--collection",
                    default=os.getenv("QDRANT_COLLECTION", "parent_plus_wiki"),
                    help="Qdrant collection name (default: env QDRANT_COLLECTION or 'parent_plus_wiki')")
    ap.add_argument("--exact", action="store_true",
                    help="Ask Qdrant for exact count (slower). Default is approximate/fast.")
    ap.add_argument("--url", default=os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/"),
                    help="Qdrant base URL (default: env QDRANT_URL or http://qdrant:6333)")
    ap.add_argument("--timeout", type=float, default=10.0,
                    help="HTTP timeout in seconds (default: 10)")
    args = ap.parse_args()

    try:
        r = requests.post(
            f"{args.url}/collections/{args.collection}/points/count",
            json={"exact": bool(args.exact)},
            timeout=args.timeout,
        )
        print(f"HTTP {r.status_code} {r.text}")
        r.raise_for_status()
        data = r.json()
        cnt = (data.get("result") or {}).get("count")
        print(f"count={cnt}")
        return 0
    except requests.RequestException as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3

if __name__ == "__main__":
    raise SystemExit(main())
