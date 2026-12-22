#!/usr/bin/env python3
import os, sys, json, argparse, requests

def qdrant_url() -> str:
    return os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/")

def get_collection(url: str, coll: str) -> requests.Response:
    return requests.get(f"{url}/collections/{coll}", timeout=10)

def delete_collection(url: str, coll: str) -> requests.Response:
    return requests.delete(f"{url}/collections/{coll}", timeout=30)

def create_collection(url: str, coll: str, size: int, distance: str) -> requests.Response:
    payload = {"vectors": {"size": int(size), "distance": str(distance)}}
    return requests.put(f"{url}/collections/{coll}", json=payload, timeout=15)

def schema_ok(resp_json: dict, size: int, distance: str) -> bool:
    """Accept either old or new Qdrant shapes; check size & distance."""
    try:
        body = resp_json.get("result") or {}
        cfg  = body.get("config", body)
        vecs = cfg.get("params", {}).get("vectors") or cfg.get("vectors") or {}
        s, d = None, None
        if isinstance(vecs, dict) and "size" in vecs and "distance" in vecs:
            s, d = vecs["size"], vecs["distance"]
        elif isinstance(vecs, dict):
            # multi-vector form: {"myvec": {"size":..., "distance":...}}
            for _, spec in vecs.items():
                if isinstance(spec, dict) and "size" in spec and "distance" in spec:
                    s, d = spec["size"], spec["distance"]
                    break
        return int(s) == int(size) and str(d).lower() == str(distance).lower()
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser(description="Reset or ensure a Qdrant collection")
    ap.add_argument("--collection", required=True, help="Collection name (e.g., parent_plus_wiki)")
    ap.add_argument("--vector-size", type=int, default=1024, help="Vector size (default 1024)")
    ap.add_argument("--distance", default="Cosine", help="Distance metric (Cosine, Dot, Euclidean)")
    ap.add_argument("--recreate", action="store_true", help="Delete if exists, then create fresh")
    args = ap.parse_args()

    url  = qdrant_url()
    coll = args.collection
    size = args.vector_size
    dist = args.distance

    print(f"[cfg] QDRANT_URL={url}  collection={coll}  size={size}  distance={dist}")

    if args.recreate:
        r = delete_collection(url, coll)
        print("DELETE:", r.status_code, r.text[:200])
        c = create_collection(url, coll, size, dist)
        c.raise_for_status()
        print("CREATE:", c.status_code, c.text[:200])
    else:
        # ensure mode: create if missing; otherwise verify schema
        g = get_collection(url, coll)
        if g.status_code == 404:
            c = create_collection(url, coll, size, dist)
            c.raise_for_status()
            print("CREATE:", c.status_code, c.text[:200])
        elif g.status_code == 200:
            ok = schema_ok(g.json(), size, dist)
            print("EXISTS: schema_ok=", ok)
            if not ok:
                print("Schema differs. Use --recreate to rebuild.", file=sys.stderr)
                sys.exit(2)
        else:
            print("Unexpected GET status:", g.status_code, g.text[:200], file=sys.stderr)
            sys.exit(1)

    # Verify
    gv = get_collection(url, coll)
    print("VERIFY:", gv.status_code)
    if gv.ok:
        js = gv.json()
        print(json.dumps(js.get("result", js), indent=2)[:800])

if __name__ == "__main__":
    main()
