#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "== company-chatbot cleanup report (dry-run) =="
echo "Repo root: $ROOT"
echo

# Directories we never touch
exclude_dirs=(
  "./qdrant_storage"
  "./models"
  "./data/export"
  "./data/dumps"
  "./nginx/certs"
  "./app/data/export"
  "./app/data/dumps"
)
exclude_expr=()
for d in "${exclude_dirs[@]}"; do exclude_expr+=( -path "$d" -prune -o ); done

list() {
  # $1: description, $2..: find predicates
  local desc="$1"; shift
  echo "---- $desc ----"
  # total size (guarded so empty sets don't kill the script)
  find . \( "${exclude_expr[@]}" -type f \( "$@" \) -print0 \) \
    | xargs -0 -r du -ch 2>/dev/null \
    | tail -n1 | sed 's/total$/total size/' || echo "0B total size"
  # count
  find . \( "${exclude_expr[@]}" -type f \( "$@" \) -print \) \
    | wc -l | awk '{print "count: "$1}'
  echo
}

echo "== Top disk usage at repo root =="
du -sh ./* ./.??* 2>/dev/null | sort -h | tail -n 20
echo

# Categories to review
list "Backups & snapshots (*.tgz, *.snapshot, *.sha256.txt, backup_* files)" \
  -iname '*.tgz' -o -iname '*.tar.gz' -o -iname '*.snapshot' -o -iname '*.sha256.txt' -o -name 'backup_*'

list "Old compose/.env backups (*.bak*)" \
  -name 'docker-compose*.bak*' -o -name '.env.bak*' -o -name '*.bak.*' -o -name '*.bak_*'

list "Code backups & editor junk (*.orig, *~)" \
  -name '*.orig' -o -name '*~'

list "Python caches (__pycache__, *.pyc)" \
  -path '*/__pycache__/*' -o -name '*.pyc'

list "Logs (logs/**, data/export/logs/**)" \
  -path './logs/*' -o -path './data/export/logs/*'

list "Duplicate tree docs (PROJECT_TREE.*)" \
  -name 'PROJECT_TREE.*'

list "Staging MariaDB datadirs (.staging-mariadb, .staging-mwdb)" \
  -path './.staging-mariadb/*' -o -path './.staging-mwdb/*'

list "Tmp files (tmp/**)" \
  -path './tmp/*'

echo "== Biggest 15 files overall (excluding critical dirs) =="
find . \( "${exclude_expr[@]}" -type f -print \) -printf '%s\t%p\n' 2>/dev/null \
 | sort -nr | head -n 15 | awk '{printf "%8.2f MiB\t%s\n", $1/1024/1024, $2}'
echo

echo "== SUMMARY =="
echo "Review the categories above. Next step will MOVE selected items to ./trash/ (not delete)."
