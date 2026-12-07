#!/usr/bin/env bash
# Clone every upstream provider repo at the commit the demos were built against (see upstream.tsv).
set -euo pipefail
cd "$(dirname "$0")"
tail -n +2 upstream.tsv | while IFS=$'\t' read -r path url commit; do
  [ -z "$path" ] && continue
  if [ -d "$path/.git" ]; then echo "= $path (đã có)"; continue; fi
  echo "+ $path <- $url @ $commit"
  git clone --quiet "$url" "$path"
  git -C "$path" checkout --quiet "$commit"
done
echo "Xong. Cài môi trường từng provider: xem README.md trong thư mục của nó."
