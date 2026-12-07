#!/usr/bin/env bash
# Pack the built index and section files and publish them as the `data-snapshot` release asset.
# CI downloads this instead of re-embedding (about 25 min on CPU). Re-run after the update job changes the data.
set -euo pipefail
cd "$(dirname "$0")/.."
tar czf /tmp/snapshot.tar.gz data/chroma data/status.json data/processed/units.jsonl \
    data/finlex/aliens_act/sections_fi.jsonl data/finlex/aliens_act/sections_sv.jsonl
ls -lh /tmp/snapshot.tar.gz
if gh release view data-snapshot >/dev/null 2>&1; then
  gh release upload data-snapshot /tmp/snapshot.tar.gz --clobber
else
  gh release create data-snapshot /tmp/snapshot.tar.gz --prerelease \
    --title "Data snapshot" --notes "Built index and section files used by CI. Rebuild with scripts/make_snapshot.sh."
fi
