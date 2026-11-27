#!/usr/bin/env bash
# Sync the public parts of labs/learning-notes into the public repo (github.com/freemty/notes) and push.
# Usage: bash _build/publish.sh [clone_dir]   (default clone dir: ~/notes-public)
# Served by GitHub Pages at https://freemty.github.io/notes/
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")/.." && pwd)"
dest="${1:-$HOME/notes-public}"
[[ -d "$dest/.git" ]] || git clone -q https://github.com/freemty/notes.git "$dest"
for d in "$here"/*/; do
  t="$(basename "$d")"; [[ "$t" == _* ]] && continue
  [[ -f "$d/$t.md" ]] || continue
  bash "$here/build.sh" "$t" >/dev/null
  mkdir -p "$dest/$t"
  cp "$d/$t.md" "$d/index.html" "$dest/$t/"
  [[ -f "$d/$t.pdf" ]] && cp "$d/$t.pdf" "$dest/$t/"
done
rsync -a --delete --exclude '__pycache__' "$here/_build/" "$dest/_build/"
cp "$here/build.sh" "$here/index.html" "$dest/"
cp "$here/README.md" "$dest/README.md"
touch "$dest/.nojekyll"
cd "$dest"
git add -A
if git diff --cached --quiet; then echo "nothing to publish"; exit 0; fi
git commit -q -m "docs: update notes ($(date +%F))" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q origin HEAD
echo "published to https://freemty.github.io/notes/"
