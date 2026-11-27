#!/usr/bin/env bash
# Build one note to PDF:  bash build.sh <Topic>   (expects <Topic>/<Topic>.md)
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
topic="${1:?usage: build.sh <Topic>}"
topic="${topic%/}"
dir="$here/$topic"
src="$dir/$topic.md"
[[ -f "$src" ]] || { echo "missing $src" >&2; exit 1; }

python3 "$here/_build/check_refs.py" "$src" || { echo "reference check failed: fix 参考资料 first" >&2; exit 1; }

mkdir -p "$dir/.build"
cd "$dir"
pandoc "$topic.md" \
  --from=markdown+tex_math_dollars+tex_math_single_backslash-implicit_figures \
  --standalone --pdf-engine=xelatex \
  --variable=documentclass:ctexart --variable=classoption:fontset=none \
  --variable=fontsize:11pt --variable=papersize:a4 \
  --variable=geometry:margin=22mm,headheight=15pt \
  --include-in-header="$here/_build/pdf-header.tex" \
  --lua-filter="$here/_build/note.lua" \
  --output=".build/$topic.tex"

for pass in 1 2; do
  if ! xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build ".build/$topic.tex" \
      > .build/xelatex.log 2>&1; then
    tail -40 .build/xelatex.log >&2
    exit 1
  fi
done
cp ".build/$topic.pdf" "$topic.pdf"
echo "built $topic/$topic.pdf"

python3 "$here/_build/web/build_web.py" "$topic"
python3 "$here/_build/web/build_index.py"
