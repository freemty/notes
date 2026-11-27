#!/usr/bin/env python3
"""Build the web edition of a learning note: <Topic>/<Topic>.md -> <Topic>/<Topic>.html (single self-contained file).

Usage: python3 _build/web/build_web.py <Topic>
Math is rendered as MathML by pandoc (no external fonts), CSS and the animation library are inlined so the page
can be published as one Artifact.
"""
import datetime
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
NOTES = HERE.parent.parent


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: build_web.py <Topic>", file=sys.stderr)
        return 2
    topic = sys.argv[1].rstrip("/")
    src = NOTES / topic / f"{topic}.md"
    if not src.is_file():
        print(f"missing {src}", file=sys.stderr)
        return 1
    out = NOTES / topic / f"{topic}.html"
    updated = datetime.date.fromtimestamp(src.stat().st_mtime).isoformat()
    cmd = [
        "pandoc", str(src),
        "--from=markdown+tex_math_dollars+tex_math_single_backslash-implicit_figures",
        "--to=html5", "--mathml", "--toc", "--toc-depth=3", "--section-divs",
        f"--lua-filter={HERE / 'web.lua'}",
        f"--template={HERE / 'template.html'}",
        f"--variable=updated:{updated}",
    ]
    try:
        html = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    except subprocess.CalledProcessError as err:
        print(err.stderr, file=sys.stderr)
        return 1
    html = html.replace("@@CSS@@", (HERE / "style.css").read_text(encoding="utf-8"))
    html = html.replace("@@JS@@", (HERE / "anim.js").read_text(encoding="utf-8"))
    out.write_text(html, encoding="utf-8")
    # Full document for local serving (the Artifact publish adds its own doctype/charset skeleton).
    head = ('<!doctype html><html lang="zh"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>\n')
    (NOTES / topic / "index.html").write_text(head + html + "\n</body></html>\n", encoding="utf-8")
    print(f"built {topic}/{topic}.html ({len(html) // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
