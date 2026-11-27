#!/usr/bin/env python3
"""Write labs/learning-notes/index.html: one card per note (<Topic>/<Topic>.md), linking the web edition and the PDF.

Serve the folder locally (see .claude/launch.json, entry "learning-notes") and open http://127.0.0.1:8790/.
"""
import datetime
import html
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
NOTES = HERE.parent.parent


def note_rows():
    rows = []
    for d in sorted(p for p in NOTES.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        md = d / f"{d.name}.md"
        if not md.is_file():
            continue
        text = md.read_text(encoding="utf-8")
        m = re.search(r"^# (.+)$", text, re.M)
        title = m.group(1).strip() if m else d.name
        sections = len(re.findall(r"^## ", text, re.M))
        empty_mine = len(re.findall(r"^::: mine\n:::", text, re.M))
        updated = datetime.date.fromtimestamp(md.stat().st_mtime).isoformat()
        rows.append({
            "topic": d.name, "title": title, "sections": sections, "empty": empty_mine, "updated": updated,
            "html": (d / "index.html").is_file(), "pdf": (d / f"{d.name}.pdf").is_file(),
        })
    return sorted(rows, key=lambda r: r["updated"], reverse=True)


def main():
    style = (HERE / "style.css").read_text(encoding="utf-8")
    cards = []
    for r in note_rows():
        links = []
        if r["html"]:
            links.append(f'<a class="go" href="{r["topic"]}/">网页版</a>')
        if r["pdf"]:
            links.append(f'<a href="{r["topic"]}/{r["topic"]}.pdf">PDF</a>')
        if not links:
            links.append('<span class="muted">尚未构建：bash build.sh ' + html.escape(r["topic"]) + '</span>')
        cards.append(f"""<li class="card">
  <div class="meta">{html.escape(r["topic"])} · 更新于 {r["updated"]}</div>
  <h2>{html.escape(r["title"])}</h2>
  <div class="facts">{r["sections"]} 章 · {r["empty"]} 处复述待写</div>
  <div class="links">{" ".join(links)}</div>
</li>""")
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Yuanbo's Notes</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Noto+Sans+SC:wght@400;500;600&display=swap">
<style>{style}
.index{{max-width:960px;margin:0 auto;padding-block:48px 96px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
.index h1{{font:600 2.2rem/1.2 var(--sans);letter-spacing:-.02em;margin:10px 0 8px}}
.index .lede{{color:var(--text-2);margin:0 0 32px}}
.cards{{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px}}
.card{{border:1px solid var(--line-2);border-radius:12px;padding:18px 20px;display:grid;gap:8px}}
.card:hover{{border-color:var(--text-3)}}
.card .meta{{font:500 12px/1 var(--mono);color:var(--text-3);letter-spacing:.04em}}
.card h2{{font:600 1.15rem/1.35 var(--sans);margin:0;color:var(--text);text-wrap:balance}}
.card .facts{{font-size:13.5px;color:var(--text-2)}}
.card .links{{display:flex;gap:14px;font-size:14.5px}}
.card a.go{{color:var(--text);text-decoration:underline;text-decoration-color:var(--teal);text-underline-offset:4px}}
.muted{{color:var(--text-3);font-size:13px}}
</style></head><body>
<main class="index">
  <div class="hero"><div class="eyebrow">Learning notes · {len(cards)} 篇</div>
  <h1>Yuanbo's Notes</h1>
  <p class="lede">个人技术学习笔记。网页版是主版本（含动画），PDF 是打印版。由 build.sh 自动生成本页。</p></div>
  <ul class="cards">
{chr(10).join(cards)}
  </ul>
</main></body></html>
"""
    (NOTES / "index.html").write_text(page, encoding="utf-8")
    print(f"built index.html ({len(cards)} notes)")


if __name__ == "__main__":
    main()
