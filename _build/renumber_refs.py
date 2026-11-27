#!/usr/bin/env python3
"""Renumber a note's references in order of first citation and drop entries that are never cited.

Usage: python3 _build/renumber_refs.py <note.md> [--source <other.md>]
--source: take reference entries from another note too (used when a section is moved between notes).
Citations follow check_refs.py: [12] and ranges [49]–[55]; the list starts at the line "**参考资料**".
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HEADER = "**参考资料**"
CITE = re.compile(r"\[(\d+)\](?!\()")
RANGE = re.compile(r"\[(\d+)\]\s*([–-])\s*\[(\d+)\]")
ENTRY = re.compile(r"^\[(\d+)\]\s+(.*)$")


def entries_of(text: str) -> dict[int, str]:
    refs = text.split(HEADER, 1)[1] if HEADER in text else ""
    out = {}
    for line in refs.splitlines():
        m = ENTRY.match(line.strip())
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


def main() -> int:
    args = sys.argv[1:]
    path = Path(args[0])
    text = path.read_text(encoding="utf-8")
    body = text.split(HEADER, 1)[0]
    pool = entries_of(text)
    if "--source" in args:
        src = Path(args[args.index("--source") + 1]).read_text(encoding="utf-8")
        for k, v in entries_of(src).items():
            pool.setdefault(k, v)
    # expand ranges first so every member counts as cited
    body = RANGE.sub(lambda m: "".join(f"[{n}]" for n in range(int(m.group(1)), int(m.group(3)) + 1)), body)
    order: list[int] = []
    plain = re.sub(r"```.*?```|`[^`]*`", "", body, flags=re.S)
    for n in (int(x) for x in CITE.findall(plain)):
        if n not in order:
            order.append(n)
    missing = [n for n in order if n not in pool]
    if missing:
        print(f"cited but no entry: {missing}", file=sys.stderr)
        return 1
    new = {old: i + 1 for i, old in enumerate(order)}
    parts = re.split(r"(```.*?```|`[^`]*`)", body, flags=re.S)
    body = "".join(p if i % 2 else CITE.sub(lambda m: f"[{new[int(m.group(1))]}]", p) for i, p in enumerate(parts))
    refs = "\n\n".join(f"[{new[o]}] {pool[o]}" for o in order)
    path.write_text(body.rstrip() + "\n\n" + HEADER + "\n\n" + refs + "\n", encoding="utf-8")
    print(f"{path.name}: {len(order)} references")
    return 0


if __name__ == "__main__":
    sys.exit(main())
