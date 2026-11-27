#!/usr/bin/env python3
"""Check that a learning note's numbered references are complete and consistent.

Body citations look like [12] or ranges like [49]–[55]. The reference list
starts at a line that is exactly "**参考资料**"; each entry starts with "[n] ".

Errors (exit 1): a cited number has no entry; an entry number is duplicated;
an entry has no link and no explicit source text.
Warnings (exit 0): an entry is never cited in the body.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HEADER = "**参考资料**"
CITE = re.compile(r"\[(\d+)\](?!\()")
RANGE = re.compile(r"\[(\d+)\]\s*[–-]\s*\[(\d+)\]")
ENTRY = re.compile(r"^\[(\d+)\]\s+(.*)$")


def split_note(text: str) -> tuple[str, str]:
    if HEADER not in text:
        raise SystemExit(f"missing reference header {HEADER!r}")
    body, refs = text.split(HEADER, 1)
    return body, refs


def strip_code(body: str) -> str:
    body = re.sub(r"```.*?```", "", body, flags=re.S)
    return re.sub(r"`[^`]*`", "", body)


def cited_numbers(body: str) -> set[int]:
    body = strip_code(body)
    cited = {int(n) for n in CITE.findall(body)}
    for start, end in RANGE.findall(body):
        cited.update(range(int(start), int(end) + 1))
    return cited


def parse_entries(refs: str) -> tuple[dict[int, str], list[int]]:
    entries: dict[int, str] = {}
    duplicates: list[int] = []
    for line in refs.splitlines():
        match = ENTRY.match(line.strip())
        if not match:
            continue
        number, rest = int(match.group(1)), match.group(2)
        if number in entries:
            duplicates.append(number)
        entries[number] = rest
    return entries, duplicates


def main(path: str) -> int:
    body, refs = split_note(Path(path).read_text(encoding="utf-8"))
    cited = cited_numbers(body)
    entries, duplicates = parse_entries(refs)

    errors = [f"cited but not listed: [{n}]" for n in sorted(cited - entries.keys())]
    errors += [f"duplicate entry: [{n}]" for n in sorted(set(duplicates))]
    errors += [
        f"entry without a link: [{n}]"
        for n, rest in sorted(entries.items())
        if "](" not in rest and "http" not in rest
    ]
    warnings = [f"listed but never cited: [{n}]" for n in sorted(entries.keys() - cited)]

    for message in warnings:
        print(f"warning: {message}", file=sys.stderr)
    for message in errors:
        print(f"error: {message}", file=sys.stderr)
    print(f"refs: {len(entries)} listed, {len(cited & entries.keys())} cited, "
          f"{len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_refs.py <note.md>")
    sys.exit(main(sys.argv[1]))
