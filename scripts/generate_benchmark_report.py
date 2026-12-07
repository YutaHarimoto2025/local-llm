#!/usr/bin/env python3
"""Render a dark-theme HTML benchmark report from a JSON spec.

Spec format:
{
  "slug": "20261206-common-conditions",
  "title": "...",
  "date": "2026-12-06",
  "lead": "one-paragraph summary (HTML allowed)",
  "sections": [
    {"heading": "...", "body": "HTML", "table": {"headers": [...], "rows": [[...]]}, "note": "..."}
  ]
}

Reports are never overwritten unless --force is given. --index rebuilds
docs/report/index.html from the titles and report dates of existing reports.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs" / "report"
TEMPLATE = REPORT_DIR / "template.html"
INDEX = REPORT_DIR / "index.html"


def esc(value: object) -> str:
    return html.escape(str(value))


def render_table(table: dict) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in table["headers"])
    classes = table.get("classes") or []
    body = []
    for index, row in enumerate(table["rows"]):
        cells = []
        for column, cell in enumerate(row):
            class_name = ""
            if index < len(classes) and column < len(classes[index]):
                class_name = classes[index][column] or ""
            attribute = f' class="{esc(class_name)}"' if class_name else ""
            cells.append(f"<td{attribute}>{esc(cell)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def render_body(spec: dict) -> str:
    parts: list[str] = []
    for section in spec.get("sections", []):
        if section.get("heading"):
            level = int(section.get("level", 2))
            parts.append(f"<h{level}>{esc(section['heading'])}</h{level}>")
        if section.get("body"):
            parts.append(section["body"])
        if section.get("table"):
            parts.append(render_table(section["table"]))
        if section.get("note"):
            parts.append(f'<p class="note">{section["note"]}</p>')
    return "\n".join(parts)


def render(spec: dict) -> str:
    template = TEMPLATE.read_text()
    values = {
        "TITLE": esc(spec["title"]),
        "DATE": esc(spec.get("date", "")),
        "LEAD": spec.get("lead", ""),
        "BODY": render_body(spec),
    }
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    return template


def _scan(directory: Path, prefix: str = "") -> list[tuple[str, str, str]]:
    entries = []
    for path in directory.glob("*.html"):
        if path.name in {"index.html", "template.html"}:
            continue
        text = path.read_text()
        title = re.search(r"<title>(.*?)</title>", text, re.S)
        date = re.search(r'<meta name="report-date" content="([^"]*)"', text)
        entries.append((
            date.group(1) if date else "",
            title.group(1) if title else path.stem,
            prefix + path.name,
        ))
    return entries


def _items(entries: list[tuple[str, str, str]]) -> str:
    return "\n".join(
        f'<li><span class="note">{esc(date)}</span> <a href="{esc(name)}">{esc(title)}</a></li>'
        for date, title, name in entries
    )


def rebuild_index() -> Path:
    entries = sorted(_scan(REPORT_DIR), reverse=True)
    archive = sorted(_scan(REPORT_DIR / "archive", "archive/"), reverse=True)
    items = _items(entries)
    archive_items = _items(archive)
    archive_block = (
        "<h2>アーカイブ</h2>"
        '<p class="note">統合前の個別報告と旧版です。内容は当時のもので、最新の結論は上の総合報告を参照してください。</p>'
        f"<ul>{archive_items}</ul>"
    ) if archive else ""
    INDEX.write_text(
        '<!doctype html><html lang="ja"><head><meta charset="utf-8">'
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>local-llm ベンチマーク報告</title><style>"
        ":root{--bg:#232323;--text:#ededed;--link:#9eceff;--muted:#a6abb1}"
        "body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,"
        "\"Noto Sans JP\",sans-serif;line-height:1.8}main{max-width:860px;margin:0 auto;"
        "padding:2.5rem 1.2rem}h1{font-size:1.6rem}a{color:var(--link)}li{margin:.5rem 0}"
        ".note{color:var(--muted);font-size:.85rem;display:inline-block;min-width:7.5rem}"
        "</style></head><body><main><h1>local-llm ベンチマーク報告</h1>"
        "<p class=\"note\">最新の総合報告です。個別の詳細は章ごとにまとめています。</p>"
        f"<ul>{items}</ul>{archive_block}</main></body></html>\n"
    )
    return INDEX


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", nargs="?", help="JSON spec path")
    parser.add_argument("--force", action="store_true", help="overwrite an existing report")
    parser.add_argument("--index", action="store_true", help="rebuild docs/report/index.html")
    args = parser.parse_args(argv)
    if args.index:
        print(rebuild_index())
    if not args.spec:
        if not args.index:
            parser.error("spec or --index is required")
        return 0
    spec = json.loads(Path(args.spec).read_text())
    out = REPORT_DIR / f"{spec['slug']}.html"
    if out.exists() and not args.force:
        print(f"refusing to overwrite {out} (use --force)", file=sys.stderr)
        return 1
    out.write_text(render(spec))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
