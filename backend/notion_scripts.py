"""Notion Illness Scripts parser, PDF compiler, and RAG/Phase-3 importer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import html
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence
import uuid

import numpy as np
import pymupdf

from backend.config import Settings, get_settings
from backend.db import db_session, init_db
from backend.ingest import EmbeddingClient, OpenAIEmbeddingClient, embed_in_batches
from backend.models import (
    EmbedPendingResponse,
    GuidelineReport,
    GuidelineSummary,
    IllnessScriptItem,
    IllnessScriptListResponse,
    IllnessScriptPrompt,
    NotionScriptRawPayload,
    NotionScriptsImportResponse,
    PageReport,
)

NOTION_COMPILED_FILENAME = "notion-illness-scripts.pdf"
_NOTION_INLINE_TAGS_RE = re.compile(
    r"</?(?:b|strong|i|em|u|s|del|code|span|a|br|hr|embed|empty-block|callout|details|summary|p|div)(?:\s+[^>]*)?\s*/?>",
    re.IGNORECASE,
)
_LEADING_EMOJI_RE = re.compile(
    r"^[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\s]+"
)
_SUPPLEMENTARY_EMOJI_RE = re.compile(
    r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]"
)
_PROMPT_HEADING_RE = re.compile(
    r"^(?:#{1,3}\s+)?(Cold[- ]recall prompt|Second prompt|Third prompt|Follow[- ]up prompt)\b",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class ParsedSection:
    """One clinical teaching section from a Notion Illness Script."""

    title: str
    content: str
    is_60s: bool = False


@dataclass
class ParsedNotionScript:
    """Structured representation of a Notion Illness Script page."""

    id: str
    notion_url: str
    condition: str
    system: str
    script_type: str
    priority: str
    guideline_source: str
    status: str
    times_tested: int
    last_reviewed: str | None
    sections: list[ParsedSection]
    summary_60s: str
    markdown_content: str
    prompts: list[IllnessScriptPrompt]


@dataclass
class _DraftNotionChunk:
    id: str
    page_number: int
    section_header: str
    content: str


class _HtmlTableParser(HTMLParser):
    """Extracts rows and cells from a Notion HTML <table> block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.rows: list[list[str]] = []
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower == "tr":
            self._current_row = []
        elif lower in {"td", "th"} and self._current_row is not None:
            self._current_cell = []
        elif lower == "br" and self._current_cell is not None:
            self._current_cell.append(" ")
        elif lower in {"b", "strong", "i", "em", "u", "code"} and self._current_cell is not None:
            self._current_cell.append(f"<{lower}>")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"td", "th"} and self._current_cell is not None and self._current_row is not None:
            cell_text = " ".join("".join(self._current_cell).split())
            self._current_row.append(cell_text)
            self._current_cell = None
        elif lower == "tr" and self._current_row is not None:
            if any(cell for cell in self._current_row):
                self.rows.append(self._current_row)
            self._current_row = None
        elif lower in {"b", "strong", "i", "em", "u", "code"} and self._current_cell is not None:
            self._current_cell.append(f"</{lower}>")

    def handle_data(self, data: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(f"&#{name};")


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "ratelimit" in name or "resource_exhausted" in msg or "429" in msg or "quota" in msg


def _strip_leading_emoji(text: str) -> str:
    cleaned = _LEADING_EMOJI_RE.sub("", text).strip()
    return cleaned or text.strip()


def _strip_all_emojis(text: str) -> str:
    cleaned = re.sub(r" {2,}", " ", _SUPPLEMENTARY_EMOJI_RE.sub("", text))
    return "\n".join(line.strip() for line in cleaned.splitlines()).strip()


def _unescape_notion_escapes(text: str) -> str:
    return re.sub(r"\\([<>~*_\[\]()|\\+\-#.`!])", r"\1", text)


def _html_tables_to_markdown(text: str) -> str:
    """Convert any Notion <table ...>...</table> blocks into Markdown pipe tables."""

    def _replace(match: re.Match[str]) -> str:
        parser = _HtmlTableParser()
        parser.feed(match.group(0))
        parser.close()
        rows = parser.rows
        if not rows:
            return ""
        col_count = max(len(r) for r in rows)
        padded = [r + [""] * (col_count - len(r)) for r in rows]
        lines = [
            "| " + " | ".join(padded[0]) + " |",
            "| " + " | ".join(["---"] * col_count) + " |",
        ]
        for row in padded[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n" + "\n".join(lines) + "\n"

    return re.sub(r"<table\b[^>]*>.*?</table>", _replace, text, flags=re.IGNORECASE | re.DOTALL)


def _clean_notion_inline_text(text: str) -> str:
    """Convert Notion-flavored HTML/Markdown inline markup to clean readable text.

    Preserves mathematical/clinical inequalities such as '<15 mm' or '<40 Fr'.
    """
    value = _unescape_notion_escapes(text)
    value = html.unescape(value)
    value = re.sub(r"<br\s*/?>", "\n", value, flags=re.IGNORECASE)
    value = _NOTION_INLINE_TAGS_RE.sub("", value)
    value = re.sub(r"\[([^\]]+)\]\((?:https?://|/)[^)]+\)", r"\1", value)
    value = re.sub(r"\*\*([^\n*]+?)\*\*", r"\1", value)
    value = re.sub(r"(?<!\*)\*([^\s*\n][^\n*]*?[^\s*\n])\*(?!\*)", r"\1", value)
    value = re.sub(r"(?<!\w)_([^\s_\n][^\n_]*?[^\s_\n])_(?!\w)", r"\1", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return "\n".join(line.rstrip() for line in value.splitlines()).strip()


def _extract_prompt_blocks(prompt_markdown: str) -> list[IllnessScriptPrompt]:
    """Parse Cold-recall prompt / Second prompt sections for Phase 3 active recall."""
    cleaned_md = _html_tables_to_markdown(prompt_markdown)
    matches = list(_PROMPT_HEADING_RE.finditer(cleaned_md))
    if not matches:
        return []

    prompts: list[IllnessScriptPrompt] = []
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_md)
        body = _clean_notion_inline_text(cleaned_md[start:end])
        body = re.sub(r"^-{3,}\s*$", "", body, flags=re.MULTILINE).strip()
        if not body:
            continue

        ans_match = re.search(
            r"(?:^|\n)\s*(The answer this is testing:|Answer:)\s*(.+)$",
            body,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if ans_match:
            question_part = body[: ans_match.start()].strip()
            answer_part = ans_match.group(2).strip()
        else:
            question_part = body
            answer_part = None

        prompts.append(
            IllnessScriptPrompt(
                title=heading,
                prompt=question_part,
                answer=answer_part,
            )
        )
    return prompts


def _split_clinical_sections(clinical_md: str) -> list[ParsedSection]:
    """Split Notion markdown body before prompts into clean clinical sections."""
    lines = clinical_md.splitlines()
    sections: list[ParsedSection] = []
    current_title = "Overview"
    buffer: list[str] = []

    def _flush() -> None:
        raw_block = "\n".join(buffer).strip()
        if not raw_block:
            return
        clean_block = _clean_notion_inline_text(raw_block)
        clean_block = re.sub(r"^-{3,}\s*$", "", clean_block, flags=re.MULTILINE).strip()
        if not clean_block:
            return
        non_meta_lines = [
            ln
            for ln in clean_block.splitlines()
            if not ln.lstrip("> ").startswith("Compressed for recall under pressure.")
            and not ln.lstrip("> ").startswith("This is an approach script, not a disease script.")
        ]
        final_text = "\n".join(non_meta_lines).strip()
        if not final_text:
            return
        clean_title = _strip_leading_emoji(current_title)
        is_60s = "60-second version" in clean_title.lower()
        sections.append(ParsedSection(title=clean_title, content=final_text, is_60s=is_60s))

    for line in lines:
        heading_match = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if heading_match:
            title_text = heading_match.group(2).strip()
            _flush()
            buffer = []
            current_title = title_text
        else:
            buffer.append(line)

    _flush()
    return sections


def parse_notion_fetch_payload(
    payload: dict[str, Any] | NotionScriptRawPayload,
) -> ParsedNotionScript | None:
    """Parse one Notion fetch JSON payload into a clean structured Illness Script."""
    if isinstance(payload, NotionScriptRawPayload):
        raw_title = payload.title
        raw_url = payload.url
        raw_text = payload.text
    else:
        raw_title = str(payload.get("title") or "")
        raw_url = str(payload.get("url") or "")
        raw_text = str(payload.get("text") or "")

    url_match = re.search(r'<page url="([^"]+)"', raw_text)
    notion_url = (url_match.group(1) if url_match else raw_url).split("?")[0].strip()

    content_match = re.search(r"<content>\n?(.*?)\n?</content>", raw_text, flags=re.DOTALL)
    raw_content = content_match.group(1).strip() if content_match else raw_text.strip()
    if not raw_content or raw_title.strip().lower() == "new page":
        return None

    props: dict[str, Any] = {}
    props_match = re.search(r"<properties>\n(.*?)\n</properties>", raw_text, flags=re.DOTALL)
    if props_match:
        try:
            props = json.loads(props_match.group(1))
        except json.JSONDecodeError:
            props = {}

    raw_condition = str(props.get("Condition") or raw_title).strip()
    condition = (
        _strip_leading_emoji(raw_condition)
        or _strip_leading_emoji(raw_title)
        or "Untitled Script"
    )
    system = str(props.get("System") or "Other").strip() or "Other"
    script_type = str(props.get("Type") or "Disease script").strip() or "Disease script"
    priority = str(props.get("Priority") or "High-frequency").strip() or "High-frequency"
    guideline_source = str(props.get("Guideline source") or "Personal Illness Script").strip()
    status = str(props.get("Status") or "Draft").strip() or "Draft"
    try:
        times_tested = int(float(props.get("Times tested") or 0))
    except (TypeError, ValueError):
        times_tested = 0
    last_reviewed = props.get("date:Last reviewed:start") or None

    hex_match = re.search(r"([0-9a-fA-F]{32})(?:[/?#]|$)", notion_url)
    if hex_match:
        script_id = f"notion-{hex_match.group(1).lower()}"
    else:
        script_id = f"notion-{uuid.uuid5(uuid.NAMESPACE_URL, notion_url or condition).hex[:32]}"

    md_with_tables = _html_tables_to_markdown(raw_content)

    # Split trailing Cold-recall / Second prompts away from clinical body so quiz stems do not pollute RAG chunks
    prompt_split = _PROMPT_HEADING_RE.search(md_with_tables)
    if prompt_split:
        split_at = prompt_split.start()
        preceding_div = md_with_tables[:split_at].rfind("\n---")
        body_end = preceding_div if preceding_div != -1 and split_at - preceding_div < 12 else split_at
        clinical_md = md_with_tables[:body_end].strip()
        prompts = _extract_prompt_blocks(md_with_tables[split_at:])
    else:
        clinical_md = md_with_tables.strip()
        prompts = []

    sections = _split_clinical_sections(clinical_md)
    if not sections:
        return None

    summary_60s = next((s.content for s in sections if s.is_60s), sections[0].content)
    clean_markdown = "\n\n".join(f"## {s.title}\n\n{s.content}" for s in sections)

    return ParsedNotionScript(
        id=script_id,
        notion_url=notion_url,
        condition=condition,
        system=system,
        script_type=script_type,
        priority=priority,
        guideline_source=guideline_source,
        status=status,
        times_tested=times_tested,
        last_reviewed=str(last_reviewed) if last_reviewed else None,
        sections=sections,
        summary_60s=summary_60s,
        markdown_content=clean_markdown,
        prompts=prompts,
    )


def _format_inline_html(text: str) -> str:
    clean = re.sub(r" {2,}", " ", _SUPPLEMENTARY_EMOJI_RE.sub("", text)).strip()
    return html.escape(clean)


def _markdown_block_to_html(content: str) -> str:
    """Render clean plain-text + Markdown pipe tables & bullet lines to semantic HTML."""
    lines = content.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        if (
            line.startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|\s*[-:|\s]+\|$", lines[i + 1].strip())
        ):
            table_lines = [line]
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("|"):
                table_lines.append(lines[j].strip())
                j += 1
            header_cells = [c.strip() for c in table_lines[0].strip("|").split("|")]
            out.append("<table><thead><tr>")
            for cell in header_cells:
                out.append(f"<th>{_format_inline_html(cell)}</th>")
            out.append("</tr></thead><tbody>")
            for row_line in table_lines[2:]:
                row_cells = [c.strip() for c in row_line.strip("|").split("|")]
                while len(row_cells) < len(header_cells):
                    row_cells.append("")
                out.append("<tr>")
                for cell in row_cells[: len(header_cells)]:
                    out.append(f"<td>{_format_inline_html(cell)}</td>")
                out.append("</tr>")
            out.append("</tbody></table>")
            i = j
            continue

        if line.startswith("- ") or re.match(r"^\d+\.\s+", line):
            is_ordered = not line.startswith("- ")
            tag = "ol" if is_ordered else "ul"
            out.append(f"<{tag}>")
            while i < len(lines):
                cur = lines[i].strip()
                if not cur:
                    break
                if is_ordered and re.match(r"^\d+\.\s+", cur):
                    item_txt = re.sub(r"^\d+\.\s+", "", cur)
                    out.append(f"<li>{_format_inline_html(item_txt)}</li>")
                elif not is_ordered and cur.startswith("- "):
                    out.append(f"<li>{_format_inline_html(cur[2:].strip())}</li>")
                else:
                    break
                i += 1
            out.append(f"</{tag}>")
            continue

        para_lines = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith("- ") or nxt.startswith("|") or re.match(r"^\d+\.\s+", nxt):
                break
            para_lines.append(nxt)
            i += 1
        para_text = " ".join(para_lines).lstrip("> ").strip()
        if para_text:
            cls = ' class="callout"' if para_lines[0].startswith("> ") else ""
            out.append(f"<p{cls}>{_format_inline_html(para_text)}</p>")

    return "\n".join(out)


def _render_single_script_html(script: ParsedNotionScript) -> str:
    """Build clean styled HTML document for one Illness Script."""
    section_blocks = []
    for sec in script.sections:
        clean_sec_title = _format_inline_html(sec.title)
        body_html = _markdown_block_to_html(sec.content)
        section_blocks.append(f"<h2>{clean_sec_title}</h2>\n{body_html}")

    prompts_html = ""
    if script.prompts:
        prompt_parts = []
        for p in script.prompts:
            ans_html = (
                f"<p><strong>Answer check:</strong> {_format_inline_html(p.answer)}</p>"
                if p.answer
                else ""
            )
            prompt_parts.append(
                f"<div class='prompt-item'><strong>{html.escape(p.title)}:</strong> "
                f"{_format_inline_html(p.prompt)}{ans_html}</div>"
            )
        prompts_html = (
            f"<div class='prompt-box'><h2>Active Recall Prompts</h2>{''.join(prompt_parts)}</div>"
        )

    meta_line = (
        f"System: {script.system}  |  Type: {script.script_type}  |  "
        f"Priority: {script.priority}  |  Status: {script.status}"
    )
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {{ font-family: sans-serif; font-size: 9.6pt; line-height: 1.42; color: #0f172a; }}
  .banner {{ background-color: #f1f5f9; border-left: 4px solid #0284c7; padding: 8px 12px; margin-bottom: 12px; }}
  h1 {{ font-size: 14pt; color: #0c4a6e; margin: 0 0 4px 0; }}
  .meta {{ font-size: 8.4pt; color: #334155; margin: 0 0 3px 0; }}
  .source {{ font-size: 8pt; color: #475569; margin: 0; }}
  h2 {{ font-size: 10.6pt; color: #0369a1; margin: 11px 0 4px 0; border-bottom: 1px solid #e2e8f0; padding-bottom: 2px; }}
  p {{ margin: 0 0 6px 0; }}
  p.callout {{ background-color: #f8fafc; border-left: 3px solid #64748b; padding: 5px 8px; color: #1e293b; }}
  ul, ol {{ margin: 0 0 7px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 9px 0; font-size: 8.6pt; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 4px 6px; text-align: left; vertical-align: top; }}
  th {{ background-color: #e2e8f0; color: #0f172a; font-weight: bold; }}
  .prompt-box {{ background-color: #eff6ff; border: 1px solid #bfdbfe; padding: 8px 10px; margin-top: 10px; }}
  .prompt-item {{ margin-bottom: 5px; font-size: 8.8pt; }}
</style>
</head>
<body>
  <div class="banner">
    <h1>{_format_inline_html(script.condition)}</h1>
    <p class="meta">{html.escape(meta_line)}</p>
    <p class="source">Source: {_format_inline_html(script.guideline_source)}</p>
  </div>
  {''.join(section_blocks)}
  {prompts_html}
</body>
</html>"""


def _locate_sections_on_pages(doc_part: pymupdf.Document, sections: Sequence[ParsedSection]) -> dict[int, int]:
    """Map each section index to the 1-based local PDF page where its heading renders."""
    page_texts = [
        " ".join(doc_part[p].get_text("text").split()).lower()
        for p in range(len(doc_part))
    ]
    mapping: dict[int, int] = {}
    current_idx = 0
    for sec_idx, sec in enumerate(sections):
        needle = " ".join(_strip_all_emojis(sec.title).split()).lower()
        prefix = needle[:30]
        matched = False
        for p in range(current_idx, len(page_texts)):
            if (needle and needle in page_texts[p]) or (prefix and prefix in page_texts[p]):
                current_idx = p
                matched = True
                break
        mapping[sec_idx] = current_idx + 1 if matched or page_texts else 1
    return mapping


def _render_script_pdf(script: ParsedNotionScript) -> tuple[pymupdf.Document, dict[int, int]]:
    """Render one script to an in-memory PyMuPDF Document and locate its section pages."""
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    story = pymupdf.Story(html=_render_single_script_html(script))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (38, 36, -38, -36)
    more = 1
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    doc_part = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    local_pages = _locate_sections_on_pages(doc_part, script.sections)
    return doc_part, local_pages


def _chunk_section(
    condition: str,
    section: ParsedSection,
    page_number: int,
    max_words: int = 340,
) -> list[_DraftNotionChunk]:
    """Split oversized sections cleanly on paragraph boundaries while keeping concise sections whole."""
    clean_title = _strip_all_emojis(section.title)
    section_header = f"{condition} — {clean_title}"
    clean_content = _strip_all_emojis(section.content)
    if not clean_content:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean_content) if p.strip()]
    chunks: list[_DraftNotionChunk] = []
    current_parts: list[str] = []
    current_words = 0

    for para in paragraphs:
        pw = len(para.split())
        if current_parts and current_words + pw > max_words:
            chunks.append(
                _DraftNotionChunk(
                    id=str(uuid.uuid4()),
                    page_number=page_number,
                    section_header=section_header,
                    content="\n\n".join(current_parts),
                )
            )
            current_parts = [para]
            current_words = pw
        else:
            current_parts.append(para)
            current_words += pw

    if current_parts:
        chunks.append(
            _DraftNotionChunk(
                id=str(uuid.uuid4()),
                page_number=page_number,
                section_header=section_header,
                content="\n\n".join(current_parts),
            )
        )
    return chunks


def _embed_chunks_gracefully(
    texts: Sequence[str],
    embedding_client: EmbeddingClient | None,
    model: str,
    batch_size: int = 64,
) -> tuple[list[bytes | None], str | None]:
    """Attempt batched embeddings; fall back to NULL blobs cleanly on missing client or quota limits."""
    if not texts:
        return [], None
    if embedding_client is None:
        return [None] * len(texts), (
            "Embedding API key not configured; imported with NULL embeddings (BM25 search is active)."
        )

    blobs: list[bytes | None] = [None] * len(texts)
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        try:
            vectors = embedding_client.embed(batch, model=model)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                return blobs, (
                    "Embedding provider quota/rate limit reached; stored unembedded chunks with NULL "
                    "vectors (BM25 search works immediately). Run 'Embed Pending' later once quota resets."
                )
            raise
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Embedding provider returned {len(vectors)} vectors for batch of {len(batch)}."
            )
        for offset, vec in enumerate(vectors):
            blobs[start + offset] = np.asarray(vec, dtype=np.float32).tobytes()

    return blobs, None


def _row_to_illness_script_item(row: sqlite3.Row) -> IllnessScriptItem:
    raw_prompts = json.loads(row["prompts_json"]) if row["prompts_json"] else []
    prompts = [IllnessScriptPrompt(**item) for item in raw_prompts]
    return IllnessScriptItem(
        id=row["id"],
        notion_url=row["notion_url"],
        condition=row["condition"],
        system=row["system"],
        script_type=row["script_type"],
        priority=row["priority"],
        guideline_source=row["guideline_source"],
        status=row["status"],
        times_tested=int(row["times_tested"]),
        last_reviewed=row["last_reviewed"],
        guideline_id=row["guideline_id"],
        page_number=row["page_number"],
        summary_60s=row["summary_60s"],
        prompts=prompts,
        updated_at=row["updated_at"],
    )


def list_illness_scripts(conn: sqlite3.Connection) -> IllnessScriptListResponse:
    """Return all imported Illness Scripts ordered by System and Condition."""
    rows = conn.execute(
        """
        SELECT id, notion_url, condition, system, script_type, priority,
               guideline_source, status, times_tested, last_reviewed,
               guideline_id, page_number, summary_60s, prompts_json, updated_at
        FROM illness_scripts
        ORDER BY system ASC, condition ASC
        """
    ).fetchall()
    items = [_row_to_illness_script_item(row) for row in rows]
    return IllnessScriptListResponse(count=len(items), scripts=items)


def import_notion_illness_scripts(
    conn: sqlite3.Connection,
    settings: Settings,
    raw_scripts: Sequence[dict[str, Any] | NotionScriptRawPayload],
    embedding_client: EmbeddingClient | None = None,
    guideline_title: str = "Notion Illness Scripts",
    specialty: str = "General Surgery",
    year: int = 2026,
    embed_chunks: bool = True,
) -> NotionScriptsImportResponse:
    """Compile Notion Illness Scripts into one Library PDF, index chunks as manual notes, and upsert Phase 3 metadata."""
    parsed_scripts: list[ParsedNotionScript] = []
    for raw in raw_scripts:
        parsed = parse_notion_fetch_payload(raw)
        if parsed is not None:
            parsed_scripts.append(parsed)

    if not parsed_scripts:
        raise ValueError("No populated Notion illness scripts found in the provided payload.")

    existing = conn.execute(
        "SELECT id FROM guidelines WHERE filename = ? ORDER BY created_at DESC LIMIT 1",
        (NOTION_COMPILED_FILENAME,),
    ).fetchone()
    guideline_id = str(existing["id"]) if existing else str(uuid.uuid4())

    settings.pdfs_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = settings.pdfs_dir / f"{guideline_id}.pdf"

    master_doc = pymupdf.open()
    script_start_pages: dict[str, int] = {}
    draft_chunks: list[_DraftNotionChunk] = []

    try:
        current_offset = 0
        for script in parsed_scripts:
            doc_part, local_pages = _render_script_pdf(script)
            try:
                start_page = current_offset + 1
                script_start_pages[script.id] = start_page
                for sec_idx, sec in enumerate(script.sections):
                    target_page = current_offset + local_pages.get(sec_idx, 1)
                    draft_chunks.extend(_chunk_section(script.condition, sec, target_page))
                master_doc.insert_pdf(doc_part)
                current_offset += len(doc_part)
            finally:
                doc_part.close()

        master_doc.save(str(pdf_path), deflate=True, garbage=3)
        page_count = len(master_doc)
        pages_text: list[tuple[int, str]] = []
        page_reports: list[PageReport] = []
        for idx in range(page_count):
            page_num = idx + 1
            text_content = master_doc[idx].get_text("text").strip()
            pages_text.append((page_num, text_content))
            page_reports.append(
                PageReport(
                    page_number=page_num,
                    char_count=len(text_content),
                    image_count=0,
                    image_coverage=0.0,
                    table_count=0,
                    flags=[],
                )
            )
    finally:
        master_doc.close()

    report = GuidelineReport(
        pages=page_reports,
        flagged_page_count=0,
        total_tables=0,
        total_images=0,
    )

    if embed_chunks:
        embeddings, warning = _embed_chunks_gracefully(
            [c.content for c in draft_chunks],
            embedding_client=embedding_client,
            model=settings.embedding_model,
        )
    else:
        embeddings = [None] * len(draft_chunks)
        warning = "Skipped vector embeddings on request (BM25 search is active)."

    embedded_count = sum(1 for blob in embeddings if blob is not None)
    pending_count = len(draft_chunks) - embedded_count
    now = datetime.now(timezone.utc).isoformat()

    # Replace compiled guideline pages & chunks cleanly inside SQLite transaction
    conn.execute(
        """
        DELETE FROM chunks_fts
        WHERE chunk_id IN (SELECT id FROM chunks WHERE guideline_id = ?)
        """,
        (guideline_id,),
    )
    conn.execute("DELETE FROM chunks WHERE guideline_id = ?", (guideline_id,))
    conn.execute("DELETE FROM guideline_pages WHERE guideline_id = ?", (guideline_id,))

    if existing:
        conn.execute(
            """
            UPDATE guidelines
            SET title = ?, specialty = ?, year = ?, filename = ?,
                page_count = ?, chunk_count = ?, embedding_model = ?,
                report_json = ?, created_at = ?
            WHERE id = ?
            """,
            (
                guideline_title,
                specialty,
                year,
                NOTION_COMPILED_FILENAME,
                page_count,
                len(draft_chunks),
                settings.embedding_model,
                report.model_dump_json(),
                now,
                guideline_id,
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO guidelines (
                id, title, specialty, year, filename, page_count, chunk_count,
                embedding_model, report_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                guideline_id,
                guideline_title,
                specialty,
                year,
                NOTION_COMPILED_FILENAME,
                page_count,
                len(draft_chunks),
                settings.embedding_model,
                report.model_dump_json(),
                now,
            ),
        )

    conn.executemany(
        "INSERT INTO guideline_pages (guideline_id, page_number, text_content) VALUES (?, ?, ?)",
        [(guideline_id, page_num, txt) for page_num, txt in pages_text],
    )
    conn.executemany(
        """
        INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (c.id, guideline_id, c.page_number, c.section_header, "manual_note", c.content, blob)
            for c, blob in zip(draft_chunks, embeddings)
        ],
    )
    conn.executemany(
        "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES (?, ?, ?)",
        [(c.id, c.content, c.section_header) for c in draft_chunks],
    )

    for script in parsed_scripts:
        prompts_json = json.dumps(
            [p.model_dump() for p in script.prompts],
            ensure_ascii=False,
        )
        conn.execute(
            """
            INSERT INTO illness_scripts (
                id, notion_url, condition, system, script_type, priority,
                guideline_source, status, times_tested, last_reviewed,
                guideline_id, page_number, summary_60s, markdown_content,
                prompts_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                notion_url = excluded.notion_url,
                condition = excluded.condition,
                system = excluded.system,
                script_type = excluded.script_type,
                priority = excluded.priority,
                guideline_source = excluded.guideline_source,
                status = excluded.status,
                times_tested = MAX(illness_scripts.times_tested, excluded.times_tested),
                last_reviewed = COALESCE(illness_scripts.last_reviewed, excluded.last_reviewed),
                guideline_id = excluded.guideline_id,
                page_number = excluded.page_number,
                summary_60s = excluded.summary_60s,
                markdown_content = excluded.markdown_content,
                prompts_json = excluded.prompts_json,
                updated_at = excluded.updated_at
            """,
            (
                script.id,
                script.notion_url or None,
                script.condition,
                script.system,
                script.script_type,
                script.priority,
                script.guideline_source,
                script.status,
                script.times_tested,
                script.last_reviewed,
                guideline_id,
                script_start_pages.get(script.id, 1),
                script.summary_60s,
                script.markdown_content,
                prompts_json,
                now,
            ),
        )

    conn.commit()

    guideline_summary = GuidelineSummary(
        id=guideline_id,
        title=guideline_title,
        specialty=specialty,
        year=year,
        filename=NOTION_COMPILED_FILENAME,
        page_count=page_count,
        chunk_count=len(draft_chunks),
        embedding_model=settings.embedding_model,
        re_index_needed=False,
        pending_embedding_count=pending_count,
        flagged_page_count=0,
        report=report,
        created_at=now,
    )
    saved_scripts = list_illness_scripts(conn).scripts
    return NotionScriptsImportResponse(
        guideline=guideline_summary,
        scripts_imported=len(parsed_scripts),
        chunks_created=len(draft_chunks),
        embedded_chunks=embedded_count,
        pending_embedding_chunks=pending_count,
        warning=warning,
        scripts=saved_scripts,
    )


def embed_pending_chunks(
    conn: sqlite3.Connection,
    settings: Settings,
    embedding_client: EmbeddingClient,
    batch_size: int = 64,
) -> EmbedPendingResponse:
    """Backfill NULL vector embeddings on chunks belonging to the active embedding model."""
    rows = conn.execute(
        """
        SELECT c.id, c.content
        FROM chunks c
        JOIN guidelines g ON g.id = c.guideline_id
        WHERE c.embedding IS NULL AND g.embedding_model = ?
        ORDER BY c.rowid ASC
        """,
        (settings.embedding_model,),
    ).fetchall()

    if not rows:
        return EmbedPendingResponse(
            embedding_model=settings.embedding_model,
            embedded_now=0,
            remaining_pending=0,
            warning=None,
        )

    embedded_now = 0
    warning: str | None = None
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [str(row["content"]) for row in batch]
        try:
            blobs = embed_in_batches(
                texts,
                embedding_client=embedding_client,
                model=settings.embedding_model,
                batch_size=batch_size,
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                warning = (
                    "Embedding quota/rate limit reached before finishing all pending chunks. "
                    f"Embedded {embedded_now} chunks; retry remaining chunks once quota resets."
                )
                break
            raise

        conn.executemany(
            "UPDATE chunks SET embedding = ? WHERE id = ?",
            [(blob, row["id"]) for row, blob in zip(batch, blobs)],
        )
        conn.commit()
        embedded_now += len(batch)

    remaining_row = conn.execute(
        """
        SELECT COUNT(*) AS cnt
        FROM chunks c
        JOIN guidelines g ON g.id = c.guideline_id
        WHERE c.embedding IS NULL AND g.embedding_model = ?
        """,
        (settings.embedding_model,),
    ).fetchone()
    remaining_pending = int(remaining_row["cnt"]) if remaining_row else 0

    return EmbedPendingResponse(
        embedding_model=settings.embedding_model,
        embedded_now=embedded_now,
        remaining_pending=remaining_pending,
        warning=warning,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import Notion Illness Scripts JSON into SurgRecall.")
    parser.add_argument("json_path", help="Path to JSON array of notion-fetch payloads.")
    parser.add_argument("--title", default="Notion Illness Scripts", help="Compiled guideline title.")
    parser.add_argument("--specialty", default="General Surgery", help="Guideline specialty label.")
    parser.add_argument("--year", type=int, default=2026, help="Guideline year.")
    parser.add_argument("--no-embed", action="store_true", help="Skip API embedding call.")
    args = parser.parse_args(argv)

    raw_data = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise SystemExit("Input JSON must be a list of Notion fetch objects.")

    settings = get_settings()
    init_db(settings.db_path)

    embedding_client: EmbeddingClient | None = None
    if not args.no_embed and settings.embedding_api_key:
        embedding_client = OpenAIEmbeddingClient(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
        )

    with db_session(settings.db_path) as conn:
        result = import_notion_illness_scripts(
            conn=conn,
            settings=settings,
            raw_scripts=raw_data,
            embedding_client=embedding_client,
            guideline_title=args.title,
            specialty=args.specialty,
            year=args.year,
            embed_chunks=not args.no_embed,
        )
    print(
        json.dumps(
            {
                "guideline_id": result.guideline.id,
                "scripts_imported": result.scripts_imported,
                "page_count": result.guideline.page_count,
                "chunks_created": result.chunks_created,
                "embedded_chunks": result.embedded_chunks,
                "pending_embedding_chunks": result.pending_embedding_chunks,
                "warning": result.warning,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
