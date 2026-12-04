"""SQLite storage, FTS5 verification, and schema management."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


_PROMPT_LEAD_IN_RE = re.compile(
    r"^\s*Before opening this page\s*[:\-—–]?\s*",
    re.IGNORECASE,
)


def strip_prompt_lead_in(text: str) -> str:
    """Remove Notion 'Before opening this page:' lead-in text and capitalize the clinical stem."""
    stripped = text.strip()
    cleaned, count = _PROMPT_LEAD_IN_RE.subn("", stripped, count=1)
    if not count:
        return stripped
    cleaned = cleaned.strip()
    if cleaned and cleaned[0].islower():
        return cleaned[0].upper() + cleaned[1:]
    return cleaned


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS guidelines (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    specialty TEXT NOT NULL,
    year INTEGER NOT NULL,
    filename TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    embedding_model TEXT NOT NULL,
    report_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS guideline_pages (
    guideline_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    text_content TEXT NOT NULL,
    PRIMARY KEY (guideline_id, page_number),
    FOREIGN KEY (guideline_id) REFERENCES guidelines(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    guideline_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    section_header TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL CHECK (kind IN ('text', 'table', 'manual_note', 'figure_summary')),
    content TEXT NOT NULL,
    embedding BLOB,
    FOREIGN KEY (guideline_id) REFERENCES guidelines(id) ON DELETE CASCADE
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    content,
    section_header
);

CREATE TABLE IF NOT EXISTS consult_history (
    id TEXT PRIMARY KEY,
    vignette TEXT NOT NULL,
    response_json TEXT NOT NULL,
    retrieved_chunk_ids_json TEXT NOT NULL,
    verification_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recall_cards (
    id TEXT PRIMARY KEY,
    source_consult_id TEXT NULL,
    script_id TEXT NULL,
    guideline_id TEXT NULL,
    specialty TEXT NOT NULL,
    card_mode TEXT NOT NULL DEFAULT 'standard',
    priority_tag TEXT NOT NULL DEFAULT 'High-frequency',
    base_scenario TEXT NOT NULL,
    prompt_question TEXT NOT NULL,
    target_diagnosis TEXT NOT NULL,
    management_threshold TEXT NOT NULL,
    rationale_and_citation TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    escalation_step2_json TEXT NULL,
    active_variant_json TEXT NULL,
    mcq_cache_json TEXT NULL,
    status TEXT NOT NULL CHECK (status IN ('draft', 'approved', 'archived')),
    grounded INTEGER NOT NULL DEFAULT 0,
    mutation_count INTEGER NOT NULL DEFAULT 0,
    fsrs_state_json TEXT NOT NULL,
    due_date TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT NULL,
    FOREIGN KEY (source_consult_id) REFERENCES consult_history(id) ON DELETE SET NULL,
    FOREIGN KEY (script_id) REFERENCES illness_scripts(id) ON DELETE SET NULL,
    FOREIGN KEY (guideline_id) REFERENCES guidelines(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS review_logs (
    id TEXT PRIMARY KEY,
    card_id TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating IN (1, 2, 3, 4)),
    reviewed_at TEXT NOT NULL,
    response_text TEXT NULL,
    card_mutated INTEGER NOT NULL DEFAULT 0,
    ai_feedback_json TEXT NULL,
    FOREIGN KEY (card_id) REFERENCES recall_cards(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS illness_scripts (
    id TEXT PRIMARY KEY,
    notion_url TEXT UNIQUE,
    condition TEXT NOT NULL,
    system TEXT NOT NULL,
    script_type TEXT NOT NULL,
    priority TEXT NOT NULL,
    guideline_source TEXT NOT NULL,
    status TEXT NOT NULL,
    times_tested INTEGER NOT NULL DEFAULT 0,
    last_reviewed TEXT,
    guideline_id TEXT,
    page_number INTEGER,
    summary_60s TEXT NOT NULL DEFAULT '',
    markdown_content TEXT NOT NULL,
    prompts_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (guideline_id) REFERENCES guidelines(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS surgical_cases (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    system TEXT NOT NULL,
    search_keywords TEXT NOT NULL DEFAULT '',
    is_custom INTEGER NOT NULL DEFAULT 0,
    sort_order INTEGER NOT NULL DEFAULT 100,
    created_at TEXT NOT NULL,
    deleted_at TEXT NULL
);

CREATE TABLE IF NOT EXISTS case_checklists (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    phase TEXT NOT NULL CHECK (phase IN ('preop', 'postop')),
    response_json TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    source_chunk_ids_json TEXT NOT NULL,
    library_fingerprint TEXT NOT NULL DEFAULT '',
    active_llm_model TEXT NULL,
    generated_at TEXT NOT NULL,
    UNIQUE (case_id, phase),
    FOREIGN KEY (case_id) REFERENCES surgical_cases(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_guideline_page ON chunks(guideline_id, page_number);
CREATE INDEX IF NOT EXISTS idx_guidelines_specialty ON guidelines(specialty);
CREATE INDEX IF NOT EXISTS idx_recall_cards_status_due ON recall_cards(status, due_date);
CREATE INDEX IF NOT EXISTS idx_illness_scripts_system ON illness_scripts(system, priority);
CREATE INDEX IF NOT EXISTS idx_surgical_cases_system ON surgical_cases(system, sort_order);
CREATE INDEX IF NOT EXISTS idx_case_checklists_case_phase ON case_checklists(case_id, phase);
"""


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl_type: str) -> None:
    """Safely add a column to an existing SQLite table if missing."""
    existing = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")


def verify_fts5(conn: sqlite3.Connection | None = None) -> bool:
    """Confirm SQLite was compiled with FTS5 enabled; raise RuntimeError otherwise."""
    close_conn = False
    if conn is None:
        conn = sqlite3.connect(":memory:")
        close_conn = True
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.__fts5_probe USING fts5(probe)")
        conn.execute("DROP TABLE IF EXISTS temp.__fts5_probe")
        return True
    except sqlite3.OperationalError as exc:
        raise RuntimeError(
            "SQLite FTS5 extension is required by SurgRecall, but this Python/SQLite "
            f"build does not support FTS5 (sqlite_version={sqlite3.sqlite_version}). "
            f"Original error: {exc}"
        ) from exc
    finally:
        if close_conn:
            conn.close()


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys and WAL mode enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def db_session(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a SQLite connection that commits on success."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _strip_existing_prompt_lead_ins(conn: sqlite3.Connection) -> None:
    """Normalize existing illness script prompts and recall cards with the Notion lead-in prefix."""
    script_rows = conn.execute(
        "SELECT id, prompts_json FROM illness_scripts WHERE prompts_json LIKE '%Before opening this page%'"
    ).fetchall()
    for row in script_rows:
        try:
            prompts = json.loads(row["prompts_json"] or "[]")
        except json.JSONDecodeError:
            continue
        if not isinstance(prompts, list):
            continue
        changed = False
        for item in prompts:
            if isinstance(item, dict) and isinstance(item.get("prompt"), str):
                cleaned = strip_prompt_lead_in(item["prompt"])
                if cleaned != item["prompt"]:
                    item["prompt"] = cleaned
                    changed = True
        if changed:
            conn.execute(
                "UPDATE illness_scripts SET prompts_json = ? WHERE id = ?",
                (json.dumps(prompts, ensure_ascii=False), row["id"]),
            )

    card_rows = conn.execute(
        """
        SELECT id, prompt_question, active_variant_json
        FROM recall_cards
        WHERE prompt_question LIKE '%Before opening this page%'
           OR active_variant_json LIKE '%Before opening this page%'
        """
    ).fetchall()
    for row in card_rows:
        new_prompt = strip_prompt_lead_in(str(row["prompt_question"] or ""))
        raw_variant = row["active_variant_json"]
        new_variant_json = raw_variant
        variant_changed = False
        if raw_variant:
            try:
                variant = json.loads(raw_variant)
                if isinstance(variant, dict) and isinstance(variant.get("prompt_question"), str):
                    cleaned_var = strip_prompt_lead_in(variant["prompt_question"])
                    if cleaned_var != variant["prompt_question"]:
                        variant["prompt_question"] = cleaned_var
                        new_variant_json = json.dumps(variant, ensure_ascii=False)
                        variant_changed = True
            except json.JSONDecodeError:
                pass
        if new_prompt != row["prompt_question"] or variant_changed:
            conn.execute(
                "UPDATE recall_cards SET prompt_question = ?, active_variant_json = ? WHERE id = ?",
                (new_prompt, new_variant_json, row["id"]),
            )


def init_db(db_path: Path) -> None:
    """Initialize SQLite database schema and verify FTS5 availability."""
    with db_session(db_path) as conn:
        verify_fts5(conn)
        conn.executescript(SCHEMA_SQL)
        for col, ddl in (
            ("script_id", "TEXT NULL"),
            ("guideline_id", "TEXT NULL"),
            ("card_mode", "TEXT NOT NULL DEFAULT 'standard'"),
            ("priority_tag", "TEXT NOT NULL DEFAULT 'High-frequency'"),
            ("escalation_step2_json", "TEXT NULL"),
            ("active_variant_json", "TEXT NULL"),
            ("mcq_cache_json", "TEXT NULL"),
        ):
            _ensure_column(conn, "recall_cards", col, ddl)
        for col, ddl in (
            ("response_text", "TEXT NULL"),
            ("card_mutated", "INTEGER NOT NULL DEFAULT 0"),
            ("ai_feedback_json", "TEXT NULL"),
        ):
            _ensure_column(conn, "review_logs", col, ddl)
        _ensure_column(conn, "case_checklists", "library_fingerprint", "TEXT NOT NULL DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_recall_cards_script ON recall_cards(script_id)")
        _strip_existing_prompt_lead_ins(conn)
