"""Tests for PDF ingestion: heading detection, table preservation, chunking, and page reports."""

from __future__ import annotations

import pymupdf
import pytest

from backend.ingest import (
    OpenAIEmbeddingClient,
    TextSegment,
    _is_font_bold,
    chunk_text_segments,
    extract_pdf_document,
    is_heading_line,
)


def _build_heading_and_footer_pdf() -> bytes:
    """Create a 3-page PDF with running headers/footers and size/bold/ALL-CAPS headings."""
    doc = pymupdf.open()
    for page_idx in range(3):
        page = doc.new_page(width=595, height=842)
        # Running header in top 8% (y < 67)
        page.insert_text((72, 30), "Tokyo Guidelines 2018", fontsize=9, fontname="helv")
        # Running footer in bottom 8% (y > 775)
        page.insert_text((260, 815), f"Page {page_idx + 1} of 3", fontsize=9, fontname="helv")

        if page_idx == 0:
            # Criterion 1: Large font heading
            page.insert_text((72, 110), "Acute Cholecystitis Management", fontsize=18, fontname="helv")
            page.insert_text(
                (72, 145),
                "Early laparoscopic cholecystectomy is recommended within 72 hours of symptom onset for Grade I patients.",
                fontsize=11,
                fontname="helv",
            )
        elif page_idx == 1:
            # Criterion 2: Bold short heading
            page.insert_text((72, 110), "Antibiotic Therapy", fontsize=11, fontname="hebo")
            page.insert_text(
                (72, 145),
                "Empiric broad-spectrum antimicrobial therapy should cover Gram-negative and anaerobic biliary pathogens.",
                fontsize=11,
                fontname="helv",
            )
        else:
            # Criterion 3: ALL-CAPS short heading
            page.insert_text((72, 110), "POSTOPERATIVE DRAINAGE", fontsize=11, fontname="helv")
            page.insert_text(
                (72, 145),
                "Routine abdominal drainage after uncomplicated laparoscopic cholecystectomy is not recommended.",
                fontsize=11,
                fontname="helv",
            )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _build_pdf_with_table_and_prose() -> bytes:
    """Create a PDF containing prose around a drawn 3x3 table."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "Grading Criteria", fontsize=16, fontname="helv")
    page.insert_text(
        (72, 110),
        "Before reviewing the table below, evaluate patient hemodynamic stability and organ dysfunction.",
        fontsize=11,
        fontname="helv",
    )

    # Draw a 3x3 grid table from y=140..230, x=72..492
    x_cols = [72, 212, 352, 492]
    y_rows = [140, 170, 200, 230]
    shape = page.new_shape()
    for y in y_rows:
        shape.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        shape.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()

    cells = [
        ["Grade", "WBC Threshold", "Action"],
        ["Grade I", "Normal or mild", "Early LC"],
        ["Grade II", "Over 18000", "Urgent LC or PTGBD"],
    ]
    for r_idx, row in enumerate(cells):
        for c_idx, val in enumerate(row):
            page.insert_text((x_cols[c_idx] + 6, y_rows[r_idx] + 20), val, fontsize=10, fontname="helv")

    # Add long prose (>500 words) after the table so text chunker splits prose across multiple chunks
    long_prose = " ".join(
        [f"Clinical surveillance word{i} remains essential for biliary decompression." for i in range(65)]
    )
    rc = page.insert_textbox(pymupdf.Rect(72, 260, 520, 790), long_prose, fontsize=8, fontname="helv")
    assert rc >= 0

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _build_two_column_pdf() -> bytes:
    """Create a PDF page with clear left and right columns."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for idx in range(4):
        y = 100 + idx * 120
        page.insert_textbox(
            pymupdf.Rect(50, y, 270, y + 90),
            "Left column surgical guideline paragraph discussing biliary anatomy and safe dissection planes.",
            fontsize=10,
            fontname="helv",
        )
        page.insert_textbox(
            pymupdf.Rect(320, y, 545, y + 90),
            "Right column surgical guideline paragraph discussing critical view of safety and bailout procedures.",
            fontsize=10,
            fontname="helv",
        )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestHeadingAndFooterDetection:
    def test_detects_size_bold_allcaps_headings_and_drops_running_headers_footers(self) -> None:
        pdf_bytes = _build_heading_and_footer_pdf()
        page_count, pages_text, chunks, report = extract_pdf_document(pdf_bytes)

        assert page_count == 3
        assert len(report.pages) == 3

        # Running headers/footers must be stripped from extracted page text and chunks
        all_text = "\n".join(txt for _p, txt in pages_text)
        assert "Tokyo Guidelines 2018" not in all_text
        assert "Page 1 of 3" not in all_text
        assert "Page 2 of 3" not in all_text

        headers_found = [c.section_header for c in chunks]
        assert "Acute Cholecystitis Management" in headers_found
        assert "Antibiotic Therapy" in headers_found
        assert "POSTOPERATIVE DRAINAGE" in headers_found


class TestTableAndChunking:
    def test_table_extracted_as_single_unsplit_chunk_and_not_duplicated(self) -> None:
        pdf_bytes = _build_pdf_with_table_and_prose()
        _page_count, _pages_text, chunks, report = extract_pdf_document(pdf_bytes)

        table_chunks = [c for c in chunks if c.kind == "table"]
        text_chunks = [c for c in chunks if c.kind == "text"]

        assert len(table_chunks) == 1
        assert report.total_tables == 1
        table_content = table_chunks[0].content
        assert "Grade I" in table_content
        assert "PTGBD" in table_content
        assert table_chunks[0].section_header == "Grading Criteria"
        assert table_chunks[0].page_number == 1

        # Prose exceeded 450 words so it must split into >1 text chunks, while table remains 1 unsplit chunk
        assert len(text_chunks) >= 2
        for tc in text_chunks:
            assert "PTGBD" not in tc.content
            assert "Over 18000" not in tc.content

    def test_large_table_never_split_even_over_500_words(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        x_cols = [40, 180, 555]
        row_count = 22
        row_h = 26
        y_rows = [60 + i * row_h for i in range(row_count + 1)]
        shape = page.new_shape()
        for y in y_rows:
            shape.draw_line((x_cols[0], y), (x_cols[-1], y))
        for x in x_cols:
            shape.draw_line((x, y_rows[0]), (x, y_rows[-1]))
        shape.finish(color=(0, 0, 0), width=1)
        shape.commit()

        for r in range(row_count):
            c1 = "Factor" if r == 0 else f"Criterion_{r}"
            c2 = (
                "Recommendation"
                if r == 0
                else f"Detailed surgical management guidance row {r} specifying antibiotic timing decompression thresholds and monitoring."
            )
            page.insert_text((x_cols[0] + 4, y_rows[r] + 16), c1, fontsize=7, fontname="helv")
            page.insert_text((x_cols[1] + 4, y_rows[r] + 16), c2[:68], fontsize=7, fontname="helv")

        pdf_bytes = doc.tobytes()
        doc.close()

        _page_count, _pages_text, chunks, report = extract_pdf_document(pdf_bytes)
        table_chunks = [c for c in chunks if c.kind == "table"]
        assert report.total_tables == 1
        assert len(table_chunks) == 1
        assert "Criterion_1" in table_chunks[0].content
        assert "Criterion_21" in table_chunks[0].content

    def test_chunk_text_segments_respects_word_window_overlap_and_page_number(self) -> None:
        # 900 words within the same section across pages 1 and 2
        p1_words = " ".join(f"alpha{i}" for i in range(450))
        p2_words = " ".join(f"beta{i}" for i in range(450))
        segments = [
            TextSegment(page_number=1, section_header="Intro", text=p1_words),
            TextSegment(page_number=2, section_header="Intro", text=p2_words),
        ]
        chunks = chunk_text_segments(segments)

        assert len(chunks) >= 2
        for chunk in chunks[:-1]:
            wc = len(chunk.content.split())
            assert 350 <= wc <= 450
        assert chunks[0].page_number == 1
        assert chunks[0].section_header == "Intro"
        assert chunks[-1].page_number == 2

        # Check overlap between consecutive chunks (~60-75 words)
        first_words = chunks[0].content.split()
        second_words = chunks[1].content.split()
        overlap = 0
        for size in range(50, 90):
            if first_words[-size:] == second_words[:size]:
                overlap = size
                break
        assert 60 <= overlap <= 75


class TestPageReportFlags:
    def test_flags_possible_two_column_page(self) -> None:
        pdf_bytes = _build_two_column_pdf()
        _page_count, _pages_text, _chunks, report = extract_pdf_document(pdf_bytes)
        assert "POSSIBLE_TWO_COLUMN" in report.pages[0].flags

    def test_flags_low_text_and_has_figure(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=500, height=500)
        # Insert a large solid-color raster image covering 50% of the page
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 250, 250), False)
        pix.set_rect(pix.irect, (30, 80, 140))
        page.insert_image(pymupdf.Rect(50, 50, 400, 400), pixmap=pix)  # 350x350 = 122500 / 250000 = 49%
        page.insert_text((50, 440), "Flowchart 1", fontsize=11, fontname="helv")
        pdf_bytes = doc.tobytes()
        doc.close()

        _page_count, _pages_text, _chunks, report = extract_pdf_document(pdf_bytes)
        p = report.pages[0]
        assert p.image_count == 1
        assert p.image_coverage > 0.30
        assert p.char_count < 200
        assert "LOW_TEXT" in p.flags
        assert "HAS_FIGURE" in p.flags


class TestTwoColumnAndImageBlockOrdering:
    def test_two_column_with_image_and_spanning_box_preserves_reading_order(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        # Insert an image BEFORE text blocks (which used to shift dict block numbers!)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 40), False)
        pix.set_rect(pix.irect, (20, 90, 180))
        page.insert_image(pymupdf.Rect(450, 30, 540, 70), pixmap=pix)

        # Full-width box above columns
        page.insert_textbox(
            pymupdf.Rect(50, 90, 545, 140),
            "SPANNING_HEADER_BOX summarizing overall surgical guidance.",
            fontsize=11,
            fontname="helv",
        )
        # Left column paragraphs
        page.insert_textbox(
            pymupdf.Rect(50, 170, 270, 270),
            "LEFT_COL_ONE begins the primary evaluation of acute surgical abdomen.",
            fontsize=10,
            fontname="helv",
        )
        page.insert_textbox(
            pymupdf.Rect(50, 290, 270, 390),
            "LEFT_COL_TWO completes the left column criteria before moving right.",
            fontsize=10,
            fontname="helv",
        )
        # Right column paragraphs at same y-coordinates
        page.insert_textbox(
            pymupdf.Rect(320, 170, 545, 270),
            "RIGHT_COL_ONE continues immediately after the end of the left column.",
            fontsize=10,
            fontname="helv",
        )
        page.insert_textbox(
            pymupdf.Rect(320, 290, 545, 390),
            "RIGHT_COL_TWO finishes the page cleanly in proper reading order.",
            fontsize=10,
            fontname="helv",
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        _pc, pages_text, chunks, report = extract_pdf_document(pdf_bytes)
        assert "POSSIBLE_TWO_COLUMN" in report.pages[0].flags
        txt = pages_text[0][1]
        pos_span = txt.index("SPANNING_HEADER_BOX")
        pos_l1 = txt.index("LEFT_COL_ONE")
        pos_l2 = txt.index("LEFT_COL_TWO")
        pos_r1 = txt.index("RIGHT_COL_ONE")
        pos_r2 = txt.index("RIGHT_COL_TWO")
        assert pos_span < pos_l1 < pos_l2 < pos_r1 < pos_r2
        assert "SPANNING_HEADER_BOX" in chunks[0].content


class TestOpenAIEmbeddingIndexHandling:
    def test_handles_gemini_none_index_for_zero(self) -> None:
        class FakeItem:
            def __init__(self, index, embedding):
                self.index = index
                self.embedding = embedding

        class FakeResponse:
            data = [FakeItem(1, [2.0]), FakeItem(None, [1.0]), FakeItem(2, [3.0])]

        class FakeEmbeddingsAPI:
            def create(self, model, input):
                return FakeResponse()

        class FakeOpenAI:
            embeddings = FakeEmbeddingsAPI()

        client = OpenAIEmbeddingClient.__new__(OpenAIEmbeddingClient)
        client._client = FakeOpenAI()
        out = client.embed(["a", "b", "c"], model="gemini-embedding-001")
        assert out == [[1.0], [2.0], [3.0]]

    def test_retries_and_splits_on_rate_limit(self, monkeypatch) -> None:
        import httpx
        from openai import RateLimitError

        calls: list[int] = []

        class FakeItem:
            def __init__(self, index, embedding):
                self.index = index
                self.embedding = embedding

        class FakeResponse:
            def __init__(self, n: int):
                self.data = [FakeItem(i, [float(i)]) for i in range(n)]

        class FakeEmbeddingsAPI:
            def create(self, model, input):
                calls.append(len(input))
                if len(calls) == 1:
                    req = httpx.Request("POST", "https://example.com/embeddings")
                    resp = httpx.Response(429, request=req)
                    raise RateLimitError(
                        "Quota exceeded for tokens per minute. Please retry in 0.1s.",
                        response=resp,
                        body=None,
                    )
                return FakeResponse(len(input))

        class FakeOpenAI:
            embeddings = FakeEmbeddingsAPI()

        monkeypatch.setattr("backend.ingest.time.sleep", lambda _sec: None)
        client = OpenAIEmbeddingClient.__new__(OpenAIEmbeddingClient)
        client._client = FakeOpenAI()
        out = client.embed([f"t{i}" for i in range(32)], model="gemini-embedding-001")
        assert len(out) == 32
        assert calls == [32, 16, 16]

    def test_fast_fails_without_sleep_on_daily_quota(self, monkeypatch) -> None:
        import httpx
        from openai import RateLimitError

        slept: list[float] = []
        calls = 0

        class FakeEmbeddingsAPI:
            def create(self, model, input):
                nonlocal calls
                calls += 1
                req = httpx.Request("POST", "https://example.com/embeddings")
                resp = httpx.Response(429, request=req)
                raise RateLimitError(
                    "Embed content requests per day limit exceeded. Please retry in 15h54m12s.",
                    response=resp,
                    body=None,
                )

        class FakeOpenAI:
            embeddings = FakeEmbeddingsAPI()

        monkeypatch.setattr("backend.ingest.time.sleep", lambda sec: slept.append(sec))
        client = OpenAIEmbeddingClient.__new__(OpenAIEmbeddingClient)
        client._client = FakeOpenAI()
        with pytest.raises(RateLimitError):
            client.embed(["acute cholecystitis"], model="gemini-embedding-001")
        assert calls == 1
        assert slept == []

    def test_falls_back_to_backup_key_on_quota_and_skips_cooled_down_primary(self, monkeypatch) -> None:
        import httpx
        from openai import RateLimitError

        created_keys: list[str] = []
        calls_by_key: dict[str, int] = {"key-1": 0, "key-2": 0}
        slept: list[float] = []

        class FakeItem:
            def __init__(self, index: int, embedding: list[float]) -> None:
                self.index = index
                self.embedding = embedding

        class FakeResponse:
            def __init__(self, n: int, marker: float) -> None:
                self.data = [FakeItem(i, [marker + i]) for i in range(n)]

        class FakeEmbeddingsAPI:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key

            def create(self, model, input):
                calls_by_key[self.api_key] += 1
                if self.api_key == "key-1":
                    req = httpx.Request("POST", "https://example.com/embeddings")
                    resp = httpx.Response(429, request=req)
                    raise RateLimitError(
                        "Embed content requests per day limit exceeded. Please retry in 12h00m00s.",
                        response=resp,
                        body=None,
                    )
                return FakeResponse(len(input), 100.0)

        class FakeOpenAI:
            def __init__(self, api_key: str, **_kwargs) -> None:
                created_keys.append(api_key)
                self.embeddings = FakeEmbeddingsAPI(api_key)

        monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
        monkeypatch.setattr("backend.ingest.time.sleep", lambda sec: slept.append(sec))

        client = OpenAIEmbeddingClient(
            api_key="key-1",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            fallback_api_keys=["key-2", "key-1"],
        )
        assert created_keys == ["key-1", "key-2"]

        first = client.embed(["cholecystitis"], model="gemini-embedding-001")
        second = client.embed(["appendicitis"], model="gemini-embedding-001")

        assert first == [[100.0]]
        assert second == [[100.0]]
        # Primary was attempted once, cooled down, and skipped on the second call
        assert calls_by_key == {"key-1": 1, "key-2": 2}
        assert slept == []

    def test_fast_fails_when_all_keys_hit_daily_quota_and_splits_when_all_hit_tpm(self, monkeypatch) -> None:
        import httpx
        from openai import RateLimitError

        slept: list[float] = []
        monkeypatch.setattr("backend.ingest.time.sleep", lambda sec: slept.append(sec))

        class FakeItem:
            def __init__(self, index: int, embedding: list[float]) -> None:
                self.index = index
                self.embedding = embedding

        class FakeResponse:
            def __init__(self, n: int) -> None:
                self.data = [FakeItem(i, [float(i)]) for i in range(n)]

        # Case 1: both keys exhausted on daily/hard quota -> zero sleep, raise RateLimitError
        class DailyFailEmbeddings:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key

            def create(self, model, input):
                req = httpx.Request("POST", "https://example.com/embeddings")
                resp = httpx.Response(429, request=req)
                msg = (
                    "You exceeded your current quota, please check your plan and billing details."
                    if self.api_key == "k1"
                    else "Embed content requests per day limit exceeded. Please retry in 8h0m0s."
                )
                raise RateLimitError(msg, response=resp, body=None)

        class FakeDailyOpenAI:
            def __init__(self, api_key: str, **_kwargs) -> None:
                self.embeddings = DailyFailEmbeddings(api_key)

        monkeypatch.setattr("openai.OpenAI", FakeDailyOpenAI)
        daily_client = OpenAIEmbeddingClient(api_key="k1, k2")
        with pytest.raises(RateLimitError):
            daily_client.embed(["diverticulitis"], model="gemini-embedding-001")
        assert slept == []

        # Case 2: both keys hit per-minute token limit on 32-item batch -> splits to 16+16 and succeeds
        batch_sizes: list[tuple[str, int]] = []

        class TpmEmbeddings:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key

            def create(self, model, input):
                batch_sizes.append((self.api_key, len(input)))
                if len(input) > 16:
                    req = httpx.Request("POST", "https://example.com/embeddings")
                    resp = httpx.Response(429, request=req)
                    raise RateLimitError(
                        "Quota exceeded for tokens per minute. Please retry in 0.1s.",
                        response=resp,
                        body=None,
                    )
                return FakeResponse(len(input))

        class FakeTpmOpenAI:
            def __init__(self, api_key: str, **_kwargs) -> None:
                self.embeddings = TpmEmbeddings(api_key)

        monkeypatch.setattr("openai.OpenAI", FakeTpmOpenAI)
        tpm_client = OpenAIEmbeddingClient(api_key="k1", fallback_api_keys=["k2"])
        out = tpm_client.embed([f"item-{i}" for i in range(32)], model="gemini-embedding-001")
        assert len(out) == 32
        assert batch_sizes[:2] == [("k1", 32), ("k2", 32)]
        assert all(sz == 16 for _k, sz in batch_sizes[2:])


class TestBackMatterAndCitationFiltering:
    def test_bmc_bold_font_and_citation_rejection_helpers(self) -> None:
        assert _is_font_bold(4, "DdyytbAdvTTaf7f9f4f.B") is True
        assert _is_font_bold(4, "DdyytbAdvTTaf7f9f4f.B+20") is True
        assert _is_font_bold(4, "HgjbhqJqkbfpAdvTTaf7f9f4", {"hgjbhqjqkbfpadvttaf7f9f4f.b"}) is True
        assert _is_font_bold(4, "AdvTT5ada87cc") is False

        assert is_heading_line("AJR. 2006;186:680–6.", 7.5, False, 9.8) is False
        assert is_heading_line("1097/MCC.0000000000000289.", 7.5, False, 9.8) is False
        assert is_heading_line("12. Smith J, Doe A. Hernia trial.", 7.5, False, 9.8) is False
        assert is_heading_line("References", 7.5, False, 9.8) is True

    def test_excludes_back_matter_references_and_author_details_from_chunks(self) -> None:
        doc = pymupdf.open()
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((60, 80), "Emergency Hernia Management", fontsize=14, fontname="hebo")
        p1.insert_textbox(
            pymupdf.Rect(60, 110, 520, 400),
            "Patients undergoing emergency repair of complicated abdominal wall hernias with intestinal strangulation should receive prosthetic or biologic mesh based on contamination class.",
            fontsize=10,
            fontname="helv",
        )

        p2 = doc.new_page(width=595, height=842)
        p2.insert_textbox(
            pymupdf.Rect(60, 80, 520, 500),
            (
                "Acknowledgements\n"
                "We thank the surgical working group.\n"
                "Author details\n"
                "Department of Emergency Surgery, Bologna, Italy.\n"
                "References\n"
                "1. Smith J, Doe A. Complicated hernia outcomes. AJR. 2006;186:680–6.\n"
                "1097/MCC.0000000000000289."
            ),
            fontsize=7.5,
            fontname="helv",
        )

        p3 = doc.new_page(width=595, height=842)
        p3.insert_text((60, 80), "Publisher's Note", fontsize=10, fontname="hebo")
        p3.insert_textbox(
            pymupdf.Rect(60, 110, 520, 300),
            "2. Jones B, Lee C. Groin hernia mesh management. Surg Endosc. 2019;33:100–9.",
            fontsize=7.5,
            fontname="helv",
        )

        pdf_bytes = doc.tobytes()
        doc.close()

        page_count, pages_text, chunks, _report = extract_pdf_document(pdf_bytes)
        assert page_count == 3
        assert len(pages_text) == 3
        # Page Inspector retains raw page text for bibliography pages
        assert "Smith J, Doe A" in pages_text[1][1]

        joined_chunks = "\n".join(c.content for c in chunks)
        normalized = " ".join(joined_chunks.split())
        assert "Emergency Hernia Management" in normalized
        assert "intestinal strangulation" in normalized
        assert "Smith J" not in joined_chunks
        assert "Jones B" not in joined_chunks
        assert "1097/MCC" not in joined_chunks
        assert "Bologna, Italy" not in joined_chunks
        assert "Publisher's Note" not in joined_chunks
        for ch in chunks:
            assert "AJR" not in ch.section_header
            assert "1097/MCC" not in ch.section_header

    def test_resumes_after_mid_doc_references_and_ignores_table_column_header(self) -> None:
        doc = pymupdf.open()
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((60, 80), "Diagnostic Criteria", fontsize=14, fontname="hebo")
        p1.insert_textbox(
            pymupdf.Rect(60, 110, 520, 170),
            "Right upper quadrant Murphy sign and elevated CRP support acute cholecystitis.",
            fontsize=10,
            fontname="helv",
        )
        # Simulated unbordered table header containing non-bold "References" column
        p1.insert_textbox(
            pymupdf.Rect(60, 190, 520, 320),
            "References\nYear\nn\nGrade I\nYokoe\n2017\n120\n4 days",
            fontsize=8.5,
            fontname="helv",
        )
        p1.insert_text((60, 350), "Severity Assessment", fontsize=11, fontname="hebo")
        p1.insert_textbox(
            pymupdf.Rect(60, 380, 520, 440),
            "Organ dysfunction defines Grade III severe acute cholecystitis requiring urgent drainage.",
            fontsize=10,
            fontname="helv",
        )

        p2 = doc.new_page(width=595, height=842)
        p2.insert_text((60, 80), "References", fontsize=11, fontname="hebo")
        p2.insert_textbox(
            pymupdf.Rect(60, 110, 520, 180),
            "1. Yokoe M, Takada T. TG13 severity grading. J Hepatobiliary. 2013;20:35–46.",
            fontsize=8.5,
            fontname="helv",
        )
        p2.insert_text((60, 220), "Chapter 2: Appendicitis Treatment", fontsize=14, fontname="hebo")
        p2.insert_textbox(
            pymupdf.Rect(60, 250, 520, 320),
            "Laparoscopic appendectomy reduces surgical site infection compared with open appendectomy.",
            fontsize=10,
            fontname="helv",
        )

        pdf_bytes = doc.tobytes()
        doc.close()

        _pc, _pages_text, chunks, _report = extract_pdf_document(pdf_bytes)
        joined = "\n".join(c.content for c in chunks)
        assert "Severity Assessment" in joined
        assert "urgent drainage" in joined
        assert "TG13 severity grading" not in joined
        assert "Chapter 2: Appendicitis Treatment" in joined
        assert "Laparoscopic appendectomy reduces" in joined

    def test_drops_alternating_page_number_headers_side_watermarks_and_yes_no_labels(self) -> None:
        assert is_heading_line("Yes", 20.0, True, 10.0) is False
        assert is_heading_line("No", 20.0, True, 10.0) is False

        doc = pymupdf.open()
        for pg in range(4):
            page = doc.new_page(width=595, height=842)
            # Alternating odd/even page number side in running header
            hdr = f"Surgical Journal 2024  {41 + pg}" if pg % 2 == 0 else f"{41 + pg}  Surgical Journal 2024"
            page.insert_text((55, 32), hdr, fontsize=9, fontname="helv")
            # Vertical publisher watermark along right edge
            page.insert_text(
                (582, 700),
                "Downloaded from publisher watermark license terms",
                fontsize=6,
                fontname="helv",
                rotate=90,
            )
            page.insert_text((60, 100), "Clinical Recommendations", fontsize=14, fontname="hebo")
            page.insert_textbox(
                pymupdf.Rect(60, 130, 520, 260),
                f"Page {pg + 1} cholecystectomy biliary imaging recommendation.",
                fontsize=10,
                fontname="helv",
            )

        pdf_bytes = doc.tobytes()
        doc.close()

        _pc, pages_text, chunks, _rep = extract_pdf_document(pdf_bytes)
        all_text = "\n".join(txt for _p, txt in pages_text)
        assert "Surgical Journal 2024" not in all_text
        assert "Downloaded from publisher watermark" not in all_text
        assert all("Downloaded from" not in c.content for c in chunks)
        assert any("biliary imaging recommendation" in c.content for c in chunks)
