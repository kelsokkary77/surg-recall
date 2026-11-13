# SurgRecall Evaluation Harness

Evaluates retrieval `hit@TOP_K`, citation verification rate, share of ungrounded items, top-1 / top-3 differential accuracy, abstention precision/recall, and optimal `MIN_COSINE` threshold separation.

## Usage
1. Add your own cases to `eval/cases.jsonl` (copy any row, remove `"_example": true`, and fill in ground truth from your uploaded PDFs).
   - Required fields per line:
     - `id`: unique string identifier
     - `vignette`: de-identified clinical vignette
     - `should_abstain`: `true` if your library lacks coverage and Consult should abstain, else `false`
     - `expected_dx_any_of`: list of acceptable diagnosis substrings (case-insensitive)
     - `expected_page`: integer page number expected in retrieved top-`TOP_K` chunks, or `null`
     - `guideline_title`: guideline title substring to match alongside `expected_page`, or `null`
     - `notes`: optional human annotation
2. Run:
   ```bash
   .venv/bin/python -m backend.eval
   ```
3. Reports are written to `eval/report-YYYYMMDD-HHMM.md` and `eval/report-YYYYMMDD-HHMM.json`.
