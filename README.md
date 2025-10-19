Data Insights Team — Multi-Agent Demo
=====================================

A small, self-contained demo that orchestrates multiple "agents" (Analyst, Viz,
Manager, Narrative) over a CSV to produce a Markdown report and figures.

Key features
------------
- Deterministic offline mode via `DummyLLM` (no API key required)
- Optional OpenAI integration via `OPENAI_API_KEY`
- Safe matplotlib code execution sandbox for auto-generated charts
- Exports a Markdown report, conversation log, figures, and outliers CSV
- Tidy outputs: timestamped run folders, optional pruning, and a `latest` symlink

Quick start
-----------
python data_insights_team.py --csv path/to/data.csv \
  --project-name "My Demo" \
  --questions "What are the key trends and outliers?"

CLI arguments
-------------
--csv            Path to input CSV (required)
--project-name   Title in the report header (default: "Data Insights Team Demo")
--target-col     Optional target column for supervised plots
--questions      Analyst prompt (default provided)
--outdir         Base output directory (default: "outputs")

Notes
-----
- If `OPENAI_API_KEY` is set, the OpenAI client is used; otherwise `DummyLLM`.
- A symlink `outputs/latest` points to the most recent run (if supported by OS).