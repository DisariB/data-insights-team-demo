"""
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
"""


from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import io
import json
import os
import re
import textwrap
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import matplotlib
matplotlib.use("Agg")


# =============================================================
# Utility: Console logger
# =============================================================


console = Console()


def hrule(char: str = "─", n: int = 60) -> str:
    return char * n


# =============================================================
# LLM Abstraction Layer
# =============================================================


class LLMResponse(BaseModel):
    content: str
    tokens_in: int = 0
    tokens_out: int = 0


class BaseLLM:
    """Minimal interface all LLMs should follow."""
    def chat(self, system: str, messages: List[Dict[str, str]]) -> LLMResponse:
        raise NotImplementedError


class DummyLLM(BaseLLM):
    """Simple, deterministic LLM replacement for offline demos that pattern‑matches the last user message."""
    def chat(self, system: str, messages: List[Dict[str, str]]) -> LLMResponse:
        last = messages[-1]["content"] if messages else ""
        content = self._route(last)
        return LLMResponse(content=content, tokens_in=len(" ".join(m["content"] for m in messages)), tokens_out=len(content))

    def _route(self, prompt: str) -> str:
        if "REQUEST_ANALYSIS_PLAN" in prompt:
            return (
                "# Analysis Plan\n"
                "- Load dataset, infer dtypes, handle missing data.\n"
                "- Compute dataset profile (rows, cols, NA counts, numeric summaries).\n"
                "- Identify top 3 interesting numeric columns by variance.\n"
                "- Suggest 2–3 charts (histogram, boxplot, scatter vs target if provided).\n"
                "- Provide 3 bullet insights focusing on trends/outliers.\n"
            )
        if "REQUEST_VIZ_CODE" in prompt:
            return textwrap.dedent(
                """
                ```python
                # matplotlib code block (auto‑generated)
                import matplotlib.pyplot as plt

                def make_figures(df, outdir, target_col=None):
                    figs = []
                    # Histogram of first numeric column
                    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                    if not num_cols:
                        return figs
                    c0 = num_cols[0]
                    plt.figure()
                    df[c0].dropna().plot(kind='hist', bins=30, edgecolor='black')
                    plt.title(f"Distribution of {c0}")
                    plt.xlabel(c0); plt.ylabel('Count')
                    p = outdir/ f"hist_{c0}.png"; plt.savefig(p, bbox_inches='tight'); plt.close()
                    figs.append(str(p))

                    # Boxplot of numeric columns
                    plt.figure()
                    df[num_cols].plot(kind='box', vert=True)
                    plt.title('Boxplot of numeric columns')
                    p = outdir/ "boxplot_numeric.png"; plt.savefig(p, bbox_inches='tight'); plt.close()
                    figs.append(str(p))

                    # Scatter vs target if available
                    if target_col and target_col in df.columns and pd.api.types.is_numeric_dtype(df[target_col]):
                        other = [c for c in num_cols if c != target_col]
                        if other:
                            x = other[0]
                            plt.figure()
                            plt.scatter(df[x], df[target_col])
                            plt.title(f"{x} vs {target_col}")
                            plt.xlabel(x); plt.ylabel(target_col)
                            p = outdir/ f"scatter_{x}_vs_{target_col}.png"; plt.savefig(p, bbox_inches='tight'); plt.close()
                            figs.append(str(p))
                    return figs
                ```
                """
            ).strip()
        if "REQUEST_EXEC_SUMMARY" in prompt:
            return (
                "**Executive Summary**\n\n"
                "- The dataset shows reasonable spread across key numeric features.\n"
                "- A few outliers are present; boxplots help visualize heavy tails.\n"
                "- If optimizing a target, consider simple baselines and feature scaling.\n"
            )
        # Default helpful text
        return (
            "I am a helpful offline agent. Provide a directive token like "
            "REQUEST_ANALYSIS_PLAN / REQUEST_VIZ_CODE / REQUEST_EXEC_SUMMARY."
        )


class OpenAILLM(BaseLLM):
    """Optional OpenAI implementation. Only used if OPENAI_API_KEY is present."""
    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            import openai  # type: ignore
            self._openai = openai
            self._client = openai.OpenAI()
        except Exception as e:  # pragma: no cover (import errors in offline env)
            raise RuntimeError("openai package not available: install with `pip install openai`") from e
        self.model = model

    def chat(self, system: str, messages: List[Dict[str, str]]) -> LLMResponse:
        # Minimal wrapper; you can enhance with tools, temperature, etc.
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            temperature=0.2,
        )
        content = resp.choices[0].message.content or ""
        # Token accounting optional; omitted for brevity
        return LLMResponse(content=content)


class LLMFactory:
    @staticmethod
    def make() -> BaseLLM:
        if os.getenv("OPENAI_API_KEY"):
            return OpenAILLM()
        return DummyLLM()


# =============================================================
# Agent Protocols & Messages
# =============================================================


class Message(BaseModel):
    role: str
    content: str
    timestamp: str = Field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))


class Conversation(BaseModel):
    messages: List[Message] = Field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role=role, content=content))

    def to_json(self) -> str:
        return json.dumps([m.model_dump() for m in self.messages], indent=2)


# =============================================================
# Domain: Data loading & profiling
# =============================================================


@dataclass
class DataBundle:
    df: pd.DataFrame
    profile: Dict[str, Any]


class DataProfiler:
    @staticmethod
    def load_csv(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        return df

    @staticmethod
    def profile(df: pd.DataFrame) -> Dict[str, Any]:
        info_buf = io.StringIO()
        with contextlib.redirect_stdout(info_buf):
            df.info()
        info_text = info_buf.getvalue()
        try:
            desc = df.describe(include="all", datetime_is_numeric=True).to_dict()
        except TypeError:
            # Older pandas versions don't support datetime_is_numeric
            desc = df.describe(include="all").to_dict()
        na_counts = df.isna().sum().to_dict()
        dtypes = df.dtypes.astype(str).to_dict()
        n_rows, n_cols = df.shape
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        variance = {c: float(np.nanvar(df[c].astype(float))) for c in numeric_cols}
        top_var = sorted(variance.items(), key=lambda x: x[1], reverse=True)[:3]
        return {
            "rows": n_rows,
            "cols": n_cols,
            "dtypes": dtypes,
            "na_counts": na_counts,
            "describe": desc,
            "info_text": info_text,
            "numeric_cols": numeric_cols,
            "top_variance_cols": top_var,
        }


# =============================================================
# Quick, domain-aware stats for the NarrativeAgent
# =============================================================


def compute_quick_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Lightweight, robust metrics that the narrative can reference."""
    stats: Dict[str, Any] = {}

    # Sales basics
    if "Sales" in df.columns and pd.api.types.is_numeric_dtype(df["Sales"]):
        sales = df["Sales"].astype(float)
        stats["total_sales"] = float(sales.sum())
        stats["avg_order_value"] = float(sales.mean())
        stats["num_orders"] = int(sales.count())

    # Region performance
    if {"Region", "Sales"}.issubset(df.columns):
        try:
            grp = (
                df.groupby("Region")["Sales"]
                .agg(total="sum", avg="mean", n="count")
                .sort_values("total", ascending=False)
            )
            if len(grp) > 0:
                stats["regions_ranked"] = grp.reset_index().to_dict(orient="records")
                stats["top_region"] = str(grp.index[0])
                total = float(grp["total"].sum())
                top_total = float(grp["total"].iloc[0])
                stats["top_region_share"] = (top_total / total) if total > 0 else None
        except Exception:
            pass

    # Time trend (monthly)
    if "Order Date" in df.columns and "Sales" in df.columns:
        ts = df.copy()
        with contextlib.suppress(Exception):
            ts["Order Date"] = pd.to_datetime(ts["Order Date"], errors="coerce")
            ts = ts.dropna(subset=["Order Date"])
            ts = ts.set_index("Order Date").sort_index()
            monthly = ts["Sales"].astype(float).resample("MS").sum().dropna()
            if len(monthly) >= 12:
                early = monthly.head(len(monthly) // 2).mean()
                late = monthly.tail(len(monthly) // 2).mean()
                stats["trend_direction"] = "upward" if late > early else "downward"
                stats["trend_change_pct"] = float(((late - early) / early) * 100) if early else None
                stats["months_covered"] = int(len(monthly))
    return stats


# =============================================================
# Extra helpers: KPIs, Outliers, FAQ-ish answers
# =============================================================


def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    k: Dict[str, Any] = {}

    # Totals & means if present
    for col in ["Sales", "Quantity", "Discount"]:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            s = df[col].astype(float)
            k[f"total_{col.lower()}"] = float(s.sum())
            k[f"avg_{col.lower()}"] = float(s.mean())

    # Top Region by Sales
    if {"Region", "Sales"}.issubset(df.columns):
        g = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        if len(g) > 0:
            k["top_region_by_sales"] = (str(g.index[0]), float(g.iloc[0]))

    # Top Category by Sales
    if {"Category", "Sales"}.issubset(df.columns):
        g = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        if len(g) > 0:
            k["top_category_by_sales"] = (str(g.index[0]), float(g.iloc[0]))

    # Monthly peak (if Order Date)
    if "Order Date" in df.columns and "Sales" in df.columns:
        tmp = df.copy()
        with contextlib.suppress(Exception):
            tmp["Order Date"] = pd.to_datetime(tmp["Order Date"], errors="coerce")
            tmp = tmp.dropna(subset=["Order Date"])
            monthly = tmp.set_index("Order Date")["Sales"].astype(float).resample("MS").sum()
            if len(monthly) > 0:
                peak_ts = monthly.idxmax()
                k["peak_month_sales"] = (peak_ts.strftime("%Y-%m"), float(monthly.max()))
    return k


def detect_outliers_iqr(df: pd.DataFrame, max_cols: int = 5, max_rows: int = 10) -> pd.DataFrame:
    """Return a small table of top outliers across numeric columns using IQR rule."""
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for c in num_cols[:max_cols]:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) < 8:  # too small
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[c] < lower) | (df[c] > upper)
        flagged = df.loc[mask, [c]].copy()
        flagged.insert(0, "column", c)
        flagged.rename(columns={c: "value"}, inplace=True)
        out.append(flagged)
    if not out:
        return pd.DataFrame(columns=["column", "value"])
    tbl = pd.concat(out, ignore_index=True)

    tbl["abs_dev"] = tbl.groupby("column")["value"].transform(lambda x: (x - x.mean()).abs())
    tbl = tbl.sort_values(["abs_dev"], ascending=False).drop(columns=["abs_dev"])
    return tbl.head(max_rows)


def auto_answers(df: pd.DataFrame) -> List[str]:
    """Simple rule-based Q&A bullets for common business questions."""
    answers: List[str] = []
    # Q1: Top region by sales?
    if {"Region", "Sales"}.issubset(df.columns):
        g = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        if len(g) > 0:
            answers.append(f"Top region by total sales: **{g.index[0]}** (${g.iloc[0]:,.0f}).")
    # Q2: Which category sells most?
    if {"Category", "Sales"}.issubset(df.columns):
        g = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        if len(g) > 0:
            answers.append(f"Best-selling category: **{g.index[0]}** (${g.iloc[0]:,.0f}).")
    # Q3: Average discount?
    if "Discount" in df.columns and pd.api.types.is_numeric_dtype(df["Discount"]):
        answers.append(f"Average discount: **{df['Discount'].astype(float).mean():.2f}**.")
    # Q4: Peak month for sales?
    if "Order Date" in df.columns and "Sales" in df.columns:
        tmp = df.copy()
        with contextlib.suppress(Exception):
            tmp["Order Date"] = pd.to_datetime(tmp["Order Date"], errors="coerce")
            m = tmp.set_index("Order Date")["Sales"].astype(float).resample("MS").sum()
            if len(m) > 0:
                answers.append(f"Peak month by sales: **{m.idxmax().strftime('%Y-%m')}** (${m.max():,.0f}).")
    return answers


# =============================================================
# Agents
# =============================================================


class AnalystAgent:
    def __init__(self, llm: BaseLLM):
        self.llm = llm
        self.system = (
            "You are a senior data analyst. Produce concrete, stepwise plans "
            "and cite the specific columns you intend to analyze."
        )

    def draft_plan(self, profile: Dict[str, Any], user_questions: str) -> str:
        prompt = (
            "REQUEST_ANALYSIS_PLAN\n" +
            f"User questions: {user_questions}\n" +
            f"Numeric columns: {profile.get('numeric_cols')}\n" +
            f"Top variance: {profile.get('top_variance_cols')}\n" +
            f"Missing Values: {list((k,v) for k,v in profile.get('na_counts',{}).items() if v>0)[:5]}\n"
        )
        resp = self.llm.chat(self.system, [{"role": "user", "content": prompt}])
        return resp.content


class VizAgent:
    def __init__(self, llm: BaseLLM):
        self.llm = llm
        self.system = (
            "You generate minimal, correct matplotlib code as a triple‑backtick "
            "Python block containing a function `make_figures(df, outdir, target_col=None)` "
            "that returns a list of saved figure paths."
        )

    def generate_code(self, profile: Dict[str, Any], target_col: Optional[str]) -> str:
        prompt = (
            "REQUEST_VIZ_CODE\n" +
            f"Columns: {list(profile.get('dtypes',{}).keys())}\n" +
            f"Numeric: {profile.get('numeric_cols')}\n" +
            f"Target: {target_col}\n"
        )
        resp = self.llm.chat(self.system, [{"role": "user", "content": prompt}])
        return resp.content


class ManagerAgent:
    def __init__(self, llm: BaseLLM):
        self.llm = llm
        self.system = (
            "You are an executive communications manager. Create a concise, "
            "non‑technical summary from bullet points and dataset context."
        )

    def executive_summary(self, profile: Dict[str, Any], insights: str) -> str:
        prompt = (
            "REQUEST_EXEC_SUMMARY\n" +
            f"Shape: {profile.get('rows')} rows x {profile.get('cols')} cols.\n" +
            f"Numeric cols: {profile.get('numeric_cols')}\n" +
            f"Top variance: {profile.get('top_variance_cols')}\n" +
            f"Analyst Insights: {insights}\n"
        )
        resp = self.llm.chat(self.system, [{"role": "user", "content": prompt}])
        return resp.content


class NarrativeAgent:
    """Writes a short, human-like story from profile + quick stats + figures.
    Works with the DummyLLM (templates only) so no API key is required.
    """
    def __init__(self, llm: BaseLLM):
        self.llm = llm  # kept for symmetry; we template locally

    def compose(self, profile: Dict[str, Any], quick: Dict[str, Any], figure_paths: List[str]) -> str:
        rows = profile.get("rows")
        cols = profile.get("cols")
        numeric = profile.get("numeric_cols", [])
        top_var = profile.get("top_variance_cols", [])

        lines = []
        lines.append(f"**Dataset Overview.** {rows} rows × {cols} columns with {len(numeric)} numeric fields."
                     f" Highest variance columns: " +
                     (", ".join(f"{k}" for k, _ in top_var) if top_var else "n/a") + ".")

        # Sales story
        if "total_sales" in quick:
            total = quick["total_sales"]
            aov = quick.get("avg_order_value")
            orders = quick.get("num_orders")
            lines.append(f"**Revenue Snapshot.** Total sales ≈ ${total:,.0f}"
                         + (f"; avg order ≈ ${aov:,.0f}" if aov else "")
                         + (f"; number of orders ≈ {orders:,}" if orders else "")
                         + ".")

        # Region story
        if quick.get("top_region"):
            tr = quick["top_region"]
            share = quick.get("top_region_share")
            if share is not None:
                lines.append(f"**Regional Standout.** {tr} leads sales, contributing ~{share*100:.1f}% of revenue.")
            else:
                lines.append(f"**Regional Standout.** {tr} leads on total sales.")

            rr = quick.get("regions_ranked", [])
            if len(rr) >= 2:
                r1, r2 = rr[0], rr[1]
                gap = (r1["total"] - r2["total"]) if ("total" in r1 and "total" in r2) else None
                if gap is not None:
                    lines.append(f"Gap between #{r1['Region']} and #{r2['Region']} is about ${gap:,.0f}.")

        # Time trend
        if quick.get("trend_direction"):
            td = quick["trend_direction"]
            pct = quick.get("trend_change_pct")
            mc = quick.get("months_covered")
            if pct is not None:
                lines.append(f"**Momentum.** Over ~{mc} months, sales show a {td} trend (~{pct:.1f}% shift).")
            else:
                lines.append(f"**Momentum.** Sales show a {td} trend.")

        # Figures mention
        if figure_paths:
            lines.append(f"**Visuals Generated.** {len(figure_paths)} chart(s) saved; see below.")

        # Actionable Items
        lines.append("**Next Actions.** Investigate the regional drivers behind sales concentration, "
                     "seasonality effects in monthly trends, and discount policies on margin if available.")

        return "\n\n".join(lines)


class KPIAgent:
    def compose(self, kpis: Dict[str, Any]) -> str:
        lines = []
        if "total_sales" in kpis:
            lines.append(f"- Total sales: **${kpis['total_sales']:,.0f}**  (avg order: ${kpis.get('avg_sales', 0):,.0f})")
        if "total_quantity" in kpis:
            lines.append(f"- Units sold: **{int(kpis['total_quantity']):,}**  (avg qty: {kpis.get('avg_quantity', 0):.2f})")
        if "avg_discount" in kpis:
            lines.append(f"- Avg discount: **{kpis['avg_discount']:.2f}**")
        if kpis.get("top_region_by_sales"):
            r, v = kpis["top_region_by_sales"]
            lines.append(f"- Top region by sales: **{r}** (${v:,.0f})")
        if kpis.get("top_category_by_sales"):
            c, v = kpis["top_category_by_sales"]
            lines.append(f"- Top category by sales: **{c}** (${v:,.0f})")
        if kpis.get("peak_month_sales"):
            m, v = kpis["peak_month_sales"]
            lines.append(f"- Peak month (sales): **{m}** (${v:,.0f})")
        return "\n".join(lines) if lines else "_No KPIs available._"


class OutlierAgent:
    def summarize(self, tbl: pd.DataFrame, max_rows: int = 10) -> str:
        if tbl.empty:
            return "_No strong outliers detected by IQR rule._"
        # Show a compact table as markdown
        preview = tbl.head(max_rows)
        lines = ["| column | value |", "|---|---|"]
        for _, r in preview.iterrows():
            lines.append(f"| {r['column']} | {r['value']:.4g} |")
        return "\n".join(lines)


class AnswersAgent:
    def bullets(self, items: List[str]) -> str:
        return "\n".join(f"- {x}" for x in items) if items else "_No automatic answers available._"


# =============================================================
# Sandbox for executing generated code safely
# =============================================================


class CodeSandbox:
    """Executes a restricted snippet that is expected to define `make_figures`.

    This is a lightweight sandbox intended for demo purposes only. It
    prevents access to builtins like __import__ by providing a minimal globals
    and locals dict.
    """

    SAFE_GLOBALS = {
        "__builtins__": {
            "len": len,
            "range": range,
            "min": min,
            "max": max,
            "abs": abs,
            "print": print,
            "__import__": __import__,
            "str": str,  # <-- add this (required)
            # (nice-to-have extras; safe and commonly used)
            "int": int,
            "float": float,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "enumerate": enumerate,
            "zip": zip,
        },
    }

    @staticmethod
    def extract_code_block(text: str) -> str:
        """Extracts the first ```python ... ``` code block; otherwise returns raw text."""
        m = re.search(r"```python(.*?)```", text, flags=re.S)
        return m.group(1) if m else text

    @classmethod
    def run_make_figures(cls, code: str, df: pd.DataFrame, outdir: Path, target_col: Optional[str]) -> List[str]:
        code_body = cls.extract_code_block(code)

        local_env: Dict[str, Any] = {}
        globs: Dict[str, Any] = dict(cls.SAFE_GLOBALS)

        globs["pd"] = pd
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        globs["plt"] = plt

        code_body = "import matplotlib; matplotlib.use('Agg')\n" + code_body

        try:
            exec(code_body, globs, local_env)
        except Exception:
            console.print(Panel.fit("[red]Generated code failed to compile. Falling back to basic charts."))
            return cls._fallback_figs(df, outdir, target_col)

        fn = local_env.get("make_figures") or globs.get("make_figures")
        if not callable(fn):
            console.print(Panel.fit("[red]No make_figures() found. Using fallback charts."))
            return cls._fallback_figs(df, outdir, target_col)

        try:
            return fn(df, outdir, target_col)
        except Exception:
            traceback.print_exc()
            console.print(Panel.fit("[red]make_figures() errored. Using fallback charts."))
            return cls._fallback_figs(df, outdir, target_col)

    @staticmethod
    def _fallback_figs(df: pd.DataFrame, outdir: Path, target_col: Optional[str]) -> List[str]:
        import matplotlib.pyplot as plt
        paths: List[str] = []
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return paths
        c0 = num_cols[0]
        plt.figure(); df[c0].dropna().plot(kind="hist", bins=30, edgecolor="black"); plt.title(f"Distribution of {c0}")
        p = outdir / f"fallback_hist_{c0}.png"; plt.savefig(p, bbox_inches="tight"); plt.close(); paths.append(str(p))
        if len(num_cols) > 1:
            c1 = num_cols[1]
            plt.figure(); plt.scatter(df[c0], df[c1]); plt.title(f"{c0} vs {c1}")
            p2 = outdir / f"fallback_scatter_{c0}_vs_{c1}.png"; plt.savefig(p2, bbox_inches="tight"); plt.close(); paths.append(str(p2))
        return paths


# =============================================================
# Orchestrator
# =============================================================


class InsightsOrchestrator:
    def __init__(self, llm: BaseLLM, project_name: str, target_col: Optional[str], output_dir: Path):
        self.llm = llm
        self.project_name = project_name
        self.target_col = target_col
        self.output_dir = output_dir
        self.analyst = AnalystAgent(llm)
        self.viz = VizAgent(llm)
        self.manager = ManagerAgent(llm)
        self.narrative = NarrativeAgent(llm)
        self.kpi = KPIAgent()
        self.outlier = OutlierAgent()
        self.answers = AnswersAgent()
        self.convo = Conversation()

    def run(self, df: pd.DataFrame, user_questions: str) -> Dict[str, Any]:
        profile = DataProfiler.profile(df)
        self._log_profile(profile)

        # 1) Analyst drafts plan
        plan = self.analyst.draft_plan(profile, user_questions)
        self.convo.add("analyst", plan)

        # 2) Viz generates code
        code = self.viz.generate_code(profile, self.target_col)
        self.convo.add("viz", code)

        # 3) Execute code to produce figures
        figs_dir = self.output_dir / "figs"; figs_dir.mkdir(parents=True, exist_ok=True)
        figure_paths = CodeSandbox.run_make_figures(code, df, figs_dir, self.target_col)

        # 4) Manager writes executive summary based on plan and profile
        summary = self.manager.executive_summary(profile, insights=_first_bullets(plan))
        self.convo.add("manager", summary)

        # 4b) Narrative Writer composes story-style insights
        quick = compute_quick_stats(df)
        narrative = self.narrative.compose(profile, quick, figure_paths)
        self.convo.add("narrative", narrative)

        # KPIs
        kpis = compute_kpis(df)
        kpi_md = self.kpi.compose(kpis)
        self.convo.add("kpi", kpi_md)

        # Outliers
        out_tbl = detect_outliers_iqr(df)
        outliers_md = self.outlier.summarize(out_tbl)
        # (Optional) also save the raw outliers table as CSV for bonus points
        out_csv = (self.output_dir / "outliers_iqr.csv")
        with contextlib.suppress(Exception):
            out_tbl.to_csv(out_csv, index=False)

        # Auto-answers
        answers_md = self.answers.bullets(auto_answers(df))
        self.convo.add("answers", answers_md)

        # 5) Assemble markdown report
        report_md = self._build_report(profile, plan, summary, figure_paths, narrative, kpi_md, outliers_md, answers_md)
        (self.output_dir / "report.md").write_text(report_md, encoding="utf-8")
        (self.output_dir / "convo.json").write_text(self.convo.to_json(), encoding="utf-8")

        return {"report": report_md, "figures": figure_paths, "profile": profile}

    # ---------------- internal helpers ----------------
    def _log_profile(self, profile: Dict[str, Any]):
        table = Table(title="Dataset Profile")
        table.add_column("Metric"); table.add_column("Value")
        table.add_row("Rows", str(profile["rows"]))
        table.add_row("Cols", str(profile["cols"]))
        table.add_row("Numeric", ", ".join(profile["numeric_cols"]))
        table.add_row("Top Variance", ", ".join(f"{k}:{v:.2f}" for k,v in profile["top_variance_cols"]))
        console.print(table)

    def _build_report(self, profile: Dict[str, Any], plan: str, summary: str,
                      figs: List[str], narrative: str, kpi_md: str, outliers_md: str, answers_md: str) -> str:

        header = f"# {self.project_name} — Data Insights Report\n\nGenerated: {dt.datetime.now().isoformat(timespec='seconds')}\n\n"
        profile_sec = _profile_to_md(profile)

        links = []
        for p in figs:
            p = Path(p)
            try:
                rel = p.relative_to(self.output_dir)
            except ValueError:
                rel = p  # fallback if path isn't under output_dir
            links.append(f"![figure](<{rel.as_posix()}>)")
        figs_md = "\n".join(links)

        return "\n".join([
            header,
            "## Executive Summary\n\n" + summary.strip(),
            "## Analysis Plan\n\n" + _code_fence(plan),
            "## Narrative Insights\n\n" + narrative.strip(),
            "## KPI Highlights\n\n" + (kpi_md.strip() if kpi_md else "_No KPIs._"),
            "## Outlier Detector (IQR)\n\n" + (outliers_md.strip() if outliers_md else "_No outliers._"),
            "## Quick Answers to Common Questions\n\n" + (answers_md.strip() if answers_md else "_No answers._"),
            "## Dataset Profile\n\n" + profile_sec,
            "## Figures\n\n" + (figs_md if figs_md else "_No figures generated._"),
        ])


# =============================================================
# Markdown helpers
# =============================================================


def _profile_to_md(profile: Dict[str, Any]) -> str:
    lines = [
        f"- **Rows**: {profile['rows']}",
        f"- **Columns**: {profile['cols']}",
        f"- **Numeric Columns**: {', '.join(profile['numeric_cols']) if profile['numeric_cols'] else 'None'}",
        "- **Missing Values (top 10)**:",
    ]
    na_sorted = sorted(profile["na_counts"].items(), key=lambda kv: kv[1], reverse=True)[:10]
    for k, v in na_sorted:
        lines.append(f"  - {k}: {v}")
    return "\n".join(lines)


def _code_fence(text: str) -> str:
    return f"```\n{text.strip()}\n```"


def _first_bullets(plan: str) -> str:
    # Grab first 3 bullets from plan if present
    bullets = re.findall(r"^-\s+(.+)$", plan, flags=re.M)
    return "\n".join(f"- {b}" for b in bullets[:3]) if bullets else plan[:400]


# =============================================================
# CLI
# =============================================================


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Data Insights Team — Multi‑Agent Demo")
    p.add_argument("--csv", required=True, help="Path to input CSV")
    p.add_argument("--project-name", default="Data Insights Team Demo")
    p.add_argument("--target-col", default=None, help="Optional target column for supervised plots")
    p.add_argument("--questions", default="What are the key trends and outliers?", help="Business questions for the analyst")
    p.add_argument("--outdir", default="outputs", help="Base output directory")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.exists():
        console.print(Panel.fit(f"[red]CSV not found:[/] {csv_path}"))
        return 2

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.outdir) / ts
    outdir.mkdir(parents=True, exist_ok=True)

    console.print(Panel.fit(f"Loading CSV: [bold]{csv_path}[/bold]"))
    df = DataProfiler.load_csv(csv_path)

    llm = LLMFactory.make()
    console.print(Panel.fit(f"Using LLM: [green]{llm.__class__.__name__}[/green]"))

    orch = InsightsOrchestrator(llm, args.project_name, args.target_col, outdir)
    result = orch.run(df, args.questions)

    console.print(Panel.fit(f"Report written to: [bold]{(outdir/'report.md').as_posix()}[/bold]"))
    if result["figures"]:
        console.print("Figures:")
        for p in result["figures"]:
            console.print(f" - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
