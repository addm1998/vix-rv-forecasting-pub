# =============================================================================
# dashboard_utils.py
# -----------------------------------------------------------------------------
# PROJECT : Does the VIX forecast S&P 500 realized volatility better than
#           GARCH-family models?  (ECON-5371, UTEP, Fall 2026)
#
# PURPOSE : Helpers imported by dashboard/index.qmd (the Quarto dashboard).
#           Nothing here is run on its own, and nothing here estimates a
#           model: the dashboard only READS what scripts 01-05 already wrote,
#           so it cannot disagree with the paper. This module
#             * loads the clean data and the result tables,
#             * reads the paper's own numbers from the LaTeX macro files and
#               turns them into plain text (so the dashboard quotes exactly the
#               numbers printed in the paper),
#             * turns LaTeX-formatted labels into readable names,
#             * builds the Plotly figures and HTML tables in one shared style.
#
# INPUTS  : data/clean/daily_panel.csv, oos_forecasts.csv, oos_combination.csv,
#           oos_losses.csv
#           data/raw/fred_usrec.csv            (NBER recession months)
#           output/tables/*.csv                (result tables)
#           output/tables/results_numbers.tex, memo_numbers.tex (paper macros)
#
# OUTPUTS : none. Every function returns a DataFrame, a dict, a Plotly figure
#           or an HTML string for the dashboard to display. No file is written.
# =============================================================================

# %% Imports -------------------------------------------------------------------
from __future__ import annotations

import re
import uuid
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import HTML

# Reuse the paths, sample definitions and forecast names of the estimation
# scripts, so the dashboard and the paper share one definition of each.
import project_utils as pu

ROOT, CLEAN, RAW, TAB = pu.ROOT, pu.CLEAN, pu.RAW, pu.TAB
SUBSAMPLES, EPISODES = pu.SUBSAMPLES, pu.EPISODES


# %% Names and colors ------------------------------------------------------------
# Display name for every forecast column. The six core names come from
# project_utils (the same labels as the paper's tables); the rest are added here.
MODEL_LABELS = {
    **pu.CORE_FORECASTS,
    "rv21_fwd": "Realized vol. (next 21 days)",
    "f_comb_eq": "Combination: equal weights",
    "f_comb_w": "Combination: real-time weight",
    "f_comb_gr": "Combination: encompassing regr.",
    "f_vix_adj": "VIX minus mean premium",
    "f_vix_ar": "VIX minus AR(1) premium",
}

# Colors: dashboard/styles.scss is the single source. Its `$name: #rrggbb;`
# lines are read here, so the page theme and the Plotly charts can never drift
# apart. The reasons for each color are written next to it in that file.
def scss_tokens(path: Path | None = None) -> dict[str, str]:
    """Read every `$name: #rrggbb;` variable of dashboard/styles.scss.

    Returns {name without '$': hex}. Only literal six-digit hex values are
    read; variables defined from other variables are skipped.
    """
    path = path or ROOT / "dashboard" / "styles.scss"
    pattern = re.compile(r"^\$([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\s*;", re.MULTILINE)
    return {name: hex_ for name, hex_ in pattern.findall(path.read_text())}


TOKENS = scss_tokens()

# One color per forecast, fixed on every page. The SCSS names follow the
# column names: `$c-f-vix` is the color of column `f_vix`.
MODEL_COLORS = {name[2:].replace("-", "_"): hex_ for name, hex_ in TOKENS.items()
                if name.startswith("c-")}

# Readable names for the rows of tab_summary_stats.csv, whose own label column
# holds LaTeX (e.g. "S\&P 500 index (close)$^{\dagger}$").
SERIES_LABELS = {
    "spx_close": "S&P 500 index (close)",
    "ret": "Daily log return (%)",
    "vix": "VIX (index points)",
    "rv21_trail": "Realized vol., past 21 days (%, ann.)",
    "rv21_fwd": "Realized vol., next 21 days (%, ann.)",
    "log_vix": "log VIX",
    "iv_rv_spread": "VIX − next-21-day realized vol. (pts)",
    "vrp": "Variance risk premium (%²)",
}

# Short names for the GARCH-family table rows, e.g. "gjr_ar1".
GARCH_NAMES = {"garch": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1)", "egarch": "EGARCH(1,1)"}
MEAN_NAMES = {"const": "constant", "ar1": "AR(1)", "ar2": "AR(2)"}

# Chart surfaces and inks, from the same SCSS tokens as the page.
SURFACE, SURFACE_2 = TOKENS["surface-1"], TOKENS["surface-2"]
INK, INK_2, INK_MUTED, GRID = TOKENS["ink"], TOKENS["ink-2"], TOKENS["ink-muted"], TOKENS["grid"]
SHADE = "rgba(185, 190, 198, 0.09)"   # recession / episode shading (ink-2 at low alpha)
FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
MONO = "JetBrains Mono, SF Mono, Menlo, Consolas, monospace"


# %% Paper numbers (LaTeX macros -> plain text) ---------------------------------
def latex_to_text(value: str) -> str:
    """Turn a macro value written for LaTeX into plain text.

    Examples: '$-$0.78' -> '−0.78', '$p=0.434$' -> 'p = 0.434',
    '$p<0.001$' -> 'p < 0.001', '8.2' -> '8.2'.
    """
    text = value.replace("$-$", "−").replace("$<$", "<")
    text = re.sub(r"\$p=([^$]+)\$", r"p = \1", text)
    text = re.sub(r"\$p<([^$]+)\$", r"p < \1", text)
    text = text.replace(r"\%", "%").replace("--", "–").replace("$", "")
    return text.strip()


def load_macros() -> dict[str, str]:
    """Read every \\newcommand in memo_numbers.tex and results_numbers.tex.

    Returns {macro name: plain-text value}. Quoting these instead of
    re-rounding CSV values guarantees the dashboard prints the same digits as
    the paper.
    """
    pattern = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$")
    macros: dict[str, str] = {}
    for name in ("memo_numbers.tex", "results_numbers.tex"):
        for line in (TAB / name).read_text().splitlines():
            match = pattern.match(line)
            if match:
                macros[match.group(1)] = latex_to_text(match.group(2))
    return macros


# %% Data loaders ----------------------------------------------------------------
def load_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a clean-data CSV with its 'date' column parsed and used as index."""
    return pd.read_csv(path, parse_dates=["date"], index_col="date", **kwargs)


def load_panel() -> pd.DataFrame:
    """Daily panel from script 01: S&P 500, returns, realized vol., VIX, spread."""
    return load_csv(CLEAN / "daily_panel.csv")


def load_forecasts() -> pd.DataFrame:
    """Out-of-sample forecasts from script 02 (one row per forecast origin)."""
    return load_csv(CLEAN / "oos_forecasts.csv")


def load_combination() -> pd.DataFrame:
    """Forecast combinations and the real-time VIX weight from script 05."""
    return load_csv(CLEAN / "oos_combination.csv")


def load_table(name: str) -> pd.DataFrame:
    """Read output/tables/<name>.csv. Most tables store their row labels in an
    unnamed first column, which becomes the index here."""
    return pd.read_csv(TAB / f"{name}.csv", index_col=0)


def load_fit_log(model: str) -> pd.DataFrame:
    """Parameters of every rolling-window AR(1)-mean fit of one GARCH-family
    model ('garch', 'gjr' or 'egarch'), indexed by re-estimation date."""
    log = pd.read_csv(TAB / "garch_fit_log.csv", parse_dates=["refit_date"])
    keep = (log["model"] == model) & (log["scheme"] == "rolling") & (log["mean"] == "ar1")
    return log[keep].set_index("refit_date").sort_index()


def load_har_log() -> pd.DataFrame:
    """HAR-RV coefficients at every rolling re-estimation (variance scale, the
    main specification)."""
    log = pd.read_csv(TAB / "har_fit_log.csv", parse_dates=["refit_date"])
    keep = (log["scheme"] == "rolling") & (log["scale"] == "var")
    return log[keep].set_index("refit_date").sort_index()


def recession_spans() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """NBER recessions as (first day, last day) pairs from the monthly USREC
    indicator, for shading the time-series charts."""
    rec = pd.read_csv(RAW / "fred_usrec.csv", parse_dates=["observation_date"])
    rec = rec.set_index("observation_date")["USREC"]
    spans, start = [], None
    for month, flag in rec.items():
        if flag == 1 and start is None:
            start = month
        if flag == 0 and start is not None:
            spans.append((start, month - pd.Timedelta(days=1)))
            start = None
    if start is not None:
        spans.append((start, rec.index[-1] + pd.offsets.MonthEnd(0)))
    return spans


def persistence(fits: pd.DataFrame, model: str) -> pd.Series:
    """Volatility persistence of each fit, defined as in code/02_forecasts.py:
    alpha+beta (GARCH), alpha+beta+gamma/2 (GJR), beta (EGARCH)."""
    if model == "garch":
        return fits["alpha[1]"] + fits["beta[1]"]
    if model == "gjr":
        return fits["alpha[1]"] + fits["beta[1]"] + fits["gamma[1]"] / 2
    return fits["beta[1]"]


def cumulative_loss_gap(models: list[str], loss: str = "qlike") -> pd.DataFrame:
    """Cumulative sum of (VIX loss − model loss) over forecast origins.

    A rising line means the model is beating the VIX over that stretch; a
    falling line means the VIX is winning. Only the needed columns of the
    3.6 MB oos_losses.csv are read.
    """
    cols = ["date", f"{loss}__f_vix"] + [f"{loss}__{m}" for m in models]
    losses = pd.read_csv(CLEAN / "oos_losses.csv", usecols=cols, parse_dates=["date"], index_col="date")
    gap = pd.DataFrame({m: losses[f"{loss}__f_vix"] - losses[f"{loss}__{m}"] for m in models})
    return gap.cumsum()


# %% Number formatting (plain-text twins of project_utils.fmt / fmt_p) ----------
def fmt(value: float, decimals: int = 2) -> str:
    """Thousands separator, true minus sign; blank for missing values."""
    if value is None or pd.isna(value):
        return ""
    return f"{value:,.{decimals}f}".replace("-", "−")


def fmt_p(p: float) -> str:
    """p-value as in the paper's tables: three decimals, '<0.001' when tiny."""
    if p is None or pd.isna(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def parse_num(text: str) -> float:
    """Read back a number formatted by fmt/fmt_p ('−0.85', '1,234', '<0.001',
    '0.061 (0.012)'). Returns NaN for blanks or text. Used only to decide
    table highlighting, never to display a value."""
    if not isinstance(text, str) or not text.strip():
        return np.nan
    head = text.split(" (")[0].replace("−", "-").replace(",", "").strip()
    if head.startswith("<"):
        return float(head[1:]) / 2   # '<0.001' sorts below 0.001
    try:
        return float(head.rstrip("*%✓ "))
    except ValueError:
        return np.nan


def p_badge(text: str) -> str:
    """Wrap a formatted p-value in a badge whose style shows its level:
    filled (< 0.01), solid outline (< 0.05), dashed outline (< 0.10), plain
    muted text otherwise. The level is also readable from the number itself,
    so it never relies on color."""
    p = parse_num(text)
    if np.isnan(p):
        return escape(text)
    level = "p1" if p < 0.01 else "p5" if p < 0.05 else "p10" if p < 0.10 else "pns"
    return f'<span class="pbadge {level}">{escape(text)}</span>'


def html_table(df: pd.DataFrame, note: str = "", index_name: str = "",
               best: dict[str, str] | None = None, bars: tuple[str, ...] = (),
               pvals: tuple[str, ...] = ()) -> HTML:
    """Render an already-formatted DataFrame (strings) as a compact HTML table,
    with an optional note underneath.

    best  : {column: 'min' or 'max'} marks the best cell of that column.
    bars  : columns drawn with a thin in-cell bar (value / column maximum).
    pvals : columns of p-values shown as significance badges (`p_badge`).

    Numbers are right-aligned in a tabular (monospaced-digit) font by the
    `.num-table` rules in dashboard/styles.scss. The note may contain simple
    HTML (it is written by this project, never by a user). The table is built
    by hand rather than with DataFrame.to_html so each cell can carry a class.
    """
    best = best or {}
    nums = df.apply(lambda col: col.map(parse_num))
    best_row = {c: (nums[c].idxmin() if rule == "min" else nums[c].idxmax())
                for c, rule in best.items() if nums[c].notna().any()}
    col_max = {c: nums[c].abs().max() for c in bars}

    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    head = f"<thead><tr><th>{escape(index_name)}</th>{head}</tr></thead>"
    rows = []
    for idx, row in df.iterrows():
        cells = []
        for c in df.columns:
            text = row[c] if isinstance(row[c], str) else ("" if pd.isna(row[c]) else str(row[c]))
            classes, style = [], ""
            if best_row.get(c) == idx:
                classes.append("best")
            if c in bars and not np.isnan(nums.at[idx, c]) and col_max[c]:
                classes.append("bar")
                style = f' style="--w:{abs(nums.at[idx, c]) / col_max[c]:.3f}"'
            body = p_badge(text) if c in pvals else escape(text)
            cls = f' class="{" ".join(classes)}"' if classes else ""
            cells.append(f"<td{cls}{style}>{body}</td>")
        rows.append(f"<tr><th>{escape(str(idx))}</th>{''.join(cells)}</tr>")
    table = (f'<table class="table table-sm num-table">{head}'
             f'<tbody>{"".join(rows)}</tbody></table>')
    note_html = f'<p class="note">{note}</p>' if note else ""
    return HTML(f'<div class="table-responsive">{table}</div>{note_html}')


def stack(*parts: HTML, titles: tuple[str, ...] = ()) -> HTML:
    """Put several HTML tables in one card, one under the other, each with an
    optional small heading (a card shows one output at full width; two
    separate outputs would be squeezed side by side)."""
    blocks = []
    for i, part in enumerate(parts):
        heading = f'<h6 class="stack-title">{titles[i]}</h6>' if i < len(titles) else ""
        blocks.append(heading + part.data)
    return HTML('<div class="stack">' + "".join(blocks) + "</div>")


# %% Plotly styling ----------------------------------------------------------------
def base_layout(fig: go.Figure, y_title: str = "", height: int | None = None,
                hover: str = "x unified") -> go.Figure:
    """Apply the dashboard's chart style: dark surface, recessive grid, legend on
    top, crosshair-style unified hover for time series."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK_2, size=12),
        margin=dict(l=56, r=16, t=36, b=40),
        hovermode=hover,
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=GRID, font=dict(color=INK, family=FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=INK_2)),
        # Vertical mode bar on the right, so it never covers the last legend entry.
        modebar=dict(orientation="v", bgcolor="rgba(0,0,0,0)", color=INK_MUTED, activecolor=INK),
        yaxis_title=y_title,
    )
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks="outside", tickcolor=GRID,
                     showspikes=True, spikecolor=INK_MUTED, spikethickness=1, spikedash="dot")
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zerolinecolor=INK_MUTED, zerolinewidth=1)
    return fig


def add_shading(fig: go.Figure, spans, label: str | None = None, within=None) -> go.Figure:
    """Shade date spans (recessions or stress episodes) behind the data, in
    every subplot.

    `within` = (first date, last date) of the plotted data: spans outside it
    are dropped and the rest clipped, so shading never stretches the x-axis
    beyond the data. The label is written once, on the first span shown.
    """
    if within is not None:
        lo, hi = pd.Timestamp(within[0]), pd.Timestamp(within[1])
        spans = [(max(pd.Timestamp(a), lo), min(pd.Timestamp(b), hi)) for a, b in spans
                 if pd.Timestamp(b) >= lo and pd.Timestamp(a) <= hi]
    for i, (start, end) in enumerate(spans):
        kwargs = {}
        if label and i == 0:
            kwargs = dict(annotation_text=label, annotation_position="top left",
                          annotation_font=dict(color=INK_MUTED, size=10))
        fig.add_vrect(x0=start, x1=end, fillcolor=SHADE, line_width=0, layer="below", **kwargs)
    return fig


def label_episodes(fig: go.Figure) -> go.Figure:
    """Shade the stress episodes and name each one at the top of the plot.

    Labels cycle through three heights, because the last three episodes
    (2022, 2024 and 2025) are close together and would collide on a 26-year
    axis.
    Labels are placed on the first x-axis, so in a figure with subplots they
    sit above the top panel; the shading covers every subplot.
    """
    eps = episodes(0, 0)
    add_shading(fig, [(e["start"], e["end"]) for e in eps])
    for i, e in enumerate(eps):
        fig.add_annotation(
            x=e["start"] + (e["end"] - e["start"]) / 2, xref="x", yref="paper",
            y=1.0 - 0.07 * (i % 3), yanchor="top", showarrow=False,
            text=e["title"], font=dict(color=INK_2, size=10),
            bgcolor="rgba(12,13,15,0.65)", borderpad=2)
    return fig


def dates(index) -> list[str] | object:
    """Dates as 'YYYY-MM-DD' strings for Plotly. Plotly would otherwise write
    every date as a 26-character timestamp, which dominates the page size."""
    if isinstance(index, pd.DatetimeIndex):
        return index.strftime("%Y-%m-%d").tolist()
    return index


def vals(y) -> np.ndarray:
    """Values as 32-bit floats: Plotly embeds them in binary (base64), and 32
    bits keep 7 significant digits, far more than any chart can show."""
    return np.asarray(y, dtype="float32")


def scatter(x, y, **kwargs) -> go.Scatter:
    """go.Scatter with the compact date and value encodings above."""
    return go.Scatter(x=dates(x), y=vals(y), **kwargs)


def line(x, y, key: str, name: str | None = None, visible=True, width: float = 1.5,
         hover_fmt: str = ".2f") -> go.Scatter:
    """One time-series line in the entity's fixed color."""
    return scatter(x, y, mode="lines", name=name or MODEL_LABELS.get(key, key),
                      line=dict(color=MODEL_COLORS.get(key, INK_2), width=width),
                      visible=visible, hovertemplate=f"%{{y:{hover_fmt}}}")


def show(fig: go.Figure, min_height: int = 320, group: str | None = None,
         leader: bool = False, sync_x: bool = False) -> HTML:
    """Embed a figure so that it is drawn only once its card is visible.

    Quarto builds every page and tab of the dashboard while they are hidden.
    Plotly measures legend and button labels when it draws; inside a hidden
    container those measure as zero and Plotly caches the zero, so legends and
    buttons overlap even after the tab is opened. Here the figure is stored as
    JSON next to an empty div, and dashboard/plotly-defer.html draws it the
    first time the div becomes visible. Plotly.js itself is loaded once, from
    the official CDN, by dashboard/_quarto.yml.

    group / leader: charts that share a `group` show the same traces (same
    order). Clicking a legend entry of the group's leader shows or hides that
    trace in every chart of the group (handled in plotly-defer.html), so the
    small multiples follow the main chart.

    sync_x: the chart also follows the leader's x-axis zoom and pan (for a
    panel that shares the leader's time axis, unlike the zoomed episodes).
    """
    div_id = f"plot-{uuid.uuid4().hex[:12]}"
    spec = fig.to_json().replace("</", "<\\/")   # keep the JSON inside its <script>
    link = ""
    if group:
        link = (f' data-group="{group}"' + (' data-leader="1"' if leader else "")
                + (f' data-syncx="{group}"' if sync_x else ""))
    return HTML(
        f'<div class="html-fill-item html-fill-container" style="height:100%; width:100%; '
        f'min-height:{min_height}px;">'
        f'<div id="{div_id}" class="deferred-plot html-fill-item"{link} style="height:100%; width:100%;"></div>'
        f'<script type="application/json" id="{div_id}-spec">{spec}</script></div>'
    )


# %% Stress episodes and small multiples -----------------------------------------
def episodes(pad_before: int = 45, pad_after: int = 75) -> list[dict]:
    """The paper's stress episodes (project_utils.EPISODES), each with a short
    title, its period as text, and a padded display window.

    The padding (calendar days) only widens the zoomed charts so the run-up
    and the aftermath are visible around the shaded episode; every statistic
    quoted for an episode still uses the episode dates themselves.
    """
    out = []
    for key, (start, end) in EPISODES.items():
        match = re.match(r"^(.*?) \((.*)\)$", key)
        title, period = (match.group(1), match.group(2)) if match else (key, "")
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        out.append(dict(key=key, title=title, period=period.replace("--", "–"),
                        start=start, end=end,
                        lo=start - pd.Timedelta(days=pad_before),
                        hi=end + pd.Timedelta(days=pad_after)))
    return out


def mini_layout(fig: go.Figure, y_title: str = "") -> go.Figure:
    """Compact style for a small-multiple panel: the base style, no legend
    (the main chart above carries it; plotly-defer.html shows it when the
    panel is expanded), tight margins, few ticks."""
    base_layout(fig, y_title)
    fig.update_layout(showlegend=False, margin=dict(l=40, r=8, t=8, b=28),
                      font=dict(size=11))
    fig.update_xaxes(nticks=5, tickformat="%b %y", ticks="")
    fig.update_yaxes(nticks=5)
    return fig


def multiples(panels: list[dict], group: str | None = None, height: int = 240) -> HTML:
    """A grid of small charts, at most three per row (two on a tablet, one on
    a phone), each in its own card with an expand button.

    Each panel is a dict with
      fig   : the Plotly figure (styled with mini_layout),
      title : short heading, sub: one muted line under it,
      stats : optional list of (color, text) pairs shown as a key-value line;
              the colored dot carries identity, the text stays in ink
              (color None: no dot).
    Every chart goes through `show`, so it is drawn only when visible; with a
    `group`, the panels follow the legend of that group's leader chart.

    Each panel is marked `data-expandable`; dashboard/plotly-defer.html turns
    it into a bslib card in the browser, which gives it the same expand
    (full-screen) button Quarto puts on its own cards. The bslib markup is
    added in the browser, not here, because Quarto treats an output that
    already contains bslib cards as finished cards and drops the card that
    should hold the grid.
    """
    cells = []
    for p in panels:
        stats = ""
        if p.get("stats"):
            dot = lambda c: f'<span class="dot" style="background:{c}"></span>' if c else ""
            items = "".join(f"<span>{dot(c)}{escape(t)}</span>" for c, t in p["stats"])
            stats = f'<div class="mini-stats">{items}</div>'
        chart = show(p["fig"], min_height=height, group=group).data.replace(
            'class="deferred-plot', 'data-mini="1" class="deferred-plot', 1)
        cells.append(
            '<div class="mini" data-expandable="1">'
            f'<div class="mini-head"><div class="mini-title">{escape(p["title"])}</div>'
            f'<div class="mini-sub">{escape(p.get("sub", ""))}</div>{stats}</div>'
            f'<div class="mini-body" '
            f'style="min-height:{height}px;">{chart}</div></div>')
    return HTML(f'<div class="multiples">{"".join(cells)}</div>')


def stat_tile(kicker: str, value: str, label: str, sample: str, fig: go.Figure,
              height: int = 120) -> str:
    """One headline tile for the Overview: a short claim (kicker), the number
    that backs it, what the number is, which evaluation sample it comes from,
    and a small chart of the evidence. Returns an HTML string; `verdict` puts
    the tiles together."""
    chart = show(fig, min_height=height).data
    return (f'<div class="tile"><div class="tile-kicker">{escape(kicker)}</div>'
            f'<div class="tile-value">{escape(value)}</div>'
            f'<div class="tile-label">{escape(label)}</div>'
            f'<div class="tile-chart" style="height:{height}px">{chart}</div>'
            f'<div class="tile-sample">{escape(sample)}</div></div>')


def verdict(headline: str, sub: str, tiles: list[str]) -> HTML:
    """The Overview's opening: the answer in one line, one supporting
    sentence, then the stat tiles (three across, stacked on a phone)."""
    return HTML(f'<div class="verdict"><div class="verdict-headline">{escape(headline)}</div>'
                f'<p class="verdict-sub">{escape(sub)}</p>'
                f'<div class="tiles">{"".join(tiles)}</div></div>')


def tile_layout(fig: go.Figure) -> go.Figure:
    """Minimal style for a tile chart: no legend, no titles, tight margins."""
    base_layout(fig, hover="closest")
    fig.update_layout(showlegend=False, margin=dict(l=8, r=8, t=4, b=22), font=dict(size=10))
    fig.update_xaxes(showspikes=False)
    return fig
