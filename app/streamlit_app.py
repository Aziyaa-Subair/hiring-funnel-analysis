"""Phase 6: interactive dashboard.

Run locally:  streamlit run app/streamlit_app.py
Every chart and test re-runs on the filtered data (date range, role family, region).
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `src` importable

from src import adverse_impact, bayesian_ab, significance  # noqa: E402
from src.config import FOUR_FIFTHS, STAGES  # noqa: E402
from src.db import query  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
CHANNEL_COLORS = dict(zip(["LinkedIn", "Referral", "Company Website", "Agency", "Job Board"], PALETTE))
LEGEND = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)

st.set_page_config(page_title="Hiring Funnel Analysis", page_icon="📊", layout="wide")


@st.cache_data
def load_candidates():
    df = query("SELECT * FROM candidates")
    df["application_date"] = pd.to_datetime(df.application_date).dt.date
    return df


def style(fig, height=340, title=None):
    fig.update_layout(height=height, title=title, margin=dict(l=10, r=10, t=50, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend=LEGEND)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)", zeroline=False)
    return fig


def sql_list(values):
    """Quote a list of strings for an SQL IN (...) clause."""
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


cand = load_candidates()

# ---------------- Filters ----------------
st.sidebar.header("Filters")
dmin, dmax = cand.application_date.min(), cand.application_date.max()
dates = st.sidebar.date_input("Application date", (dmin, dmax), min_value=dmin, max_value=dmax)
start, end = (dates if isinstance(dates, (tuple, list)) and len(dates) == 2 else (dmin, dmax))
roles = st.sidebar.multiselect("Role family", sorted(cand.role_family.unique()), default=sorted(cand.role_family.unique()))
regions = st.sidebar.multiselect("Region", sorted(cand.region.unique()), default=sorted(cand.region.unique()))
st.sidebar.caption("Data is synthetic (seed 42) with planted effects. See README.")

if not roles or not regions:
    st.warning("Pick at least one role family and one region.")
    st.stop()

df = cand[(cand.application_date >= start) & (cand.application_date <= end)
          & cand.role_family.isin(roles) & cand.region.isin(regions)]
where = (f"WHERE c.application_date BETWEEN '{start}' AND '{end}' "
         f"AND c.role_family IN ({sql_list(roles)}) AND c.region IN ({sql_list(regions)})")

st.title("Hiring Funnel Analysis")
st.caption("Where do we lose candidates, which channels work, and does any stage disadvantage a group?")

if df.empty:
    st.warning("No candidates match these filters. Widen the date range or add more role families or regions.")
    st.stop()

if len(df) < 200:
    st.warning(f"Only {len(df)} candidates match these filters, so the tests below will be unreliable.")

# ---------------- KPI cards ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Applications", f"{len(df):,}")
k2.metric("Hires", f"{int(df.hired.sum()):,}")
k3.metric("Overall hire rate", f"{df.hired.mean():.1%}")
k4.metric("Median days to decision", f"{df.days_to_decision.median():.0f}")

# ---------------- Funnel + hire rate by channel ----------------
c1, c2 = st.columns(2)
order = {s: i for i, s in enumerate(STAGES)}
reached = [(df.stage_reached.map(order) >= i).sum() for i in range(len(STAGES))]
fig = go.Figure(go.Funnel(y=STAGES, x=reached, marker_color=PALETTE[0], textinfo="value+percent previous",
                          connector=dict(line=dict(width=0)),
                          hovertemplate="%{y}: %{x:,}<br>%{percentPrevious:.1%} of previous stage"
                                        "<br>%{percentInitial:.1%} of applicants<extra></extra>"))
c1.plotly_chart(style(fig, title="Funnel: candidates reaching each stage"), use_container_width=True)

by_ch = df.groupby("source_channel").hired.agg(applicants="size", hires="sum").reset_index()
by_ch["rate"] = by_ch.hires / by_ch.applicants
by_ch["se"] = (by_ch.rate * (1 - by_ch.rate) / by_ch.applicants) ** 0.5
by_ch = by_ch.sort_values("rate")
fig = go.Figure(go.Bar(
    x=by_ch.rate, y=by_ch.source_channel, orientation="h",
    marker=dict(color=[CHANNEL_COLORS[c] for c in by_ch.source_channel], cornerradius=4),
    error_x=dict(type="data", array=1.96 * by_ch.se, color="gray", thickness=1.2),
    customdata=by_ch[["hires", "applicants"]],
    hovertemplate="%{y}: %{x:.1%}<br>%{customdata[0]} hires / %{customdata[1]:,} applicants<extra></extra>"))
fig.update_xaxes(tickformat=".0%")
c2.plotly_chart(style(fig, title="Hire rate by channel (with 95% CI)"), use_container_width=True)

# ---------------- Impact heatmap + monthly trend ----------------
c3, c4 = st.columns(2)
ai = adverse_impact.four_fifths(adverse_impact.selection_table(where))
ai["row"] = ai.dimension.str.title() + ": " + ai.group
grid = ai.pivot(index="row", columns="transition", values="impact_ratio")
grid = grid[ai.sort_values("from_order").transition.unique()]
status = ai.pivot(index="row", columns="transition", values="status").loc[grid.index, grid.columns]
labels = grid.apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")) + status.replace({adverse_impact.ADVERSE: " ✖", adverse_impact.NOISE: " ?",
                                                     adverse_impact.SMALL: "<br>n<30"}).where(
    status.isin([adverse_impact.ADVERSE, adverse_impact.NOISE, adverse_impact.SMALL]), "")
fig = go.Figure(go.Heatmap(
    z=grid.values, x=grid.columns, y=grid.index, zmin=0.6, zmax=1.0,
    colorscale=[[0, "#d03b3b"], [0.5, "#f0efec"], [1, "#2a78d6"]],   # 0.80 sits at the middle
    text=labels.values, texttemplate="%{text}", textfont=dict(size=13), xgap=2, ygap=2,
    customdata=status.values,
    hovertemplate="%{y}<br>%{x}<br>Impact ratio %{z:.2f}<br>%{customdata}<extra></extra>",
    colorbar=dict(title="Ratio", tickvals=[0.6, 0.8, 1.0])))
fig.update_yaxes(autorange="reversed")
fig.update_xaxes(tickangle=0, ticktext=["→ " + t.split(" → ")[1] for t in grid.columns],
                 tickvals=list(grid.columns))
c3.plotly_chart(style(fig, height=400, title="Impact ratio (four-fifths rule; ✖ = significant, ? = possible noise)"),
                use_container_width=True)

monthly = df.assign(month=pd.to_datetime(df.application_date).dt.to_period("M").astype(str)) \
            .groupby("month").agg(applications=("candidate_id", "size"), hires=("hired", "sum")).reset_index()
monthly["hire_rate"] = monthly.hires / monthly.applications
# Two small charts instead of one dual-axis chart (counts and rates have different scales).
fig = go.Figure(go.Bar(x=monthly.month, y=monthly.applications, marker=dict(color=PALETTE[0], cornerradius=3),
                       customdata=monthly.hires,
                       hovertemplate="%{x}<br>%{y} applications, %{customdata} hires<extra></extra>"))
c4.plotly_chart(style(fig, height=200, title="Monthly applications"), use_container_width=True)
fig = go.Figure(go.Scatter(x=monthly.month, y=monthly.hire_rate, mode="lines+markers",
                           line=dict(color=PALETTE[1], width=2), customdata=monthly.hires,
                           hovertemplate="%{x}<br>Hire rate %{y:.1%} (%{customdata} hires)<extra></extra>"))
fig.update_yaxes(tickformat=".0%", rangemode="tozero")
c4.plotly_chart(style(fig, height=200, title="Monthly hire rate (by application month)"), use_container_width=True)

# ---------------- Insights ----------------
st.subheader("Insights")
try:
    sig = significance.run(where)
    bay = bayesian_ab.run(where)
    lines = [f"**Significance:** {sig['conclusions'][0]}"]
    lines += [f"**Two-proportion z-test:** {c}" for c in sig["conclusions"][1:]]
    lines += [f"**Bayesian A/B:** {bayesian_ab.explain(r)}" for r in bay]
except (KeyError, ValueError, ZeroDivisionError):
    lines = ["Not enough data in every channel to run the tests with these filters."]

flags = ai[ai.status == adverse_impact.ADVERSE]
if len(flags):
    lines += [f"**Adverse impact:** {r.group} candidates at *{r.transition}* pass at {r.selection_rate:.1%} vs "
              f"{r.selection_rate / r.impact_ratio:.1%} for {r.reference_group} (impact ratio {r.impact_ratio:.2f}, "
              f"below {FOUR_FIFTHS:.2f}; Fisher p = {r.fisher_p:.1g}). Review this stage, e.g. the assessment content."
              for r in flags.itertuples()]
else:
    lines.append("**Adverse impact:** no stage shows a significant impact ratio below 0.80 for these filters.")
noise = ai[ai.status == adverse_impact.NOISE]
if len(noise):
    lines.append(f"{len(noise)} cell(s) fall below 0.80 but are not statistically significant. "
                 "These are likely noise from small groups, so watch them rather than act on them.")
st.info("\n\n".join(lines))

with st.expander("Adverse impact table"):
    st.dataframe(ai.drop(columns=["row", "from_order"]), use_container_width=True, hide_index=True)
