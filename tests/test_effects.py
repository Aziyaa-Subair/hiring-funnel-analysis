"""Phase 8: check that every method recovers the effects planted in the synthetic data.

Run:  python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import adverse_impact, bayesian_ab, significance  # noqa: E402
from src.db import query, run_sql_file  # noqa: E402
from src.model import roc_auc  # noqa: E402


@pytest.fixture(scope="module")
def counts():
    return significance.channel_counts()


# ---- Planted effect 1: Referral beats Job Board ----
def test_referral_beats_job_board(counts):
    r = significance.two_proportion_test(counts, "Referral", "Job Board")
    assert r["rate_a"] > r["rate_b"]
    assert r["p_value"] < 0.05
    assert 1.5 < r["ratio"] < 3.0          # "about 2x"


def test_referral_survives_bonferroni(counts):
    pairs = significance.all_pairs_bonferroni(counts)
    pair = {"Referral", "Job Board"}
    row = pairs[pairs.a.isin(pair) & pairs.b.isin(pair)]
    assert len(row) == 1 and bool(row.significant_after_correction.iloc[0])


# ---- Planted effect 2: LinkedIn = Company Website (null result) ----
def test_linkedin_vs_company_website_not_significant(counts):
    r = significance.two_proportion_test(counts, "LinkedIn", "Company Website")
    assert r["p_value"] > 0.05
    assert r["ci_low"] < 0 < r["ci_high"]


def test_bayesian_agrees(counts):
    ref_jb = bayesian_ab.compare(counts, "Referral", "Job Board")
    li_cw = bayesian_ab.compare(counts, "LinkedIn", "Company Website")
    assert ref_jb["prob_a_better"] > 0.95
    assert 0.1 < li_cw["prob_a_better"] < 0.9
    assert li_cw["uplift_ci"][0] < 0 < li_cw["uplift_ci"][1]


def test_chi_square_detects_channel_effect(counts):
    res = significance.chi_square_test(counts)
    assert res["p_value"] < 0.05 and res["dof"] == 4
    assert 0 < res["cramers_v"] < 0.3


# ---- Planted effect 3: four-fifths flags exactly the planted stage ----
def test_four_fifths_flags_exactly_the_planted_stage():
    res = adverse_impact.four_fifths(adverse_impact.selection_table())
    confirmed = res[res.status == adverse_impact.ADVERSE]
    assert len(confirmed) == 1
    row = confirmed.iloc[0]
    assert (row.dimension, row.group, row.transition) == ("gender", "Female", "Assessment → Interview")
    assert 0.6 < row.impact_ratio < 0.8


# ---- Planted effect 4: Agency is slowest ----
def test_agency_slowest():
    tth = run_sql_file("04_time_to_hire.sql")
    assert tth.sort_values("avg_days_to_decision").source_channel.iloc[-1] == "Agency"


# ---- Sanity checks on the data and helpers ----
def test_funnel_is_monotonic():
    overall = run_sql_file("01_funnel_overall.sql")
    assert list(overall.candidates) == sorted(overall.candidates, reverse=True)
    assert overall.candidates.iloc[0] == query("SELECT COUNT(*) AS n FROM candidates").n.iloc[0]


def test_assessment_score_null_iff_not_reached():
    bad = query("""SELECT COUNT(*) AS n FROM candidates
                   WHERE (assessment_score IS NULL) != (stage_reached IN ('Applied', 'Screened'))""")
    assert bad.n.iloc[0] == 0


def test_four_fifths_handles_stages_nobody_reached():
    # One day of applications: later stages are reached by nobody, or nobody passes them.
    sel = adverse_impact.selection_table("WHERE c.application_date BETWEEN '2026-03-01' AND '2026-03-01'")
    res = adverse_impact.four_fifths(sel)                  # used to raise IndexError
    assert not res.empty
    assert res.transition.nunique() < 5                    # empty stages are skipped
    assert not res[res.impact_ratio.isna()].status.ne(adverse_impact.NO_PASSES).any()


@pytest.mark.parametrize("dates", [("2026-03-01", "2026-03-01"), ("2026-01-01", "2026-12-31")])
def test_dashboard_runs_with_narrow_and_full_filters(dates):
    from datetime import date

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"),
                           default_timeout=60).run()
    at.date_input[0].set_value(tuple(date.fromisoformat(d) for d in dates)).run()
    assert not at.exception, at.exception


def test_roc_auc_helper():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
