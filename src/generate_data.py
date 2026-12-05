"""Phase 1: generate a synthetic, reproducible recruitment dataset.

Real candidate data is private, so we simulate ~5,000 applications made in 2026.
Some effects are PLANTED on purpose, so we can check that each method finds them:

  1. Referral candidates are hired at about 2x the rate of Job Board candidates.
  2. LinkedIn and Company Website have IDENTICAL pass rates (a planted null result).
  3. At Assessment -> Interview, women pass at about 75% of men's rate. This comes from
     the assessment itself: women's scores are shifted down a few points, as a biased
     test would do. Every other stage treats the gender groups the same.
  4. Agency candidates take longer to reach a decision.

Region has no planted effect.

Run:  python -m src.generate_data
Outputs: data/raw/candidates.csv, data/raw/stage_events.csv and data/hiring.db
"""
import sqlite3

import numpy as np
import pandas as pd

from src.config import DB_PATH, RAW_DIR, STAGES

SEED = 42
N = 5000

# Share of applicants in each category (each must sum to 1).
CHANNEL_MIX = {"LinkedIn": 0.30, "Job Board": 0.25, "Company Website": 0.20,
               "Referral": 0.12, "Agency": 0.13}
ROLE_MIX = {"Engineering": 0.30, "Sales": 0.20, "Support": 0.20, "Marketing": 0.15, "Operations": 0.15}
REGION_MIX = {"EMEA": 0.40, "Americas": 0.35, "APAC": 0.25}
GENDER_MIX = {"Male": 0.50, "Female": 0.44, "Undisclosed": 0.06}
DEGREE_MIX = {"Computer Science": 0.25, "Engineering": 0.20, "Business": 0.25,
              "Psychology": 0.10, "Other": 0.20}

# Base chance of passing each transition:
# Applied->Screened, Screened->Assessment, Assessment->Interview, Interview->Offer, Offer->Hired.
# (Assessment->Interview is decided by the assessment score instead; see below.)
BASE_PASS = [0.50, 0.70, None, 0.40, 0.80]

# Channel multipliers on the base pass rates. LinkedIn and Company Website are identical.
CHANNEL_MULT = {
    "LinkedIn":        [1.00, 1.00, None, 1.00, 1.00],
    "Company Website": [1.00, 1.00, None, 1.00, 1.00],
    "Job Board":       [0.85, 0.95, None, 0.95, 0.97],
    "Referral":        [1.25, 1.05, None, 1.15, 1.05],
    "Agency":          [1.15, 1.00, None, 1.00, 0.92],
}
ROLE_MULT = {"Engineering": 0.90, "Sales": 1.10, "Support": 1.10, "Marketing": 0.95, "Operations": 1.00}

# Assessment: score ~ Normal(62, 12) and you pass if score + noise >= 60.
SCORE_MEAN, SCORE_SD, PASS_MARK = 62, 12, 60
SCORE_SHIFT = {"Male": 0.0, "Female": -4.5, "Undisclosed": 0.0}   # planted effect 3
DEGREE_SHIFT = {"Computer Science": 2.0, "Engineering": 2.0, "Business": 0.0,
                "Psychology": 0.0, "Other": -2.0}

# Days spent before entering each next stage (min, max). Agency is 1.6x slower (effect 4).
STAGE_LAG = [(2, 8), (3, 10), (3, 12), (5, 15), (5, 20)]
AGENCY_SLOWDOWN = 1.6
REJECTION_LAG = (2, 7)   # days to tell a rejected candidate


def pick(rng, mix, n):
    """Draw n category labels using the given shares."""
    return rng.choice(list(mix), size=n, p=list(mix.values()))


def generate(n=N, seed=SEED):
    rng = np.random.default_rng(seed)

    cand = pd.DataFrame({
        "candidate_id": np.arange(1, n + 1),
        "application_date": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        "role_family": pick(rng, ROLE_MIX, n),
        "source_channel": pick(rng, CHANNEL_MIX, n),
        "region": pick(rng, REGION_MIX, n),
        "gender": pick(rng, GENDER_MIX, n),
        "degree_field": pick(rng, DEGREE_MIX, n),
    })

    # Every candidate gets a latent score; we only reveal it if they reach Assessment.
    score = (rng.normal(SCORE_MEAN, SCORE_SD, n)
             + cand.gender.map(SCORE_SHIFT).values
             + cand.degree_field.map(DEGREE_SHIFT).values)
    score = np.clip(np.round(score), 0, 100)

    stage_rows, reached, decision_days = [], [], []
    for i, row in cand.iterrows():
        date = row.application_date
        stage = 1
        stage_rows.append((row.candidate_id, STAGES[0], 1, date))
        slow = AGENCY_SLOWDOWN if row.source_channel == "Agency" else 1.0

        for t in range(5):            # five transitions
            if t == 2:                 # Assessment -> Interview: decided by score
                passed = score[i] + rng.normal(0, 4) >= PASS_MARK
            else:
                p = BASE_PASS[t] * CHANNEL_MULT[row.source_channel][t]
                if t in (0, 3):       # role family matters at screening and interview
                    p *= ROLE_MULT[row.role_family]
                if t == 3:            # better assessment score -> better interview odds
                    p *= 0.8 + 0.4 * (score[i] - PASS_MARK) / 40
                passed = rng.random() < min(p, 0.97)
            if not passed:
                break
            lo, hi = STAGE_LAG[t]
            date = date + pd.Timedelta(days=int(rng.integers(lo, hi + 1) * slow))
            stage += 1
            stage_rows.append((row.candidate_id, STAGES[stage - 1], stage, date))

        reached.append(stage)
        if stage < len(STAGES):       # rejected: add the time to tell them
            date = date + pd.Timedelta(days=int(rng.integers(*REJECTION_LAG) * slow))
        decision_days.append((date - row.application_date).days)

    reached = np.array(reached)
    cand["assessment_score"] = np.where(reached >= 3, score, np.nan)
    cand["assessment_score"] = cand["assessment_score"].astype("Int64")   # nullable int
    cand["stage_reached"] = [STAGES[s - 1] for s in reached]
    cand["hired"] = (reached == 6).astype(int)
    cand["days_to_decision"] = decision_days
    cand["application_date"] = cand.application_date.dt.date

    events = pd.DataFrame(stage_rows, columns=["candidate_id", "stage", "stage_order", "entered_date"])
    events["entered_date"] = pd.to_datetime(events.entered_date).dt.date
    return cand, events


def save(cand, events):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cand.to_csv(RAW_DIR / "candidates.csv", index=False)
    events.to_csv(RAW_DIR / "stage_events.csv", index=False)
    with sqlite3.connect(DB_PATH) as conn:
        cand.to_sql("candidates", conn, if_exists="replace", index=False)
        events.to_sql("stage_events", conn, if_exists="replace", index=False)


def main():
    cand, events = generate()
    save(cand, events)
    # Quick check (Phase 1 definition of done)
    print(f"candidates: {len(cand):,} rows | stage_events: {len(events):,} rows")
    print("\nHire rate by channel:")
    print(cand.groupby("source_channel").hired.agg(applicants="size", hires="sum", hire_rate="mean")
          .sort_values("hire_rate", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
