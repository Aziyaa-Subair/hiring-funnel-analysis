"""Run the whole analysis end to end (data -> SQL -> tests -> figures -> reports/).

    python run_all.py
"""
from src import adverse_impact, bayesian_ab, funnel, generate_data, model, significance

STEPS = [
    ("Phase 1: generate data", generate_data.main),
    ("Phase 2: SQL funnel analysis", funnel.main),
    ("Phase 3: significance tests", significance.main),
    ("Phase 4: Bayesian A/B", bayesian_ab.main),
    ("Phase 5: adverse impact", adverse_impact.main),
    ("Phase 7: logistic regression", model.main),
]

if __name__ == "__main__":
    for title, step in STEPS:
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
        step()
