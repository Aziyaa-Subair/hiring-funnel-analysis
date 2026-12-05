"""Shared paths and constants. Every other module imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "hiring.db"
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# Funnel stages in order. stage_order 1..6 is used everywhere.
STAGES = ["Applied", "Screened", "Assessment", "Interview", "Offer", "Hired"]
STAGE_ORDER = {name: i + 1 for i, name in enumerate(STAGES)}

CHANNELS = ["LinkedIn", "Job Board", "Referral", "Company Website", "Agency"]

# Thresholds used by the statistics modules.
ALPHA = 0.05
FOUR_FIFTHS = 0.80
MIN_GROUP_N = 30   # groups smaller than this give unreliable impact ratios
