import os
from dotenv import load_dotenv

load_dotenv()

# Database
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "nba_predictor")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# NBA API
NBA_API_DELAY = 1.65  # seconds between requests (be respectful)

# Season
CURRENT_SEASON = "2026-27"
_CURRENT_SEASON_START_YEAR = int(CURRENT_SEASON.split("-")[0])
PREVIOUS_SEASON = f"{_CURRENT_SEASON_START_YEAR - 1}-{str(_CURRENT_SEASON_START_YEAR)[-2:]}"

# Minutes after the scheduled tip-off that a forecast can still become official.
# NBA games rarely tip on time (usually 5-10 minutes late). Used by model/predict.py
# (official lock) and web/scripts/export_data.py (timing check).
TIP_GRACE_MINUTES = 7