import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import time
import pandas as pd
from datetime import date, timedelta
from nba_api.stats.endpoints import leaguegamefinder, scheduleleaguev2
from sqlalchemy.orm import Session
from data.storage.db import engine
from data.storage.models import Game, Team
from config.settings import NBA_API_DELAY, CURRENT_SEASON


def _rows_are_final(game_rows):
    """LeagueGameFinder returns live games with partial PTS; WL is only set
    once the game is over, so require WL and PTS on both team rows."""
    if len(game_rows) < 2 or 'WL' not in game_rows.columns:
        return False
    return bool(game_rows['WL'].notna().all()
                and game_rows['PTS'].notna().all())


def fetch_and_store_games(season=CURRENT_SEASON, season_type="Playoffs", date_from=None):
    """date_from (datetime.date): only fetch games on or after this date."""
    print(f"Fetching {season_type} games for {season}"
          f"{f' from {date_from}' if date_from else ''}...")

    try:
        gamefinder = leaguegamefinder.LeagueGameFinder(
            season_nullable=season,
            season_type_nullable=season_type,
            league_id_nullable="00",
            date_from_nullable=date_from.isoformat() if date_from else ""
        )
        games_df = gamefinder.get_data_frames()[0]
        print(f"Found {len(games_df)} game records")

    except Exception as e:
        print(f"❌ Failed to fetch games: {e}")
        return

    game_ids = games_df['GAME_ID'].unique()
    print(f"Unique games: {len(game_ids)}")

    with Session(engine) as session:
        for game_id in game_ids:
            existing = session.query(Game).filter_by(
                nba_game_id=game_id
            ).first()

            game_rows = games_df[games_df['GAME_ID'] == game_id]

            if existing:
                # Games inserted earlier as 'scheduled' (via fetch_upcoming_games)
                # still need their final scores filled in
                if not existing.is_final and _rows_are_final(game_rows):
                    home_team = session.get(Team, existing.home_team_id)
                    for _, row in game_rows.iterrows():
                        if int(row['TEAM_ID']) == home_team.nba_team_id:
                            existing.home_score = int(row['PTS'])
                        else:
                            existing.away_score = int(row['PTS'])
                    existing.is_final = True
                    existing.status   = 'final'
                    print(f"  Updated final score for game {game_id}")
                else:
                    print(f"  Skipping game {game_id} — already exists")
                continue

            if len(game_rows) < 2:
                print(f"  Skipping game {game_id} — incomplete data")
                continue

            home_row = game_rows[
                game_rows['MATCHUP'].str.contains('vs\.')
            ].iloc[0] if any(
                game_rows['MATCHUP'].str.contains('vs\.')
            ) else game_rows.iloc[0]

            away_row = game_rows[
                game_rows['MATCHUP'].str.contains('@')
            ].iloc[0] if any(
                game_rows['MATCHUP'].str.contains('@')
            ) else game_rows.iloc[1]

            home_team = session.query(Team).filter_by(
                nba_team_id=int(home_row['TEAM_ID'])
            ).first()
            away_team = session.query(Team).filter_by(
                nba_team_id=int(away_row['TEAM_ID'])
            ).first()

            if not home_team or not away_team:
                print(f"  Skipping game {game_id} — team not found")
                continue

            game_date = pd.to_datetime(home_row['GAME_DATE']).date()
            is_final = _rows_are_final(game_rows)

            game = Game(
                nba_game_id  = game_id,
                season       = season,
                season_type  = season_type,
                game_date    = game_date,
                home_team_id = home_team.team_id,
                away_team_id = away_team.team_id,
                home_score   = int(home_row['PTS']) if is_final else None,
                away_score   = int(away_row['PTS']) if is_final else None,
                is_final     = is_final,
                status       = 'final' if is_final else 'scheduled'
            )
            session.add(game)
            print(f"  Added {away_team.abbreviation} @ "
                  f"{home_team.abbreviation} on {game_date}")

            time.sleep(0.1)

        session.commit()
        print(f"✅ Games saved to database")


def _fetch_season_schedule(season, attempts=3):
    """Whole-season schedule in one ScheduleLeagueV2 request (retried on the empty
    responses stats.nba.com sends when it throttles)."""
    for attempt in range(1, attempts + 1):
        try:
            return scheduleleaguev2.ScheduleLeagueV2(
                season=season, league_id="00", timeout=60
            ).get_data_frames()[0]
        except Exception as e:
            print(f"  ❌ Schedule request failed (attempt {attempt}/{attempts}): {e}")
            if attempt < attempts:
                time.sleep(NBA_API_DELAY * 3 * attempt)
    return None


def _tipoff_utc(value):
    """Schedule gameDateTimeUTC -> naive UTC datetime (the DB column's convention), or None."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.tz_convert(None).to_pydatetime()


def backfill_tipoff_times(seasons):
    """Fill games.tipoff_time_utc from the season schedule wherever it is missing."""
    for season in seasons:
        schedule = _fetch_season_schedule(season)
        if schedule is None or schedule.empty:
            print(f"  ❌ {season}: no schedule returned")
            continue
        tips = {str(r.gameId): _tipoff_utc(r.gameDateTimeUTC)
                for r in schedule.drop_duplicates('gameId').itertuples()}
        filled = 0
        with Session(engine) as session:
            for game in session.query(Game).filter(Game.season == season,
                                                   Game.tipoff_time_utc.is_(None)):
                tip = tips.get(str(game.nba_game_id))
                if tip:
                    game.tipoff_time_utc = tip
                    filled += 1
            session.commit()
        print(f"  {season}: filled {filled} tip-off times")
        time.sleep(NBA_API_DELAY)


def fetch_upcoming_games(season=CURRENT_SEASON, days_ahead=8):
    """Fetch scheduled games from today through today + days_ahead - 1.

    Uses ScheduleLeagueV2 (one request for the season) rather than ScoreboardV2
    per day, which got throttled and returned duplicate GameHeader rows."""
    print(f"\nFetching upcoming games for next {days_ahead} days...")

    games_added = 0
    schedule = _fetch_season_schedule(season)
    if schedule is None or schedule.empty:
        print("  ❌ No schedule returned")
        return

    schedule = schedule.drop_duplicates('gameId').copy()
    schedule['target_date'] = pd.to_datetime(schedule['gameDateEst']).dt.date
    start, end = date.today(), date.today() + timedelta(days=days_ahead - 1)
    window = schedule[(schedule['target_date'] >= start) & (schedule['target_date'] <= end)]

    for target_date, games_df in window.groupby('target_date'):
        print(f"  {target_date:%m/%d/%Y}: {len(games_df)} games")
        with Session(engine) as session:
            for _, row in games_df.iterrows():
                game_id = str(row['gameId'])
                tipoff = _tipoff_utc(row.get('gameDateTimeUTC'))

                existing = session.query(Game).filter_by(
                    nba_game_id=game_id
                ).first()

                if existing:
                    # Keep the stored tip-off in step with the schedule (times get
                    # set late or moved); the official-forecast lock window uses it.
                    if tipoff and not existing.is_final and existing.tipoff_time_utc != tipoff:
                        existing.tipoff_time_utc = tipoff
                        print(f"    Updated tip-off for {game_id} → {tipoff:%Y-%m-%d %H:%M} UTC")
                    else:
                        print(f"    Skipping {game_id} — already exists")
                    continue

                home_id = row['homeTeam_teamId']
                away_id = row['awayTeam_teamId']
                if pd.isna(home_id) or pd.isna(away_id) or not home_id or not away_id:
                    print(f"    ⚠️  Skipping {game_id} — team IDs not yet available (TBD)")
                    continue

                home_team = session.query(Team).filter_by(
                    nba_team_id=int(home_id)
                ).first()
                away_team = session.query(Team).filter_by(
                    nba_team_id=int(away_id)
                ).first()

                if not home_team or not away_team:
                    print(f"    ⚠️  Team not found for game {game_id}")
                    continue

                # Determine season type from the NBA game-ID prefix:
                # 001x = Preseason, 002x = Regular Season, 004x = Playoffs,
                # 005x = Play-In, 003x = All-Star.
                game_id_prefix = game_id[:3]
                if game_id_prefix == '001':
                    season_type = 'Preseason'
                elif game_id_prefix == '002':
                    season_type = 'Regular Season'
                elif game_id_prefix == '004':
                    season_type = 'Playoffs'
                elif game_id_prefix == '005':
                    season_type = 'Play-In'
                else:
                    season_type = 'Regular Season'

                game = Game(
                    nba_game_id  = game_id,
                    season       = season,
                    season_type  = season_type,
                    game_date    = target_date,
                    home_team_id = home_team.team_id,
                    away_team_id = away_team.team_id,
                    is_final     = False,
                    status       = 'scheduled',
                    tipoff_time_utc = tipoff
                )
                session.add(game)
                games_added += 1
                print(f"    ✅ Added {away_team.abbreviation} @ "
                      f"{home_team.abbreviation} on {target_date}")

            session.commit()

    print(f"\n✅ Added {games_added} upcoming games")


if __name__ == "__main__":
    # Fetch historical games
    seasons = ["2026-27", "2025-26", "2024-25", "2023-24"]
    for season in seasons:
        fetch_and_store_games(season=season, season_type="Regular Season")
        fetch_and_store_games(season=season, season_type="Playoffs")

    # Fetch upcoming scheduled games
    fetch_upcoming_games()