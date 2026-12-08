"""SQLite cache for one Champions League league-phase season."""
from datetime import date, datetime

from sqlalchemy import CheckConstraint, ForeignKey, UniqueConstraint, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from .images import monogram


class Base(DeclarativeBase):
    pass


class CacheInfo(Base):
    __tablename__ = "cache_info"
    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str]
    synced_at: Mapped[str]


class ImageFallback:
    @property
    def fallback_image_url(self):
        return monogram(self.name)


class Team(ImageFallback, Base):
    __tablename__ = "teams"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    short_name: Mapped[str]
    crest_url: Mapped[str | None]
    country: Mapped[str | None]
    stadium: Mapped[str | None]
    manager: Mapped[str | None]
    elo_rating: Mapped[float | None]
    market_value_eur: Mapped[int | None]
    uefa_coeff: Mapped[float | None]
    source: Mapped[str]


class Player(ImageFallback, Base):
    __tablename__ = "players"
    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    name: Mapped[str]
    position: Mapped[str | None]
    jersey_number: Mapped[int | None]
    nationality: Mapped[str | None]
    age: Mapped[int | None]
    photo_url: Mapped[str | None]
    goals: Mapped[int | None]
    assists: Mapped[int | None]
    xg: Mapped[float | None]
    minutes: Mapped[int | None]
    availability: Mapped[str | None]
    availability_reason: Mapped[str | None]
    availability_date: Mapped[date | None]


class Match(Base):
    __tablename__ = "matches"
    __table_args__ = (
        UniqueConstraint("season", "home_team_id", "away_team_id"),
        CheckConstraint("home_team_id <> away_team_id"),
        CheckConstraint("(home_goals IS NULL) = (away_goals IS NULL)"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    season: Mapped[int]
    matchday: Mapped[int]
    match_date: Mapped[date] = mapped_column(index=True)
    kickoff_utc: Mapped[datetime | None]
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    status: Mapped[str]
    home_goals: Mapped[int | None]
    away_goals: Mapped[int | None]
    home_xg: Mapped[float | None]
    away_xg: Mapped[float | None]


class HistoricalMatch(Base):
    __tablename__ = "historical_matches"
    season: Mapped[int] = mapped_column(primary_key=True)
    home: Mapped[str] = mapped_column(primary_key=True)
    away: Mapped[str] = mapped_column(primary_key=True)
    matchday: Mapped[int]
    match_date: Mapped[date]
    home_goals: Mapped[int]
    away_goals: Mapped[int]
    home_xg: Mapped[float | None]
    away_xg: Mapped[float | None]


class DetailFixture(Base):
    __tablename__ = "detail_fixtures"
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), primary_key=True)
    remote_id: Mapped[int] = mapped_column(unique=True)
    fetched: Mapped[bool] = mapped_column(default=False)


class ProviderPlayer(Base):
    __tablename__ = "provider_players"
    remote_id: Mapped[int] = mapped_column(primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"), unique=True)


class Appearance(Base):
    __tablename__ = "fixture_appearances"
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"), primary_key=True)
    minutes: Mapped[int | None]
    goals: Mapped[int | None]
    assists: Mapped[int | None]


class SquadValue(Base):
    """Dated valuations only. Undated team metadata is excluded from training."""
    __tablename__ = "squad_values"
    club: Mapped[str] = mapped_column(primary_key=True)
    available_on: Mapped[date] = mapped_column(primary_key=True)
    value_eur: Mapped[int]
    __table_args__ = (CheckConstraint("value_eur > 0"),)


def database(path):
    from sqlalchemy.engine import URL
    engine = create_engine(URL.create("sqlite", database=str(path)))

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    return engine
