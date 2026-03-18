"""
SQLAlchemy ORM models — star schema for AlphaEdge.

Tables
------
- **dim_stocks** – Dimension table for equity metadata.
- **fact_prices** – Daily OHLCV price data.
- **fact_fundamentals** – Quarterly fundamental metrics with ``is_synthetic`` flag.
- **fact_macro** – Daily macro-economic indicators.

Every fact table carries a foreign key back to ``dim_stocks`` (except
``fact_macro`` which is market-wide) and follows a consistent naming
convention for downstream SQL analytics.
"""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Declarative base for all AlphaEdge ORM models."""
    pass


class DimStock(Base):
    """
    Dimension table – one row per equity in the universe.

    Attributes
    ----------
    stock_id : int
        Auto-incremented surrogate key.
    ticker : str
        Exchange ticker symbol (e.g. ``AAPL``).
    company_name : str
        Legal / common company name.
    sector : str
        GICS sector classification.
    industry : str
        GICS industry classification.
    """

    __tablename__ = "dim_stocks"

    stock_id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(10), unique=True, nullable=False, index=True)
    company_name = Column(String(200), nullable=True)
    sector = Column(String(100), nullable=True)
    industry = Column(String(200), nullable=True)

    # Relationships
    prices = relationship("FactPrice", back_populates="stock", lazy="dynamic")
    fundamentals = relationship("FactFundamental", back_populates="stock", lazy="dynamic")

    def __repr__(self) -> str:
        return f"<DimStock(ticker={self.ticker!r}, sector={self.sector!r})>"


class FactPrice(Base):
    """
    Fact table – daily OHLCV price observations.

    Attributes
    ----------
    price_id : int
        Auto-incremented surrogate key.
    stock_id : int
        FK → ``dim_stocks.stock_id``.
    date : date
        Trading date.
    open, high, low, close : float
        Standard OHLC prices (split-adjusted).
    adj_close : float
        Dividend-adjusted close.
    volume : int
        Shares traded.
    daily_return : float
        Simple daily return ``(close / prev_close) - 1``.
    log_return : float
        Continuously-compounded daily return.
    """

    __tablename__ = "fact_prices"
    __table_args__ = (
        UniqueConstraint("stock_id", "date", name="uq_price_stock_date"),
    )

    price_id = Column(Integer, primary_key=True, autoincrement=True)
    stock_id = Column(Integer, ForeignKey("dim_stocks.stock_id"), nullable=False, index=True)
    date = Column(Date, nullable=False, index=True)
    open = Column(Float, nullable=True)
    high = Column(Float, nullable=True)
    low = Column(Float, nullable=True)
    close = Column(Float, nullable=True)
    adj_close = Column(Float, nullable=True)
    volume = Column(Float, nullable=True)  # Float to handle large values
    daily_return = Column(Float, nullable=True)
    log_return = Column(Float, nullable=True)

    stock = relationship("DimStock", back_populates="prices")

    def __repr__(self) -> str:
        return f"<FactPrice(stock_id={self.stock_id}, date={self.date})>"


class FactFundamental(Base):
    """
    Fact table – quarterly fundamental metrics.

    The ``is_synthetic`` flag is **critical**: it marks rows whose values
    were generated synthetically (sector-distribution-based simulation)
    rather than sourced from a live data feed.  Downstream consumers
    (notebooks, models, dashboards) must surface this distinction.

    Attributes
    ----------
    fundamental_id : int
        Auto-incremented surrogate key.
    stock_id : int
        FK → ``dim_stocks.stock_id``.
    date : date
        Quarter-end date.
    pe_ratio : float
        Trailing twelve-month price-to-earnings.
    forward_pe : float
        Forward (consensus) P/E ratio.
    earnings_surprise_pct : float
        Actual EPS vs. consensus estimate, in percent.
    revenue_growth_qoq : float
        Quarter-over-quarter revenue growth rate.
    debt_to_equity : float
        Total debt / total equity.
    is_synthetic : bool
        ``True`` if the row contains synthetic (simulated) data;
        ``False`` if sourced from a live fundamental data feed.
    """

    __tablename__ = "fact_fundamentals"
    __table_args__ = (
        UniqueConstraint("stock_id", "date", name="uq_fundamental_stock_date"),
    )

    fundamental_id = Column(Integer, primary_key=True, autoincrement=True)
    stock_id = Column(Integer, ForeignKey("dim_stocks.stock_id"), nullable=False, index=True)
    date = Column(Date, nullable=False, index=True)
    pe_ratio = Column(Float, nullable=True)
    forward_pe = Column(Float, nullable=True)
    earnings_surprise_pct = Column(Float, nullable=True)
    revenue_growth_qoq = Column(Float, nullable=True)
    debt_to_equity = Column(Float, nullable=True)
    is_synthetic = Column(Boolean, nullable=False, default=False)

    stock = relationship("DimStock", back_populates="fundamentals")

    def __repr__(self) -> str:
        return (
            f"<FactFundamental(stock_id={self.stock_id}, date={self.date}, "
            f"synthetic={self.is_synthetic})>"
        )


class FactMacro(Base):
    """
    Fact table – daily macro-economic indicators (market-wide, no FK).

    Attributes
    ----------
    macro_id : int
        Auto-incremented surrogate key.
    date : date
        Observation date.
    vix : float
        CBOE Volatility Index (VIX) close.
    cpi : float
        Consumer Price Index (seasonally adjusted).
    yield_curve_spread : float
        10-Year minus 2-Year Treasury yield spread.
    """

    __tablename__ = "fact_macro"
    __table_args__ = (
        UniqueConstraint("date", name="uq_macro_date"),
    )

    macro_id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, nullable=False, index=True)
    vix = Column(Float, nullable=True)
    cpi = Column(Float, nullable=True)
    yield_curve_spread = Column(Float, nullable=True)

    def __repr__(self) -> str:
        return f"<FactMacro(date={self.date}, vix={self.vix})>"
