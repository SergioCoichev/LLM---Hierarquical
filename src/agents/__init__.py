"""Domain-specific agents."""

from src.agents.credit_risk_agent import CreditRiskAgent
from src.agents.finance_agent import FinanceAgent
from src.agents.football_agent import FootballAgent
from src.agents.market_risk_agent import MarketRiskAgent

__all__ = [
    "FinanceAgent",
    "CreditRiskAgent",
    "MarketRiskAgent",
    "FootballAgent",
]
