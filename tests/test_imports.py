import importlib
import unittest

from tests.helpers import ROOT  # noqa

CORE = ["config", "data.market_data", "data.data_validation", "strategies.indicators", "strategies.technical_strategies",
        "strategies.regime", "strategies.explain", "environment.features", "environment.trading_engine",
        "environment.trading_environment", "risk.risk_engine", "backtesting.backtester", "backtesting.performance_metrics",
        "backtesting.monitoring", "portfolio.portfolio_manager", "database.database_manager", "forecasting.forecast_utils",
        "agents.agent_manager", "agents.ppo_agent", "agents.paper_trading", "agents.training"]
NEEDS_STREAMLIT = ["dashboard.common", "dashboard.charts", "dashboard.market_overview", "dashboard.agent_dashboard",
                   "dashboard.risk_dashboard", "dashboard.forecast_dashboard", "dashboard.trading_journal",
                   "dashboard.training_centre", "dashboard.advanced"]


class TestImports(unittest.TestCase):
    def test_core_imports(self):
        for m in CORE:
            importlib.import_module(m)

    def test_dashboard_imports_if_libs_present(self):
        try:
            import streamlit, plotly  # noqa
        except ImportError:
            self.skipTest("streamlit/plotly not installed")
        for m in NEEDS_STREAMLIT:
            importlib.import_module(m)


if __name__ == "__main__":
    unittest.main()
