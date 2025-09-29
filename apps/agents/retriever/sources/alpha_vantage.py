# retriever/sources/alpha_vantage.py
import os

import requests
from dotenv import load_dotenv

load_dotenv()
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY")
BASE_URL = "https://www.alphavantage.co/query"


def _get(endpoint: str, symbol: str):
    """Helper to call Alpha Vantage endpoints."""
    params = {"function": endpoint, "symbol": symbol, "apikey": ALPHA_VANTAGE_KEY}
    r = requests.get(BASE_URL, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def get_income_statement(symbol: str):
    data = _get("INCOME_STATEMENT", symbol)
    if "annualReports" not in data:
        return None
    return data["annualReports"][0]  # most recent year


def get_balance_sheet(symbol: str):
    data = _get("BALANCE_SHEET", symbol)
    if "annualReports" not in data:
        return None
    return data["annualReports"][0]


def get_cash_flow(symbol: str):
    data = _get("CASH_FLOW", symbol)
    if "annualReports" not in data:
        return None
    return data["annualReports"][0]


def get_earnings(symbol: str):
    """Forward-looking estimates and past earnings."""
    data = _get("EARNINGS", symbol)
    if "annualEarnings" not in data:
        return None
    return {
        "history": data.get("annualEarnings", []),
        "quarterly": data.get("quarterlyEarnings", []),
    }
