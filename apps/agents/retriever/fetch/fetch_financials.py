# retriever/fetch/fetch_financials.py
from apps.agents.retriever.sources.alpha_vantage import (
    get_balance_sheet,
    get_cash_flow,
    get_earnings,
    get_income_statement,
)


def fetch_financials(symbol: str):
    """
    Fetch the Minimal Set of financial data for a company.
    Returns normalized JSON.
    """
    income = get_income_statement(symbol)
    balance = get_balance_sheet(symbol)
    cashflow = get_cash_flow(symbol)
    earnings = get_earnings(symbol)

    # print(balance, file=sys.stderr)

    if not income:
        raise ValueError(f"No financial data found for {symbol}")

    operating_cf = int(cashflow.get("operatingCashflow", 0) or 0)
    capex = int(cashflow.get("capitalExpenditures", 0) or 0)

    free_cash_flow = operating_cf - capex

    return {
        "symbol": symbol,
        "income_statement": {
            "fiscal_date": income.get("fiscalDateEnding"),
            "EBITDA": income.get("ebitda"),
            "totalRevenue": income.get("totalRevenue"),
            "grossProfit": income.get("grossProfit"),
            "netIncome": income.get("netIncome"),
            "eps": income.get("reportedEPS"),
        },
        "balance_sheet": {
            "totalAssets": balance.get("totalAssets") if balance else None,
            "totalLiabilities": balance.get("totalLiabilities") if balance else None,
            "totalEquity": balance.get("totalShareholderEquity") if balance else None,
        },
        "cash_flow": {
            "operatingCashFlow": cashflow.get("operatingCashflow")
            if cashflow
            else None,
            "capitalExpenditures": cashflow.get("capitalExpenditures")
            if cashflow
            else None,
            "freeCashFlow": str(free_cash_flow),
        },
        "earnings_estimates": earnings if earnings else {},
    }
