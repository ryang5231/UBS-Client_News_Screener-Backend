from enum import Enum


class HitlDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    RERUN = "rerun"


class Intent(str, Enum):
    SMALL_TALK = "smallltalk"
    FINANCIAL_LOOKUP = "financial_lookup"
    ADVISE = "advisory_query"
    NEWS_LOOKUP = "news_lookup"
    SUMMARIZE = "summarize"
    HITL = "hitl"
    NIL = ""


class HitlRerunReason(str, Enum):
    GENERIC = "generic"
    DIFF_SOURCE = "change_source"
    TIMEFRAME = "change_timeframe"
    SHIFT_FOCUS = "shift_focus"
    NIL = ""


class CosmosContainer(str, Enum):
    LOGS = "logs"
    INSIGHTS = "insights"
    RAW = "raw"
    SUMMARIES = "summaries"
    HNWI = "hnwi"
    MISC = "misc"
