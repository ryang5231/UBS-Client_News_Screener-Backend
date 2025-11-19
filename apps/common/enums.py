from enum import Enum


class HitlDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    RERUN = "rerun"
    NIL = ""


class Intent(str, Enum):
    SMALL_TALK = "smalltalk"
    NEWS_LOOKUP = "news_lookup"
    FINANCIAL_LOOKUP = "financial_lookup"
    OVERVIEW = "overview"
    SUMMARIZE = "summarize"
    ADVISE = "advisory_query"
    HITL = "hitl"
    NIL = ""


class HitlRerunReason(str, Enum):
    GENERIC = "generic"  # adjust timeframe to 10 days, num_sources += 10?
    DIFF_SOURCE = "change_source"  # use a different api?
    TIMEFRAME = "change_timeframe"  # increase/decrease since_days accordingly
    ADJUST_SCOPE = (
        "adjust_scope"  # include/exclude sources about <>, use more/less sources
    )
    NIL = ""


class EvaluationMetric(str, Enum):
    ADVISORY_COMPLETENESS = "advisory_completeness"
    ADVISORY_CORRECTNESS = "advisory_correctness"
    ANS_RELEVANCY = "answer_relevancy"


class Node(str, Enum):
    ROUTE = "route"
    CLARIFY = "clarify_entity"
    OVERVIEW = "overview"
    RETRIEVE = "retrieve"
    SUMMARIZE = "summarize"
    ADVISORY = "advisory"
    HITL = "hitl"
    RENDER = "render"


# TODO: to replace
class CosmosContainer(str, Enum):
    LOGS = "logs"
    INSIGHTS = "insights"
    RAW = "raw"
    SUMMARIES = "summaries"
    HNWI = "hnwi"
    MISC = "misc"
