from enum import Enum


class HitlDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    RERUN = "rerun"
