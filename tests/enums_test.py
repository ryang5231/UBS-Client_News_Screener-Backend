"""
Test suite for apps/common/enums.py
Tests enum definitions and their values
"""

import pytest

from apps.common.enums import (
    HitlDecision,
    Intent,
    HitlRerunReason,
    CosmosContainer,
)


class TestHitlDecisionEnum:
    """Tests for HitlDecision enum"""

    def test_hitl_decision_values(self):
        """Test that HitlDecision has correct values"""
        assert HitlDecision.APPROVE == "approve"
        assert HitlDecision.REJECT == "reject"
        assert HitlDecision.RERUN == "rerun"
        assert HitlDecision.NIL == ""

    def test_hitl_decision_is_string_enum(self):
        """Test that HitlDecision is a string enum"""
        assert isinstance(HitlDecision.APPROVE, str)
        assert isinstance(HitlDecision.REJECT, str)
        assert isinstance(HitlDecision.RERUN, str)

    def test_hitl_decision_membership(self):
        """Test membership checks for HitlDecision"""
        assert "approve" in [e.value for e in HitlDecision]
        assert "reject" in [e.value for e in HitlDecision]
        assert "rerun" in [e.value for e in HitlDecision]

    def test_hitl_decision_iteration(self):
        """Test that we can iterate over HitlDecision"""
        decisions = list(HitlDecision)
        assert len(decisions) == 4
        assert HitlDecision.APPROVE in decisions
        assert HitlDecision.REJECT in decisions
        assert HitlDecision.RERUN in decisions
        assert HitlDecision.NIL in decisions

    def test_hitl_decision_comparison(self):
        """Test string comparison with enum values"""
        decision = "approve"
        assert decision == HitlDecision.APPROVE
        assert HitlDecision.APPROVE.value == decision


class TestIntentEnum:
    """Tests for Intent enum"""

    def test_intent_values(self):
        """Test that Intent has correct values"""
        assert Intent.SMALL_TALK == "smallltalk"  # Note: typo in original
        assert Intent.FINANCIAL_LOOKUP == "financial_lookup"
        assert Intent.ADVISE == "advisory_query"
        assert Intent.NEWS_LOOKUP == "news_lookup"
        assert Intent.SUMMARIZE == "summarize"
        assert Intent.HITL == "hitl"
        assert Intent.NIL == ""

    def test_intent_is_string_enum(self):
        """Test that Intent is a string enum"""
        assert isinstance(Intent.NEWS_LOOKUP, str)
        assert isinstance(Intent.FINANCIAL_LOOKUP, str)
        assert isinstance(Intent.ADVISE, str)

    def test_intent_membership(self):
        """Test membership checks for Intent"""
        intents_values = [e.value for e in Intent]
        assert "news_lookup" in intents_values
        assert "financial_lookup" in intents_values
        assert "advisory_query" in intents_values
        assert "summarize" in intents_values

    def test_intent_count(self):
        """Test that we have all expected intents"""
        intents = list(Intent)
        assert len(intents) == 7  # 6 intents + NIL

    def test_intent_by_name(self):
        """Test accessing intents by name"""
        assert Intent["NEWS_LOOKUP"] == Intent.NEWS_LOOKUP
        assert Intent["FINANCIAL_LOOKUP"] == Intent.FINANCIAL_LOOKUP
        assert Intent["ADVISE"] == Intent.ADVISE

    def test_intent_comparison_with_strings(self):
        """Test comparing intents with strings"""
        intent_str = "news_lookup"
        assert intent_str == Intent.NEWS_LOOKUP
        assert Intent.NEWS_LOOKUP == intent_str

    def test_intent_in_dict_key(self):
        """Test using Intent as dictionary key"""
        intent_handlers = {
            Intent.NEWS_LOOKUP: "handle_news",
            Intent.FINANCIAL_LOOKUP: "handle_financials",
            Intent.ADVISE: "handle_advisory",
        }
        assert intent_handlers[Intent.NEWS_LOOKUP] == "handle_news"
        assert Intent.FINANCIAL_LOOKUP in intent_handlers


class TestHitlRerunReasonEnum:
    """Tests for HitlRerunReason enum"""

    def test_hitl_rerun_reason_values(self):
        """Test that HitlRerunReason has correct values"""
        assert HitlRerunReason.GENERIC == "generic"
        assert HitlRerunReason.DIFF_SOURCE == "change_source"
        assert HitlRerunReason.TIMEFRAME == "change_timeframe"
        assert HitlRerunReason.ADJUST_SCOPE == "adjust_scope"
        assert HitlRerunReason.NIL == ""

    def test_hitl_rerun_reason_is_string_enum(self):
        """Test that HitlRerunReason is a string enum"""
        assert isinstance(HitlRerunReason.GENERIC, str)
        assert isinstance(HitlRerunReason.DIFF_SOURCE, str)

    def test_hitl_rerun_reason_iteration(self):
        """Test iterating over HitlRerunReason"""
        reasons = list(HitlRerunReason)
        assert len(reasons) == 5
        assert HitlRerunReason.GENERIC in reasons
        assert HitlRerunReason.DIFF_SOURCE in reasons

    def test_hitl_rerun_reason_descriptions(self):
        """Test that enum values have meaningful names"""
        # Based on comments in the original code
        assert HitlRerunReason.GENERIC == "generic"
        assert HitlRerunReason.DIFF_SOURCE == "change_source"
        assert HitlRerunReason.TIMEFRAME == "change_timeframe"
        assert HitlRerunReason.ADJUST_SCOPE == "adjust_scope"


class TestCosmosContainerEnum:
    """Tests for CosmosContainer enum"""

    def test_cosmos_container_values(self):
        """Test that CosmosContainer has correct values"""
        assert CosmosContainer.LOGS == "logs"
        assert CosmosContainer.INSIGHTS == "insights"
        assert CosmosContainer.RAW == "raw"
        assert CosmosContainer.SUMMARIES == "summaries"
        assert CosmosContainer.HNWI == "hnwi"
        assert CosmosContainer.MISC == "misc"

    def test_cosmos_container_is_string_enum(self):
        """Test that CosmosContainer is a string enum"""
        assert isinstance(CosmosContainer.LOGS, str)
        assert isinstance(CosmosContainer.INSIGHTS, str)

    def test_cosmos_container_count(self):
        """Test that we have all expected containers"""
        containers = list(CosmosContainer)
        assert len(containers) == 6

    def test_cosmos_container_membership(self):
        """Test membership checks"""
        container_names = [e.value for e in CosmosContainer]
        assert "logs" in container_names
        assert "insights" in container_names
        assert "raw" in container_names
        assert "summaries" in container_names
        assert "hnwi" in container_names
        assert "misc" in container_names

    def test_cosmos_container_usage_in_routing(self):
        """Test using containers in routing logic"""

        def get_container_name(container_type: CosmosContainer) -> str:
            return container_type.value

        assert get_container_name(CosmosContainer.LOGS) == "logs"
        assert get_container_name(CosmosContainer.SUMMARIES) == "summaries"


class TestEnumInteractions:
    """Tests for interactions between different enums"""

    def test_all_enums_have_nil_value(self):
        """Test that all enums have a NIL/empty value"""
        assert HitlDecision.NIL == ""
        assert Intent.NIL == ""
        assert HitlRerunReason.NIL == ""
        # CosmosContainer doesn't have NIL, which is expected

    def test_enums_are_distinct(self):
        """Test that enums are separate types"""
        assert type(HitlDecision.APPROVE) is not type(Intent.NEWS_LOOKUP)
        assert HitlDecision.APPROVE != Intent.NEWS_LOOKUP

    def test_nil_values_are_falsy(self):
        """Test that NIL/empty values are falsy"""
        assert not HitlDecision.NIL
        assert not Intent.NIL
        assert not HitlRerunReason.NIL

    def test_non_nil_values_are_truthy(self):
        """Test that non-NIL values are truthy"""
        assert HitlDecision.APPROVE
        assert Intent.NEWS_LOOKUP
        assert HitlRerunReason.GENERIC


class TestEnumEdgeCases:
    """Tests for edge cases and error handling"""

    def test_invalid_enum_access_raises_error(self):
        """Test that accessing invalid enum raises AttributeError"""
        with pytest.raises(AttributeError):
            _ = Intent.INVALID_INTENT  # type: ignore

    def test_invalid_enum_by_name_raises_error(self):
        """Test that accessing invalid enum by name raises KeyError"""
        with pytest.raises(KeyError):
            _ = Intent["INVALID_INTENT"]

    def test_enum_values_are_unique_within_enum(self):
        """Test that values within each enum are unique"""
        intent_values = [e.value for e in Intent]
        # Check uniqueness (accounting for possible duplicates)
        assert len(intent_values) == len(Intent)

    def test_enum_comparison_with_wrong_type(self):
        """Test enum comparison with incompatible types"""
        assert Intent.NEWS_LOOKUP != 123
        assert Intent.NEWS_LOOKUP is not None
        assert Intent.NEWS_LOOKUP != []

    def test_enum_hashing(self):
        """Test that enums are hashable and can be used in sets"""
        intent_set = {Intent.NEWS_LOOKUP, Intent.FINANCIAL_LOOKUP, Intent.NEWS_LOOKUP}
        assert len(intent_set) == 2  # Duplicate removed

        # Can use as dict keys
        intent_map = {
            Intent.NEWS_LOOKUP: "news",
            Intent.FINANCIAL_LOOKUP: "finance",
        }
        assert intent_map[Intent.NEWS_LOOKUP] == "news"


class TestEnumStringOperations:
    """Tests for string operations with enums"""

    def test_enum_in_string_formatting(self):
        """Test using enums in string formatting"""
        intent = Intent.NEWS_LOOKUP
        message = f"Processing intent: {intent.value}"
        assert message == "Processing intent: news_lookup"

    def test_enum_concatenation(self):
        """Test string concatenation with enum values"""
        prefix = "intent_"
        full_name = prefix + Intent.NEWS_LOOKUP.value
        assert full_name == "intent_news_lookup"

    def test_enum_in_conditional_statements(self):
        """Test using enums in conditional logic"""
        intent = Intent.NEWS_LOOKUP

        if intent == Intent.NEWS_LOOKUP:
            result = "news"
        elif intent == Intent.FINANCIAL_LOOKUP:
            result = "finance"
        else:
            result = "unknown"

        assert result == "news"

    def test_enum_with_lower_upper_operations(self):
        """Test case operations on enum values"""
        intent = Intent.NEWS_LOOKUP
        assert intent.upper() == "NEWS_LOOKUP"
        assert intent.lower() == "news_lookup"

    def test_enum_startswith_endswith(self):
        """Test string methods on enum values"""
        assert Intent.NEWS_LOOKUP.startswith("news")
        assert Intent.FINANCIAL_LOOKUP.endswith("lookup")
        assert Intent.ADVISE.endswith("query")


class TestEnumSerialization:
    """Tests for enum serialization (useful for JSON APIs)"""

    def test_enum_to_json_compatible_value(self):
        """Test converting enum to JSON-compatible value"""
        intent = Intent.NEWS_LOOKUP
        json_value = intent.value
        assert isinstance(json_value, str)
        assert json_value == "news_lookup"

    def test_enum_list_to_values(self):
        """Test converting list of enums to values"""
        intents = [Intent.NEWS_LOOKUP, Intent.FINANCIAL_LOOKUP, Intent.ADVISE]
        intent_values = [i.value for i in intents]
        assert intent_values == ["news_lookup", "financial_lookup", "advisory_query"]

    def test_reconstruct_enum_from_string(self):
        """Test reconstructing enum from string value"""
        value = "news_lookup"

        # Find matching enum
        for intent in Intent:
            if intent.value == value:
                result = intent
                break

        assert result == Intent.NEWS_LOOKUP
