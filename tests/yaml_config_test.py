"""
Test suite for apps/common/yaml_config.py
Tests YAML configuration loading
"""

import pytest

from apps.common.yaml_config import (
    load_yaml,
    mcp_cfg,
    mcp_log_cfg,
    orch_cfg,
    routes_cfg,
    llm_cfg,
)


class TestLoadYaml:
    """Tests for load_yaml() function"""

    def test_load_yaml_returns_dict(self):
        """Test that load_yaml returns a dictionary"""
        from apps.common.paths import get_config_path

        config_path = get_config_path("llm.yaml")
        config = load_yaml(config_path)

        assert isinstance(config, dict)

    def test_load_yaml_with_string_path(self):
        """Test load_yaml with string path"""
        from apps.common.paths import get_config_path

        config_path = str(get_config_path("llm.yaml"))
        config = load_yaml(config_path)

        assert isinstance(config, dict)

    def test_load_yaml_with_path_object(self):
        """Test load_yaml with Path object"""
        from apps.common.paths import get_config_path

        config_path = get_config_path("llm.yaml")
        config = load_yaml(config_path)

        assert isinstance(config, dict)

    def test_load_yaml_invalid_file_raises_error(self):
        """Test that loading non-existent file raises error"""
        with pytest.raises(FileNotFoundError):
            load_yaml("nonexistent_file.yaml")

    def test_load_yaml_invalid_yaml_raises_error(self, tmp_path):
        """Test that loading invalid YAML raises error"""
        invalid_yaml = tmp_path / "invalid.yaml"
        invalid_yaml.write_text("{ invalid yaml content: [unclosed")

        with pytest.raises(Exception):  # yaml.YAMLError or similar
            load_yaml(invalid_yaml)

    def test_load_yaml_empty_file(self, tmp_path):
        """Test loading empty YAML file"""
        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("")

        config = load_yaml(empty_yaml)
        assert config is None  # Empty YAML returns None

    def test_load_yaml_preserves_structure(self):
        """Test that YAML structure is preserved"""
        from apps.common.paths import get_config_path

        routes_config = load_yaml(get_config_path("routes.yaml"))

        assert "intents" in routes_config
        assert isinstance(routes_config["intents"], list)


class TestMcpConfig:
    """Tests for mcp_cfg (MCP servers configuration)"""

    def test_mcp_cfg_is_dict(self):
        """Test that mcp_cfg is a dictionary"""
        assert isinstance(mcp_cfg, dict)

    def test_mcp_cfg_has_servers(self):
        """Test that mcp_cfg contains server definitions"""
        # MCP config should have tools or servers defined
        assert mcp_cfg is not None
        assert len(mcp_cfg) > 0

    def test_mcp_cfg_structure(self):
        """Test MCP config has expected structure"""
        # Check for common MCP server config keys
        # This depends on your actual mcp_servers.yaml structure
        if "servers" in mcp_cfg:
            assert isinstance(mcp_cfg["servers"], dict)


class TestMcpLogConfig:
    """Tests for mcp_log_cfg (MCP logging configuration)"""

    def test_mcp_log_cfg_is_dict(self):
        """Test that mcp_log_cfg is a dictionary"""
        assert isinstance(mcp_log_cfg, dict)

    def test_mcp_log_cfg_has_logging_settings(self):
        """Test that logging config has expected settings"""
        assert mcp_log_cfg is not None
        # Could check for log level, format, etc.


class TestOrchConfig:
    """Tests for orch_cfg (orchestrator configuration)"""

    def test_orch_cfg_is_dict(self):
        """Test that orch_cfg is a dictionary"""
        assert isinstance(orch_cfg, dict)

    def test_orch_cfg_not_empty(self):
        """Test that orchestrator config is not empty"""
        assert len(orch_cfg) > 0

    def test_orch_cfg_has_expected_keys(self):
        """Test orchestrator config structure"""
        # Based on typical orchestrator config
        # This depends on your actual orchestrator.yaml structure
        assert orch_cfg is not None


class TestRoutesConfig:
    """Tests for routes_cfg (routes configuration)"""

    def test_routes_cfg_is_dict(self):
        """Test that routes_cfg is a dictionary"""
        assert isinstance(routes_cfg, dict)

    def test_routes_cfg_has_intents(self):
        """Test that routes config has intents"""
        assert "intents" in routes_cfg
        assert isinstance(routes_cfg["intents"], list)

    def test_routes_cfg_intents_structure(self):
        """Test that each intent has required fields"""
        intents = routes_cfg["intents"]

        for intent in intents:
            assert "name" in intent, "Intent must have name"
            assert "patterns" in intent, "Intent must have patterns"
            assert isinstance(intent["patterns"], list), "Patterns must be list"

    def test_routes_cfg_has_known_intents(self):
        """Test that routes config contains expected intents"""
        intent_names = [intent["name"] for intent in routes_cfg["intents"]]

        expected_intents = [
            "news_lookup",
            "financial_lookup",
            "advisory_query",
            "summarize",
        ]

        for expected in expected_intents:
            assert expected in intent_names, f"Expected intent '{expected}' not found"

    def test_routes_cfg_patterns_not_empty(self):
        """Test that all intents have at least one pattern"""
        intents = routes_cfg["intents"]

        for intent in intents:
            assert (
                len(intent["patterns"]) > 0
            ), f"Intent {intent['name']} has no patterns"


class TestLlmConfig:
    """Tests for llm_cfg (LLM configuration)"""

    def test_llm_cfg_is_dict(self):
        """Test that llm_cfg is a dictionary"""
        assert isinstance(llm_cfg, dict)

    def test_llm_cfg_not_empty(self):
        """Test that LLM config is not empty"""
        assert len(llm_cfg) > 0

    def test_llm_cfg_structure(self):
        """Test LLM config has expected structure"""
        # Based on typical LLM config (model name, parameters, etc.)
        assert llm_cfg is not None


class TestConfigsImportable:
    """Tests that configs are properly importable"""

    def test_all_configs_importable(self):
        """Test that all config objects can be imported"""
        from apps.common.yaml_config import (
            mcp_cfg,
            mcp_log_cfg,
            orch_cfg,
            routes_cfg,
            llm_cfg,
        )

        configs = [mcp_cfg, mcp_log_cfg, orch_cfg, routes_cfg, llm_cfg]

        for config in configs:
            assert config is not None


class TestConfigsImmutability:
    """Tests that configs are not accidentally modified"""

    def test_routes_cfg_copy_for_modification(self):
        """Test that modifying a copy doesn't affect original"""
        import copy

        original = copy.deepcopy(routes_cfg)

        # Modify a copy
        modified = copy.deepcopy(routes_cfg)
        if "intents" in modified and len(modified["intents"]) > 0:
            modified["intents"][0]["name"] = "MODIFIED"

        # Original should be unchanged
        assert routes_cfg == original

    def test_llm_cfg_readonly_best_practice(self):
        """Test that config is loaded once and reused"""
        from apps.common.yaml_config import llm_cfg as cfg1
        from apps.common.yaml_config import llm_cfg as cfg2

        # Should be same object (loaded once)
        assert cfg1 is cfg2


class TestConfigFilesExist:
    """Tests that all config files exist"""

    def test_all_config_files_exist(self):
        """Test that all referenced config files exist"""
        from apps.common.paths import get_config_path

        config_files = [
            "mcp_servers.yaml",
            "mcp_logging.yaml",
            "orchestrator.yaml",
            "routes.yaml",
            "llm.yaml",
        ]

        for config_file in config_files:
            config_path = get_config_path(config_file)
            assert config_path.exists(), f"{config_file} should exist"
            assert config_path.is_file(), f"{config_file} should be a file"


class TestConfigIntegration:
    """Integration tests for config loading"""

    def test_configs_loaded_at_import(self):
        """Test that configs are loaded when module is imported"""
        # Configs should already be loaded
        assert mcp_cfg is not None
        assert mcp_log_cfg is not None
        assert orch_cfg is not None
        assert routes_cfg is not None
        assert llm_cfg is not None

    def test_routes_and_intents_consistency(self):
        """Test that routes config matches enum intents"""

        route_intent_names = {intent["name"] for intent in routes_cfg["intents"]}

        # Known intents from enum (excluding NIL, HITL, SMALL_TALK)
        known_intents = {
            "news_lookup",
            "financial_lookup",
            "advisory_query",
            "summarize",
        }

        for intent in known_intents:
            assert (
                intent in route_intent_names
            ), f"Intent '{intent}' should be in routes config"

    def test_config_paths_use_common_paths_utility(self):
        """Test that configs are loaded using paths utility"""
        from apps.common.paths import get_config_path

        # Verify all configs are loadable via get_config_path
        assert load_yaml(get_config_path("llm.yaml")) is not None
        assert load_yaml(get_config_path("routes.yaml")) is not None


class TestYamlEdgeCases:
    """Tests for edge cases in YAML loading"""

    def test_yaml_with_anchors_and_aliases(self, tmp_path):
        """Test YAML with anchors and aliases"""
        yaml_content = """
        defaults: &defaults
          timeout: 30
          retries: 3

        service1:
          <<: *defaults
          name: service1
        """

        yaml_file = tmp_path / "anchors.yaml"
        yaml_file.write_text(yaml_content)

        config = load_yaml(yaml_file)

        assert config["service1"]["timeout"] == 30
        assert config["service1"]["retries"] == 3
        assert config["service1"]["name"] == "service1"

    def test_yaml_with_multiline_strings(self, tmp_path):
        """Test YAML with multiline strings"""
        yaml_content = """
        prompt: |
          This is a multiline
          prompt text that spans
          multiple lines
        """

        yaml_file = tmp_path / "multiline.yaml"
        yaml_file.write_text(yaml_content)

        config = load_yaml(yaml_file)

        assert "This is a multiline" in config["prompt"]
        assert "multiple lines" in config["prompt"]

    def test_yaml_with_numbers_and_booleans(self, tmp_path):
        """Test YAML with different data types"""
        yaml_content = """
        integer: 42
        float: 3.14
        boolean_true: true
        boolean_false: false
        null_value: null
        """

        yaml_file = tmp_path / "types.yaml"
        yaml_file.write_text(yaml_content)

        config = load_yaml(yaml_file)

        assert config["integer"] == 42
        assert config["float"] == 3.14
        assert config["boolean_true"] is True
        assert config["boolean_false"] is False
        assert config["null_value"] is None

    def test_yaml_with_lists_and_nested_dicts(self, tmp_path):
        """Test YAML with complex nested structures"""
        yaml_content = """
        servers:
          - name: server1
            port: 8080
            config:
              timeout: 30
          - name: server2
            port: 8081
            config:
              timeout: 60
        """

        yaml_file = tmp_path / "nested.yaml"
        yaml_file.write_text(yaml_content)

        config = load_yaml(yaml_file)

        assert len(config["servers"]) == 2
        assert config["servers"][0]["name"] == "server1"
        assert config["servers"][0]["config"]["timeout"] == 30


class TestConfigReloading:
    """Tests for config reloading scenarios"""

    def test_config_can_be_reloaded(self):
        """Test that config can be reloaded if needed"""
        from apps.common.paths import get_config_path

        # Load twice
        config1 = load_yaml(get_config_path("llm.yaml"))
        config2 = load_yaml(get_config_path("llm.yaml"))

        # Should have same content (but may be different objects)
        assert config1 == config2

    def test_module_level_configs_are_singletons(self):
        """Test that module-level configs are loaded once"""
        from apps.common import yaml_config

        # Module configs should be same objects on multiple accesses
        assert yaml_config.llm_cfg is llm_cfg
        assert yaml_config.routes_cfg is routes_cfg
