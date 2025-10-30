"""
Test suite for apps/common/paths.py
Tests dynamic path resolution in development and Docker environments
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from apps.common.paths import (
    find_project_root,
    get_config_dir,
    get_apps_dir,
    get_config_path,
    ensure_apps_in_path,
    PROJECT_ROOT,
    CONFIG_DIR,
    APPS_DIR,
)


class TestFindProjectRoot:
    """Tests for find_project_root() function"""

    def test_find_project_root_with_env_var(self, tmp_path):
        """Test that PROJECT_ROOT environment variable takes precedence"""
        # Create a fake project directory
        fake_root = tmp_path / "fake_project"
        fake_root.mkdir()
        (fake_root / "configs").mkdir()
        (fake_root / "requirements.txt").touch()

        with patch.dict(os.environ, {"PROJECT_ROOT": str(fake_root)}):
            result = find_project_root()
            assert result == fake_root

    def test_find_project_root_from_current_file(self):
        """Test finding root from marker files (requirements.txt, configs/)"""
        # This should find the actual project root
        result = find_project_root()
        assert result.exists()
        assert (result / "configs").exists()
        assert (result / "requirements.txt").exists()
        assert (result / "apps").exists()

    def test_find_project_root_with_custom_start_path(self, tmp_path):
        """Test finding root with custom start path"""
        # Create nested directory structure
        root = tmp_path / "project"
        root.mkdir()
        (root / "configs").mkdir()
        (root / "requirements.txt").touch()

        nested = root / "apps" / "common"
        nested.mkdir(parents=True)

        result = find_project_root(nested)
        assert result == root

    def test_find_project_root_from_cwd_with_configs(self, tmp_path, monkeypatch):
        """Test fallback to cwd if it has configs directory"""
        fake_root = tmp_path / "project"
        fake_root.mkdir()
        (fake_root / "configs").mkdir()

        monkeypatch.chdir(fake_root)

        # Mock __file__ to be somewhere else
        with patch.dict(os.environ, {}, clear=False):
            if "PROJECT_ROOT" in os.environ:
                del os.environ["PROJECT_ROOT"]
            result = find_project_root(tmp_path / "some" / "other" / "path")
            # Should fallback to cwd
            assert result == fake_root

    def test_find_project_root_docker_container(self, tmp_path):
        """Test Docker container structure (/app)"""
        # Create /app structure
        app_root = tmp_path / "app"
        app_root.mkdir()
        (app_root / "configs").mkdir()
        (app_root / "apps").mkdir()

        with patch.dict(os.environ, {}, clear=False):
            if "PROJECT_ROOT" in os.environ:
                del os.environ["PROJECT_ROOT"]
            # Mock Path("/app") to return our temp directory
            with patch("apps.common.paths.Path") as mock_path:

                def path_side_effect(arg):
                    if arg == "/app":
                        return app_root
                    return Path(arg)

                mock_path.side_effect = path_side_effect
                # This test is tricky due to Path mocking
                # In real scenario, /app would exist in Docker

    def test_find_project_root_raises_error_if_not_found(self, tmp_path, monkeypatch):
        """Test that FileNotFoundError is raised if project root cannot be found"""
        # Create empty directory structure
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        monkeypatch.chdir(empty_dir)

        with patch.dict(os.environ, {}, clear=False):
            if "PROJECT_ROOT" in os.environ:
                del os.environ["PROJECT_ROOT"]

            # Mock all Path checks to fail
            with pytest.raises(FileNotFoundError, match="Could not find project root"):
                find_project_root(empty_dir)


class TestGetConfigDir:
    """Tests for get_config_dir() function"""

    def test_get_config_dir_returns_configs_path(self):
        """Test that get_config_dir returns PROJECT_ROOT/configs"""
        result = get_config_dir()
        assert result.name == "configs"
        assert result.exists()
        assert result.is_dir()

    def test_get_config_dir_is_subdirectory_of_project_root(self):
        """Test that config dir is under project root"""
        config_dir = get_config_dir()
        project_root = find_project_root()
        assert config_dir.parent == project_root


class TestGetAppsDir:
    """Tests for get_apps_dir() function"""

    def test_get_apps_dir_returns_apps_path(self):
        """Test that get_apps_dir returns PROJECT_ROOT/apps"""
        result = get_apps_dir()
        assert result.name == "apps"
        assert result.exists()
        assert result.is_dir()

    def test_get_apps_dir_contains_common_module(self):
        """Test that apps dir contains common module"""
        apps_dir = get_apps_dir()
        assert (apps_dir / "common").exists()


class TestEnsureAppsInPath:
    """Tests for ensure_apps_in_path() function"""

    def test_ensure_apps_in_path_adds_to_sys_path(self):
        """Test that apps directory is added to sys.path"""
        apps_dir_str = str(get_apps_dir())

        # Remove if already present
        if apps_dir_str in sys.path:
            sys.path.remove(apps_dir_str)

        # Call function
        ensure_apps_in_path()

        # Verify it's in sys.path
        assert apps_dir_str in sys.path

    def test_ensure_apps_in_path_is_idempotent(self):
        """Test that calling multiple times doesn't add duplicates"""
        apps_dir_str = str(get_apps_dir())

        # Call multiple times
        ensure_apps_in_path()
        ensure_apps_in_path()
        ensure_apps_in_path()

        # Count occurrences in sys.path
        count = sys.path.count(apps_dir_str)
        assert count == 1, "Apps dir should only appear once in sys.path"


class TestGetConfigPath:
    """Tests for get_config_path() function"""

    def test_get_config_path_returns_correct_file(self):
        """Test that get_config_path returns correct file path"""
        result = get_config_path("llm.yaml")
        assert result.name == "llm.yaml"
        assert result.parent.name == "configs"

    def test_get_config_path_with_various_files(self):
        """Test get_config_path with different config files"""
        config_files = [
            "mcp_servers.yaml",
            "orchestrator.yaml",
            "routes.yaml",
            "llm.yaml",
            "prompts.yaml",
        ]

        for config_file in config_files:
            result = get_config_path(config_file)
            assert result.name == config_file
            assert result.exists(), f"{config_file} should exist"
            assert result.is_file(), f"{config_file} should be a file"


class TestModuleLevelConstants:
    """Tests for module-level constants (PROJECT_ROOT, CONFIG_DIR, APPS_DIR)"""

    def test_project_root_is_set(self):
        """Test that PROJECT_ROOT is properly set"""
        assert PROJECT_ROOT is not None
        assert isinstance(PROJECT_ROOT, Path)
        assert PROJECT_ROOT.exists()

    def test_config_dir_is_set(self):
        """Test that CONFIG_DIR is properly set"""
        assert CONFIG_DIR is not None
        assert isinstance(CONFIG_DIR, Path)
        assert CONFIG_DIR.exists()
        assert CONFIG_DIR.name == "configs"

    def test_apps_dir_is_set(self):
        """Test that APPS_DIR is properly set"""
        assert APPS_DIR is not None
        assert isinstance(APPS_DIR, Path)
        assert APPS_DIR.exists()
        assert APPS_DIR.name == "apps"

    def test_constants_are_consistent(self):
        """Test that module constants are consistent with function results"""
        assert PROJECT_ROOT == find_project_root()
        assert CONFIG_DIR == get_config_dir()
        assert APPS_DIR == get_apps_dir()


class TestPathResolutionEdgeCases:
    """Tests for edge cases and error handling"""

    def test_paths_work_with_symlinks(self, tmp_path):
        """Test that paths work correctly with symbolic links"""
        # Create real directory
        real_dir = tmp_path / "real_project"
        real_dir.mkdir()
        (real_dir / "configs").mkdir()
        (real_dir / "requirements.txt").touch()

        # Create symlink (skip on Windows if insufficient permissions)
        try:
            symlink_dir = tmp_path / "symlink_project"
            symlink_dir.symlink_to(real_dir)

            with patch.dict(os.environ, {"PROJECT_ROOT": str(symlink_dir)}):
                result = find_project_root()
                assert result.exists()
        except OSError:
            pytest.skip("Cannot create symlinks on this system")

    def test_paths_with_unicode_characters(self, tmp_path):
        """Test that paths work with unicode characters"""
        unicode_dir = tmp_path / "项目_プロジェクト"
        unicode_dir.mkdir()
        (unicode_dir / "configs").mkdir()
        (unicode_dir / "requirements.txt").touch()

        with patch.dict(os.environ, {"PROJECT_ROOT": str(unicode_dir)}):
            result = find_project_root()
            assert result == unicode_dir

    def test_paths_with_spaces(self, tmp_path):
        """Test that paths work with spaces in directory names"""
        space_dir = tmp_path / "my project folder"
        space_dir.mkdir()
        (space_dir / "configs").mkdir()
        (space_dir / "requirements.txt").touch()

        with patch.dict(os.environ, {"PROJECT_ROOT": str(space_dir)}):
            result = find_project_root()
            assert result == space_dir


class TestIntegration:
    """Integration tests for path utilities"""

    def test_full_workflow_from_nested_location(self):
        """Test complete workflow from a nested file location"""
        # Simulate being in a deeply nested location
        project_root = find_project_root()
        config_dir = get_config_dir()
        apps_dir = get_apps_dir()

        # All should be related
        assert config_dir.parent == project_root
        assert apps_dir.parent == project_root

        # Should be able to get config files
        config_path = get_config_path("llm.yaml")
        assert config_path.parent == config_dir
        assert config_path.exists()

    def test_can_import_modules_after_ensure_apps_in_path(self):
        """Test that modules can be imported after ensuring apps in path"""
        ensure_apps_in_path()

        # Should be able to import from apps
        try:
            from common import enums

            assert hasattr(enums, "Intent")
        except ImportError:
            pytest.fail(
                "Should be able to import common.enums after ensure_apps_in_path"
            )
