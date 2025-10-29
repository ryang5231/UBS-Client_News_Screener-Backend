"""
Master test suite for common utilities
Run all tests for apps/common/ modules
"""

import pytest
import sys
from pathlib import Path

# Ensure project root is in path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Note: Don't import test modules here - let pytest discover them automatically
# Importing them can cause import errors and duplicate test collection


def run_all_tests():
    """Run all common utility tests"""
    pytest.main(
        [
            "tests/",
            "-v",
            "--tb=short",
            "--cov=apps.common",
            "--cov-report=term-missing",
            "--cov-report=html:htmlcov",
        ]
    )


def run_unit_tests():
    """Run only unit tests"""
    pytest.main(
        [
            "tests/",
            "-v",
            "-m",
            "unit",
            "--tb=short",
        ]
    )


def run_integration_tests():
    """Run only integration tests"""
    pytest.main(
        [
            "tests/",
            "-v",
            "-m",
            "integration",
            "--tb=short",
        ]
    )


def run_specific_module(module_name: str):
    """Run tests for a specific module"""
    test_file = f"tests/{module_name}_test.py"
    pytest.main(
        [
            test_file,
            "-v",
            "--tb=short",
        ]
    )


if __name__ == "__main__":
    print("=" * 70)
    print("Common Utilities Test Suite")
    print("=" * 70)
    print("\nAvailable test modules:")
    print("  - test_common_paths.py (Path resolution utilities)")
    print("  - test_common_enums.py (Enum definitions)")
    print("  - test_common_memory_session.py (Session management)")
    print("  - test_common_yaml_config.py (YAML configuration)")
    print("\nRunning all tests...\n")

    run_all_tests()
