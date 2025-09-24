"""
Dynamic path resolution utility for development and Docker environments.
"""

import os
import sys
from pathlib import Path
from typing import Optional


def find_project_root(start_path: Optional[Path] = None) -> Path:
    """
    Dynamically find the project root directory.
    Works in both development and Docker container environments.

    Args:
        start_path: Optional starting path. If None, uses __file__ location.

    Returns:
        Path to the project root directory
    """
    # Method 1: Check environment variable (best for Docker)
    if "PROJECT_ROOT" in os.environ:
        root = Path(os.environ["PROJECT_ROOT"])
        if root.exists():
            return root

    # Method 2: Look for marker files that indicate project root
    if start_path is None:
        current = Path(__file__).resolve()
    else:
        current = start_path.resolve()

    for parent in [current.parent] + list(current.parents):
        # Check for project marker files
        required_markers = ["requirements.txt", "configs"]
        # optional_markers = ["Dockerfile", "bitbucket-pipelines.yml", "README.md"]

        # Must have required markers
        if all((parent / marker).exists() for marker in required_markers):
            return parent

    # Method 3: Fallback to current working directory if it has configs
    cwd = Path.cwd()
    if (cwd / "configs").exists():
        return cwd

    # Method 4: Docker container structure - assume /app
    app_root = Path("/app")
    if app_root.exists() and (app_root / "configs").exists():
        return app_root

    # Method 5: Look for configs in parent directories of cwd
    for parent in [cwd] + list(cwd.parents):
        if (parent / "configs").exists() and (parent / "apps").exists():
            return parent

    # If all else fails, raise an error
    raise FileNotFoundError(
        f"Could not find project root. Searched from {current}. "
        f"CWD: {cwd}. Please set PROJECT_ROOT environment variable."
    )


def get_config_dir() -> Path:
    """Get the configs directory path."""
    return find_project_root() / "configs"


def get_apps_dir() -> Path:
    """Get the apps directory path."""
    return find_project_root() / "apps"


def ensure_apps_in_path():
    """Ensure the apps directory is in sys.path for imports."""
    apps_dir = str(get_apps_dir())
    if apps_dir not in sys.path:
        sys.path.insert(0, apps_dir)


def get_config_path(config_name: str) -> Path:
    """
    Get path to a specific config file.

    Args:
        config_name: Name of the config file (e.g., 'mcp_servers.yaml')

    Returns:
        Path to the config file
    """
    return get_config_dir() / config_name


# Pre-compute common paths
try:
    PROJECT_ROOT = find_project_root()
    CONFIG_DIR = PROJECT_ROOT / "configs"
    APPS_DIR = PROJECT_ROOT / "apps"
except FileNotFoundError:
    # Set to None if we can't find the root - let individual modules handle it
    PROJECT_ROOT = None  # type: ignore
    CONFIG_DIR = None  # type: ignore
    APPS_DIR = None  # type: ignore
