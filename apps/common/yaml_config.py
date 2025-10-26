from apps.common.paths import ensure_apps_in_path, get_config_path
from pathlib import Path
import yaml

ensure_apps_in_path()


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


mcp_cfg = load_yaml(get_config_path("mcp_servers.yaml"))
mcp_log_cfg = load_yaml(get_config_path("mcp_logging.yaml"))
orch_cfg = load_yaml(get_config_path("orchestrator.yaml"))
routes_cfg = load_yaml(get_config_path("routes.yaml"))
llm_cfg = load_yaml(get_config_path("llm.yaml"))
prompt_cfg = load_yaml(get_config_path("prompts.yaml"))
metrics_cfg = load_yaml(get_config_path("evaluation_metrics.yaml"))
