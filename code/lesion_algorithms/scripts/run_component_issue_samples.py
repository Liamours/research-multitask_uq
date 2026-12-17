from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.analysis.component_issue_samples import export_component_issue_samples
from src.config.loader import load_yaml_config
from src.logs.runtime import create_logger
from src.metadata.writer import write_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_name = str(config["run_name"])
    logger, log_path = create_logger(
        "wbbs_component_issues",
        config["logging"]["save_dir"],
        run_name,
        level=str(config["logging"].get("level", "INFO")),
    )

    payload = {
        "run_name": run_name,
        "config_path": config.get("_config_path"),
        "log_path": log_path,
        "status": "running",
    }

    try:
        result = export_component_issue_samples(config, logger)
        payload["status"] = "complete"
        payload.update(result)
    except Exception as exc:
        payload["status"] = "failed"
        payload["error"] = {"type": type(exc).__name__, "message": str(exc)}
        logger.exception("component issue export failed")
        raise
    finally:
        write_metadata(config["metadata"]["save_dir"], run_name, payload)


if __name__ == "__main__":
    main()
