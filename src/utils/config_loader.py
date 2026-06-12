"""
config_loader.py
----------------
Loads and provides access to the central YAML configuration file.
"""

import yaml
from pathlib import Path


def load_config(config_path: str = None) -> dict:
    """
    Load the YAML configuration file.

    Parameters
    ----------
    config_path : str, optional
        Path to config.yaml. Defaults to configs/config.yaml relative to project root.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    if config_path is None:
        # Resolve relative to project root (2 levels up from this file)
        root = Path(__file__).resolve().parents[2]
        config_path = root / "configs" / "config.yaml"

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parents[2]