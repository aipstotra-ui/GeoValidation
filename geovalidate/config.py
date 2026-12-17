"""Loading rule configuration and resolving profiles."""

from __future__ import annotations

import copy
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(ROOT, "configs", "rules.yaml")
MODELS_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")

SEVERITIES = ["Critical", "Major", "Minor", "Info"]
SEVERITY_WEIGHT = {"Critical": 3, "Major": 2, "Minor": 1, "Info": 0.5}


class ConfigError(ValueError):
    pass


def load_config(path: str | None = None) -> dict:
    path = path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    if not isinstance(cfg, dict) or "rules" not in cfg or "profiles" not in cfg:
        raise ConfigError("Config needs 'rules' and 'profiles' sections.")
    for rid, rule in cfg["rules"].items():
        sev = rule.get("severity")
        if sev not in SEVERITIES:
            raise ConfigError(f"Rule {rid}: invalid severity {sev!r}")
    for pname, prof in cfg["profiles"].items():
        for rid, over in (prof.get("rules") or {}).items():
            if rid not in cfg["rules"]:
                raise ConfigError(f"Profile {pname} overrides unknown rule {rid}")
            if "severity" in over and over["severity"] not in SEVERITIES:
                raise ConfigError(f"Profile {pname}, rule {rid}: invalid severity {over['severity']!r}")
    if cfg.get("default_profile") not in cfg["profiles"]:
        raise ConfigError("default_profile must name one of the profiles")


def profile_names(cfg: dict) -> list[str]:
    return list(cfg["profiles"].keys())


def profile_label(cfg: dict, name: str) -> str:
    return cfg["profiles"][name].get("label", name)


def resolve_profile(cfg: dict, name: str | None = None) -> dict:
    """Effective parameters of every rule under a profile.

    Returns ``{rule_id: params}`` where params include ``enabled`` and
    ``severity`` plus the rule's thresholds.
    """
    name = name or cfg["default_profile"]
    if name not in cfg["profiles"]:
        raise ConfigError(f"Unknown profile {name!r}. Available: {', '.join(cfg['profiles'])}")
    overrides = cfg["profiles"][name].get("rules") or {}
    out = {}
    for rid, base in cfg["rules"].items():
        params = copy.deepcopy(base)
        params.setdefault("enabled", True)
        params.update(copy.deepcopy(overrides.get(rid, {})))
        out[rid] = params
    return out
