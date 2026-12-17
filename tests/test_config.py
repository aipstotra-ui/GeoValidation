import copy

import pytest

from geovalidate.config import ConfigError, load_config, profile_names, resolve_profile, validate_config


def test_default_config_loads_with_three_profiles():
    cfg = load_config()
    assert cfg["default_profile"] in profile_names(cfg)
    assert {"injection_molding", "cnc_machining", "3d_printing"} <= set(profile_names(cfg))
    assert len(cfg["rules"]) >= 8


def test_profile_overrides_only_what_it_lists():
    cfg = load_config()
    im = resolve_profile(cfg, "injection_molding")
    cnc = resolve_profile(cfg, "cnc_machining")
    assert im["DFM-101"]["min_thickness_mm"] == 1.5
    assert cnc["DFM-101"]["min_thickness_mm"] == 0.8
    assert cnc["DFM-102"]["enabled"] is False
    # untouched rules keep their defaults
    assert cnc["DFM-103"]["min_edge_distance_ratio"] == im["DFM-103"]["min_edge_distance_ratio"]
    assert all("enabled" in p and "severity" in p for p in im.values())


def test_unknown_profile_is_rejected():
    with pytest.raises(ConfigError):
        resolve_profile(load_config(), "no_such_profile")


@pytest.mark.parametrize("mutate", [
    lambda c: c["rules"]["DFM-101"].__setitem__("severity", "Huge"),
    lambda c: c["profiles"]["cnc_machining"]["rules"].__setitem__("XYZ-999", {"enabled": False}),
    lambda c: c.__setitem__("default_profile", "missing"),
])
def test_invalid_configs_are_rejected(mutate):
    cfg = copy.deepcopy(load_config())
    mutate(cfg)
    with pytest.raises(ConfigError):
        validate_config(cfg)
