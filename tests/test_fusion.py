import pytest

from geovalidate.fusion import compute_verdict, count_by_severity, fuse


def issue(sev, status="open"):
    return {"severity": sev, "status": status}


@pytest.mark.parametrize("issues,major_fails,expected", [
    ([], False, "PASS"),
    ([issue("Minor"), issue("Info")], False, "PASS"),
    ([issue("Major")], False, "PASS WITH WARNINGS"),
    ([issue("Major")], True, "FAIL"),
    ([issue("Critical"), issue("Minor")], False, "FAIL"),
    ([issue("Critical", "dismissed")], False, "PASS"),
    ([issue("Critical", "accepted")], False, "FAIL"),
])
def test_verdict(issues, major_fails, expected):
    assert compute_verdict(issues, major_fails) == expected


def test_counts_skip_dismissed():
    c = count_by_severity([issue("Major"), issue("Major", "dismissed"), issue("Info")])
    assert c == {"Critical": 0, "Major": 1, "Minor": 0, "Info": 1}


def _rule(rule_id, status, defect, severity="Major", measured=1.0, threshold=1.5):
    return {
        "rule_id": rule_id, "name": rule_id, "category": "manufacturability", "defect_type": defect,
        "severity": severity, "unit": "mm", "threshold": threshold, "status": status, "passed": status != "fail",
        "findings": ([{"faces": [3], "measured": measured, "location": [0, 0, 0], "detail": {}}]
                     if status == "fail" else []),
    }


def _ml(label, p):
    probs = {"valid": 1 - p, label: p} if label != "valid" else {"valid": p}
    return {"classifier": {"predicted": label, "confidence": p, "probabilities": probs, "top_features": []},
            "anomaly": {"score": 0.1, "review_recommended": False, "top_deviations": []}}


def effective(**enabled):
    return {rid: {"enabled": en, "severity": "Major"} for rid, en in enabled.items()}


def test_rule_and_ml_agree_raises_confidence():
    rules = [_rule("DFM-101", "fail", "thin_wall")]
    issues, _ = fuse(rules, _ml("thin_wall", 0.8), [], "Injection Molding", effective(**{"DFM-101": True}))
    assert len(issues) == 1
    i = issues[0]
    assert "ml:part_classifier" in i["source"] and i["confidence"] > 0.95
    assert i["issue_id"] == "ISS-01" and i["status"] == "open"


def test_ml_only_finding_is_advisory_when_rule_passed():
    rules = [_rule("DFM-101", "pass", "thin_wall")]
    issues, _ = fuse(rules, _ml("thin_wall", 0.9), [], "Injection Molding", effective(**{"DFM-101": True}))
    assert [i["severity"] for i in issues] == ["Info"]


def test_ml_finding_is_suppressed_when_profile_disables_rule():
    rules = [_rule("DFM-102", "disabled", "missing_draft")]
    issues, notes = fuse(rules, _ml("missing_draft", 0.9), [], "CNC Machining", effective(**{"DFM-102": False}))
    assert issues == [] and notes


def test_issues_are_sorted_by_priority():
    rules = [_rule("DFM-104", "fail", "sharp_internal_corner", severity="Minor", measured=0.0, threshold=0.5),
             _rule("TOPO-001", "fail", "open_shell", severity="Critical", measured=4, threshold=0)]
    issues, _ = fuse(rules, None, [], "Injection Molding", effective(**{"DFM-104": True, "TOPO-001": True}))
    assert [i["severity"] for i in issues] == ["Critical", "Minor"]
