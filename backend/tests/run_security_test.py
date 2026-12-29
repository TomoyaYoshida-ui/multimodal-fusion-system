
import sys
import json
import os
import tempfile
import importlib.util

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, backend_dir)

module_path = os.path.join(backend_dir, "services", "security", "vulnerability_report.py")
spec = importlib.util.spec_from_file_location("vulnerability_report", module_path)
vuln_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vuln_module)

SecurityReport = vuln_module.SecurityReport
VulnerabilityFinding = vuln_module.VulnerabilityFinding
VulnerabilityReportGenerator = vuln_module.VulnerabilityReportGenerator
VulnerabilitySummary = vuln_module.VulnerabilitySummary

passed = 0
failed = 0


def test(name, condition):
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✓ {name}")
    else:
        failed += 1
        print(f"  ✗ {name}")


print("Testing VulnerabilitySummary...")
s = VulnerabilitySummary()
test("default init", s.critical == 0 and s.total == 0)
s2 = VulnerabilitySummary(critical=1, high=2, total=3)
test("custom init", s2.critical == 1 and s2.high == 2 and s2.total == 3)
d = s2.to_dict()
test("to_dict", d["critical"] == 1 and d["total"] == 3)

print()
print("Testing VulnerabilityFinding...")
f = VulnerabilityFinding(
    source="bandit",
    severity="HIGH",
    rule_id="B101",
    description="test",
    filename="test.py",
    line_number=42,
)
test("severity lowercased", f.severity == "high")
test("source correct", f.source == "bandit")
test("to_dict has all fields", "source" in f.to_dict() and "severity" in f.to_dict())

print()
print("Testing SecurityReport...")
r = SecurityReport()
test("default init empty", len(r.bandit_findings) == 0 and r.security_score == 0.0)
test("generated_at set", r.generated_at is not None)
d = r.to_dict()
test("to_dict has keys", "bandit_findings" in d and "summary" in d and "security_score" in d)

print()
print("Testing VulnerabilityReportGenerator...")
gen = VulnerabilityReportGenerator()

print("  parse_bandit_results:")
bandit_empty = {"results": []}
findings = gen.parse_bandit_results(bandit_empty)
test("  empty results", len(findings) == 0)

bandit_list = [
    {
        "test_id": "B101",
        "test_name": "assert_used",
        "issue_severity": "LOW",
        "issue_text": "Use of assert",
        "filename": "test.py",
        "line_number": 10,
    }
]
findings = gen.parse_bandit_results(bandit_list)
test("  list input", len(findings) == 1 and findings[0].rule_id == "B101")

bandit_dict = {
    "results": [
        {
            "test_id": "B201",
            "issue_severity": "HIGH",
            "issue_text": "Debug mode",
            "filename": "app.py",
        }
    ]
}
findings = gen.parse_bandit_results(bandit_dict)
test("  results key", len(findings) == 1 and findings[0].severity == "high")

print("  parse_safety_results:")
safety_empty = {"vulnerabilities": []}
findings = gen.parse_safety_results(safety_empty)
test("  empty", len(findings) == 0)

safety_data = {
    "vulnerabilities": [
        {
            "id": "CVE-2024-1234",
            "severity": "critical",
            "package": "requests",
            "installed_version": "2.28.0",
            "advisory": "Proxy injection",
            "cvss": 9.1,
        }
    ]
}
findings = gen.parse_safety_results(safety_data)
test("  basic parse", len(findings) == 1 and findings[0].severity == "critical")
test("  package name", findings[0].package == "requests")
test("  cvss score", findings[0].cvss_score == 9.1)

safety_cvss = {
    "vulnerabilities": [
        {"id": "v1", "severity": "unknown", "cvss": 9.5, "package": "p1"},
        {"id": "v2", "severity": "unknown", "cvss": 7.5, "package": "p2"},
        {"id": "v3", "severity": "unknown", "cvss": 5.0, "package": "p3"},
        {"id": "v4", "severity": "unknown", "cvss": 2.0, "package": "p4"},
    ]
}
findings = gen.parse_safety_results(safety_cvss)
test("  cvss-based critical", findings[0].severity == "critical")
test("  cvss-based high", findings[1].severity == "high")
test("  cvss-based medium", findings[2].severity == "medium")
test("  cvss-based low", findings[3].severity == "low")

print("  calculate_summary:")
findings_all = [
    VulnerabilityFinding(source="t", severity="critical", rule_id="1", description=""),
    VulnerabilityFinding(source="t", severity="high", rule_id="2", description=""),
    VulnerabilityFinding(source="t", severity="medium", rule_id="3", description=""),
    VulnerabilityFinding(source="t", severity="low", rule_id="4", description=""),
    VulnerabilityFinding(source="t", severity="info", rule_id="5", description=""),
]
summary = gen.calculate_summary(findings_all)
test(
    "  all levels count",
    summary.critical == 1
    and summary.high == 1
    and summary.medium == 1
    and summary.low == 1
    and summary.info == 1,
)
test("  total correct", summary.total == 5)

summary_empty = gen.calculate_summary([])
test("  empty summary", summary_empty.total == 0)

print("  calculate_security_score:")
perfect = gen.calculate_security_score(VulnerabilitySummary())
test("  perfect score 100", perfect == 100.0)

score = gen.calculate_security_score(
    VulnerabilitySummary(critical=1, high=2, medium=3, low=4)
)
expected = 100 - 25 - 20 - 9 - 4
test("  score calculation", score == expected)

floor = gen.calculate_security_score(VulnerabilitySummary(critical=100))
test("  score floor at 0", floor == 0.0)

print("  calculate_trend:")
current = VulnerabilitySummary(critical=3, high=5, total=10)
prev = {"critical": 1, "high": 2, "total": 5}
trend = gen.calculate_trend(current, prev)
test(
    "  trend increase",
    trend["critical"] == 2 and trend["high"] == 3 and trend["total"] == 5,
)

trend_none = gen.calculate_trend(current, None)
test("  trend no previous", trend_none["total"] == 0)

print("  generate_report:")
report_empty = gen.generate_report()
test("  empty report", report_empty.summary.total == 0 and report_empty.security_score == 100.0)

report_bandit = gen.generate_report(
    bandit_data={
        "results": [
            {"test_id": "B101", "issue_severity": "LOW", "issue_text": "", "filename": ""}
        ]
    }
)
test(
    "  bandit only",
    len(report_bandit.bandit_findings) == 1 and report_bandit.summary.low == 1,
)

report_safety = gen.generate_report(
    safety_data={
        "vulnerabilities": [
            {"id": "CVE", "severity": "high", "package": "", "advisory": ""}
        ]
    }
)
test(
    "  safety only",
    len(report_safety.safety_findings) == 1 and report_safety.summary.high == 1,
)

print("  generate_report with previous:")
with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
    prev_report = {
        "summary": {
            "critical": 0,
            "high": 1,
            "medium": 2,
            "low": 3,
            "info": 0,
            "total": 6,
        }
    }
    json.dump(prev_report, f)
    prev_path = f.name

try:
    gen2 = VulnerabilityReportGenerator(previous_report_path=prev_path)
    safety_data2 = {
        "vulnerabilities": [
            {"id": "CVE-1", "severity": "high", "package": "", "advisory": ""},
            {"id": "CVE-2", "severity": "high", "package": "", "advisory": ""},
        ]
    }
    report_prev = gen2.generate_report(safety_data=safety_data2)
    test("  trend high +1", report_prev.trend["high"] == 1)
    test("  previous_summary has high", report_prev.previous_summary.get("high") == 1)
finally:
    os.unlink(prev_path)

print("  generate_html_report:")
report = SecurityReport(security_score=95.0)
html = gen.generate_html_report(report)
test("  has DOCTYPE", "<!DOCTYPE html>" in html)
test("  has title", "安全扫描报告" in html)

html_empty = gen.generate_html_report(SecurityReport())
test("  empty findings text", "未发现代码安全问题" in html_empty)

print("  generate_json_report:")
json_str = gen.generate_json_report(SecurityReport(security_score=85.0))
data = json.loads(json_str)
test("  json valid", data["security_score"] == 85.0)

print("  generate_pr_comment:")
comment_pass = gen.generate_pr_comment(
    SecurityReport(
        summary=VulnerabilitySummary(low=2, total=2), security_score=98.0
    )
)
test("  pr comment pass text", "✅ 检查通过" in comment_pass)

comment_fail = gen.generate_pr_comment(
    SecurityReport(
        summary=VulnerabilitySummary(critical=1, total=1), security_score=75.0
    )
)
test("  pr comment fail text", "❌ 检查失败" in comment_fail)

comment_with_findings = gen.generate_pr_comment(
    SecurityReport(
        bandit_findings=[
            VulnerabilityFinding(
                source="bandit",
                severity="medium",
                rule_id="B201",
                description="",
                filename="app.py",
                line_number=10,
                test_name="test",
                issue_text="Some issue",
            )
        ],
        safety_findings=[
            VulnerabilityFinding(
                source="safety",
                severity="high",
                rule_id="CVE-1",
                description="",
                package="requests",
                installed_version="2.0",
                advisory="Security issue",
            )
        ],
        summary=VulnerabilitySummary(high=1, medium=1, total=2),
        security_score=87.0,
    )
)
test("  pr comment has bandit section", "Bandit 代码扫描发现" in comment_with_findings)
test("  pr comment has safety section", "Safety 依赖漏洞发现" in comment_with_findings)
test("  pr comment has B201", "B201" in comment_with_findings or "test" in comment_with_findings)
test("  pr comment has requests", "requests" in comment_with_findings)

print()
print("=" * 50)
print(f"Results: {passed} passed, {failed} failed")
print("=" * 50)

if failed > 0:
    sys.exit(1)
else:
    print("All tests passed!")
    sys.exit(0)
