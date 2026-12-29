
param(
    [string]$OutputDir = "security-reports",
    [switch]$SkipBandit,
    [switch]$SkipSafety,
    [switch]$HtmlReport
)

$ErrorActionPreference = "Continue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Split-Path -Parent $ScriptDir

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  安全扫描工具" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

if (-not (Test-Path $OutputDir)) {
    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
}

$OutputPath = Join-Path $BackendDir $OutputDir
if (-not (Test-Path $OutputPath)) {
    New-Item -ItemType Directory -Force -Path $OutputPath | Out-Null
}

$banditResults = Join-Path $OutputPath "bandit-results.json"
$safetyResults = Join-Path $OutputPath "safety-results.json"
$jsonReport = Join-Path $OutputPath "security-report.json"
$htmlReport = Join-Path $OutputPath "security-report.html"

if (-not $SkipBandit) {
    Write-Host "[1/3] 运行 Bandit 代码扫描..." -ForegroundColor Yellow
    $banditConfig = Join-Path $BackendDir "security\bandit.yaml"

    $banditCmd = "bandit -r `"$BackendDir`" -f json -o `"$banditResults`""
    if (Test-Path $banditConfig) {
        $banditCmd += " -c `"$banditConfig`""
    }
    $banditCmd += " --exit-zero"

    Invoke-Expression $banditCmd
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Bandit scan completed with issues"
    }
    Write-Host "    Bandit 结果已保存到: $banditResults" -ForegroundColor Green
    Write-Host ""
} else {
    Write-Host "[1/3] 跳过 Bandit 扫描" -ForegroundColor Gray
    '{"results": [], "errors": []}' | Out-File -FilePath $banditResults -Encoding utf8
    Write-Host ""
}

if (-not $SkipSafety) {
    Write-Host "[2/3] 运行 Safety 依赖扫描..." -ForegroundColor Yellow
    $requirementsFile = Join-Path $BackendDir "requirements.txt"
    $safetyPolicy = Join-Path $BackendDir "security\safety-policy.yml"

    if (Test-Path $requirementsFile) {
        $safetyCmd = "safety check --file `"$requirementsFile`" --json --output `"$safetyResults`""
        if (Test-Path $safetyPolicy) {
            $safetyCmd += " --policy-file `"$safetyPolicy`""
        }

        try {
            Invoke-Expression $safetyCmd
        } catch {
            Write-Warning "Safety scan completed with vulnerabilities"
        }
        Write-Host "    Safety 结果已保存到: $safetyResults" -ForegroundColor Green
    } else {
        Write-Warning "    未找到 requirements.txt，跳过 Safety 扫描"
        '{"vulnerabilities": []}' | Out-File -FilePath $safetyResults -Encoding utf8
    }
    Write-Host ""
} else {
    Write-Host "[2/3] 跳过 Safety 扫描" -ForegroundColor Gray
    '{"vulnerabilities": []}' | Out-File -FilePath $safetyResults -Encoding utf8
    Write-Host ""
}

Write-Host "[3/3] 生成安全报告..." -ForegroundColor Yellow

$reportScript = @"
import json
import sys
sys.path.insert(0, '$BackendDir')
from services.security.vulnerability_report import VulnerabilityReportGenerator

generator = VulnerabilityReportGenerator()

with open('$banditResults', 'r', encoding='utf-8') as f:
    bandit_data = json.load(f)
with open('$safetyResults', 'r', encoding='utf-8') as f:
    safety_data = json.load(f)

report = generator.generate_report(bandit_data, safety_data)

with open('$jsonReport', 'w', encoding='utf-8') as f:
    json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)

if ($HtmlReport.IsPresent -or 1) {
    html_report = generator.generate_html_report(report)
    with open('$htmlReport', 'w', encoding='utf-8') as f:
        f.write(html_report)
}

summary = report.summary
print('')
print('========== 扫描结果摘要 ==========')
print(f'  严重 Critical: {summary.critical}')
print(f'  高危 High:     {summary.high}')
print(f'  中危 Medium:   {summary.medium}')
print(f'  低危 Low:      {summary.low}')
print(f'  信息 Info:     {summary.info}')
print(f'  总计 Total:    {summary.total}')
print(f'  安全评分:       {report.security_score}/100')
print('============================')
print('')

if summary.critical > 0 or summary.high > 0:
    print('⚠️  发现高危或严重级别漏洞!')
    sys.exit(1)
else:
    print('✅ 未发现高危或严重级别漏洞')
    sys.exit(0)
"@

$reportScript | Out-File -FilePath (Join-Path $OutputPath "generate_report.py") -Encoding utf8

python (Join-Path $OutputPath "generate_report.py")
$exitCode = $LASTEXITCODE

Write-Host ""
Write-Host "报告文件:" -ForegroundColor Cyan
Write-Host "  JSON  JSON 报告: $jsonReport" -ForegroundColor White
Write-Host "  HTML 报告: $htmlReport" -ForegroundColor White
Write-Host ""

if ($exitCode -eq 0) {
    Write-Host "✅ 安全扫描完成 - 通过" -ForegroundColor Green
} else {
    Write-Host "⚠️  安全扫描完成 - 发现问题" -ForegroundColor Yellow
}

exit $exitCode
