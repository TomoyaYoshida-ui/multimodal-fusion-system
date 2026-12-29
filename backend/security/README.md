
# 安全测试说明文档

## 概述

本项目使用多种安全工具进行自动化安全测试，确保代码质量和依赖安全。

## 工具清单

| 工具 | 类型 | 用途 |
|------|------|------|
| Bandit | SAST | Python 代码静态安全分析 |
| Safety | SCA | Python 依赖包漏洞扫描 |

## 目录结构

```
backend/
├── security/
│   ├── README.md          # 本文档
│   ├── bandit.yaml        # Bandit 扫描配置
│   └── safety-policy.yml  # Safety 依赖检查策略
├── services/security/
│   ├── __init__.py
│   └── vulnerability_report.py  # 漏洞报告生成器
├── scripts/
│   └── run_security_scan.ps1    # 本地扫描脚本
├── .bandit                # Bandit 忽略配置
└── tests/
    └── test_vulnerability_report.py  # 报告生成器单元测试
```

## CI/CD 集成

安全扫描已集成到 GitHub Actions 工作流中，配置文件位于：
`.github/workflows/security-scan.yml`

### 触发条件

- **Push 事件**: 推送到 `main` 或 `master` 分支时
- **PR 事件**: 向 `main` 或 `master` 分支提交 Pull Request 时
- **路径过滤**: 仅当 `backend/**` 或工作流文件本身变更时触发

### PR 检查规则

- **失败条件**: 发现 1 个或以上严重(Critical)或高危(High)漏洞
- **PR 评论**: 自动在 PR 中添加安全扫描结果评论
- **安全评分**: 0-100 分，根据漏洞数量和级别计算

## 本地运行

### 前置条件

```bash
pip install bandit safety
```

### 使用 PowerShell 脚本（Windows）

```powershell
# 完整扫描
.\scripts\run_security_scan.ps1

# 只运行 Bandit
.\scripts\run_security_scan.ps1 -SkipSafety

# 只运行 Safety
.\scripts\run_security_scan.ps1 -SkipBandit

# 指定输出目录
.\scripts\run_security_scan.ps1 -OutputDir my-reports
```

### 手动运行 Bandit

```bash
# 基本扫描
bandit -r backend/

# 使用配置文件
bandit -r backend/ -c backend/security/bandit.yaml

# 输出 JSON 格式
bandit -r backend/ -f json -o bandit-results.json
```

### 手动运行 Safety

```bash
# 检查 requirements.txt
safety check --file backend/requirements.txt

# JSON 输出
safety check --file backend/requirements.txt --json --output safety-results.json

# 使用策略文件
safety check --file backend/requirements.txt --policy-file backend/security/safety-policy.yml
```

## 安全评分规则

安全评分基于漏洞数量和严重级别计算（满分 100 分）：

| 严重级别 | 扣分/每个 |
|---------|----------|
| Critical | 25 分 |
| High | 10 分 |
| Medium | 3 分 |
| Low | 1 分 |

等级划分：
- 🟢 **优秀**: 90-100 分
- 🟡 **良好**: 70-89 分
- 🔴 **需改进**: 0-69 分

## 漏洞级别定义

### Critical (严重)
- 远程代码执行 (RCE)
- SQL 注入
- 身份认证绕过
- 敏感数据明文存储

### High (高危)
- 命令注入
- 路径遍历
- XXE 攻击
- 不安全的反序列化

### Medium (中危)
- 弱密码算法
- 缺少 CSRF 保护
- 信息泄露
- 不安全的 cookie 配置

### Low (低危)
- 代码风格问题
- 最佳实践建议
- 调试代码残留

## 配置文件说明

### bandit.yaml

Bandit 扫描配置文件，主要配置：
- `exclude_dirs`: 排除扫描的目录
- `skips`: 跳过的检查规则
- `tests`: 启用的检查规则
- `severity`: 报告的严重级别
- `confidence`: 报告的置信度级别

### safety-policy.yml

Safety 依赖检查策略文件，主要配置：
- `ignore-vulnerabilities`: 忽略的漏洞 ID 列表
- `ignore-cvss-severity-below`: 忽略低于指定级别的漏洞
- `dependency-groups`: 依赖分组配置

## 报告格式

### JSON 报告

包含完整的扫描结果数据结构：
- `generated_at`: 生成时间
- `bandit_findings`: Bandit 扫描发现
- `safety_findings`: Safety 扫描发现
- `summary`: 漏洞统计摘要
- `security_score`: 安全评分
- `previous_summary`: 上次扫描结果（用于对比）
- `trend`: 趋势变化数据

### HTML 报告

可视化的 HTML 报告，包含：
- 安全评分仪表盘
- 漏洞统计卡片
- 趋势对比图表
- 详细的漏洞列表

## 误报处理

如果确认扫描结果为误报，可以通过以下方式排除：

### Bandit 误报排除

1. 在代码行添加注释: `# nosec`
2. 在 `bandit.yaml` 的 `skips` 中添加规则 ID
3. 在 `.bandit` 文件中配置排除项

### Safety 误报排除

在 `safety-policy.yml` 的 `ignore-vulnerabilities` 中添加漏洞 ID，并注明原因和过期时间。

## 最佳实践

1. **定期运行**: 每次提交代码前本地运行扫描
2. **及时修复**: 优先修复 Critical 和 High 级别的漏洞
3. **持续监控**: 关注依赖包的安全更新
4. **文档记录**: 所有忽略的漏洞都需要记录原因
5. **定期审查**: 每季度审查一次安全策略和忽略列表

## 相关链接

- [Bandit 官方文档](https://bandit.readthedocs.io/)
- [Safety 官方文档](https://pyup.io/safety/)
- [OWASP Top 10](https://owasp.org/www-project-top-ten/)
