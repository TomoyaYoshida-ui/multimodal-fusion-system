# MemPalace 集成指南

## 概述

本文档说明如何在当前后端服务中集成 MemPalace，覆盖从安装初始化到采集、检索、MCP 接入以及 Hook 安全治理的完整流程。  
文档中的接口示例默认基于本项目后端地址 `http://localhost:8000`，API 前缀为 `/api/v1`。

## 目录

1. [安装与初始化](#安装与初始化)
2. [MemPalace CLI 快速命令](#mempalace-cli-快速命令)
3. [采集流程](#采集流程)
4. [检索流程](#检索流程)
5. [projects/convos 组织建议](#projectsconvos-组织建议)
6. [wing-room 端到端示例](#wing-room-端到端示例)
7. [MCP 集成](#mcp-集成)
8. [Hook 安全](#hook-安全)
9. [决策回溯模板](#决策回溯模板)
10. [联调检查清单](#联调检查清单)

---

## 安装与初始化

### 1) 安装依赖

在项目根目录完成基础依赖安装：

```bash
cd backend
pip install -r requirements.txt
```

### 2) 初始化运行环境

建议在启动前准备以下环境变量：

```bash
APP_ENV=dev
DEBUG=true
API_PREFIX=/api/v1

# 嵌入与模型能力
OPENAI_API_KEY=your-openai-key
QWEN_AUDIO_API_KEY=your-qwen-audio-key
QWEN_VL_API_KEY=your-qwen-vl-key
GLM4V_API_KEY=your-glm4v-key

# 存储与数据库
DATABASE_URL=sqlite+aiosqlite:///./data/multimodal.db
CHROMA_PERSIST_DIRECTORY=./data/chroma
```

### 3) 启动后端服务

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

服务启动后会自动执行数据库初始化与检索预热，可通过健康检查确认状态：

```bash
curl http://localhost:8000/health
```

---

## MemPalace CLI 快速命令

以下命令用于对齐 MemPalace 侧常用工作流，建议统一在 `backend` 目录执行。

### 1) 初始化工作区：`mempalace init`

```bash
mempalace init --workspace ./mem-workspace --profile dev
```

建议输出结果包含：
- `workspace_path`：初始化目录
- `profile`：运行配置
- `config_version`：配置版本

### 2) 采集数据：`mempalace mine`

```bash
mempalace mine --source ./datasets --database-id demo_kb --user-id mem_user_001
```

建议能力映射：
- 文件识别与批量入队
- 自动触发 `/api/v1/files/upload`
- 记录 `file_id/task_id` 以供补偿重试

### 3) 语义检索：`mempalace search`

```bash
mempalace search --database-id demo_kb --query "请总结核心结论" --top-k 5
```

建议能力映射：
- 主查 `/api/v1/search`
- 可选降级 `/api/v1/search/images`
- 统一返回召回片段、得分、来源元数据

### 4) 会话唤醒：`mempalace wake-up`

```bash
mempalace wake-up --session-id conv_20260411_001 --database-id demo_kb
```

建议用于：
- 加载最近对话上下文
- 回放上次检索结果摘要
- 进入低延迟预热状态

### 5) MCP 入口：`mempalace mcp`

```bash
mempalace mcp --mode server --transport stdio --port 8765
```

建议最小参数基线：
- `mode`：`server` 或 `client`
- `transport`：`stdio`、`http`
- `tool-whitelist`：仅允许已审批工具
- `audit-enabled`：默认开启审计

---

## 采集流程

MemPalace 采集侧建议按“入库 -> 任务处理 -> 状态轮询”三段式接入。

### 1) 上传资源

文本、音频、视频等内容统一走文件上传接口，触发后台处理：

```bash
curl -X POST "http://localhost:8000/api/v1/files/upload" \
  -F "database_id=demo_kb" \
  -F "user_id=mem_user_001" \
  -F "file=@./sample.pdf"
```

返回字段重点关注：
- `file_id`：资源主键
- `task_id`：异步处理任务 ID
- `status`：初始状态

### 2) 跟踪处理状态

上传后轮询任务状态，直到处理完成：

```bash
curl "http://localhost:8000/api/v1/tasks/{task_id}"
```

建议策略：
- 首次轮询间隔 2 秒
- 稳态轮询间隔 5~10 秒
- 超时后标记为失败并写入重试队列

### 3) 采集补偿

当出现失败任务时，建议按以下顺序补偿：
1. 记录失败原因和输入元数据
2. 基于 `file_id` 做幂等重试
3. 超过重试阈值后转人工审查

---

## 检索流程

MemPalace 检索侧建议区分“通用语义检索”和“图片检索”。

### 1) 语义检索

```bash
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "请总结文档中的关键观点",
    "database_id": "demo_kb",
    "top_k": 5
  }'
```

结果字段重点：
- `results[].content`：召回片段
- `results[].score`：相关性分值
- `results[].file_metadata`：文件名称与类型
- `results[].start_time/end_time`：音视频时间范围

### 2) 图片检索

```bash
curl -X POST "http://localhost:8000/api/v1/search/images" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "查找流程图截图",
    "database_id": "demo_kb",
    "top_k": 5
  }'
```

### 3) 检索质量建议

- 统一查询改写策略，减少口语化噪声
- 优先传递业务关键词与实体名
- 对低分结果设置阈值，避免误召回
- 对时间片段结果启用二次重排

---

## projects/convos 组织建议

建议将 MemPalace 工作区的长期资产与会话资产分层管理：

```text
mem-workspace/
  projects/
    wing-room/
      data/
      indexes/
      snapshots/
  convos/
    conv_20260411_001/
      context.json
      retrieval_log.json
      decisions.md
```

治理建议：
- `projects/` 按业务域沉淀知识库与索引快照
- `convos/` 按会话沉淀上下文、检索证据与决策记录
- 会话归档后仅保留必要字段，避免敏感信息长期驻留
- 对 `projects/*/snapshots` 增加版本号，支持快速回滚

---

## wing-room 端到端示例

以 `wing-room` 项目为例，一次“采集 -> 检索 -> MCP 暴露”的最小流程如下：

### 1) 初始化项目

```bash
mempalace init --workspace ./mem-workspace --profile dev
```

### 2) 采集 wing-room 数据

```bash
mempalace mine --source ./wing-room/raw --database-id wing_room_kb --user-id pm_wing
```

### 3) 在会话中检索

```bash
mempalace search --database-id wing_room_kb --query "翼房项目预算变更原因" --top-k 5
```

### 4) 唤醒会话继续追问

```bash
mempalace wake-up --session-id wing_room_conv_001 --database-id wing_room_kb
```

### 5) 通过 MCP 对外提供工具

```bash
mempalace mcp --mode server --transport stdio --tool-whitelist mem.search.semantic,mem.collect.upload
```

---

## MCP 集成

MemPalace 通过 MCP 适配层对接本系统时，建议将能力拆分为三个工具面向：

1. 采集工具：封装上传与任务查询
2. 检索工具：封装语义检索与图片检索
3. 管理工具：封装文件元数据查询与删除

### 推荐能力映射

- `mem.collect.upload` -> `POST /api/v1/files/upload`
- `mem.collect.task_status` -> `GET /api/v1/tasks/{task_id}`
- `mem.search.semantic` -> `POST /api/v1/search`
- `mem.search.image` -> `POST /api/v1/search/images`
- `mem.file.get` -> `GET /api/v1/files/{file_id}`
- `mem.file.delete` -> `DELETE /api/v1/files/{file_id}`

### MCP 接入约束

- 仅开放白名单工具名，不透出内部调试端点
- 工具参数做强校验，禁止任意透传
- 对外返回统一结构，隐藏内部堆栈信息
- 增加调用审计字段：`request_id`、`operator`、`tool_name`

### MCP 排障手册

常见问题建议按“连通性 -> 参数 -> 权限 -> 依赖”顺序排查：

1. 进程与传输层
   - `mempalace mcp` 进程是否存活
   - `stdio/http` 传输模式是否和客户端一致
   - 端口占用、反向代理与超时设置是否正确
2. 工具注册与参数
   - 工具名是否命中白名单
   - 必填参数是否缺失，参数类型是否匹配
   - `database_id`、`task_id`、`file_id` 是否有效
3. 权限与审计
   - 操作角色是否具备对应工具权限
   - 审计日志是否记录 `request_id/tool_name/error_code`
   - 是否触发限流或风控策略
4. 下游依赖
   - `/api/v1/search`、`/api/v1/files/upload` 是否可达
   - 向量库、数据库、模型服务是否健康
   - 是否存在冷启动导致的瞬时超时

建议保留以下最小诊断包用于复盘：
- MCP 请求体与响应体（脱敏后）
- 对应后端请求日志（带 `request_id`）
- 工具白名单快照与发布时间
- 失败窗口期依赖健康状态

---

## Hook 安全

Hook 用于在采集前后、检索前后插入扩展逻辑时，必须遵守最小权限与最小暴露原则。

### 风险面

- 输入注入：Hook 接收到未清洗参数后执行危险操作
- 数据泄露：Hook 打印或转发敏感字段
- 权限越界：低权限调用触发高危 Hook
- 链路失控：Hook 异常导致主流程中断

### 安全基线

1. 参数校验：所有 Hook 入参做类型、长度、枚举和值域校验
2. 权限隔离：按角色与工具维度控制 Hook 可执行范围
3. 敏感脱敏：日志中屏蔽密钥、Token、个人隐私信息
4. 超时熔断：设置执行超时与失败降级策略
5. 幂等保护：同一事件重复触发时保持结果一致
6. 审计追踪：记录触发时间、来源、执行结果和错误码

### 推荐落地策略

- 默认禁用高风险 Hook，按需逐项开启
- 非核心 Hook 失败不阻断主链路
- 所有 Hook 配置变更走审批和发布流程
- 生产环境开启完整审计并定期复盘异常调用

### Hook 白名单策略

建议采用“事件白名单 + 动作白名单 + 环境白名单”三层控制：

1. 事件白名单
   - 仅允许 `pre_collect`、`post_collect`、`pre_search`、`post_search`
   - 禁止未登记事件动态注入 Hook
2. 动作白名单
   - 仅允许只读查询、标签补全、脱敏处理等低风险动作
   - 默认禁止外部网络写入、系统命令执行、任意文件写入
3. 环境白名单
   - 开发环境可放宽用于联调
   - 预发与生产环境仅允许审批通过的 Hook 版本

策略执行建议：
- 白名单配置与代码版本绑定，禁止运行时漂移
- 每次发布自动生成白名单差异报告
- 命中拒绝策略时返回标准错误码并保留审计证据

---

## 决策回溯模板

建议每个重要会话或上线变更都沉淀一份回溯记录，便于后续复盘与追责。

```markdown
# 决策回溯记录

## 基本信息
- 回溯ID：
- 项目：
- 会话ID：
- 记录时间：
- 记录人：

## 决策上下文
- 触发问题：
- 输入证据：
- 影响范围：

## 备选方案
1) 方案A：
2) 方案B：
3) 方案C：

## 结论与理由
- 选定方案：
- 决策理由：
- 放弃理由：

## 执行与结果
- 执行动作：
- 结果摘要：
- 偏差说明：

## 后续动作
- 待办事项：
- 风险跟踪：
- 复盘日期：
```

---

## 联调检查清单

- 后端健康检查 `GET /health` 返回 `healthy`
- 文件上传后可获得 `file_id` 与 `task_id`
- 任务状态可从 `pending/processing` 进入 `completed`
- 语义检索与图片检索都能返回有效结果
- `mempalace init/mine/search/wake-up/mcp` 命令可按预期执行
- `projects/` 与 `convos/` 目录有清晰边界与归档策略
- MCP 工具调用参数均通过校验
- MCP 异常可按排障手册快速定位
- Hook 执行日志无敏感信息泄露
- Hook 白名单策略生效且有审计记录

完成以上检查后，可将 MemPalace 接入切换到生产流量灰度阶段。
