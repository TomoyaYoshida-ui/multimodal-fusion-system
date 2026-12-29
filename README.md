# Multimodal Fusion System（多模态融合分析系统）

面向文档、音频与视频等多源异构资料的端到端智能检索与问答平台，覆盖**文件管理、语义检索、智能问答、知识图谱与异步任务状态追踪**五大核心模块。

## 核心特性

- **多模态统一解析与入库**：支持文档（PDF / DOCX / XLSX / Markdown / 图片）、音频（MP3 / WAV / M4A / FLAC 等）与视频（MP4 / MOV / MKV 等）的上传、异步解析、动态分块（Dynamic Chunking）与 Index-First 批量入库；支持语音识别（ASR）、说话人分离、字幕提取与关键帧视觉理解。
- **混合检索与重排**：基于 `BGE-M3` 向量化与 `ChromaDB`（HNSW 索引）实现语义与时间段/模态过滤检索，结合知识图谱检索（Neo4j / 内存图）与 `BGE-Reranker-v2-M3` 重排，并支持通过复杂度评估与意图路由在直连 RAG 与 Agent 多步推理间自适应切换。
- **低延迟缓存与流式输出**：设计问题级 QA 缓存与向量双层缓存（diskcache / Redis），支持 SSE 流式输出与 Agent 思考过程事件推送，并构建统一记忆池（短期会话、文档、长期记忆与外部检索融合）及可选的 MemPalace / Zhuai 外部论文检索集成。
- **全栈交互工作台**：前端基于 React 18、TypeScript、Vite、Tailwind CSS 构建，集成 3D 知识图谱可视化（`react-force-graph-3d` / Three.js）、图表分析（Recharts）与多轮问答界面。

## 技术栈

| 层级 | 技术选型 |
| --- | --- |
| **后端** | Python、FastAPI、Uvicorn、SQLAlchemy（SQLite / MySQL）、ChromaDB、Neo4j、MinIO |
| **AI 与多模态** | DeepSeek / Qwen / OpenAI 兼容 API、BGE-M3、BGE-Reranker-v2-M3、PaddleOCR、FFmpeg、OpenCV |
| **前端** | React 18、TypeScript、Vite、Tailwind CSS、React Router、Three.js（`react-force-graph-3d`）、Recharts |
| **质量与监控** | pytest（90+ 测试文件）、Hypothesis 属性测试、mypy、Prometheus Metrics |

## 项目结构

```text
.
├── backend/                # FastAPI 后端服务
│   ├── api/                # RESTful API 路由与中间件
│   ├── config/             # 基于 pydantic-settings 的环境变量配置
│   ├── services/           # 文档/音视频解析、向量检索、知识图谱、QA、缓存与记忆池服务
│   ├── storage/            # ChromaDB / SQLite / MySQL / Neo4j / MinIO 存储适配
│   ├── eval/               # 问答质量评估与权重校准脚本
│   ├── docs/               # API 文档、部署指南、用户指南与架构设计文档
│   └── tests/              # 单元测试与集成测试
├── frontend/               # React + TypeScript + Vite 前端工作台
└── .env.example            # 环境变量配置模板（请复制为 .env 后填写密钥）
```

## 快速开始

### 1. 配置环境变量

复制配置模板并填写你的 API Key 与服务地址（`.env` 已被 `.gitignore` 忽略，不会提交到版本库）：

```bash
cp .env.example .env
```

### 2. 启动后端服务

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. 启动前端服务

```bash
cd frontend
npm install
npm run dev
```

### 4. 可选外部集成

- **Zhuai 学术论文检索**：如需启用外部论文检索，可在项目根目录克隆 [Zhuai](https://github.com/cycleuser/Zhuai) 并在 `.env` 中配置 `ZHUAI_ENABLED=true`。
- **MemPalace 记忆模块**：参考 [MemPalace 集成指南](backend/docs/MemPalace集成指南.md) 配置 `MEMPALACE_ENABLED=true`。

## 文档索引

- [API 文档](backend/docs/API文档.md) / [API Documentation (EN)](backend/docs/API_DOCUMENTATION.md)
- [部署指南](backend/docs/部署指南.md) / [Deployment Guide (EN)](backend/docs/DEPLOYMENT_GUIDE.md)
- [用户指南](backend/docs/用户指南.md) / [User Guide (EN)](backend/docs/USER_GUIDE.md)
- [MemPalace 集成指南](backend/docs/MemPalace集成指南.md)
- [安全扫描说明](backend/security/README.md)
