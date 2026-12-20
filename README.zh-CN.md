<div align="center">

<img src="docs/images/banner.svg" alt="Colab Studio for Antigravity" width="100%" />

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Antigravity-2.0%2B-0ea5e9.svg" alt="Antigravity 2.0+" />
  <img src="https://img.shields.io/badge/MCP%20App-零运行时依赖-f97316.svg" alt="MCP App Zero Runtime Deps" />
  <img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-64748b.svg" alt="Cross Platform" />
  <a href="https://www.agensi.io/r/LEOLU?to=/skills/cloud-gpu-training-conductor-preflight-vram-teardown&utm_source=github"><img src="https://img.shields.io/badge/Agensi-跨%20Agent%20通用%20SKILL.md-7c3aed.svg" alt="Agensi 跨 Agent 通用 SKILL.md" /></a>
</p>

<p>
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

</div>

**Colab Studio** 是一款专为 **Google Antigravity 2.0** 打造的原生 **MCP App** 插件：以完全合规的方式封装 Google 官方 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)，彻底绕开 Antigravity 终端代理导致的 WebSocket `403` 握手拦截问题（无需禁用 `scientific-literature` 等其他插件），并在右侧辅助面板提供显卡显存监控与算力全流程控制台。

> **使用 Claude Code、Cursor、Codex CLI、Copilot 或 Gemini CLI？** 可在 Agensi 获取跨 20+ 智能体通用的独立 `SKILL.md` 版本（**Cloud GPU Training Conductor: Preflight, VRAM & Teardown**）：**[直达该技能](https://www.agensi.io/r/LEOLU?to=/skills/cloud-gpu-training-conductor-preflight-vram-teardown&utm_source=github)** · **[全部技能商店 (agensi.io/r/LEOLU)](https://www.agensi.io/r/LEOLU?to=/creators/leo-lu&utm_source=github)**

---

## 侧边栏实景预览

<div align="center">

**亮色模式 · CU 配额总览、运行态动态流光与 7 阶段算力生命周期**
<img src="docs/images/overview-light.png" alt="Colab Studio 配额概览与生命周期" width="820" />

**亮色模式 · L4 GPU 显存实时遥测、内存磁盘与显存进程表**
<img src="docs/images/gpu-telemetry-light.png" alt="Colab Studio L4 GPU 与显存监控" width="820" />

**暗色模式 · 后台训练进度追踪与深色终端实时日志**
<img src="docs/images/console-dark.png" alt="Colab Studio 暗色训练终端控制台" width="820" />

</div>

---

## 核心功能

- **彻底绕开终端代理 WebSocket `403`**：作为独立 stdio MCP Server 运行，不走沙盒终端代理链路，与其他插件和平共存。
- **先问后开审批护栏**：通过 `colab_preflight` 静默读取计算单元（`CU`）余额、实时耗速（`CU/h`）与可用加速器（`T4`、`L4`、`G4`、`A100`、`H100`、`V5E1`、`V6E1`），支持将 Agent 拟申请显卡摘要高亮展示在看板，待用户确认后再创建实例。
- **三层渐进式显卡与显存监控（`colab_gpu_status`）**：
  1. **REST 无阻塞探测**：优先查询运行时 `/api/resources` 与 `/api/kernels`；
  2. **SSH 并发探测**：存在 `id_ed25519` / `id_ecdsa` 时，即使训练占满内核也能通过官方 `colab ssh` 并发采集 `nvidia-smi`；
  3. **内核空闲兜底**：内核空闲时执行轻量只读探针采集。
  - 直观呈现：**VRAM 显存占用进度条、GPU 核心利用率、显存带宽利用率、核心温度、功耗、显存占用进程表、系统 RAM 与 `/content` 磁盘**。
- **运行态动态流光特效**：仅在实际执行任务、文件传输或实例 `BUSY` 时激活液态旋转流光描边与进度条扫光动画，空闲时自动恢复克制静谧态。
- **文件传输、异步训练与一键紧急停机**：全程追踪上传/下载队列（下载产物支持一键在面板打开），异步长训练自动提取 `Epoch / Step / % / Loss` 与尾部日志（支持一键将报错上下文回传给 Agent 排查），并提供带二次确认的一键停机释放按钮。

---

## 安装指南

### 1. 前置条件

在系统终端安装并完成官方 `google-colab-cli` 授权：

```bash
uv tool install google-colab-cli
colab usage
```

### 2. 克隆到 Antigravity 插件目录

仓库已内置自包含构建产物（`dist/server.cjs` 与 `dist/app.html`），零 `node_modules` 依赖，克隆即用：

```bash
git clone https://github.com/Leo-luxy/agy-colab-studio.git ~/.gemini/config/plugins/colab-studio
```

前往 Antigravity 的 **Customizations → Plugins** 启用 `Colab Studio`，即可在右侧辅助面板 **`+`** 菜单打开。

---

## 开发与测试

```bash
npm install
npm run build
npm test
python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
