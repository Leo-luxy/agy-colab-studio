<div align="center">

<img src="docs/images/banner.svg" alt="Colab Studio for Antigravity" width="100%" />

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Antigravity-2.0%2B-0ea5e9.svg" alt="Antigravity 2.0+" />
  <img src="https://img.shields.io/badge/MCP%20App-Zero%20Runtime%20Deps-f97316.svg" alt="MCP App Zero Runtime Deps" />
  <img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-64748b.svg" alt="Cross Platform" />
  <a href="https://www.agensi.io/r/LEOLU?to=/skills/cloud-gpu-training-conductor-preflight-vram-teardown&utm_source=github"><img src="https://img.shields.io/badge/Agensi-Cross--Agent%20SKILL.md-7c3aed.svg" alt="Agensi Cross-Agent SKILL.md" /></a>
</p>

<p>
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

</div>

**Colab Studio** is an official-policy-compliant **Google Antigravity 2.0 MCP App** plugin that wraps [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) into a standalone stdio MCP server and interactive Auxiliary Pane console — bypassing Antigravity's terminal WebSocket `403` proxy restrictions without disabling any other plugins.

> **Using Claude Code, Cursor, Codex CLI, Copilot, or Gemini CLI?** Get the standalone cross-agent `SKILL.md` edition (**Cloud GPU Training Conductor: Preflight, VRAM & Teardown**) on Agensi: **[Install Skill](https://www.agensi.io/r/LEOLU?to=/skills/cloud-gpu-training-conductor-preflight-vram-teardown&utm_source=github)** · **[All Skills (agensi.io/r/LEOLU)](https://www.agensi.io/r/LEOLU?to=/creators/leo-lu&utm_source=github)**

---

## Sidebar Preview

<div align="center">

**Light Mode · Quota Overview, Working Glow & 7-Stage Compute Lifecycle**
<img src="docs/images/overview-light.png" alt="Colab Studio Quota Overview & Lifecycle" width="820" />

**Light Mode · Live L4 GPU/VRAM Telemetry, System RAM/Disk & Process Table**
<img src="docs/images/gpu-telemetry-light.png" alt="Colab Studio L4 GPU & VRAM Telemetry" width="820" />

**Dark Mode · Async Training Progress & Live Terminal Logs**
<img src="docs/images/console-dark.png" alt="Colab Studio Dark Training Console" width="820" />

</div>

---

## Key Features

- **Bypasses Terminal WebSocket `403` Cleanly**: Runs `google-colab-cli` inside a dedicated stdio MCP process rather than the sandboxed shell, allowing peaceful coexistence with plugins like `scientific-literature`.
- **Ask-Before-Launch Safeguards**: Built-in `colab_preflight` inspects your Compute Units (`CU`) balance, burn rate (`CU/h`), eligible GPUs/TPUs (`T4`, `L4`, `G4`, `A100`, `H100`, `V5E1`, `V6E1`), and highlights proposed GPU requests on the dashboard for explicit user approval before billing starts.
- **3-Tier Progressive GPU & VRAM Telemetry (`colab_gpu_status`)**:
  1. **REST Probe**: Non-blocking query to `/api/resources` and `/api/kernels`.
  2. **Concurrent SSH Probe**: Uses `colab ssh` (with `id_ed25519` / `id_ecdsa`) to capture `nvidia-smi` metrics even while a training job keeps the Jupyter kernel `BUSY`.
  3. **Idle Kernel Fallback**: Lightweight read-only Python probe when the kernel is `IDLE`.
  - Displays VRAM bar, GPU & memory utilization, temperature, power draw, compute processes, system RAM, and `/content` disk usage.
- **6-Stage Compute Lifecycle & Dynamic Working Glow**: Automatically lights up a rotating liquid-glow border and shimmer progress bars only while sessions are busy, files are transferring, or jobs are running.
- **File Transfers, Async Logs & 1-Click Stop**: Track uploads/downloads, stream background training logs with automatic `Epoch / Step / % / Loss` parsing, send error tails back to the agent via `updateModelContext()`, and stop billable VMs with two-step confirmation.

---

## Installation

### 1. Prerequisites

Install and authenticate the official `google-colab-cli` once in your terminal:

```bash
uv tool install google-colab-cli
colab usage
```

### 2. Clone into Antigravity Plugins Directory

Pre-built self-contained bundles (`dist/server.cjs` and `dist/app.html`) are committed for zero-dependency deployment:

```bash
git clone https://github.com/Leo-luxy/agy-colab-studio.git ~/.gemini/config/plugins/colab-studio
```

Enable **`Colab Studio`** under **Customizations → Plugins**, then open **Colab Studio** from the Auxiliary Pane **`+`** menu.

---

## Development & Testing

```bash
npm install
npm run build
npm test
python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## License

Released under the [MIT License](LICENSE).
