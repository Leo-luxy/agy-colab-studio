---
name: colab-studio-operator
description: 通过 Colab Studio MCP 工具安全调度官方 Google Colab GPU/TPU 实例，监控显卡显存与利用率、传输文件、异步执行训练任务并同步刷新右侧监控看板。
---

# Colab Studio 操作指南

本技能用于指导 Agent 通过 `colab_studio` MCP Server 合规使用官方 `google-colab-cli`（不经过终端沙盒代理，且严格遵循先问后开与用完停机原则）。

## 标准工作流

1. **打开监控看板与预检（Preflight）**
   - 调用 `colab_open_dashboard` 在右侧栏显示 Colab Studio 监控面板。
   - 调用 `colab_preflight` 读取当前 CU 余额、现有活跃实例及可用加速器（T4/L4/G4/A100/H100/TPU）。如果准备申请实例，传入 `proposedRequest`（如 `accelerator`, `reason`, `estimatedHours`），看板会高亮展示待批申请摘要。
   - 若尚未得到用户同意，**停止在预检阶段**，向用户汇报评估结果与预计开销并等待确认。

2. **本地小样本冒烟**
   - 上云前先在本地确认脚本语法、路径与小样本逻辑通过，避免浪费云端计算单元。

3. **创建实例（已获用户确认后）**
   - 调用 `colab_session_new` 并务必指定清晰的 `sessionName`（例如 `train-lora`），可选 `gpu` / `tpu` / `highMem`。

4. **上传数据与代码**
   - 使用 `colab_upload` 上传本地文件到 `/content/...`（传输进度与文件体积会自动写入看板传输队列）。
   - 使用 `colab_ls` 检查远端目录状态。

5. **执行与显卡状态监控**
   - 短脚本或交互片段使用 `colab_exec`（内置内核状态持久化，默认目录 `/content`）。
   - 长时间训练/推理使用 `colab_job_start` 在后台异步启动，定期用 `colab_job_status` 拉取解析后的训练进度（Epoch / Step / % / Loss）与尾部日志。
   - 使用 `colab_gpu_status` 实时采集显卡显存（VRAM）占用、GPU 核心利用率、显存带宽利用率、温度、功耗、GPU 进程以及系统 RAM / 磁盘状态。

6. **拉回产物与销毁停机**
   - 训练或计算完成后，先用 `colab_download` 将结果文件拉回本地工作区。
   - 确认全部产物就绪后，立即调用 `colab_session_stop` 释放实例，确保不再扣费。
