# Colab Studio 运行规范

- 调用 Google Colab 时，**优先使用 `colab_studio` MCP 工具**（`colab_preflight`、`colab_session_new`、`colab_gpu_status`、`colab_upload`、`colab_download`、`colab_exec`、`colab_job_start`、`colab_job_status`、`colab_session_stop`、`colab_open_dashboard`），避免在内置终端中直接运行 `colab` 命令而受本地终端代理拦截 WebSocket（`403`）。
- 严格执行**先问后开**原则：
  1. 准备申请云端算力前，必须先调用 `colab_preflight` 查询计算单元（CU）余额、耗速与可用卡型，并在可传入 `proposedRequest` 参数时在看板中标出拟申请卡型与用途。
  2. 先在本地完成小样本代码或冒烟测试，再向用户说明需要上云的原因、推荐卡型（本机 M5 Max 128 GB 通常跳过 T4；轻中载/CUDA 兼容优先 L4；重度训练优先 A100 或配额支持时选 G4）、预计耗时与大约 CU 消耗。
  3. 仅在得到用户明确同意后，才能调用 `colab_session_new` 创建实例。
- 运行中及时调用 `colab_open_dashboard` 刷新右侧看板，长训练使用 `colab_job_start` + `colab_job_status` 异步跟踪，并按需调用 `colab_gpu_status` 采集显存与 GPU 利用率。
- 任务结束后必须先通过 `colab_download` 将模型权重、日志或图表拉回本地工作区，再调用 `colab_session_stop` 销毁实例停止计费。
