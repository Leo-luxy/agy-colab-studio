import { execFile, spawn } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { z } from 'zod';
import { StudioStateStore, resolveColabPython, resolveDataDir } from './state.mjs';

const APP_URI = 'ui://colab-studio/app.html';
const MIME_TYPE = 'text/html;profile=mcp-app';

function getRootDir() {
  if (typeof __dirname !== 'undefined') {
    return resolve(__dirname, '..');
  }
  return resolve(dirname(fileURLToPath(import.meta.url)), '..');
}

function getWorkerPath() {
  return join(getRootDir(), 'scripts', 'colab_worker.py');
}

function getAppHtmlPath() {
  if (process.env.COLAB_STUDIO_APP_HTML?.trim()) {
    return resolve(process.env.COLAB_STUDIO_APP_HTML.trim());
  }
  return join(getRootDir(), 'dist', 'app.html');
}

function runWorker(args, timeoutMs = 120000) {
  return new Promise((resolvePromise) => {
    const py = resolveColabPython();
    if (!py) {
      resolvePromise({
        ok: false,
        code: 'cli_not_installed',
        error: '未在本机检测到 google-colab-cli，请确认已安装 `uv tool install google-colab-cli` 并运行过 `colab usage`。',
      });
      return;
    }
    const workerPath = getWorkerPath();
    if (!existsSync(workerPath)) {
      resolvePromise({
        ok: false,
        code: 'worker_missing',
        error: `找不到工作脚本：${workerPath}`,
      });
      return;
    }

    execFile(
      py,
      [workerPath, ...args],
      {
        encoding: 'utf-8',
        timeout: timeoutMs,
        maxBuffer: 4 * 1024 * 1024,
      },
      (err, stdout, stderr) => {
        const trimmed = (stdout || '').trim();
        if (!trimmed) {
          resolvePromise({
            ok: false,
            code: 'worker_no_output',
            error: (stderr || err?.message || 'Colab worker 执行无输出').trim(),
          });
          return;
        }
        const lastLine = trimmed.split(/\r?\n/).pop() || trimmed;
        try {
          resolvePromise(JSON.parse(lastLine));
        } catch (parseErr) {
          resolvePromise({
            ok: false,
            code: 'worker_parse_error',
            error: `解析 Colab 输出失败：${parseErr.message}`,
            raw: lastLine.slice(0, 500),
          });
        }
      }
    );
  });
}

function formatSummaryText(snapshot) {
  const acc = snapshot.account;
  if (!acc) {
    return 'Colab Studio 看板已就绪，请先执行预检获取计算单元与实例状态。';
  }
  const sessions = snapshot.sessions || [];
  const sessionLines = sessions.length
    ? sessions
        .map((s) => {
          const gpu = snapshot.gpuMetricsBySession?.[s.name || s.endpoint];
          const vramText =
            gpu?.gpus?.[0] && gpu.gpus[0].memoryTotalMiB
              ? ` · VRAM ${Math.round(gpu.gpus[0].memoryUsedMiB || 0)}/${Math.round(gpu.gpus[0].memoryTotalMiB)} MiB (${gpu.gpus[0].memoryUsedPct ?? '--'}%)`
              : '';
          return `- ${s.name || s.endpoint} [${s.accelerator}/${s.machineShape}] (${s.status}${vramText})`;
        })
        .join('\n')
    : '- 当前无运行中实例';

  return [
    `Colab 账号：${acc.email || '已连接'}`,
    `剩余 CU：${acc.currentBalance.toFixed(2)} | 当前耗速：${acc.consumptionRateHourly.toFixed(2)} CU/h`,
    `可用 GPU：${acc.eligibleGpus.join(', ') || '无'}`,
    `当前阶段：${snapshot.workflowStage}`,
    `活跃实例（${sessions.length}）：\n${sessionLines}`,
  ].join('\n');
}

function jsonText(obj) {
  return JSON.stringify(obj, null, 2);
}

export function createColabStudioServer(dataDir = resolveDataDir()) {
  const store = new StudioStateStore(dataDir);
  const server = new McpServer(
    {
      name: 'colab-studio',
      version: '1.0.0',
    },
    {
      capabilities: {
        resources: {},
        tools: {},
      },
    }
  );

  // 注册前端单文件 MCP App 资源
  server.registerResource(
    'colab-studio-ui',
    APP_URI,
    {
      title: 'Colab Studio 监控看板',
      description: 'Google Colab 算力审批、显卡显存监控、传输与训练日志界面',
      mimeType: MIME_TYPE,
      _meta: {
        ui: {
          prefersBorder: false,
        },
      },
    },
    async () => {
      const htmlPath = getAppHtmlPath();
      const html = existsSync(htmlPath)
        ? readFileSync(htmlPath, 'utf-8')
        : '<!doctype html><html><body><h3>Colab Studio UI 尚未构建，请运行 npm run build。</h3></body></html>';
      return {
        contents: [
          {
            uri: APP_URI,
            mimeType: MIME_TYPE,
            text: html,
            _meta: {
              ui: {
                prefersBorder: false,
              },
            },
          },
        ],
      };
    }
  );

  // 1. 打开/刷新右侧面板（支持空参数 {}，用于 aux_pane 入口与智能体联动刷新）
  server.registerTool(
    'colab_open_dashboard',
    {
      title: '打开 Colab Studio 看板',
      description: '在 Antigravity 右侧辅助面板打开或刷新 Colab Studio 监控看板。支持空参数调用。',
      inputSchema: {
        refresh: z.boolean().optional().describe('是否顺带向 Colab 后端执行一次只读预检刷新'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
        'com.google.antigravity/ui': {
          entrypoints: [
            {
              type: 'aux_pane',
              title: 'Colab Studio',
            },
          ],
        },
      },
    },
    async (args = {}) => {
      if (args?.refresh) {
        const pre = await runWorker(['preflight'], 20000);
        if (pre.ok) {
          store.applyPreflight(pre);
        }
      }
      const snapshot = store.getDashboardSnapshot();
      return {
        content: [{ type: 'text', text: formatSummaryText(snapshot) }],
        structuredContent: snapshot,
      };
    }
  );

  // 2. 算力预检（先问后开核心入口）
  server.registerTool(
    'colab_preflight',
    {
      title: 'Colab 算力预检与申请评估',
      description:
        '只读查询 Colab CU 余额、耗速、可用显卡/TPU 及活跃会话；可选提交拟申请显卡配置（proposedRequest）并在看板标出待确认状态。',
      inputSchema: {
        proposedRequest: z
          .object({
            accelerator: z.string().describe('拟申请的显卡或 TPU，如 L4 / A100 / T4 / CPU'),
            reason: z.string().describe('上云原因与任务说明'),
            estimatedHours: z.number().optional().describe('预计运行时长（小时）'),
            estimatedCuPerHour: z.number().optional().describe('预估每小时 CU 消耗'),
          })
          .optional()
          .describe('拟申请的算力评估摘要（用于先问后开，向用户展示待确认信息）'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async (args = {}) => {
      if (args?.proposedRequest) {
        store.setStage('preflight');
        store.setProposedRequest(args.proposedRequest);
        store.addEvent(
          'preflight',
          `评估申请 ${args.proposedRequest.accelerator}：${args.proposedRequest.reason}`
        );
      }
      const res = await runWorker(['preflight'], 25000);
      if (res.ok) {
        store.applyPreflight(res);
      }
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [
          {
            type: 'text',
            text: res.ok
              ? formatSummaryText(snapshot)
              : `Colab 预检失败：${res.error || '未知错误'}`,
          },
        ],
        structuredContent: {
          ...snapshot,
          lastPreflightResult: res,
        },
      };
    }
  );

  // 3. 创建实例
  server.registerTool(
    'colab_session_new',
    {
      title: '创建 Colab 实例',
      description: '在获得用户明确同意后创建指定名称与硬件配置的 Google Colab 实例。',
      inputSchema: {
        sessionName: z.string().min(1).describe('会话名称，例如 train-lora'),
        gpu: z.enum(['T4', 'L4', 'G4', 'A100', 'H100']).optional().describe('申请的 GPU 型号'),
        tpu: z.enum(['v5e1', 'v6e1']).optional().describe('申请的 TPU 型号'),
        highMem: z.boolean().optional().describe('是否请求 High-RAM 内存规格'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ sessionName, gpu, tpu, highMem }) => {
      store.setStage('provisioning');
      store.addEvent('provision', `正在向 Google Colab 申请实例 '${sessionName}' (${gpu || tpu || 'CPU'})...`);

      const workerArgs = ['session-new', '--session', sessionName];
      if (gpu) workerArgs.push('--gpu', gpu);
      if (tpu) workerArgs.push('--tpu', tpu);
      if (highMem) workerArgs.push('--high-mem');

      const res = await runWorker(workerArgs, 120000);
      if (res.ok) {
        store.setProposedRequest(null);
        store.addEvent('provision_ok', `实例 '${sessionName}' 创建成功 (${res.session?.accelerator || gpu || 'CPU'})`);
        const pre = await runWorker(['preflight'], 20000);
        if (pre.ok) store.applyPreflight(pre);
      } else {
        store.addEvent('provision_err', `实例 '${sessionName}' 创建失败：${res.error}`);
      }
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: jsonText(res) }],
        structuredContent: { ...snapshot, actionResult: res },
      };
    }
  );

  // 4. 列出与同步会话
  server.registerTool(
    'colab_session_list',
    {
      title: '同步 Colab 活跃会话',
      description: '同步远端 Colab assignments、内核运行状态（IDLE/BUSY）及剩余 CU 余额。',
      inputSchema: {},
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async () => {
      const res = await runWorker(['preflight'], 25000);
      if (res.ok) {
        store.applyPreflight(res);
      }
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: res.ok ? formatSummaryText(snapshot) : res.error }],
        structuredContent: snapshot,
      };
    }
  );

  // 5. 采集显卡运行状态与显存占用
  server.registerTool(
    'colab_gpu_status',
    {
      title: '采集 Colab 显卡与显存状态',
      description:
        '采集指定（或唯一活跃）Colab 实例的显卡显存（VRAM）占用、GPU 核心/显存带宽利用率、温度、功耗、占用进程以及系统 RAM 与磁盘空间。',
      inputSchema: {
        sessionName: z.string().optional().describe('目标会话名称或 endpoint，只有一个活跃会话时可省略'),
        allowKernelFallback: z
          .boolean()
          .optional()
          .describe('当 REST 与 SSH 均不可用且内核空闲时，是否允许执行只读 Python 探针采集 nvidia-smi（默认 true）'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ sessionName, allowKernelFallback = true } = {}) => {
      const workerArgs = ['gpu-metrics'];
      if (sessionName) workerArgs.push('--session', sessionName);
      if (allowKernelFallback === false) workerArgs.push('--no-kernel-fallback');

      const res = await runWorker(workerArgs, 30000);
      if (res.ok) {
        store.recordGpuMetrics(res);
      }
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: jsonText(res) }],
        structuredContent: { ...snapshot, gpuMetrics: res },
      };
    }
  );

  // 6. 停止/释放实例
  server.registerTool(
    'colab_session_stop',
    {
      title: '停止 Colab 实例',
      description: '停止并销毁指定或全部 Colab 实例以结束计费。',
      inputSchema: {
        sessionName: z.string().optional().describe('要停止的会话名称或 endpoint'),
        all: z.boolean().optional().describe('为 true 时停止全部活跃实例'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ sessionName, all } = {}) => {
      const workerArgs = ['session-stop'];
      if (all) workerArgs.push('--all');
      else if (sessionName) workerArgs.push('--session', sessionName);

      const res = await runWorker(workerArgs, 45000);
      if (res.ok) {
        store.setStage('released');
        store.addEvent('stop', `已释放 Colab 实例：${(res.stopped || []).join(', ') || '完成'}`);
        const pre = await runWorker(['preflight'], 20000);
        if (pre.ok) store.applyPreflight(pre);
      } else {
        store.addEvent('stop_err', `停机失败：${res.error}`);
      }
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: jsonText(res) }],
        structuredContent: { ...snapshot, actionResult: res },
      };
    }
  );

  // 7. 列出远端文件
  server.registerTool(
    'colab_ls',
    {
      title: '查看远端文件目录',
      description: '列出 Colab 实例上的目录内容（默认 /content）。',
      inputSchema: {
        sessionName: z.string().optional().describe('会话名称'),
        remotePath: z.string().optional().describe('远端目录路径，默认 /content'),
      },
    },
    async ({ sessionName, remotePath = '/content' } = {}) => {
      const args = ['ls', '--path', remotePath];
      if (sessionName) args.push('--session', sessionName);
      const res = await runWorker(args, 30000);
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: jsonText(res) }],
      };
    }
  );

  // 8. 上传文件
  server.registerTool(
    'colab_upload',
    {
      title: '上传本地文件到 Colab',
      description: '将本地文件上传至 Colab 实例，并同步更新看板传输进度列表。',
      inputSchema: {
        localPath: z.string().min(1).describe('本地文件绝对路径'),
        remotePath: z.string().min(1).describe('远端目标路径，如 /content/train.py'),
        sessionName: z.string().optional().describe('会话名称'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ localPath, remotePath, sessionName }) => {
      const tid = `tx_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      store.setStage('transferring');
      store.upsertTransfer({
        id: tid,
        direction: 'upload',
        localPath,
        remotePath,
        sessionName: sessionName || '',
        status: 'running',
        startedAt: new Date().toISOString(),
      });

      const args = ['upload', '--local', localPath, '--remote', remotePath];
      if (sessionName) args.push('--session', sessionName);
      const res = await runWorker(args, 300000);

      store.upsertTransfer({
        id: tid,
        status: res.ok ? 'done' : 'error',
        sizeBytes: res.sizeBytes ?? null,
        elapsedMs: res.elapsedMs ?? null,
        error: res.ok ? null : res.error,
        finishedAt: new Date().toISOString(),
      });
      store.addEvent(
        res.ok ? 'upload_ok' : 'upload_err',
        res.ok ? `上传完成：${localPath} → ${remotePath}` : `上传失败：${res.error}`
      );
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: jsonText(res) }],
        structuredContent: { ...snapshot, actionResult: res },
      };
    }
  );

  // 9. 下载产物
  server.registerTool(
    'colab_download',
    {
      title: '从 Colab 下载文件',
      description: '从 Colab 实例拉取模型权重、结果图表或日志文件到本地，并更新看板传输列表。',
      inputSchema: {
        remotePath: z.string().min(1).describe('远端文件路径，如 /content/output.pt'),
        localPath: z.string().min(1).describe('本地保存绝对路径'),
        sessionName: z.string().optional().describe('会话名称'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ remotePath, localPath, sessionName }) => {
      const tid = `tx_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      store.setStage('downloading');
      store.upsertTransfer({
        id: tid,
        direction: 'download',
        localPath,
        remotePath,
        sessionName: sessionName || '',
        status: 'running',
        startedAt: new Date().toISOString(),
      });

      const args = ['download', '--remote', remotePath, '--local', localPath];
      if (sessionName) args.push('--session', sessionName);
      const res = await runWorker(args, 300000);

      store.upsertTransfer({
        id: tid,
        localPath: res.localPath || localPath,
        status: res.ok ? 'done' : 'error',
        sizeBytes: res.sizeBytes ?? null,
        elapsedMs: res.elapsedMs ?? null,
        error: res.ok ? null : res.error,
        finishedAt: new Date().toISOString(),
      });
      store.addEvent(
        res.ok ? 'download_ok' : 'download_err',
        res.ok ? `下载完成：${remotePath} → ${res.localPath || localPath}` : `下载失败：${res.error}`
      );
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: jsonText(res) }],
        structuredContent: { ...snapshot, actionResult: res },
      };
    }
  );

  // 10. 同步执行代码/脚本
  server.registerTool(
    'colab_exec',
    {
      title: '在 Colab 同步执行代码或脚本',
      description: '在持久化 Jupyter 内核中同步执行 Python 代码或本地脚本文件，并返回输出与退出状态。',
      inputSchema: {
        code: z.string().optional().describe('要执行的 Python 代码'),
        filePath: z.string().optional().describe('要执行的本地 .py 脚本路径'),
        sessionName: z.string().optional().describe('会话名称'),
        timeoutSec: z.number().optional().describe('空闲超时秒数，默认 300'),
        label: z.string().optional().describe('展示在看板上的简短任务名称'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ code, filePath, sessionName, timeoutSec = 300, label }) => {
      if (!code && !filePath) {
        return {
          isError: true,
          content: [{ type: 'text', text: '必须提供 code 或 filePath。' }],
        };
      }
      const jobId = `exec_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      const logPath = join(store.logsDir, `${jobId}.log`);
      store.setStage('running');
      store.upsertJob({
        id: jobId,
        mode: 'sync',
        label: label || filePath || '内联 Python 执行',
        sessionName: sessionName || '',
        status: 'running',
        logPath,
        startedAt: new Date().toISOString(),
      });

      const args = ['exec'];
      if (sessionName) args.push('--session', sessionName);
      if (filePath) args.push('--file', filePath);
      else args.push('--code', code);
      if (timeoutSec) args.push('--timeout', String(timeoutSec));

      const res = await runWorker(args, Math.max(60000, (timeoutSec + 30) * 1000));
      const fullLog = [res.stdout || '', res.stderr ? `\n[STDERR]\n${res.stderr}` : ''].join('');
      writeFileSync(logPath, fullLog, 'utf-8');

      store.upsertJob({
        id: jobId,
        status: res.ok ? 'completed' : 'failed',
        exitCode: res.exitCode ?? (res.ok ? 0 : 1),
        elapsedMs: res.elapsedMs ?? null,
        progressPct: res.progressPct ?? (res.ok ? 100 : null),
        epoch: res.epoch ?? null,
        step: res.step ?? null,
        loss: res.loss ?? null,
        error: res.error ?? null,
        finishedAt: new Date().toISOString(),
      });
      store.addEvent(
        res.ok ? 'exec_ok' : 'exec_err',
        `${label || filePath || '同步执行'} ${res.ok ? '成功' : '失败'}`
      );
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: jsonText(res) }],
        structuredContent: { ...snapshot, execResult: res },
      };
    }
  );

  // 11. 异步长训练启动
  server.registerTool(
    'colab_job_start',
    {
      title: '后台异步启动 Colab 训练任务',
      description: '在后台非阻塞启动长耗时训练脚本，实时落盘日志并自动提取 Epoch/Step/%/Loss 进度到右侧看板。',
      inputSchema: {
        label: z.string().min(1).describe('任务名称，例如 LoRA 微调训练'),
        code: z.string().optional().describe('要执行的 Python 代码'),
        filePath: z.string().optional().describe('要执行的本地脚本路径'),
        sessionName: z.string().optional().describe('目标会话名称'),
        timeoutSec: z.number().optional().describe('空闲超时秒数（<=0 表示无限制）'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ label, code, filePath, sessionName, timeoutSec }) => {
      if (!code && !filePath) {
        return { isError: true, content: [{ type: 'text', text: '必须提供 code 或 filePath。' }] };
      }
      const py = resolveColabPython();
      if (!py) {
        return { isError: true, content: [{ type: 'text', text: '未检测到 google-colab-cli Python 环境。' }] };
      }
      const jobId = `job_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      const logPath = join(store.logsDir, `${jobId}.log`);
      const metaPath = join(store.jobsDir, `${jobId}.meta.json`);
      writeFileSync(logPath, '', 'utf-8');
      writeFileSync(metaPath, JSON.stringify({ status: 'running', updatedAt: new Date().toISOString() }), 'utf-8');

      const args = [getWorkerPath(), 'job-runner', '--log-path', logPath, '--meta-path', metaPath];
      if (sessionName) args.push('--session', sessionName);
      if (filePath) args.push('--file', filePath);
      else args.push('--code', code);
      if (typeof timeoutSec === 'number') args.push('--timeout', String(timeoutSec));

      const child = spawn(py, args, { detached: true, stdio: 'ignore' });
      child.unref();

      store.setStage('running');
      const job = store.upsertJob({
        id: jobId,
        mode: 'async',
        pid: child.pid,
        label,
        sessionName: sessionName || '',
        status: 'running',
        logPath,
        metaPath,
        startedAt: new Date().toISOString(),
      });
      store.addEvent('job_start', `启动后台任务：${label}`);

      const snapshot = store.getDashboardSnapshot();
      return {
        content: [{ type: 'text', text: jsonText({ ok: true, job }) }],
        structuredContent: snapshot,
      };
    }
  );

  // 12. 查询后台任务状态与尾部日志
  server.registerTool(
    'colab_job_status',
    {
      title: '查询后台任务状态与日志',
      description: '读取指定或全部异步任务的最新训练进度与尾部日志输出。',
      inputSchema: {
        jobId: z.string().optional().describe('任务 ID，不填则返回最新任务列表'),
        tailLines: z.number().optional().describe('读取尾部日志行数，默认 60'),
      },
      _meta: {
        ui: {
          resourceUri: APP_URI,
        },
      },
    },
    async ({ jobId, tailLines = 60 } = {}) => {
      const snapshot = store.getDashboardSnapshot();
      const targetJob = jobId
        ? (snapshot.jobs || []).find((j) => j.id === jobId)
        : (snapshot.jobs || [])[0];
      const tail = targetJob ? store.readJobTail(targetJob.id, tailLines) : null;
      return {
        content: [
          {
            type: 'text',
            text: jsonText({
              job: targetJob || null,
              tailText: tail?.text || '',
            }),
          },
        ],
        structuredContent: {
          ...snapshot,
          activeJobLog: tail,
        },
      };
    }
  );

  // ================= App-only 交互工具（仅前端看板可调用，对模型隐藏） =================

  server.registerTool(
    'app_get_state',
    {
      title: '读取看板完整状态',
      inputSchema: {},
      _meta: { ui: { visibility: ['app'] } },
    },
    async () => {
      const snapshot = store.getDashboardSnapshot();
      return {
        content: [{ type: 'text', text: 'ok' }],
        structuredContent: snapshot,
      };
    }
  );

  server.registerTool(
    'app_refresh_preflight',
    {
      title: '看板刷新余额与活跃实例',
      inputSchema: {},
      _meta: { ui: { visibility: ['app'] } },
    },
    async () => {
      const res = await runWorker(['preflight'], 25000);
      if (res.ok) store.applyPreflight(res);
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: res.ok ? 'ok' : res.error }],
        structuredContent: { ...snapshot, lastPreflightResult: res },
      };
    }
  );

  server.registerTool(
    'app_refresh_gpu',
    {
      title: '看板刷新显卡运行状态',
      inputSchema: {
        sessionName: z.string().optional(),
      },
      _meta: { ui: { visibility: ['app'] } },
    },
    async ({ sessionName } = {}) => {
      const args = ['gpu-metrics'];
      if (sessionName) args.push('--session', sessionName);
      const res = await runWorker(args, 30000);
      if (res.ok) store.recordGpuMetrics(res);
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: res.ok ? 'ok' : res.error }],
        structuredContent: { ...snapshot, gpuMetrics: res },
      };
    }
  );

  server.registerTool(
    'app_stop_session',
    {
      title: '看板一键停机',
      inputSchema: {
        sessionName: z.string().optional(),
        all: z.boolean().optional(),
      },
      _meta: { ui: { visibility: ['app'] } },
    },
    async ({ sessionName, all } = {}) => {
      const args = ['session-stop'];
      if (all) args.push('--all');
      else if (sessionName) args.push('--session', sessionName);
      const res = await runWorker(args, 45000);
      if (res.ok) {
        store.setStage('released');
        store.addEvent('stop', `看板触发停机：${(res.stopped || []).join(', ') || '全部释放'}`);
        const pre = await runWorker(['preflight'], 20000);
        if (pre.ok) store.applyPreflight(pre);
      }
      const snapshot = store.getDashboardSnapshot();
      return {
        isError: !res.ok,
        content: [{ type: 'text', text: res.ok ? 'ok' : res.error }],
        structuredContent: { ...snapshot, actionResult: res },
      };
    }
  );

  server.registerTool(
    'app_tail_job_log',
    {
      title: '读取任务尾部日志',
      inputSchema: {
        jobId: z.string(),
        tailLines: z.number().optional(),
      },
      _meta: { ui: { visibility: ['app'] } },
    },
    async ({ jobId, tailLines = 100 }) => {
      store.syncJobsFromDisk();
      const tail = store.readJobTail(jobId, tailLines);
      const job = (store.state.jobs || []).find((j) => j.id === jobId) || null;
      return {
        content: [{ type: 'text', text: 'ok' }],
        structuredContent: { tail, job },
      };
    }
  );

  server.registerTool(
    'app_clear_finished',
    {
      title: '清理已完成传输和任务记录',
      inputSchema: {},
      _meta: { ui: { visibility: ['app'] } },
    },
    async () => {
      store.clearFinished();
      return {
        content: [{ type: 'text', text: 'ok' }],
        structuredContent: store.getDashboardSnapshot(),
      };
    }
  );

  return { server, store };
}

async function main() {
  const { server } = createColabStudioServer();
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

const isEntry =
  typeof require !== 'undefined' && typeof module !== 'undefined'
    ? require.main === module
    : false;

if (isEntry) {
  main().catch((err) => {
    console.error('[colab-studio] Fatal error:', err);
    process.exit(1);
  });
}
