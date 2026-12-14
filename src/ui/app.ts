import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';
import { z } from 'zod';

interface GpuInfo {
  index: number;
  name: string;
  utilizationGpuPct?: number | null;
  utilizationMemPct?: number | null;
  memoryUsedMiB?: number | null;
  memoryTotalMiB?: number | null;
  memoryUsedPct?: number | null;
  temperatureC?: number | null;
  powerDrawW?: number | null;
  powerLimitW?: number | null;
  pstate?: string | null;
}

interface GpuMetrics {
  ok: boolean;
  sessionName?: string;
  endpoint?: string;
  accelerator?: string;
  variant?: string;
  machineShape?: string;
  kernelStatus?: string;
  hasGpu?: boolean;
  source?: string;
  gpus?: GpuInfo[];
  processes?: Array<{ pid: number; processName: string; usedMemoryMiB?: number | null }>;
  ram?: { usedBytes?: number | null; totalBytes?: number | null; usedPct?: number | null } | null;
  disk?: { usedBytes?: number | null; totalBytes?: number | null; freeBytes?: number | null; usedPct?: number | null } | null;
  note?: string | null;
  collectedAt?: string;
  error?: string;
}

interface DashboardState {
  workflowStage?: string;
  proposedRequest?: {
    accelerator: string;
    reason: string;
    estimatedHours?: number;
    estimatedCuPerHour?: number;
    updatedAt?: string;
  } | null;
  account?: {
    email?: string;
    currentBalance: number;
    consumptionRateHourly: number;
    assignmentsCount: number;
    eligibleGpus: string[];
    ineligibleGpus: string[];
    eligibleTpus: string[];
    fetchedAt?: string;
  } | null;
  sessions?: Array<{
    endpoint: string;
    name?: string | null;
    managedByCli?: boolean;
    accelerator: string;
    variant: string;
    machineShape: string;
    status: string;
    kernelState?: string | null;
    lastActivity?: string | null;
    createdAt?: string | null;
    url?: string;
  }>;
  gpuMetricsBySession?: Record<string, GpuMetrics>;
  transfers?: Array<{
    id: string;
    direction: 'upload' | 'download';
    localPath: string;
    remotePath: string;
    status: string;
    sizeBytes?: number | null;
    elapsedMs?: number | null;
    error?: string | null;
    startedAt?: string;
    finishedAt?: string;
  }>;
  jobs?: Array<{
    id: string;
    mode: string;
    label: string;
    sessionName?: string;
    status: string;
    progressPct?: number | null;
    epoch?: string | null;
    step?: string | null;
    loss?: number | null;
    exitCode?: number | null;
    elapsedMs?: number | null;
    error?: string | null;
    startedAt?: string;
    finishedAt?: string;
  }>;
  events?: Array<{
    id: string;
    type: string;
    message: string;
    at: string;
  }>;
  stages?: Array<{ id: string; label: string }>;
  lastPreflightResult?: { ok: boolean; error?: string };
}

const app = new App({ name: 'Colab Studio', version: '1.0.0' }, {});

let state: DashboardState = {};
let activeTab: 'transfers' | 'jobs' | 'events' = 'transfers';
let selectedJobId = '';
let selectedJobLog = '';
let busyAction = '';
let errorBanner = '';
let stopConfirmTarget: string | null = null;
let autoGpuTimer: number | null = null;
let autoGpuIntervalSec = 0;

function esc(v: unknown): string {
  return String(v ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtBytes(bytes?: number | null): string {
  if (bytes == null || !Number.isFinite(bytes)) return '--';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KiB', 'MiB', 'GiB', 'TiB'];
  let val = bytes / 1024;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(val >= 10 ? 1 : 2)} ${units[idx]}`;
}

function fmtMiB(mib?: number | null): string {
  if (mib == null || !Number.isFinite(mib)) return '--';
  if (mib >= 1024) return `${(mib / 1024).toFixed(2)} GiB`;
  return `${Math.round(mib)} MiB`;
}

function fmtTime(iso?: string | null): string {
  if (!iso) return '--';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleTimeString('zh-CN', { hour12: false });
}

function fmtDuration(ms?: number | null): string {
  if (ms == null || !Number.isFinite(ms)) return '--';
  if (ms < 1000) return `${ms}ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}m ${s}s`;
}

function toneClass(pct?: number | null): string {
  if (pct == null || !Number.isFinite(pct)) return 'tone-info';
  if (pct >= 85) return 'tone-danger';
  if (pct >= 65) return 'tone-warn';
  return 'tone-ok';
}

function maskEmail(email?: string): string {
  if (!email || !email.includes('@')) return email || '未登录';
  const [name, domain] = email.split('@');
  if (name.length <= 2) return `${name[0] || '*'}***@${domain}`;
  return `${name.slice(0, 2)}***@${domain}`;
}

function applyStructuredState(payload: any): void {
  if (!payload || typeof payload !== 'object') return;
  if (payload.workflowStage || payload.account || payload.sessions || payload.jobs || payload.transfers) {
    state = { ...state, ...payload };
  }
  if (payload.lastPreflightResult && payload.lastPreflightResult.ok === false) {
    errorBanner = payload.lastPreflightResult.error || '预检失败';
  } else if (payload.gpuMetrics && payload.gpuMetrics.ok === false) {
    errorBanner = payload.gpuMetrics.error || '采集显卡状态失败';
  }
  if (!selectedJobId && state.jobs && state.jobs.length > 0) {
    selectedJobId = state.jobs[0].id;
  }
}

async function callAppTool(name: string, args: Record<string, unknown> = {}): Promise<any> {
  busyAction = name;
  render();
  try {
    const res = await app.callServerTool({ name, arguments: args });
    if (res?.isError) {
      const msg = (res.content?.[0] as any)?.text || '操作失败';
      errorBanner = msg;
    } else {
      errorBanner = '';
    }
    if (res?.structuredContent) {
      applyStructuredState(res.structuredContent);
    }
    return res;
  } catch (err: any) {
    errorBanner = String(err?.message || err || '调用服务失败');
    return null;
  } finally {
    busyAction = '';
    render();
  }
}

async function refreshTailLog(jobId: string): Promise<void> {
  if (!jobId) return;
  try {
    const res = await app.callServerTool({
      name: 'app_tail_job_log',
      arguments: { jobId, tailLines: 100 },
    });
    const sc = res?.structuredContent as any;
    if (sc?.tail?.ok) {
      selectedJobLog = sc.tail.text || '(暂无输出)';
    }
    if (sc?.job && state.jobs) {
      const idx = state.jobs.findIndex((j) => j.id === jobId);
      if (idx >= 0) state.jobs[idx] = sc.job;
    }
    render();
  } catch {
    // 忽略瞬时日志拉取异常
  }
}

async function openLocalFile(path: string): Promise<void> {
  try {
    const uri = 'file://' + encodeURI(path);
    await app.request(
      {
        method: 'com.google.antigravity/toggle-aux-pane',
        params: { tabType: 'fileView', uri },
      },
      z.object({ isError: z.boolean().optional() }).passthrough()
    );
  } catch {
    errorBanner = `无法在面板直接打开 ${path}`;
    render();
  }
}

async function sendErrorToAgent(jobLabel: string, logText: string): Promise<void> {
  const caps = app.getHostCapabilities();
  const snippet = logText.slice(-2500);
  const text = `Colab 任务「${jobLabel}」执行异常，请结合以下尾部日志排查问题：\n\`\`\`\n${snippet}\n\`\`\``;
  try {
    if (caps?.updateModelContext) {
      await app.updateModelContext({
        content: [
          {
            type: 'text',
            text,
            _meta: { 'com.google.antigravity/ui': { label: `Colab 报错日志：${jobLabel}` } },
          },
        ],
      });
    }
    if (caps?.message) {
      await app.sendMessage({
        role: 'user',
        content: [{ type: 'text', text: `请帮我排查刚同步的 Colab 任务「${jobLabel}」报错。` }],
      });
    }
  } catch (err: any) {
    errorBanner = `回传失败：${err?.message || err}`;
    render();
  }
}

function setAutoGpuInterval(sec: number): void {
  if (autoGpuTimer !== null) {
    window.clearInterval(autoGpuTimer);
    autoGpuTimer = null;
  }
  autoGpuIntervalSec = sec;
  if (sec > 0) {
    autoGpuTimer = window.setInterval(async () => {
      if ((state.sessions || []).length === 0 || busyAction) return;
      await callAppTool('app_refresh_gpu', {});
    }, sec * 1000);
  }
  render();
}

function renderPipeline(): string {
  const stages = state.stages || [
    { id: 'idle', label: '待命' },
    { id: 'preflight', label: '评估待批' },
    { id: 'provisioning', label: '申请显卡' },
    { id: 'transferring', label: '上传文件' },
    { id: 'running', label: '远端运行' },
    { id: 'downloading', label: '下载产物' },
    { id: 'released', label: '已释放' },
  ];
  const curId = state.workflowStage || 'idle';
  const curIdx = stages.findIndex((s) => s.id === curId);
  const stepsHtml = stages
    .map((s, idx) => {
      const cls = idx === curIdx ? 'is-active' : idx < curIdx && curIdx > 0 ? 'is-done' : '';
      return `<div class="stage-step ${cls}">${idx + 1}. ${esc(s.label)}</div>`;
    })
    .join('');

  const req = state.proposedRequest;
  const proposedHtml = req
    ? `<div class="proposed-banner">
         <strong>待你确认申请显卡：</strong>
         <span class="pill pill-warn">${esc(req.accelerator)}</span>
         ${req.estimatedHours ? `<span>预计 ${esc(req.estimatedHours)} 小时</span>` : ''}
         ${req.estimatedCuPerHour ? `<span>· 约 ${esc(req.estimatedCuPerHour)} CU/h</span>` : ''}
         <div style="margin-top:4px;color:var(--color-text-secondary,#52525b)">用途：${esc(req.reason)}</div>
       </div>`
    : '';

  return `<section class="card">
    <div class="section-title">
      <h3>算力生命周期</h3>
      <span class="pill">${esc(stages[curIdx]?.label || curId)}</span>
    </div>
    <div class="pipeline">${stepsHtml}</div>
    ${proposedHtml}
  </section>`;
}

function renderSessionGpuPanel(sessionName: string, gpu?: GpuMetrics): string {
  if (!gpu) {
    return `<div class="empty-hint" style="padding:8px 0">尚未采集硬件运行数据，点击上方「采集显卡状态」即可查看显存与利用率。</div>`;
  }
  if (!gpu.ok) {
    return `<div class="error-bar">${esc(gpu.error || '采集失败')}</div>`;
  }

  const parts: string[] = [];
  if (gpu.gpus && gpu.gpus.length > 0) {
    for (const g of gpu.gpus) {
      const vramPct = g.memoryUsedPct;
      const utilPct = g.utilizationGpuPct;
      parts.push(`
        <div class="bar-block">
          <div class="bar-label">
            <span><strong>GPU ${g.index}: ${esc(g.name)}</strong> · 显存 (VRAM)</span>
            <span>${fmtMiB(g.memoryUsedMiB)} / ${fmtMiB(g.memoryTotalMiB)} (${vramPct != null ? `${vramPct}%` : '--'})</span>
          </div>
          <div class="bar-track"><div class="bar-fill ${toneClass(vramPct)}" style="width:${Math.min(100, Math.max(0, vramPct || 0))}%"></div></div>
        </div>
        <div class="gpu-stats-grid">
          <div class="stat-mini"><div class="stat-mini-k">GPU 核心利用率</div><div class="stat-mini-v">${utilPct != null ? `${utilPct}%` : '--'}</div></div>
          <div class="stat-mini"><div class="stat-mini-k">显存带宽利用率</div><div class="stat-mini-v">${g.utilizationMemPct != null ? `${g.utilizationMemPct}%` : '--'}</div></div>
          <div class="stat-mini"><div class="stat-mini-k">核心温度</div><div class="stat-mini-v">${g.temperatureC != null ? `${g.temperatureC}°C` : '--'}</div></div>
          <div class="stat-mini"><div class="stat-mini-k">功耗</div><div class="stat-mini-v">${g.powerDrawW != null ? `${g.powerDrawW}W` : '--'}${g.powerLimitW != null ? ` / ${g.powerLimitW}W` : ''}</div></div>
        </div>
      `);
    }
  } else if (!gpu.hasGpu) {
    parts.push(`<div class="pill">当前为 CPU/TPU 运行时，无独立 NVIDIA GPU</div>`);
  }

  if (gpu.ram || gpu.disk) {
    const sysBars: string[] = [];
    if (gpu.ram && gpu.ram.totalBytes) {
      sysBars.push(`
        <div class="bar-block">
          <div class="bar-label">
            <span>系统内存 (RAM)</span>
            <span>${fmtBytes(gpu.ram.usedBytes)} / ${fmtBytes(gpu.ram.totalBytes)} (${gpu.ram.usedPct ?? '--'}%)</span>
          </div>
          <div class="bar-track"><div class="bar-fill ${toneClass(gpu.ram.usedPct)}" style="width:${Math.min(100, Math.max(0, gpu.ram.usedPct || 0))}%"></div></div>
        </div>
      `);
    }
    if (gpu.disk && gpu.disk.totalBytes) {
      sysBars.push(`
        <div class="bar-block">
          <div class="bar-label">
            <span>/content 磁盘空间</span>
            <span>${fmtBytes(gpu.disk.usedBytes)} / ${fmtBytes(gpu.disk.totalBytes)} (${gpu.disk.usedPct ?? '--'}%)</span>
          </div>
          <div class="bar-track"><div class="bar-fill ${toneClass(gpu.disk.usedPct)}" style="width:${Math.min(100, Math.max(0, gpu.disk.usedPct || 0))}%"></div></div>
        </div>
      `);
    }
    parts.push(...sysBars);
  }

  if (gpu.processes && gpu.processes.length > 0) {
    const rows = gpu.processes
      .map(
        (p) =>
          `<tr><td class="mono">${p.pid}</td><td class="mono">${esc(p.processName)}</td><td>${fmtMiB(p.usedMemoryMiB)}</td></tr>`
      )
      .join('');
    parts.push(`
      <div>
        <div class="metric-label" style="margin-bottom:4px">显存占用进程</div>
        <table class="proc-table">
          <thead><tr><th>PID</th><th>进程名</th><th>显存占用</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `);
  }

  if (gpu.note) {
    parts.push(`<div class="metric-sub">${esc(gpu.note)}</div>`);
  }

  parts.push(
    `<div class="chip-row"><span class="pill">采集通道：${esc(gpu.source || '--')}</span><span class="pill">采集时间：${fmtTime(gpu.collectedAt)}</span></div>`
  );

  return parts.join('');
}

function isColabWorking(): boolean {
  const activeStage = ['provisioning', 'transferring', 'running', 'downloading'].includes(
    state.workflowStage || ''
  );
  const busySess = (state.sessions || []).some((s) => s.status === 'BUSY');
  const runningJob = (state.jobs || []).some((j) => j.status === 'running');
  const runningTx = (state.transfers || []).some((t) => t.status === 'running');
  return Boolean(busyAction || activeStage || busySess || runningJob || runningTx);
}

function renderSessions(): string {
  const sessions = state.sessions || [];
  const gpuMap = state.gpuMetricsBySession || {};

  const autoSelect = `
    <div class="actions-row">
      <button class="btn btn-sm ${autoGpuIntervalSec === 0 ? 'btn-primary' : ''}" data-auto-gpu="0">手动刷新</button>
      <button class="btn btn-sm ${autoGpuIntervalSec === 15 ? 'btn-primary' : ''}" data-auto-gpu="15">每15s自动</button>
    </div>
  `;

  if (sessions.length === 0) {
    return `<section class="card">
      <div class="section-title"><h3>活跃实例与显卡状态</h3>${autoSelect}</div>
      <div class="empty-hint">当前无正在计费的 Colab 实例（0 运行中）。需要上云时向 Agent 提出即可触发“先问后开”。</div>
    </section>`;
  }

  const cards = sessions
    .map((s) => {
      const key = s.name || s.endpoint;
      const gpu = gpuMap[key] || gpuMap[s.endpoint];
      const isBusySess = s.status === 'BUSY';
      const statusCls = isBusySess ? 'pill-warn' : 'pill-ok';
      const isConfirm = stopConfirmTarget === key;
      return `
        <div class="session-card ${isBusySess ? 'is-working' : ''}">
          <div class="session-head">
            <div class="chip-row">
              <strong>${esc(s.name || s.endpoint)}</strong>
              <span class="pill pill-info">${esc(s.accelerator)} · ${esc(s.machineShape)}</span>
              <span class="pill ${statusCls}">${esc(s.status)}</span>
              ${!s.managedByCli ? '<span class="pill">网页/外部实例</span>' : ''}
            </div>
            <div class="actions-row">
              <button class="btn btn-sm" data-refresh-gpu="${esc(key)}" ${busyAction ? 'disabled' : ''}>采集显卡状态</button>
              ${
                isConfirm
                  ? `<button class="btn btn-sm btn-danger" data-stop-confirm="${esc(key)}" ${busyAction ? 'disabled' : ''}>确认销毁停机</button>
                     <button class="btn btn-sm" data-stop-cancel="1">取消</button>`
                  : `<button class="btn btn-sm btn-warn" data-stop-ask="${esc(key)}" ${busyAction ? 'disabled' : ''}>停机释放</button>`
              }
            </div>
          </div>
          ${renderSessionGpuPanel(key, gpu)}
        </div>
      `;
    })
    .join('');

  return `<section class="card">
    <div class="section-title"><h3>活跃实例与显卡运行状态 (${sessions.length})</h3>${autoSelect}</div>
    ${cards}
  </section>`;
}

function renderTabs(): string {
  const transfers = state.transfers || [];
  const jobs = state.jobs || [];
  const events = state.events || [];
  const caps = app.getHostCapabilities();

  let bodyHtml = '';
  if (activeTab === 'transfers') {
    if (transfers.length === 0) {
      bodyHtml = `<div class="empty-hint">暂无文件上传/下载记录。</div>`;
    } else {
      bodyHtml = transfers
        .map((t) => {
          const dirLabel = t.direction === 'upload' ? '上传 ↑' : '下载 ↓';
          const statusCls = t.status === 'done' ? 'pill-ok' : t.status === 'error' ? 'pill-danger' : 'pill-info';
          const openBtn =
            t.direction === 'download' && t.status === 'done' && t.localPath
              ? `<button class="btn btn-sm" data-open-file="${esc(t.localPath)}">打开文件</button>`
              : '';
          return `
            <div class="list-item">
              <div class="item-top">
                <div class="chip-row">
                  <span class="pill ${statusCls}">${dirLabel} · ${esc(t.status)}</span>
                  <span>${fmtBytes(t.sizeBytes)}</span>
                  <span>${fmtDuration(t.elapsedMs)}</span>
                </div>
                ${openBtn}
              </div>
              <div class="mono">${esc(t.direction === 'upload' ? `${t.localPath} → ${t.remotePath}` : `${t.remotePath} → ${t.localPath}`)}</div>
              ${t.error ? `<div class="error-bar">${esc(t.error)}</div>` : ''}
            </div>
          `;
        })
        .join('');
    }
  } else if (activeTab === 'jobs') {
    if (jobs.length === 0) {
      bodyHtml = `<div class="empty-hint">暂无远程脚本执行记录。</div>`;
    } else {
      const selected = jobs.find((j) => j.id === selectedJobId) || jobs[0];
      selectedJobId = selected.id;
      const listHtml = jobs
        .map((j) => {
          const cls = j.status === 'completed' ? 'pill-ok' : j.status === 'failed' ? 'pill-danger' : 'pill-warn';
          const activeMark = j.id === selected.id ? 'border-color:var(--color-border-info,#0284c7);' : '';
          const progParts = [
            j.epoch ? `Epoch ${j.epoch}` : '',
            j.step ? `Step ${j.step}` : '',
            j.progressPct != null ? `${j.progressPct}%` : '',
            j.loss != null ? `Loss ${j.loss}` : '',
          ].filter(Boolean);
          return `
            <div class="list-item" style="cursor:pointer;${activeMark}" data-select-job="${esc(j.id)}">
              <div class="item-top">
                <strong>${esc(j.label)}</strong>
                <div class="chip-row">
                  ${progParts.length ? `<span class="pill pill-info">${esc(progParts.join(' · '))}</span>` : ''}
                  <span class="pill ${cls}">${esc(j.status)}</span>
                </div>
              </div>
              ${
                j.progressPct != null
                  ? `<div class="bar-track"><div class="bar-fill ${j.status === 'failed' ? 'tone-danger' : 'tone-info'} ${j.status === 'running' ? 'is-shimmer' : ''}" style="width:${Math.min(100, Math.max(0, j.progressPct))}%"></div></div>`
                  : ''
              }
            </div>
          `;
        })
        .join('');

      const canSendBack = Boolean(caps?.updateModelContext || caps?.message);
      const sendErrBtn =
        selected.status === 'failed' && canSendBack && selectedJobLog
          ? `<button class="btn btn-sm btn-warn" id="btn-send-error">将报错回传给 Agent 排查</button>`
          : '';

      bodyHtml = `
        ${listHtml}
        <div class="terminal-box">
          <div class="terminal-head">
            <strong style="font-size:12px">终端日志：${esc(selected.label)}</strong>
            <div class="actions-row">
              ${sendErrBtn}
              <button class="btn btn-sm" id="btn-tail-log">刷新日志</button>
            </div>
          </div>
          <pre class="log-pre">${esc(selectedJobLog || '点击「刷新日志」加载最新输出…')}</pre>
        </div>
      `;
    }
  } else {
    if (events.length === 0) {
      bodyHtml = `<div class="empty-hint">暂无事件记录。</div>`;
    } else {
      bodyHtml = events
        .map(
          (ev) => `<div class="list-item">
            <div class="item-top">
              <span>${esc(ev.message)}</span>
              <span class="metric-sub">${fmtTime(ev.at)}</span>
            </div>
          </div>`
        )
        .join('');
    }
  }

  return `<section class="card">
    <div class="section-title" style="margin-bottom:6px">
      <div class="tabs" style="margin-bottom:0;border-bottom:none;padding-bottom:0">
        <button class="tab-btn ${activeTab === 'transfers' ? 'is-active' : ''}" data-tab="transfers">传输队列 (${transfers.length})</button>
        <button class="tab-btn ${activeTab === 'jobs' ? 'is-active' : ''}" data-tab="jobs">运行与日志 (${jobs.length})</button>
        <button class="tab-btn ${activeTab === 'events' ? 'is-active' : ''}" data-tab="events">时间线 (${events.length})</button>
      </div>
      <button class="btn btn-sm" id="btn-clear-finished">清理已完成</button>
    </div>
    ${bodyHtml}
  </section>`;
}

function render(): void {
  const root = document.getElementById('root');
  if (!root) return;

  const acc = state.account;
  const sessions = state.sessions || [];
  const rate = acc?.consumptionRateHourly || 0;
  const balance = acc?.currentBalance || 0;
  const remainHours = rate > 0 ? `${(balance / rate).toFixed(1)} 小时` : '未在计费';
  const gpusText = acc?.eligibleGpus?.length ? acc.eligibleGpus.join(' / ') : '--';
  const stopAllConfirm = stopConfirmTarget === '__ALL__';

  const working = isColabWorking();

  root.innerHTML = `
    <section class="card header-card ${working ? 'is-working' : ''}">
      <div class="header-top">
        <div class="brand">
          <span class="brand-dot">CO</span>
          <div>
            <div class="brand-title">Colab Studio · 云端算力与显卡控制台</div>
            <div class="brand-sub">${acc ? `${esc(maskEmail(acc.email))} · 同步于 ${fmtTime(acc.fetchedAt)}` : '点击右侧按钮执行只读预检'}</div>
          </div>
        </div>
        <div class="actions-row">
          <button class="btn btn-primary" id="btn-refresh-all" ${busyAction ? 'disabled' : ''}>
            ${busyAction === 'app_refresh_preflight' ? '同步中…' : '刷新余额与实例'}
          </button>
          ${
            sessions.length > 0
              ? stopAllConfirm
                ? `<button class="btn btn-danger" id="btn-stop-all-confirm" ${busyAction ? 'disabled' : ''}>确认全部停机</button>
                   <button class="btn" id="btn-stop-all-cancel">取消</button>`
                : `<button class="btn btn-warn" id="btn-stop-all-ask" ${busyAction ? 'disabled' : ''}>一键全部停机</button>`
              : ''
          }
        </div>
      </div>

      ${errorBanner ? `<div class="error-bar">${esc(errorBanner)}</div>` : ''}

      <div class="metrics-grid">
        <div class="metric-box">
          <div class="metric-label">剩余 Compute Units</div>
          <div class="metric-val">${acc ? balance.toFixed(2) : '--'}</div>
          <div class="metric-sub">官方余额</div>
        </div>
        <div class="metric-box accent-blue">
          <div class="metric-label">当前耗速 / 续航</div>
          <div class="metric-val">${acc ? `${rate.toFixed(2)} CU/h` : '--'}</div>
          <div class="metric-sub">${esc(remainHours)}</div>
        </div>
        <div class="metric-box accent-green">
          <div class="metric-label">活跃实例</div>
          <div class="metric-val">${sessions.length} 个</div>
          <div class="metric-sub">${rate > 0 ? '计费进行中' : '当前 0 计费'}</div>
        </div>
        <div class="metric-box accent-purple">
          <div class="metric-label">账号可用 GPU</div>
          <div class="metric-val" style="font-size:13.5px">${esc(gpusText)}</div>
          <div class="metric-sub">${acc?.eligibleTpus?.length ? `TPU: ${esc(acc.eligibleTpus.join('/'))}` : '官方配额列表'}</div>
        </div>
      </div>
    </section>

    ${renderPipeline()}
    ${renderSessions()}
    ${renderTabs()}
  `;

  bindEvents();
}

function bindEvents(): void {
  document.getElementById('btn-refresh-all')?.addEventListener('click', () => {
    void callAppTool('app_refresh_preflight', {});
  });
  document.getElementById('btn-stop-all-ask')?.addEventListener('click', () => {
    stopConfirmTarget = '__ALL__';
    render();
  });
  document.getElementById('btn-stop-all-cancel')?.addEventListener('click', () => {
    stopConfirmTarget = null;
    render();
  });
  document.getElementById('btn-stop-all-confirm')?.addEventListener('click', () => {
    stopConfirmTarget = null;
    void callAppTool('app_stop_session', { all: true });
  });
  document.getElementById('btn-clear-finished')?.addEventListener('click', () => {
    void callAppTool('app_clear_finished', {});
  });
  document.getElementById('btn-tail-log')?.addEventListener('click', () => {
    if (selectedJobId) void refreshTailLog(selectedJobId);
  });
  document.getElementById('btn-send-error')?.addEventListener('click', () => {
    const job = (state.jobs || []).find((j) => j.id === selectedJobId);
    if (job && selectedJobLog) void sendErrorToAgent(job.label, selectedJobLog);
  });

  document.querySelectorAll<HTMLElement>('[data-tab]').forEach((el) => {
    el.addEventListener('click', () => {
      activeTab = (el.dataset.tab as any) || 'transfers';
      render();
      if (activeTab === 'jobs' && selectedJobId && !selectedJobLog) {
        void refreshTailLog(selectedJobId);
      }
    });
  });

  document.querySelectorAll<HTMLElement>('[data-refresh-gpu]').forEach((el) => {
    el.addEventListener('click', () => {
      const sname = el.dataset.refreshGpu;
      void callAppTool('app_refresh_gpu', sname ? { sessionName: sname } : {});
    });
  });

  document.querySelectorAll<HTMLElement>('[data-stop-ask]').forEach((el) => {
    el.addEventListener('click', () => {
      stopConfirmTarget = el.dataset.stopAsk || null;
      render();
    });
  });
  document.querySelectorAll<HTMLElement>('[data-stop-cancel]').forEach((el) => {
    el.addEventListener('click', () => {
      stopConfirmTarget = null;
      render();
    });
  });
  document.querySelectorAll<HTMLElement>('[data-stop-confirm]').forEach((el) => {
    el.addEventListener('click', () => {
      const sname = el.dataset.stopConfirm;
      stopConfirmTarget = null;
      void callAppTool('app_stop_session', sname ? { sessionName: sname } : {});
    });
  });

  document.querySelectorAll<HTMLElement>('[data-auto-gpu]').forEach((el) => {
    el.addEventListener('click', () => {
      setAutoGpuInterval(Number(el.dataset.autoGpu || 0));
    });
  });

  document.querySelectorAll<HTMLElement>('[data-select-job]').forEach((el) => {
    el.addEventListener('click', () => {
      selectedJobId = el.dataset.selectJob || '';
      selectedJobLog = '';
      render();
      if (selectedJobId) void refreshTailLog(selectedJobId);
    });
  });

  document.querySelectorAll<HTMLElement>('[data-open-file]').forEach((el) => {
    el.addEventListener('click', () => {
      const fp = el.dataset.openFile;
      if (fp) void openLocalFile(fp);
    });
  });
}

// 必须在 app.connect() 前注册所有事件回调
app.ontoolinput = () => {
  render();
};

app.ontoolresult = (result) => {
  if (result?.structuredContent) {
    applyStructuredState(result.structuredContent);
  }
  render();
};

app.ontoolcancelled = () => {
  busyAction = '';
  render();
};

function syncHostTheme(ctx: any): void {
  if (ctx?.theme) {
    applyDocumentTheme(ctx.theme);
    document.documentElement.dataset.theme = ctx.theme === 'dark' ? 'dark' : 'light';
  }
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
}

app.onhostcontextchanged = (ctx) => {
  syncHostTheme(ctx);
};

async function init(): Promise<void> {
  await app.connect();
  syncHostTheme(app.getHostContext());

  // 首次打开时先从服务端读取持久化状态，若尚无账号缓存则执行一次静默只读预检
  await callAppTool('app_get_state', {});
  if (!state.account) {
    await callAppTool('app_refresh_preflight', {});
  }
}

void init();
