import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { dirname, isAbsolute, join, resolve } from 'node:path';

const IS_WIN = process.platform === 'win32';
let cachedPython = null;

export const WORKFLOW_STAGES = [
  { id: 'idle', label: '待命' },
  { id: 'preflight', label: '评估待批' },
  { id: 'provisioning', label: '申请显卡' },
  { id: 'transferring', label: '上传文件' },
  { id: 'running', label: '远端运行' },
  { id: 'downloading', label: '下载产物' },
  { id: 'released', label: '已释放' },
];

export function resolveDataDir(argv = process.argv) {
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg.startsWith('--data-dir=')) {
      return resolve(arg.slice('--data-dir='.length));
    }
    if (arg === '--data-dir' && argv[i + 1]) {
      return resolve(argv[i + 1]);
    }
  }
  if (process.env.COLAB_STUDIO_DATA_DIR?.trim()) {
    return resolve(process.env.COLAB_STUDIO_DATA_DIR.trim());
  }
  return join(homedir(), '.gemini', 'config', 'plugins', 'colab-studio', 'data');
}

export function resolveColabPython() {
  if (cachedPython && existsSync(cachedPython)) {
    return cachedPython;
  }

  const envPy = process.env.COLAB_CLI_PYTHON?.trim();
  if (envPy && existsSync(envPy)) {
    cachedPython = envPy;
    return cachedPython;
  }

  const home = homedir();
  const candidates = [
    join(home, '.local', 'share', 'uv', 'tools', 'google-colab-cli', 'bin', 'python'),
    join(home, '.local', 'share', 'uv', 'tools', 'google-colab-cli', 'bin', 'python3'),
    join(home, 'Library', 'Application Support', 'uv', 'tools', 'google-colab-cli', 'bin', 'python'),
    join(home, '.local', 'share', 'uv', 'tools', 'google-colab-cli', 'Scripts', 'python.exe'),
  ];
  for (const p of candidates) {
    if (existsSync(p)) {
      cachedPython = p;
      return cachedPython;
    }
  }

  const pathDirs = [
    ...(process.env.PATH ? process.env.PATH.split(IS_WIN ? ';' : ':') : []),
    join(home, '.local', 'bin'),
    '/opt/homebrew/bin',
    '/usr/local/bin',
  ].filter(Boolean);

  for (const dir of pathDirs) {
    const binPath = join(dir, IS_WIN ? 'colab.exe' : 'colab');
    if (!existsSync(binPath)) continue;
    try {
      const head = readFileSync(binPath, 'utf-8').slice(0, 256);
      const firstLine = head.split(/\r?\n/)[0] || '';
      if (firstLine.startsWith('#!')) {
        const target = firstLine.slice(2).trim().split(/\s+/)[0];
        if (target && isAbsolute(target) && existsSync(target)) {
          cachedPython = target;
          return cachedPython;
        }
      }
    } catch {
      // 忽略不可读文件
    }
  }
  return '';
}

export function createDefaultState() {
  return {
    version: 1,
    workflowStage: 'idle',
    proposedRequest: null,
    account: null,
    sessions: [],
    gpuMetricsBySession: {},
    transfers: [],
    jobs: [],
    events: [],
    lastUpdatedAt: new Date().toISOString(),
  };
}

export class StudioStateStore {
  constructor(dataDir) {
    this.dataDir = dataDir;
    this.stateFile = join(dataDir, 'state.json');
    this.logsDir = join(dataDir, 'logs');
    this.jobsDir = join(dataDir, 'jobs');
    mkdirSync(this.dataDir, { recursive: true });
    mkdirSync(this.logsDir, { recursive: true });
    mkdirSync(this.jobsDir, { recursive: true });
    this.state = this._load();
  }

  _load() {
    if (!existsSync(this.stateFile)) {
      return createDefaultState();
    }
    try {
      const raw = JSON.parse(readFileSync(this.stateFile, 'utf-8'));
      return { ...createDefaultState(), ...raw };
    } catch {
      return createDefaultState();
    }
  }

  save() {
    this.state.lastUpdatedAt = new Date().toISOString();
    const tmp = `${this.stateFile}.tmp`;
    writeFileSync(tmp, JSON.stringify(this.state, null, 2), 'utf-8');
    renameSync(tmp, this.stateFile);
  }

  setStage(stage) {
    this.state.workflowStage = stage;
    this.save();
  }

  setProposedRequest(req) {
    this.state.proposedRequest = req ? { ...req, updatedAt: new Date().toISOString() } : null;
    this.save();
  }

  addEvent(type, message, detail = null) {
    const entry = {
      id: `evt_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      type,
      message,
      detail,
      at: new Date().toISOString(),
    };
    this.state.events = [entry, ...(this.state.events || [])].slice(0, 60);
    this.save();
    return entry;
  }

  applyPreflight(res) {
    if (!res?.ok) return;
    this.state.account = {
      email: res.email || this.state.account?.email || '',
      currentBalance: Number(res.currentBalance || 0),
      consumptionRateHourly: Number(res.consumptionRateHourly || 0),
      assignmentsCount: Number(res.assignmentsCount || 0),
      eligibleGpus: Array.isArray(res.eligibleGpus) ? res.eligibleGpus : [],
      ineligibleGpus: Array.isArray(res.ineligibleGpus) ? res.ineligibleGpus : [],
      eligibleTpus: Array.isArray(res.eligibleTpus) ? res.eligibleTpus : [],
      fetchedAt: res.fetchedAt || new Date().toISOString(),
    };
    this.state.sessions = Array.isArray(res.assignments) ? res.assignments : [];

    // 清理已消失会话的旧显存快照
    const activeKeys = new Set(
      this.state.sessions.flatMap((s) => [s.name, s.endpoint].filter(Boolean))
    );
    for (const k of Object.keys(this.state.gpuMetricsBySession || {})) {
      if (!activeKeys.has(k)) {
        delete this.state.gpuMetricsBySession[k];
      }
    }

    if (this.state.sessions.length === 0 && ['provisioning', 'transferring', 'running', 'downloading'].includes(this.state.workflowStage)) {
      this.state.workflowStage = 'released';
    }
    this.save();
  }

  recordGpuMetrics(metrics) {
    if (!metrics?.ok) return;
    const key = metrics.sessionName || metrics.endpoint;
    if (!key) return;
    this.state.gpuMetricsBySession = this.state.gpuMetricsBySession || {};
    this.state.gpuMetricsBySession[key] = metrics;
    this.save();
  }

  upsertTransfer(item) {
    const list = this.state.transfers || [];
    const idx = list.findIndex((t) => t.id === item.id);
    if (idx >= 0) {
      list[idx] = { ...list[idx], ...item };
    } else {
      list.unshift(item);
    }
    this.state.transfers = list.slice(0, 40);
    this.save();
    return item;
  }

  upsertJob(job) {
    const list = this.state.jobs || [];
    const idx = list.findIndex((j) => j.id === job.id);
    if (idx >= 0) {
      list[idx] = { ...list[idx], ...job };
    } else {
      list.unshift(job);
    }
    this.state.jobs = list.slice(0, 30);
    this.save();
    return job;
  }

  syncJobsFromDisk() {
    let changed = false;
    for (const job of this.state.jobs || []) {
      if (!job.metaPath || !existsSync(job.metaPath)) continue;
      try {
        const meta = JSON.parse(readFileSync(job.metaPath, 'utf-8'));
        const prev = JSON.stringify([job.status, job.progressPct, job.epoch, job.step, job.loss, job.exitCode]);
        Object.assign(job, {
          status: meta.status || job.status,
          progressPct: meta.progressPct ?? job.progressPct ?? null,
          epoch: meta.epoch ?? job.epoch ?? null,
          step: meta.step ?? job.step ?? null,
          loss: meta.loss ?? job.loss ?? null,
          exitCode: meta.exitCode ?? job.exitCode ?? null,
          error: meta.error ?? job.error ?? null,
          updatedAt: meta.updatedAt || job.updatedAt,
        });
        const next = JSON.stringify([job.status, job.progressPct, job.epoch, job.step, job.loss, job.exitCode]);
        if (prev !== next) changed = true;
      } catch {
        // 忽略正在写入中的瞬时读取失败
      }
    }
    if (changed) this.save();
  }

  readJobTail(jobId, maxLines = 80) {
    const job = (this.state.jobs || []).find((j) => j.id === jobId);
    if (!job || !job.logPath || !existsSync(job.logPath)) {
      return { ok: false, error: '暂无日志输出', lines: [], text: '' };
    }
    try {
      const content = readFileSync(job.logPath, 'utf-8');
      const allLines = content.split(/\r?\n/);
      const tail = allLines.slice(-Math.max(1, Math.min(400, maxLines)));
      return {
        ok: true,
        jobId,
        totalLines: allLines.length,
        lines: tail,
        text: tail.join('\n'),
      };
    } catch (err) {
      return { ok: false, error: String(err?.message || err), lines: [], text: '' };
    }
  }

  clearFinished() {
    this.state.transfers = (this.state.transfers || []).filter((t) => t.status === 'running' || t.status === 'queued');
    this.state.jobs = (this.state.jobs || []).filter((j) => j.status === 'running' || j.status === 'queued');
    this.save();
  }

  getDashboardSnapshot() {
    this.syncJobsFromDisk();
    return {
      ...this.state,
      stages: WORKFLOW_STAGES,
    };
  }
}
