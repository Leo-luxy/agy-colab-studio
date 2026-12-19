import {
  closeSync,
  existsSync,
  fstatSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  realpathSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';

const IS_WIN = process.platform === 'win32';
const MAX_LOG_TAIL_BYTES = 256 * 1024;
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

function toFiniteNumber(value, fallback = 0) {
  const num = Number(value);
  return Number.isFinite(num) ? num : fallback;
}

function normalizeLogLines(rawText) {
  if (!rawText) return [];
  // 先按 \r\n 或 \n 拆分为逻辑行，保留正常换行语义
  const logicalLines = rawText.split(/\r\n|\n/);
  if (logicalLines.length > 0 && logicalLines[logicalLines.length - 1] === '') {
    logicalLines.pop();
  }
  // 对同一逻辑行内由 tqdm 等进度条产生的 \r 回车覆盖片段，取最后一个非空片段
  return logicalLines.map((line) => {
    if (!line.includes('\r')) return line;
    const segments = line.split('\r');
    for (let i = segments.length - 1; i >= 0; i -= 1) {
      if (segments[i].trim().length > 0) return segments[i];
    }
    return '';
  });
}

function isSubpath(baseDir, targetPath) {
  const rel = relative(baseDir, targetPath);
  return Boolean(rel) && rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel);
}

export class StudioStateStore {
  constructor(dataDir) {
    this.dataDir = resolve(dataDir);
    this.stateFile = join(this.dataDir, 'state.json');
    this.logsDir = join(this.dataDir, 'logs');
    this.jobsDir = join(this.dataDir, 'jobs');
    this._lastStateMtimeMs = 0;
    mkdirSync(this.dataDir, { recursive: true });
    mkdirSync(this.logsDir, { recursive: true });
    mkdirSync(this.jobsDir, { recursive: true });
    this.state = this._load();
  }

  _load() {
    const base = createDefaultState();
    if (!existsSync(this.stateFile)) {
      this._lastStateMtimeMs = 0;
      return base;
    }
    try {
      this._lastStateMtimeMs = statSync(this.stateFile).mtimeMs;
    } catch {
      this._lastStateMtimeMs = 0;
    }
    try {
      const raw = JSON.parse(readFileSync(this.stateFile, 'utf-8'));
      if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
        return base;
      }
      return {
        ...base,
        ...raw,
        sessions: Array.isArray(raw.sessions) ? raw.sessions : [],
        gpuMetricsBySession:
          raw.gpuMetricsBySession &&
          typeof raw.gpuMetricsBySession === 'object' &&
          !Array.isArray(raw.gpuMetricsBySession)
            ? raw.gpuMetricsBySession
            : {},
        transfers: Array.isArray(raw.transfers) ? raw.transfers : [],
        jobs: Array.isArray(raw.jobs) ? raw.jobs : [],
        events: Array.isArray(raw.events) ? raw.events : [],
      };
    } catch {
      return base;
    }
  }

  _reloadIfChanged() {
    if (!existsSync(this.stateFile)) return;
    try {
      const mtimeMs = statSync(this.stateFile).mtimeMs;
      if (mtimeMs !== this._lastStateMtimeMs) {
        this.state = this._load();
      }
    } catch {
      // 忽略瞬时 stat 失败
    }
  }

  save() {
    this.state.lastUpdatedAt = new Date().toISOString();
    const tmp = `${this.stateFile}.${process.pid}.${Date.now()}_${Math.random().toString(36).slice(2, 6)}.tmp`;
    try {
      writeFileSync(tmp, JSON.stringify(this.state, null, 2), 'utf-8');
      renameSync(tmp, this.stateFile);
    } catch (err) {
      try {
        if (existsSync(tmp)) unlinkSync(tmp);
      } catch {
        // 清理失败时不覆盖原始写入错误
      }
      throw err;
    }
    try {
      this._lastStateMtimeMs = statSync(this.stateFile).mtimeMs;
    } catch {
      // 忽略瞬时 stat 失败
    }
  }

  setStage(stage) {
    this._reloadIfChanged();
    this.state.workflowStage = stage;
    this.save();
  }

  setProposedRequest(req) {
    this._reloadIfChanged();
    this.state.proposedRequest = req ? { ...req, updatedAt: new Date().toISOString() } : null;
    this.save();
  }

  addEvent(type, message, detail = null) {
    this._reloadIfChanged();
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
    this._reloadIfChanged();
    this.state.account = {
      email: res.email || this.state.account?.email || '',
      currentBalance: toFiniteNumber(res.currentBalance, 0),
      consumptionRateHourly: toFiniteNumber(res.consumptionRateHourly, 0),
      assignmentsCount: toFiniteNumber(res.assignmentsCount, 0),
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

    if (
      this.state.sessions.length === 0 &&
      ['provisioning', 'transferring', 'running', 'downloading'].includes(this.state.workflowStage)
    ) {
      this.state.workflowStage = 'released';
    }
    this.save();
  }

  recordGpuMetrics(metrics) {
    if (!metrics?.ok) return;
    const key = metrics.sessionName || metrics.endpoint;
    if (!key) return;
    this._reloadIfChanged();
    this.state.gpuMetricsBySession = this.state.gpuMetricsBySession || {};
    this.state.gpuMetricsBySession[key] = metrics;
    this.save();
  }

  upsertTransfer(item) {
    this._reloadIfChanged();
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
    this._reloadIfChanged();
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
    this._reloadIfChanged();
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
    this._reloadIfChanged();
    const job = (this.state.jobs || []).find((j) => j.id === jobId);
    if (!job || typeof job.logPath !== 'string' || !job.logPath.trim()) {
      return { ok: false, error: '暂无日志输出', lines: [], text: '' };
    }

    const baseDir = resolve(this.dataDir);
    const candidatePath = resolve(job.logPath);
    let realBaseDir = baseDir;
    try {
      if (existsSync(baseDir)) {
        realBaseDir = realpathSync(baseDir);
      }
    } catch {
      realBaseDir = baseDir;
    }

    if (!existsSync(candidatePath)) {
      const withinBase = isSubpath(baseDir, candidatePath) || isSubpath(realBaseDir, candidatePath);
      return {
        ok: false,
        error: withinBase ? '暂无日志输出' : '日志路径越权，已拒绝读取',
        lines: [],
        text: '',
      };
    }

    let realLogPath;
    try {
      realLogPath = realpathSync(candidatePath);
    } catch (err) {
      return { ok: false, error: String(err?.message || err), lines: [], text: '' };
    }

    // 校验日志文件必须严格位于 dataDir 内，防止通过篡改 state.json 任意读盘
    if (!isSubpath(realBaseDir, realLogPath)) {
      return { ok: false, error: '日志路径越权，已拒绝读取', lines: [], text: '' };
    }

    let fd;
    try {
      if (!statSync(realLogPath).isFile()) {
        return { ok: false, error: '日志路径不是普通文件', lines: [], text: '' };
      }
      fd = openSync(realLogPath, 'r');
      const st = fstatSync(fd);
      if (!st.isFile()) {
        return { ok: false, error: '日志路径不是普通文件', lines: [], text: '' };
      }

      const totalBytes = st.size;
      const truncated = totalBytes > MAX_LOG_TAIL_BYTES;
      const readLength = truncated ? MAX_LOG_TAIL_BYTES : totalBytes;
      const startOffset = truncated ? totalBytes - MAX_LOG_TAIL_BYTES : 0;

      let actualBuf = Buffer.alloc(0);
      if (readLength > 0) {
        const buf = Buffer.allocUnsafe(readLength);
        let bytesRead = 0;
        while (bytesRead < readLength) {
          const n = readSync(fd, buf, bytesRead, readLength - bytesRead, startOffset + bytesRead);
          if (n <= 0) break;
          bytesRead += n;
        }
        actualBuf = bytesRead === readLength ? buf : buf.subarray(0, bytesRead);
      }

      let sliceStart = 0;
      if (truncated) {
        // 跳过可能落在多字节 UTF-8 字符中间的前导续字节（10xxxxxx）
        while (sliceStart < actualBuf.length && (actualBuf[sliceStart] & 0xc0) === 0x80) {
          sliceStart += 1;
        }
      }

      let rawText = actualBuf.subarray(sliceStart).toString('utf-8');
      if (truncated) {
        // 跳过可能被截断的首个残缺行
        const firstNewline = rawText.indexOf('\n');
        if (firstNewline >= 0) {
          rawText = rawText.slice(firstNewline + 1);
        }
      }

      const allLines = normalizeLogLines(rawText);
      const parsedMax = Number.isFinite(Number(maxLines)) ? Math.floor(Number(maxLines)) : 80;
      const safeMax = Math.max(1, Math.min(400, parsedMax));
      const tail = allLines.slice(-safeMax);
      return {
        ok: true,
        jobId,
        totalLines: allLines.length,
        totalBytes,
        truncated,
        lines: tail,
        text: tail.join('\n'),
      };
    } catch (err) {
      return { ok: false, error: String(err?.message || err), lines: [], text: '' };
    } finally {
      if (fd !== undefined) {
        try {
          closeSync(fd);
        } catch {
          // 忽略关闭句柄时的异常
        }
      }
    }
  }

  clearFinished() {
    this._reloadIfChanged();
    this.state.transfers = (this.state.transfers || []).filter((t) => t.status === 'running' || t.status === 'queued');
    this.state.jobs = (this.state.jobs || []).filter((j) => j.status === 'running' || j.status === 'queued');
    this.save();
  }

  getDashboardSnapshot() {
    this._reloadIfChanged();
    this.syncJobsFromDisk();
    return {
      ...this.state,
      stages: WORKFLOW_STAGES,
    };
  }
}
