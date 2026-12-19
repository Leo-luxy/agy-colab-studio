import assert from 'node:assert/strict';
import {
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { StudioStateStore } from '../src/state.mjs';

function makeTempDir(prefix = 'colab-state-test-') {
  return mkdtempSync(join(tmpdir(), prefix));
}

function listTmpFiles(dir) {
  return readdirSync(dir).filter((name) => name.endsWith('.tmp'));
}

function bumpFileMtime(filePath, offsetSec = 2) {
  const future = new Date(Date.now() + offsetSec * 1000);
  utimesSync(filePath, future, future);
}

test('save() 原子写入：无残留 .tmp 文件，并发多实例写入后 state.json 完整有效', async () => {
  const dataDir = makeTempDir();
  try {
    const stores = Array.from({ length: 4 }, () => new StudioStateStore(dataDir));
    await Promise.all(
      stores.map((s, idx) =>
        Promise.resolve().then(() => {
          for (let i = 0; i < 8; i += 1) {
            s.addEvent('test', `实例 ${idx} 第 ${i} 条事件`);
          }
        })
      )
    );

    assert.deepEqual(listTmpFiles(dataDir), [], '正常写入后不应残留 .tmp 文件');
    const verifier = new StudioStateStore(dataDir);
    assert.ok(verifier._lastStateMtimeMs > 0, 'save() 后应更新 _lastStateMtimeMs');
    const snap = verifier.getDashboardSnapshot();
    assert.ok(Array.isArray(snap.events) && snap.events.length > 0);
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('save() 异常时自动清理残留唯一 .tmp 文件', () => {
  const dataDir = makeTempDir();
  try {
    const store = new StudioStateStore(dataDir);
    // 将 state.json 替换为同名目录，触发 renameSync 失败以验证 catch 清理路径
    mkdirSync(store.stateFile, { recursive: true });

    assert.throws(() => {
      store.save();
    });
    assert.deepEqual(listTmpFiles(dataDir), [], '写入失败后必须清理残留 .tmp 文件');
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('跨进程磁盘热重载：读快照与写操作前均同步外部变更', () => {
  const dataDir = makeTempDir();
  try {
    const storeA = new StudioStateStore(dataDir);
    const storeB = new StudioStateStore(dataDir);

    storeA.setStage('idle');
    storeB.setStage('running');
    storeB.upsertJob({
      id: 'job_ext_1',
      label: '外部进程训练任务',
      status: 'running',
    });
    // 确保 mtime 明确前进，避免低精度文件系统同毫秒冲突
    bumpFileMtime(storeB.stateFile, 2);

    const snapA = storeA.getDashboardSnapshot();
    assert.equal(snapA.workflowStage, 'running');
    assert.equal(snapA.jobs.length, 1);
    assert.equal(snapA.jobs[0].id, 'job_ext_1');

    // storeA 执行写操作前应先重载外部新事件，避免覆盖 storeB 的记录
    storeB.addEvent('ext', '来自 storeB 的新事件');
    bumpFileMtime(storeB.stateFile, 4);
    storeA.addEvent('local', '来自 storeA 的新事件');

    const finalSnap = new StudioStateStore(dataDir).getDashboardSnapshot();
    const messages = finalSnap.events.map((e) => e.message);
    assert.ok(messages.includes('来自 storeB 的新事件'));
    assert.ok(messages.includes('来自 storeA 的新事件'));
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('readJobTail 对 >256KB 大日志执行有界尾部读取，UTF-8 中文边界无乱码且首行完整', () => {
  const dataDir = makeTempDir();
  try {
    const store = new StudioStateStore(dataDir);
    const logPath = join(store.logsDir, 'huge_utf8.log');

    const chunkUnit = '训练日志中文字节边界测试_0123456789\n';
    const lines = [];
    let byteLen = 0;
    const targetBytes = 300 * 1024;
    let idx = 0;
    while (byteLen < targetBytes) {
      const line = `[${idx}] ${chunkUnit}`;
      lines.push(line);
      byteLen += Buffer.byteLength(line, 'utf-8');
      idx += 1;
    }
    const content = lines.join('');
    // 在末尾追加 ASCII 填充，使 (totalBytes - 262144) 精确落在 content 中某个 3 字节中文字符的续字节上
    const baseTail = '\n尾行_完成_中文验证\n';
    const baseBuf = Buffer.from(`${content}${baseTail}`, 'utf-8');
    const baseOffset = baseBuf.length - 256 * 1024;
    let pad = 0;
    while (pad < 64 && (baseBuf[baseOffset + pad] & 0xc0) !== 0x80) {
      pad += 1;
    }
    const finalBuf = Buffer.from(`${content}${'a'.repeat(pad)}${baseTail}`, 'utf-8');
    const finalOffset = finalBuf.length - 256 * 1024;
    assert.equal(finalBuf[finalOffset] & 0xc0, 0x80, '测试前置条件：尾部起点应落在 UTF-8 续字节内');

    writeFileSync(logPath, finalBuf);
    store.upsertJob({ id: 'job_huge', label: '超大中文日志', status: 'completed', logPath });

    const tail = store.readJobTail('job_huge', 5);
    assert.equal(tail.ok, true);
    assert.equal(tail.truncated, true);
    assert.equal(tail.totalBytes, finalBuf.length);
    assert.equal(tail.lines.length, 5);
    assert.equal(tail.lines[4], '尾行_完成_中文验证');
    assert.ok(!tail.text.includes('\uFFFD'), '输出中不应出现 UTF-8 解码乱码替换字符');

    // 验证全量（在 256KB 窗口内）首行不是残缺前缀
    const wideTail = store.readJobTail('job_huge', 400);
    assert.equal(wideTail.ok, true);
    assert.ok(!wideTail.text.includes('\uFFFD'));
    assert.ok(
      /^\[?\d+\] /.test(wideTail.lines[0]) || wideTail.lines[0].startsWith('['),
      `首行应从完整行起始：${wideTail.lines[0]}`
    );

    // 验证 >256KB 且无换行符的单行日志，中文边界同样无前导乱码
    const singleLinePath = join(store.logsDir, 'single_line_utf8.log');
    const singleText = '甲乙丙丁戊己庚辛壬癸'.repeat(12000); // ~360KB
    writeFileSync(singleLinePath, singleText, 'utf-8');
    store.upsertJob({ id: 'job_single', label: '超长单行中文日志', status: 'running', logPath: singleLinePath });
    const singleTail = store.readJobTail('job_single', 10);
    assert.equal(singleTail.ok, true);
    assert.equal(singleTail.truncated, true);
    assert.ok(!singleTail.text.includes('\uFFFD'), '超长单行日志不应出现前导 UTF-8 乱码');
    assert.ok(singleTail.text.endsWith('甲乙丙丁戊己庚辛壬癸'));
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('readJobTail 规范化 tqdm 的 \\r 进度条覆盖行并保留 \\r\\n 换行语义', () => {
  const dataDir = makeTempDir();
  try {
    const store = new StudioStateStore(dataDir);
    const logPath = join(store.logsDir, 'tqdm.log');
    const raw = [
      '开始训练\r\n',
      '10%|#   | 1/10\r50%|#####| 5/10\r100%|#####| 10/10\r\n',
      '验证中...\r   \n',
      'Epoch 1 loss=0.9\rEpoch 2 loss=0.4\r\r\n',
      '全部完成',
    ].join('');
    writeFileSync(logPath, raw, 'utf-8');
    store.upsertJob({ id: 'job_tqdm', label: '进度条测试', status: 'completed', logPath });

    const tail = store.readJobTail('job_tqdm', 20);
    assert.equal(tail.ok, true);
    assert.deepEqual(tail.lines, [
      '开始训练',
      '100%|#####| 10/10',
      '验证中...',
      'Epoch 2 loss=0.4',
      '全部完成',
    ]);
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('readJobTail 拦截篡改的越权 logPath（相对穿越、绝对路径、兄弟前缀、符号链接、目录）', () => {
  const baseTemp = makeTempDir('colab-sec-parent-');
  const dataDir = join(baseTemp, 'data');
  const siblingDir = join(baseTemp, 'data-evil');
  const secretPath = join(baseTemp, 'secret.txt');
  const siblingSecret = join(siblingDir, 'sibling.log');
  try {
    mkdirSync(dataDir, { recursive: true });
    mkdirSync(siblingDir, { recursive: true });
    writeFileSync(secretPath, 'TOP_SECRET_CONTENT', 'utf-8');
    writeFileSync(siblingSecret, 'SIBLING_SECRET', 'utf-8');

    const store = new StudioStateStore(dataDir);
    const symlinkPath = join(store.logsDir, 'escape.log');
    symlinkSync(secretPath, symlinkPath);

    const cases = [
      { id: 'abs_secret', logPath: secretPath },
      { id: 'rel_traversal', logPath: join(store.logsDir, '..', '..', 'secret.txt') },
      { id: 'sibling_prefix', logPath: siblingSecret },
      { id: 'symlink_escape', logPath: symlinkPath },
      { id: 'dir_target', logPath: store.logsDir },
      { id: 'nonexistent_outside', logPath: join(baseTemp, 'missing-outside.log') },
    ];

    for (const c of cases) {
      store.upsertJob({ id: c.id, label: c.id, status: 'failed', logPath: c.logPath });
      const res = store.readJobTail(c.id, 20);
      assert.equal(res.ok, false, `越权路径应被拒绝：${c.id}`);
      assert.equal(res.text, '', `越权路径不应返回内容：${c.id}`);
      assert.ok(!JSON.stringify(res).includes('TOP_SECRET_CONTENT'));
      assert.ok(!JSON.stringify(res).includes('SIBLING_SECRET'));
    }
  } finally {
    rmSync(baseTemp, { recursive: true, force: true });
  }
});

test('applyPreflight 实例消失后自动切回 released 并清理残留 gpuMetricsBySession', () => {
  const dataDir = makeTempDir();
  try {
    const store = new StudioStateStore(dataDir);
    store.setStage('running');
    store.applyPreflight({
      ok: true,
      email: 'user@example.com',
      currentBalance: 100,
      consumptionRateHourly: 5,
      assignmentsCount: 2,
      assignments: [
        { name: 'sess-a', endpoint: 'ep-a', accelerator: 'L4', status: 'IDLE' },
        { name: 'sess-b', endpoint: 'ep-b', accelerator: 'A100', status: 'BUSY' },
      ],
    });
    store.recordGpuMetrics({ ok: true, sessionName: 'sess-a', gpus: [] });
    store.recordGpuMetrics({ ok: true, sessionName: 'sess-b', gpus: [] });
    assert.deepEqual(Object.keys(store.state.gpuMetricsBySession).sort(), ['sess-a', 'sess-b']);

    // 仅剩 sess-b：只清理 sess-a 的缓存，不切回 released
    store.applyPreflight({
      ok: true,
      currentBalance: 98,
      consumptionRateHourly: 3,
      assignmentsCount: 1,
      assignments: [{ name: 'sess-b', endpoint: 'ep-b', accelerator: 'A100', status: 'IDLE' }],
    });
    assert.equal(store.state.workflowStage, 'running');
    assert.deepEqual(Object.keys(store.state.gpuMetricsBySession), ['sess-b']);

    // 所有实例消失：自动切回 released 且清空缓存
    store.applyPreflight({
      ok: true,
      currentBalance: 95,
      consumptionRateHourly: 0,
      assignmentsCount: 0,
      assignments: [],
    });
    assert.equal(store.state.workflowStage, 'released');
    assert.deepEqual(store.state.gpuMetricsBySession, {});
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('clearFinished 仅保留 running 和 queued 的传输与任务记录', () => {
  const dataDir = makeTempDir();
  try {
    const store = new StudioStateStore(dataDir);
    store.upsertTransfer({ id: 't_run', status: 'running' });
    store.upsertTransfer({ id: 't_queue', status: 'queued' });
    store.upsertTransfer({ id: 't_done', status: 'done' });
    store.upsertTransfer({ id: 't_err', status: 'error' });

    store.upsertJob({ id: 'j_run', status: 'running' });
    store.upsertJob({ id: 'j_queue', status: 'queued' });
    store.upsertJob({ id: 'j_ok', status: 'completed' });
    store.upsertJob({ id: 'j_fail', status: 'failed' });

    store.clearFinished();
    const snap = store.getDashboardSnapshot();
    assert.deepEqual(snap.transfers.map((t) => t.id).sort(), ['t_queue', 't_run']);
    assert.deepEqual(snap.jobs.map((j) => j.id).sort(), ['j_queue', 'j_run']);
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('applyPreflight 对非法 NaN / Infinity / 异常字符串数值兜底归零', () => {
  const dataDir = makeTempDir();
  try {
    const store = new StudioStateStore(dataDir);
    store.applyPreflight({
      ok: true,
      email: 'test@example.com',
      currentBalance: Number.NaN,
      consumptionRateHourly: Number.POSITIVE_INFINITY,
      assignmentsCount: 'invalid-number',
      assignments: [],
    });

    const acc = store.getDashboardSnapshot().account;
    assert.equal(acc.currentBalance, 0);
    assert.equal(acc.consumptionRateHourly, 0);
    assert.equal(acc.assignmentsCount, 0);
    assert.equal(acc.currentBalance.toFixed(2), '0.00');
    assert.equal(acc.consumptionRateHourly.toFixed(2), '0.00');
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('损坏 state.json 或非对象顶层值时优雅回退默认态，并在文件修复后热重载', () => {
  const dataDir = makeTempDir();
  const stateFile = join(dataDir, 'state.json');
  try {
    writeFileSync(stateFile, '{corrupted json!!!', 'utf-8');
    const store = new StudioStateStore(dataDir);
    assert.equal(store.state.workflowStage, 'idle');
    assert.deepEqual(store.state.sessions, []);
    assert.deepEqual(store.state.jobs, []);

    // 非对象顶层值（数组）同样优雅回退
    writeFileSync(stateFile, '[1, 2, 3]', 'utf-8');
    const store2 = new StudioStateStore(dataDir);
    assert.equal(store2.state.workflowStage, 'idle');
    assert.deepEqual(store2.state.gpuMetricsBySession, {});

    // 外部修复后自动热重载
    writeFileSync(
      stateFile,
      JSON.stringify({ version: 1, workflowStage: 'preflight', sessions: 'bad', jobs: [] }),
      'utf-8'
    );
    bumpFileMtime(stateFile, 2);
    const recovered = store.getDashboardSnapshot();
    assert.equal(recovered.workflowStage, 'preflight');
    assert.deepEqual(recovered.sessions, []);
  } finally {
    rmSync(dataDir, { recursive: true, force: true });
  }
});
