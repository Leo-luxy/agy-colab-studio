import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';

const ROOT = resolve(import.meta.dirname, '..');

test('colab-studio MCP server stdio smoke test', async () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'colab-studio-test-'));
  const transport = new StdioClientTransport({
    command: 'node',
    args: [join(ROOT, 'dist', 'server.cjs'), `--data-dir=${dataDir}`],
  });
  const client = new Client({ name: 'test-client', version: '1.0.0' }, { capabilities: {} });

  try {
    await client.connect(transport);

    const toolsRes = await client.listTools();
    const tools = toolsRes.tools || [];
    const byName = new Map(tools.map((t) => [t.name, t]));

    assert.ok(byName.has('colab_open_dashboard'), 'missing colab_open_dashboard');
    assert.ok(byName.has('colab_preflight'), 'missing colab_preflight');
    assert.ok(byName.has('colab_gpu_status'), 'missing colab_gpu_status');
    assert.ok(byName.has('app_refresh_gpu'), 'missing app_refresh_gpu');

    const openTool = byName.get('colab_open_dashboard');
    assert.equal(openTool._meta?.ui?.resourceUri, 'ui://colab-studio/app.html');
    assert.deepEqual(openTool._meta?.['com.google.antigravity/ui']?.entrypoints, [
      { type: 'aux_pane', title: 'Colab Studio' },
    ]);

    const appOnlyTool = byName.get('app_refresh_gpu');
    assert.deepEqual(appOnlyTool._meta?.ui?.visibility, ['app']);

    // 空参数 {} 调用 aux_pane 入口工具必须成功
    const openResult = await client.callTool({ name: 'colab_open_dashboard', arguments: {} });
    assert.ok(!openResult.isError);
    assert.ok(openResult.structuredContent);
    assert.equal(openResult.structuredContent.workflowStage, 'idle');

    // 验证 UI 资源 MIME 与单文件 HTML 合规性
    const resList = await client.listResources();
    assert.ok((resList.resources || []).some((r) => r.uri === 'ui://colab-studio/app.html'));
    const readRes = await client.readResource({ uri: 'ui://colab-studio/app.html' });
    const item = readRes.contents?.[0];
    assert.equal(item.mimeType, 'text/html;profile=mcp-app');
    assert.ok(item.text.includes('Colab Studio'));
    assert.ok(!item.text.includes('<script src='), 'must not contain external script tags');
    assert.ok(Buffer.byteLength(item.text, 'utf-8') < 1024 * 1024, 'app.html should stay well under 1 MiB');

    // 验证 plugin.json 字段严格合法
    const manifest = JSON.parse(readFileSync(join(ROOT, 'plugin.json'), 'utf-8'));
    const allowedKeys = new Set([
      'name',
      'displayName',
      'version',
      'description',
      'logo',
      'author',
      'homepage',
      'repository',
      'suggestedPrompts',
      'disabled',
    ]);
    for (const key of Object.keys(manifest)) {
      assert.ok(allowedKeys.has(key), `unexpected plugin.json key: ${key}`);
    }
  } finally {
    await client.close();
    rmSync(dataDir, { recursive: true, force: true });
  }
});
