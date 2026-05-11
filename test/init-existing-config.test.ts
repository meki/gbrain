/**
 * Regression coverage for `gbrain init` honoring a pre-seeded config file.
 *
 * Repro fixed here:
 *   1. Pre-create ~/.gbrain/config.json with a custom embedding model + dims.
 *   2. Run bare `gbrain init`.
 *   3. Pre-fix, init rebuilt config from scratch, dropped the embedding
 *      settings, and initSchema fell back to 1536.
 *
 * This test keeps the CLI subprocess boundary because `runInit()` calls
 * `process.exit()` on failure paths.
 */

import { afterEach, describe, expect, test as testRaw } from 'bun:test';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'fs';
import { join } from 'path';

import { readContentChunksEmbeddingDim } from '../src/core/embedding-dim-check.ts';
import { PGLiteEngine } from '../src/core/pglite-engine.ts';

function test(name: string, fn: () => void | Promise<unknown>): void {
  testRaw(name, fn, 30000);
}

const CLI = join(__dirname, '..', 'src', 'cli.ts');
const TMP_ROOT = join(__dirname, '.tmp-tests');

let tmp = '';

afterEach(() => {
  if (!tmp) return;
  try { rmSync(tmp, { recursive: true, force: true }); } catch { /* best-effort */ }
  tmp = '';
});

interface RunResult {
  exitCode: number;
  stdout: string;
  stderr: string;
}

async function run(args: string[]): Promise<RunResult> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined) env[key] = value;
  }
  env.GBRAIN_HOME = toConfigOverridePath(tmp);
  delete env.DATABASE_URL;
  delete env.GBRAIN_DATABASE_URL;

  const proc = Bun.spawn({
    cmd: [process.execPath, 'run', CLI, ...args],
    cwd: tmp,
    env,
    stdin: 'ignore',
    stdout: 'pipe',
    stderr: 'pipe',
  });

  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);

  return { exitCode, stdout, stderr };
}

function toConfigOverridePath(dir: string): string {
  const slash = dir.replace(/\\/g, '/');
  return slash.replace(/^[A-Za-z]:/, '');
}

function configFile(): string {
  return join(tmp, '.gbrain', 'config.json');
}

describe('gbrain init with pre-seeded config', () => {
  test('preserves custom embedding config and templates schema with that dimension', async () => {
    mkdirSync(TMP_ROOT, { recursive: true });
    tmp = mkdtempSync(join(TMP_ROOT, 'gbrain-init-existing-config-'));
    const dbPath = join(tmp, '.gbrain', 'custom-brain.pglite');
    mkdirSync(join(tmp, '.gbrain'), { recursive: true });

    writeFileSync(configFile(), JSON.stringify({
      engine: 'pglite',
      database_path: dbPath,
      embedding_model: 'ollama:qwen3-embedding:8b',
      embedding_dimensions: 4096,
      provider_base_urls: {
        ollama: 'http://127.0.0.1:11434/v1',
      },
      eval: {
        capture: false,
      },
    }, null, 2) + '\n');

    const result = await run(['init', '--json']);
    if (result.exitCode !== 0) {
      throw new Error(`init exited ${result.exitCode}\nstdout:\n${result.stdout}\nstderr:\n${result.stderr}`);
    }
    expect(result.exitCode).toBe(0);
    expect(result.stdout).toContain('Setting up local brain with PGLite');

    const parsed = JSON.parse(readFileSync(configFile(), 'utf-8'));
    expect(parsed.engine).toBe('pglite');
    expect(parsed.database_path).toBe(dbPath);
    expect(parsed.embedding_model).toBe('ollama:qwen3-embedding:8b');
    expect(parsed.embedding_dimensions).toBe(4096);
    expect(parsed.provider_base_urls).toEqual({
      ollama: 'http://127.0.0.1:11434/v1',
    });
    expect(parsed.eval).toEqual({ capture: false });
    expect(existsSync(dbPath)).toBe(true);

    const engine = new PGLiteEngine();
    await engine.connect({ engine: 'pglite', database_path: dbPath });
    try {
      const dim = await readContentChunksEmbeddingDim(engine);
      expect(dim.exists).toBe(true);
      expect(dim.dims).toBe(4096);
    } finally {
      await engine.disconnect();
    }
  });
});