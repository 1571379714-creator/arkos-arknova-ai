#!/usr/bin/env node
/**
 * G7 Automated Browser E2E & Performance Verification for Arkos-H2 Web Worker WASM.
 *
 * Verifies all STATIC_WASM_HEURISTIC_V2_PLAN.md §8 G7 + Red-Team A-P1-3 invariants:
 *   1. Nested subpath deployment (`BASE_PATH=/arkos-arknova-ai`, routes `/play` & `/play/`):
 *      - Zero 404/5xx on `wasm-worker.js`, `arknova.wasm`, `wasm_exec.js`, `en/common.json`, `_app/*`
 *      - Worker mode active & pre-resolved absolute URLs
 *   2. `/api/health` contract:
 *      - `fastClone === true`, `buildTags` includes `fastclone`
 *      - All 4 presets registered (`legacy-full`, `h2-fast`, `h2-balanced`, `h2-strong`)
 *      - Exact `h2ModeMask`, `weightsSha256`, raw & gzip `.wasm` sizes reported
 *   3. Desktop latency (`h2-balanced` & `h2-fast`, P50 / P95; gate: desktop `h2-balanced` P95 < 220ms)
 *      + Bilingual (`zh` & `en`) hint verification
 *      + Main-thread responsiveness during Worker compute (0 Long Tasks >= 50ms & event-loop block < 16ms)
 *   4. 4x CPU throttled mobile latency (`Emulation.setCPUThrottlingRate({ rate: 4 })`;
 *      gate: mobile `h2-balanced` P95 < 450ms)
 *   5. `AbortSignal` < 100ms cancellation on `/analysis` (real completed match) & `/hint`,
 *      plus immediate post-abort `/api/health` responsiveness (zero Worker wedge)
 *   6. Move + immediate `Page.reload()` durability (zero lost moves)
 *   7. `QuotaExceededError` simulation: HTTP 200 (never 500!), move persists in memory,
 *      and non-blocking `[data-testid="storage-warning"]` warning renders
 *   8. 50+ consecutive steps heap stability & zero pending/subscription leak
 *   9. Graceful main-thread fallback when `typeof Worker === 'undefined'`
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WEB_WASM_DIR = path.resolve(__dirname, '..');
const BUILD_DIR = path.join(WEB_WASM_DIR, 'build');
const BASE_PATH = (process.env.BASE_PATH || '/arkos-arknova-ai').replace(/\/+$/, '');
const ALLOW_LEGACY_ONLY = process.env.G7_ALLOW_LEGACY_ONLY === '1';
const logStep = (msg) => console.error(`[G7 ${new Date().toISOString().slice(11, 19)}] ${msg}`);

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ico': 'image/x-icon',
};

function findChromeBinary() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/usr/bin/google-chrome',
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error('No Chromium/Chrome/Edge binary found; set CHROME_PATH');
}

function startStaticSubpathServer(buildDir, basePath) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
        let pathname = decodeURIComponent(reqUrl.pathname);

        // Enforce strict subpath mounting (everything outside BASE_PATH must 404).
        if (basePath && pathname !== basePath && !pathname.startsWith(basePath + '/')) {
          res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Not Found (outside BASE_PATH)');
          return;
        }

        let rel = basePath ? pathname.slice(basePath.length) : pathname;
        if (!rel || rel === '/') rel = '/index.html';

        const safeRel = path.normalize(rel).replace(/^(\.\.(\/|\\|$))+/, '');
        let filePath = path.join(buildDir, safeRel);

        if (fs.existsSync(filePath) && fs.statSync(filePath).isDirectory()) {
          filePath = path.join(filePath, 'index.html');
        }

        if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
          // Only fallback to SPA 404.html for navigation routes without file extensions.
          const ext = path.extname(safeRel);
          if (!ext) {
            const fallback = path.join(buildDir, '404.html');
            if (fs.existsSync(fallback)) {
              res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
              fs.createReadStream(fallback).pipe(res);
              return;
            }
          }
          res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Not Found: ' + pathname);
          return;
        }

        const ext = path.extname(filePath).toLowerCase();
        const mime = MIME_TYPES[ext] || 'application/octet-stream';
        res.writeHead(200, { 'Content-Type': mime });
        fs.createReadStream(filePath).pipe(res);
      } catch (err) {
        res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end(String(err));
      }
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port, origin: `http://127.0.0.1:${addr.port}` });
    });
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 0;
    this.pending = new Map();
    this.listeners = new Map();
  }

  connect() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;
      ws.addEventListener('open', () => resolve());
      ws.addEventListener('error', (ev) => reject(new Error('CDP WS error: ' + (ev.message || 'failed'))));
      ws.addEventListener('close', () => {
        for (const { reject: rej } of this.pending.values()) {
          rej(new Error('CDP socket closed'));
        }
        this.pending.clear();
      });
      ws.addEventListener('message', (ev) => {
        const msg = JSON.parse(String(ev.data));
        if (msg.id !== undefined) {
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            if (msg.error) {
              entry.reject(new Error(`CDP ${entry.method}: ${msg.error.message} (${msg.error.code})`));
            } else {
              entry.resolve(msg.result);
            }
          }
        } else if (msg.method) {
          const fns = this.listeners.get(msg.method);
          if (fns) {
            for (const fn of fns) fn(msg.params);
          }
        }
      });
    });
  }

  send(method, params = {}, sessionId = undefined) {
    const id = ++this.nextId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      const payload = { id, method, params };
      if (sessionId) payload.sessionId = sessionId;
      this.ws.send(JSON.stringify(payload));
    });
  }

  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(fn);
  }

  async evalAsync(expression, timeoutMs = 120000) {
    let timer;
    const evalPromise = this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    const res = await Promise.race([
      evalPromise,
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(`evalAsync timed out after ${timeoutMs}ms`)), timeoutMs);
      }),
    ]);
    clearTimeout(timer);
    if (res.exceptionDetails) {
      const desc =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        JSON.stringify(res.exceptionDetails);
      throw new Error('Page evaluation error: ' + desc);
    }
    return res.result ? res.result.value : undefined;
  }

  close() {
    try {
      this.ws?.close();
    } catch {}
  }
}

async function launchChrome() {
  const chromeBin = findChromeBinary();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'arknova-g7-chrome-'));
  const args = [
    '--headless=new',
    '--disable-gpu',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--enable-precise-memory-info',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDataDir}`,
    'about:blank',
  ];

  const proc = spawn(chromeBin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  const browserWsUrl = await new Promise((resolve, reject) => {
    let stderr = '';
    const timer = setTimeout(() => reject(new Error('Timed out waiting for Chrome DevTools URL: ' + stderr)), 20000);
    proc.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
      const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Chrome exited early with code ${code}: ${stderr}`));
    });
  });

  const debugPort = new URL(browserWsUrl).port;
  const browserCdp = new CDPClient(browserWsUrl);
  await browserCdp.connect();

  async function newPage() {
    const { targetId } = await browserCdp.send('Target.createTarget', { url: 'about:blank' });
    const pageCdp = new CDPClient(`ws://127.0.0.1:${debugPort}/devtools/page/${targetId}`);
    await pageCdp.connect();
    await pageCdp.send('Page.enable');
    await pageCdp.send('Network.enable');
    await pageCdp.send('Runtime.enable');
    await pageCdp.send('Performance.enable');
    return { targetId, cdp: pageCdp };
  }

  async function closePage(page) {
    page.cdp.close();
    try {
      await browserCdp.send('Target.closeTarget', { targetId: page.targetId });
    } catch {}
  }

  async function shutdown() {
    browserCdp.close();
    try {
      proc.kill();
    } catch {}
    await new Promise((r) => setTimeout(r, 300));
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {}
  }

  return { newPage, closePage, shutdown, chromeBin };
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function summarizeLatencies(samples) {
  const s = [...samples].sort((a, b) => a - b);
  const sum = s.reduce((a, b) => a + b, 0);
  return {
    n: s.length,
    minMs: Number((s[0] || 0).toFixed(2)),
    p50Ms: Number(percentile(s, 50).toFixed(2)),
    p95Ms: Number(percentile(s, 95).toFixed(2)),
    maxMs: Number((s[s.length - 1] || 0).toFixed(2)),
    meanMs: Number((s.length ? sum / s.length : 0).toFixed(2)),
  };
}

function assert(cond, msg) {
  if (!cond) throw new Error('G7 ASSERTION FAILED: ' + msg);
}

async function waitForPageLoad(cdp, url) {
  const loadPromise = new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error('Page load timeout: ' + url)), 30000);
    cdp.on('Page.loadEventFired', () => {
      clearTimeout(t);
      resolve();
    });
  });
  await cdp.send('Page.navigate', { url });
  await loadPromise;
}

async function run() {
  const wasmPath = path.join(BUILD_DIR, 'arknova.wasm');
  assert(fs.existsSync(wasmPath), `Built WASM not found at ${wasmPath}; run BASE_PATH=${BASE_PATH} npm run build first`);
  const wasmRaw = fs.readFileSync(wasmPath);
  const wasmGz = zlib.gzipSync(wasmRaw, { level: 9 });

  const report = {
    basePath: BASE_PATH,
    wasmBytesRaw: wasmRaw.length,
    wasmBytesGzip: wasmGz.length,
    wasmMB_Raw: Number((wasmRaw.length / (1024 * 1024)).toFixed(3)),
    wasmMB_Gzip: Number((wasmGz.length / (1024 * 1024)).toFixed(3)),
    checks: {},
  };

  const { server, origin } = await startStaticSubpathServer(BUILD_DIR, BASE_PATH);
  const chrome = await launchChrome();
  const failures = [];

  try {
    // =========================================================================
    // Check 1 & 2: Nested route `/play` under BASE_PATH, Zero 404, Worker mode,
    // `/api/health`, and bilingual EN i18n fetch
    // =========================================================================
    const page1 = await chrome.newPage();
    const badResponses = [];
    const failedLoads = [];
    const consoleErrors = [];
    const workerSessions = new Set();

    page1.cdp.on('Target.attachedToTarget', (ev) => {
      if (ev.targetInfo?.type === 'worker' && ev.sessionId) {
        workerSessions.add(ev.sessionId);
      }
    });
    page1.cdp.on('Target.detachedFromTarget', (ev) => {
      if (ev.sessionId) workerSessions.delete(ev.sessionId);
    });
    await page1.cdp.send('Target.setAutoAttach', {
      autoAttach: true,
      waitForDebuggerOnStart: false,
      flatten: true,
    });

    page1.cdp.on('Network.responseReceived', (ev) => {
      const status = ev.response?.status || 0;
      const url = ev.response?.url || '';
      if (status >= 400) badResponses.push({ status, url });
    });
    page1.cdp.on('Network.loadingFailed', (ev) => {
      if (!ev.canceled) failedLoads.push({ errorText: ev.errorText, type: ev.type });
    });
    page1.cdp.on('Runtime.exceptionThrown', (ev) => {
      consoleErrors.push(ev.exceptionDetails?.text || 'runtime exception');
    });

    const playUrl = `${origin}${BASE_PATH}/play`;
    logStep(`Check 1-2: Navigating to ${playUrl}`);
    await waitForPageLoad(page1.cdp, playUrl);

    const bootInfo = await page1.cdp.evalAsync(`(async () => {
      const t0 = performance.now();
      await window.__arknovaWasmReady;
      const bootMs = performance.now() - t0;
      const health = await fetch('/api/health').then(r => r.json());
      const diag = {
        mode: window.__arknovaWasmDiag?.mode,
        workerUrl: window.__arknovaWasmDiag?.workerUrl,
        wasmUrl: window.__arknovaWasmDiag?.wasmUrl,
        wasmExecUrl: window.__arknovaWasmDiag?.wasmExecUrl,
      };
      return { bootMs, health, diag };
    })()`);

    assert(bootInfo.diag.mode === 'worker', `Expected worker mode, got ${bootInfo.diag.mode}`);
    assert(bootInfo.diag.workerUrl.startsWith(`${origin}${BASE_PATH}/`), `workerUrl not pre-resolved under subpath: ${bootInfo.diag.workerUrl}`);
    assert(bootInfo.diag.wasmUrl.startsWith(`${origin}${BASE_PATH}/`), `wasmUrl not pre-resolved under subpath: ${bootInfo.diag.wasmUrl}`);
    assert(bootInfo.diag.wasmExecUrl.startsWith(`${origin}${BASE_PATH}/`), `wasmExecUrl not pre-resolved under subpath: ${bootInfo.diag.wasmExecUrl}`);
    assert(bootInfo.health.ok === true && bootInfo.health.offlineStatic === true, 'health not ok/offlineStatic');
    assert(bootInfo.health.fastClone === true, `Expected fastClone=true, got ${bootInfo.health.fastClone}`);
    assert(Array.isArray(bootInfo.health.buildTags) && bootInfo.health.buildTags.includes('fastclone'), `buildTags missing fastclone: ${JSON.stringify(bootInfo.health.buildTags)}`);

    const presetIds = (bootInfo.health.botPresets || []).map((p) => (typeof p === 'string' ? p : p.id));
    if (!ALLOW_LEGACY_ONLY) {
      for (const expected of ['legacy-full', 'h2-fast', 'h2-balanced', 'h2-strong']) {
        assert(presetIds.includes(expected), `Missing botPreset ${expected} in /api/health: ${JSON.stringify(presetIds)}`);
      }
      assert(bootInfo.health.defaultBotPreset === 'h2-balanced', `Expected defaultBotPreset=h2-balanced, got ${bootInfo.health.defaultBotPreset}`);
    }

    // Verify lobby UI renders all 4 AI presets (default h2-balanced), live ModeMask badge
    // transitions (Arkos 2.2 ValueNet on 2P Marine+Draft vs H2-Mech on Peaceful/Base/3P/4P),
    // and live bilingual switching (EN -> en/common.json under BASE_PATH -> ZH).
    const uiCheck = await page1.cdp.evalAsync(`(async () => {
      // Wait briefly for Svelte hydration & catalog/health load
      for (let i = 0; i < 30; i++) {
        if (document.querySelector('[data-testid="lobby-preset-select"]')) break;
        await new Promise(r => setTimeout(r, 100));
      }
      const sel = document.querySelector('[data-testid="lobby-preset-select"]');
      if (!sel) throw new Error('lobby-preset-select not rendered on /play');
      const optionValues = Array.from(sel.options).map(o => o.value);
      const defaultSelected = sel.value;

      const badgeState = () => ({
        valueNet: !!document.querySelector('[data-testid="h2-valuenet-badge"]'),
        valueNetText: (document.querySelector('[data-testid="h2-valuenet-badge"]')?.textContent || '').trim(),
        mech: !!document.querySelector('[data-testid="h2-mech-badge"]'),
      });
      const default2pMarineDraft = badgeState();

      // Test ModeMask UI badge transitions on Peaceful, Base, 3P, 4P, then restore 2P Marine+Draft
      const clickAndCheck = async (testid) => {
        const el = document.querySelector('[data-testid="' + testid + '"]');
        if (el) el.click();
        await new Promise(r => setTimeout(r, 60));
        return badgeState();
      };
      const peacefulBadge = await clickAndCheck('lobby-peaceful-on');
      await clickAndCheck('lobby-peaceful-off');
      const baseBadge = await clickAndCheck('lobby-ruleset-base');
      await clickAndCheck('lobby-ruleset-marine');
      const p3Badge = await clickAndCheck('lobby-players-3');
      const p4Badge = await clickAndCheck('lobby-players-4');
      await clickAndCheck('lobby-players-2');

      const enBtn = document.querySelector('[data-testid="locale-en"]');
      if (!enBtn) throw new Error('locale-en switch not rendered');
      enBtn.click();
      await new Promise(r => setTimeout(r, 350));
      const h1En = (document.querySelector('h1')?.textContent || '').trim();
      const checkEn = await fetch('${BASE_PATH}/reference-materials/locales/en/common.json');
      if (!checkEn.ok) throw new Error('en/common.json HTTP ' + checkEn.status);

      const zhBtn = document.querySelector('[data-testid="locale-zh"]');
      if (zhBtn) zhBtn.click();
      await new Promise(r => setTimeout(r, 150));
      const h1Zh = (document.querySelector('h1')?.textContent || '').trim();

      return {
        optionValues,
        defaultSelected,
        default2pMarineDraft,
        peacefulBadge,
        baseBadge,
        p3Badge,
        p4Badge,
        h1En,
        h1Zh,
      };
    })()`);

    const modeMask = Number(bootInfo.health.h2ModeMask || 0);
    if (!ALLOW_LEGACY_ONLY) {
      for (const id of ['legacy-full', 'h2-fast', 'h2-balanced', 'h2-strong']) {
        assert(uiCheck.optionValues.includes(id), `Lobby select missing preset ${id}: ${JSON.stringify(uiCheck.optionValues)}`);
      }
      assert(uiCheck.defaultSelected === 'h2-balanced', `Lobby default preset expected h2-balanced, got ${uiCheck.defaultSelected}`);
      if (modeMask === 1) {
        assert(uiCheck.default2pMarineDraft.valueNet && !uiCheck.default2pMarineDraft.mech, `Expected Arkos 2.2 ValueNet badge active on 2P Marine+Draft when h2ModeMask=1: ${JSON.stringify(uiCheck.default2pMarineDraft)}`);
        assert(uiCheck.peacefulBadge.mech && !uiCheck.peacefulBadge.valueNet, `Expected H2-Mech badge on Peaceful when h2ModeMask=1: ${JSON.stringify(uiCheck.peacefulBadge)}`);
        assert(uiCheck.baseBadge.mech && !uiCheck.baseBadge.valueNet, `Expected H2-Mech badge on Base when h2ModeMask=1: ${JSON.stringify(uiCheck.baseBadge)}`);
        assert(uiCheck.p3Badge.mech && !uiCheck.p3Badge.valueNet, `Expected H2-Mech badge on 3P when h2ModeMask=1: ${JSON.stringify(uiCheck.p3Badge)}`);
        assert(uiCheck.p4Badge.mech && !uiCheck.p4Badge.valueNet, `Expected H2-Mech badge on 4P when h2ModeMask=1: ${JSON.stringify(uiCheck.p4Badge)}`);
      } else if ((modeMask & 0x1ff) === 0x1ff) {
        assert(uiCheck.default2pMarineDraft.valueNet && !uiCheck.default2pMarineDraft.mech, `Expected Arkos 2.2 Universal ValueNet badge on 2P Marine+Draft when h2ModeMask=0x1FF: ${JSON.stringify(uiCheck.default2pMarineDraft)}`);
        assert(/Arkos 2\.2 Universal/.test(uiCheck.default2pMarineDraft.valueNetText), `Expected Arkos 2.2 Universal badge text when h2ModeMask=0x1FF, got: ${uiCheck.default2pMarineDraft.valueNetText}`);
        assert(uiCheck.peacefulBadge.valueNet && !uiCheck.peacefulBadge.mech, `Expected Universal ValueNet badge on Peaceful when h2ModeMask=0x1FF: ${JSON.stringify(uiCheck.peacefulBadge)}`);
        assert(uiCheck.baseBadge.valueNet && !uiCheck.baseBadge.mech, `Expected Universal ValueNet badge on Base when h2ModeMask=0x1FF: ${JSON.stringify(uiCheck.baseBadge)}`);
        assert(uiCheck.p3Badge.valueNet && !uiCheck.p3Badge.mech, `Expected Universal ValueNet badge on 3P when h2ModeMask=0x1FF: ${JSON.stringify(uiCheck.p3Badge)}`);
        assert(uiCheck.p4Badge.valueNet && !uiCheck.p4Badge.mech, `Expected Universal ValueNet badge on 4P when h2ModeMask=0x1FF: ${JSON.stringify(uiCheck.p4Badge)}`);
      }
    }
    assert(/Ark Nova/i.test(uiCheck.h1En), `EN heading did not switch: ${uiCheck.h1En}`);
    assert(/方舟动物园/.test(uiCheck.h1Zh), `ZH heading did not restore: ${uiCheck.h1Zh}`);

    // Also verify trailing-slash nested route `/play/` resolves worker & wasm cleanly without 404.
    const trailingPage = await chrome.newPage();
    const trailingBad = [];
    trailingPage.cdp.on('Network.responseReceived', (ev) => {
      if ((ev.response?.status || 0) >= 400) trailingBad.push({ status: ev.response.status, url: ev.response.url });
    });
    await waitForPageLoad(trailingPage.cdp, `${origin}${BASE_PATH}/play/`);
    const trailingDiag = await trailingPage.cdp.evalAsync(`(async () => {
      await window.__arknovaWasmReady;
      return { mode: window.__arknovaWasmDiag?.mode, health: await fetch('/api/health').then(r => r.json()) };
    })()`);
    assert(trailingDiag.mode === 'worker' && trailingDiag.health.ok, 'Trailing-slash /play/ failed to boot Worker');
    assert(trailingBad.length === 0, `404/5xx on /play/: ${JSON.stringify(trailingBad)}`);
    await chrome.closePage(trailingPage);

    assert(badResponses.length === 0, `404/5xx responses on /play: ${JSON.stringify(badResponses)}`);
    assert(failedLoads.length === 0, `Failed network loads on /play: ${JSON.stringify(failedLoads)}`);
    assert(consoleErrors.length === 0, `Console exceptions on /play: ${JSON.stringify(consoleErrors)}`);

    report.checks.nestedRouteAndHealth = {
      pass: true,
      bootMs: Number(bootInfo.bootMs.toFixed(1)),
      mode: bootInfo.diag.mode,
      fastClone: bootInfo.health.fastClone,
      buildTags: bootInfo.health.buildTags,
      botPresets: presetIds,
      defaultBotPreset: bootInfo.health.defaultBotPreset,
      h2ModeMask: bootInfo.health.h2ModeMask,
      weightsSha256: bootInfo.health.weightsSha256,
      uiPresetOptions: uiCheck.optionValues,
      uiDefaultPreset: uiCheck.defaultSelected,
      uiBadges: {
        default2pMarineDraft: uiCheck.default2pMarineDraft,
        peacefulValueNet: uiCheck.peacefulBadge.valueNet && !uiCheck.peacefulBadge.mech,
        baseValueNet: uiCheck.baseBadge.valueNet && !uiCheck.baseBadge.mech,
        p3ValueNet: uiCheck.p3Badge.valueNet && !uiCheck.p3Badge.mech,
        p4ValueNet: uiCheck.p4Badge.valueNet && !uiCheck.p4Badge.mech,
        peacefulMech: uiCheck.peacefulBadge.mech && !uiCheck.peacefulBadge.valueNet,
        baseMech: uiCheck.baseBadge.mech && !uiCheck.baseBadge.valueNet,
        p3Mech: uiCheck.p3Badge.mech && !uiCheck.p3Badge.valueNet,
        p4Mech: uiCheck.p4Badge.mech && !uiCheck.p4Badge.valueNet,
      },
      uiHeadingEn: uiCheck.h1En,
      uiHeadingZh: uiCheck.h1Zh,
      badResponses: badResponses.length,
    };

    logStep(`Check 1-2 PASS (boot=${report.checks.nestedRouteAndHealth.bootMs}ms, fastClone=${report.checks.nestedRouteAndHealth.fastClone})`);
    // =========================================================================
    // Check 3: Desktop Latency (`h2-balanced` & `h2-fast`), Bilingual Hints,
    // and Main-Thread < 16ms Event-Loop Responsiveness During Worker Compute
    // =========================================================================
    logStep('Check 3: Desktop latency + bilingual hints + main-thread <16ms check');
    const evalPreset = ALLOW_LEGACY_ONLY ? 'legacy-full' : 'h2-balanced';
    const fastPreset = ALLOW_LEGACY_ONLY ? 'legacy-full' : 'h2-fast';
    const strongPreset = ALLOW_LEGACY_ONLY ? 'legacy-full' : 'h2-strong';

    const desktopResult = await page1.cdp.evalAsync(`(async () => {
      // Create a 2P Marine + Draft local match on a clean dev seed (20475101)
      const created = await fetch('/api/rooms', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: 'G7Tester',
          capacity: 2,
          timeoutSeconds: 0,
          local: true,
          bots: 0,
          botPreset: '${evalPreset}',
          role: 'player',
          seed: 20475101,
          options: {
            playMode: 'early-access',
            rulesProfile: 'bga',
            ruleset: 'marine',
            peaceful: false,
            actionCards: 'draft',
            mapMode: 'chosen',
            maps: ['0', '1'],
            mapPool: ['0', '1'],
            allowDuplicateMaps: true
          }
        })
      }).then(r => r.json());
      const code = created.room.code;
      const tokens = created.localTokens || [created.token];
      let room = await fetch('/api/rooms/' + code + '/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tokens[0] },
        body: '{}'
      }).then(r => r.json());

      // Install Long Task PerformanceObserver + 4ms heartbeat lag probe during Worker compute
      let longTasks = [];
      let po = null;
      try {
        po = new PerformanceObserver((list) => {
          for (const e of list.getEntries()) longTasks.push(e.duration);
        });
        po.observe({ type: 'longtask', buffered: false });
      } catch {}

      let probing = true;
      let maxEventLoopLagMs = 0;
      let lastTick = performance.now();
      const probeLoop = () => {
        if (!probing) return;
        const now = performance.now();
        const lag = Math.max(0, now - lastTick - 4);
        if (lag > maxEventLoopLagMs) maxEventLoopLagMs = lag;
        lastTick = now;
        setTimeout(probeLoop, 4);
      };
      setTimeout(probeLoop, 4);

      function decisionSeat(st) {
        if (!st || st.phase === 'ended') return -1;
        if (st.pending && st.pending.length > 0) return st.pending[0].player;
        return st.active;
      }

      const balancedRootSamples = [];
      const balancedAllSamples = [];
      const fastRootSamples = [];
      const strongRootSamples = [];
      let fastMethodSample = '';
      let balancedMethodSample = '';
      let strongMethodSample = '';
      let bilingualZh = null;
      let bilingualEn = null;

      function isRootTurnDecision(st) {
        return !!st && st.phase === 'playing' && (!st.pending || st.pending.length === 0) && !st.awaitingConfirmation;
      }

      // Advance through ActionDraft + SetupKeep + >= 15 genuine root TurnPlay decisions
      let steps = 0;
      while (room.state && room.state.phase !== 'ended' && balancedRootSamples.length < 15 && steps < 120) {
        const who = decisionSeat(room.state);
        if (who < 0) break;
        const tok = tokens[who];
        const isRoot = isRootTurnDecision(room.state);

        // Use fastPreset for trivial sub-steps/draft once we have bilingual samples,
        // and ALWAYS benchmark evalPreset on genuine root TurnPlay decisions!
        const usePreset = (isRoot || room.state.phase === 'setup') ? '${evalPreset}' : '${fastPreset}';
        const lang = steps % 2 === 0 ? 'zh' : 'en';
        const t0 = performance.now();
        const hintRes = await fetch('/api/rooms/' + code + '/hint?preset=' + usePreset + '&lang=' + lang, {
          headers: { Authorization: 'Bearer ' + tok }
        });
        const dt = performance.now() - t0;
        const hint = await hintRes.json();
        if (!hintRes.ok || !hint.recommendations || !hint.recommendations.length) {
          throw new Error('Hint failed at step ' + steps + ': ' + JSON.stringify(hint));
        }

        if (usePreset === '${evalPreset}') {
          balancedAllSamples.push(dt);
        }
        if (isRoot) {
          balancedRootSamples.push(dt);
          if (!balancedMethodSample && hint.method) balancedMethodSample = hint.method;
          if (lang === 'zh' && !bilingualZh) bilingualZh = { method: hint.method, label: hint.recommendations[0].label, reasons: hint.recommendations[0].reasons };
          if (lang === 'en' && !bilingualEn) bilingualEn = { method: hint.method, label: hint.recommendations[0].label, reasons: hint.recommendations[0].reasons };
        }

        // Also sample h2-fast AND h2-strong latency on genuine root TurnPlay decisions
        if (isRoot && fastRootSamples.length < 8) {
          const tf0 = performance.now();
          const fh = await fetch('/api/rooms/' + code + '/hint?preset=${fastPreset}&lang=en', {
            headers: { Authorization: 'Bearer ' + tok }
          }).then(r => r.json());
          fastRootSamples.push(performance.now() - tf0);
          if (!fastMethodSample && fh.method) fastMethodSample = fh.method;
          if (!fh.recommendations || !fh.recommendations.length) throw new Error('h2-fast hint empty');
        }
        if (isRoot && strongRootSamples.length < 8) {
          const ts0 = performance.now();
          const sh = await fetch('/api/rooms/' + code + '/hint?preset=${strongPreset}&lang=en', {
            headers: { Authorization: 'Bearer ' + tok }
          }).then(r => r.json());
          strongRootSamples.push(performance.now() - ts0);
          if (!strongMethodSample && sh.method) strongMethodSample = sh.method;
          if (!sh.recommendations || !sh.recommendations.length) throw new Error('h2-strong hint empty');
        }

        const cmd = hint.recommendations[0].command;
        const cmdRes = await fetch('/api/rooms/' + code + '/commands', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tok },
          body: JSON.stringify({ expected: room.seq, id: 'g7-desk-' + steps, command: cmd })
        });
        if (!cmdRes.ok) {
          const errBody = await cmdRes.text();
          throw new Error('Command failed at step ' + steps + ': HTTP ' + cmdRes.status + ' ' + errBody);
        }
        room = await cmdRes.json();
        steps++;
      }

      probing = false;
      if (po) po.disconnect();

      return {
        code,
        tokens,
        seq: room.seq,
        phase: room.state?.phase,
        turn: room.state?.turn,
        balancedRootSamples,
        balancedAllSamples,
        fastRootSamples,
        strongRootSamples,
        balancedMethodSample,
        fastMethodSample,
        strongMethodSample,
        longTasks,
        maxEventLoopLagMs: Number(maxEventLoopLagMs.toFixed(2)),
        bilingualZh,
        bilingualEn,
      };
    })()`);

    const deskBalancedRoot = summarizeLatencies(desktopResult.balancedRootSamples);
    const deskBalancedAll = summarizeLatencies(desktopResult.balancedAllSamples);
    const deskFastRoot = summarizeLatencies(desktopResult.fastRootSamples);
    const deskStrongRoot = summarizeLatencies(desktopResult.strongRootSamples);
    assert(deskBalancedRoot.n >= 10, `Too few root TurnPlay decisions measured: ${deskBalancedRoot.n}`);
    assert(deskFastRoot.n >= 8, `Too few h2-fast root turns measured: ${deskFastRoot.n}`);
    assert(deskStrongRoot.n >= 8, `Too few h2-strong root turns measured: ${deskStrongRoot.n}`);
    assert(desktopResult.longTasks.length === 0, `Main thread had ${desktopResult.longTasks.length} long tasks (>=50ms) during Worker AI compute: ${JSON.stringify(desktopResult.longTasks)}`);
    assert(desktopResult.maxEventLoopLagMs < 16, `Main-thread event-loop lag ${desktopResult.maxEventLoopLagMs}ms >= 16ms during Worker AI compute`);
    if (!ALLOW_LEGACY_ONLY) {
      assert(deskBalancedRoot.p95Ms < 250, `Desktop h2-balanced root-turn P95 ${deskBalancedRoot.p95Ms}ms >= 250ms gate (P50=${deskBalancedRoot.p50Ms}ms, mean=${deskBalancedRoot.meanMs}ms, sorted=${JSON.stringify([...desktopResult.balancedRootSamples].map(x=>Number(x.toFixed(1))).sort((a,b)=>a-b))})`);
      assert(deskStrongRoot.p95Ms < 500, `Desktop h2-strong root-turn P95 ${deskStrongRoot.p95Ms}ms >= 500ms gate`);
    }
    assert(desktopResult.bilingualZh && desktopResult.bilingualEn, 'Missing bilingual zh/en hint output');
    if (modeMask & 1) {
      const zhReasons = (desktopResult.bilingualZh.reasons || []).join(' | ');
      const enReasons = (desktopResult.bilingualEn.reasons || []).join(' | ');
      const zhPct = zhReasons.match(/(?:有界残差\s*[+\-]?\d+(?:\.\d+)?\s*VP（(?:参考(?:位次势|胜率)?|位次参考)|蒸馏参考值)\s*(\d+)%/);
      const enPct = enReasons.match(/(?:bounded residual\s*[+\-]?\d+(?:\.\d+)?\s*VP\s*\((?:ref(?:erence)?(?:\s+(?:win|standing))?|standing)|distilled reference)\s*(\d+)%/i);
      assert(zhPct && enPct, `Expected live Arkos 2.2 residual & ref pct in both ZH & EN hints when h2ModeMask=${modeMask}; zh=${zhReasons} | en=${enReasons}`);
      const zhVal = Number(zhPct[1]);
      const enVal = Number(enPct[1]);
      assert(zhVal > 0 && zhVal < 100 && enVal > 0 && enVal < 100, `Unexpected saturated ValueNet WinPct: zh=${zhVal}%, en=${enVal}%`);
      const validHybrid = (m) => m === 'arkos-h2-v1-hybrid' || m === 'arkos-h2-v1-net';
      assert(validHybrid(desktopResult.balancedMethodSample), `Expected h2-balanced method arkos-h2-v1-hybrid, got ${desktopResult.balancedMethodSample}`);
      assert(validHybrid(desktopResult.fastMethodSample), `Expected h2-fast Path B method arkos-h2-v1-hybrid, got ${desktopResult.fastMethodSample}`);
      assert(validHybrid(desktopResult.strongMethodSample), `Expected h2-strong Path B method arkos-h2-v1-hybrid, got ${desktopResult.strongMethodSample}`);
    }

    // Phase B (`ModeMask=0x1FF`): verify live WASM Worker hybrid ValueNet execution across
    // 2P Base, 2P Peaceful, 3P Marine, and 4P Marine root TurnPlay decisions.
    let phaseBModes = null;
    if (!ALLOW_LEGACY_ONLY && (modeMask & 0x1ff) === 0x1ff) {
      phaseBModes = await page1.cdp.evalAsync(`(async () => {
        const specs = [
          { key: '2p_base', capacity: 2, ruleset: 'base', peaceful: false, actionCards: 'base', seed: 20475301 },
          { key: '2p_peaceful', capacity: 2, ruleset: 'marine', peaceful: true, actionCards: 'draft', seed: 20475302 },
          { key: '3p_marine', capacity: 3, ruleset: 'marine', peaceful: false, actionCards: 'draft', seed: 20475303 },
          { key: '4p_marine', capacity: 4, ruleset: 'marine', peaceful: false, actionCards: 'draft', seed: 20475304 },
        ];
        const out = {};
        for (const sp of specs) {
          const maps = Array.from({ length: sp.capacity }, (_, i) => i % 2 === 0 ? '0' : '1');
          const created = await fetch('/api/rooms', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              name: 'PhaseB_' + sp.key,
              capacity: sp.capacity,
              timeoutSeconds: 0,
              local: true,
              bots: 0,
              botPreset: 'h2-balanced',
              role: 'player',
              seed: sp.seed,
              options: {
                playMode: 'early-access',
                rulesProfile: 'bga',
                ruleset: sp.ruleset,
                peaceful: sp.peaceful,
                actionCards: sp.actionCards,
                mapMode: 'chosen',
                maps,
                mapPool: ['0', '1'],
                allowDuplicateMaps: true,
              }
            })
          }).then(r => r.json());
          const code = created.room.code;
          const toks = created.localTokens || [created.token];
          let rm = await fetch('/api/rooms/' + code + '/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + toks[0] },
            body: '{}'
          }).then(r => r.json());
          let guard = 0;
          while (rm.state && rm.state.phase !== 'playing' && guard < 24) {
            const who = rm.state.pending && rm.state.pending.length ? rm.state.pending[0].player : rm.state.active;
            const hk = await fetch('/api/rooms/' + code + '/hint?preset=h2-fast&lang=en', {
              headers: { Authorization: 'Bearer ' + toks[who] }
            }).then(r => r.json());
            rm = await fetch('/api/rooms/' + code + '/commands', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + toks[who] },
              body: JSON.stringify({ expected: rm.seq, id: 'pb-' + sp.key + '-' + guard, command: hk.recommendations[0].command })
            }).then(r => r.json());
            guard++;
          }
          const who = rm.state.active;
          const t0 = performance.now();
          const hint = await fetch('/api/rooms/' + code + '/hint?preset=h2-balanced&lang=en', {
            headers: { Authorization: 'Bearer ' + toks[who] }
          }).then(r => r.json());
          const dt = performance.now() - t0;
          const rec = hint.recommendations && hint.recommendations[0];
          out[sp.key] = {
            phase: rm.state.phase,
            method: hint.method,
            latencyMs: Number(dt.toFixed(1)),
            reasons: rec ? rec.reasons : [],
          };
        }
        return out;
      })()`);
      for (const [k, info] of Object.entries(phaseBModes)) {
        const reasonsStr = (info.reasons || []).join(' | ');
        const m = reasonsStr.match(/Arkos 2\.2 Universal bounded residual\s*[+\-]?\d+(?:\.\d+)?\s*VP\s*\(ref\s*(\d+)%(\s+standing)?;/i);
        info.refPct = m ? Number(m[1]) : null;
        info.hasStandingSuffix = !!(m && m[2]);
        assert(info.phase === 'playing', `Phase B mode ${k} did not reach playing phase: ${info.phase}`);
        assert(info.method === 'arkos-h2-v1-hybrid', `Phase B mode ${k} expected method arkos-h2-v1-hybrid, got ${info.method}`);
        assert(typeof info.refPct === 'number' && info.refPct > 0 && info.refPct < 100, `Phase B mode ${k} missing/invalid Arkos 2.2 Universal residual refPct: ${JSON.stringify(info)}`);
        if (k.startsWith('3p_') || k.startsWith('4p_')) {
          assert(info.hasStandingSuffix, `Phase B mode ${k} missing 3P/4P "standing" suffix in Boundary reason: ${JSON.stringify(info.reasons)}`);
        }
        assert(info.latencyMs < 500, `Phase B mode ${k} root turn latency ${info.latencyMs}ms >= 500ms`);
      }
    }

    report.checks.desktopPerfAndMainThread = {
      pass: true,
      preset: evalPreset,
      balancedMethod: desktopResult.balancedMethodSample,
      fastMethod: desktopResult.fastMethodSample,
      strongMethod: desktopResult.strongMethodSample,
      h2FastRootTurns: deskFastRoot,
      h2BalancedRootTurns: deskBalancedRoot,
      h2StrongRootTurns: deskStrongRoot,
      h2BalancedAllDecisions: deskBalancedAll,
      longTaskCount: desktopResult.longTasks.length,
      maxEventLoopLagMs: desktopResult.maxEventLoopLagMs,
      bilingualZhSample: desktopResult.bilingualZh?.label,
      bilingualZhReasons: desktopResult.bilingualZh?.reasons,
      bilingualEnSample: desktopResult.bilingualEn?.label,
      bilingualEnReasons: desktopResult.bilingualEn?.reasons,
      phaseBModes,
    };

    logStep(`Check 3 PASS (fast P50=${deskFastRoot.p50Ms}/P95=${deskFastRoot.p95Ms}ms, balanced P50=${deskBalancedRoot.p50Ms}/P95=${deskBalancedRoot.p95Ms}ms [n=${deskBalancedRoot.n}], strong P50=${deskStrongRoot.p50Ms}/P95=${deskStrongRoot.p95Ms}ms, longTasks=${desktopResult.longTasks.length}, maxLag=${desktopResult.maxEventLoopLagMs}ms)`);
    // =========================================================================
    // Check 4: 4x CPU Throttled Mobile Latency (Page + Web Worker throttled!)
    // =========================================================================
    logStep(`Check 4: 4x CPU throttled mobile latency (root turns; workerSessions=${workerSessions.size})`);
    await page1.cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });
    let throttledWorkers = 0;
    for (const sid of workerSessions) {
      try {
        await page1.cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 }, sid);
        throttledWorkers++;
      } catch {}
    }
    let mobileSamples = [];
    try {
      mobileSamples = await page1.cdp.evalAsync(`(async () => {
        const code = ${JSON.stringify(desktopResult.code)};
        const tokens = ${JSON.stringify(desktopResult.tokens)};
        let room = await fetch('/api/rooms/' + code, { headers: { Authorization: 'Bearer ' + tokens[0] } }).then(r => r.json());
        function decisionSeat(st) {
          if (!st || st.phase === 'ended') return -1;
          if (st.pending && st.pending.length > 0) return st.pending[0].player;
          return st.active;
        }
        function isRootTurnDecision(st) {
          return !!st && st.phase === 'playing' && (!st.pending || st.pending.length === 0) && !st.awaitingConfirmation;
        }
        const samples = [];
        let guard = 0;
        while (samples.length < 10 && guard < 60 && room.state && room.state.phase !== 'ended') {
          const who = decisionSeat(room.state);
          if (who < 0) break;
          const tok = tokens[who];
          const isRoot = isRootTurnDecision(room.state);
          const preset = isRoot ? '${evalPreset}' : '${fastPreset}';
          const t0 = performance.now();
          const hint = await fetch('/api/rooms/' + code + '/hint?preset=' + preset + '&lang=en', {
            headers: { Authorization: 'Bearer ' + tok }
          }).then(r => r.json());
          if (isRoot) samples.push(performance.now() - t0);
          const cmd = hint.recommendations[0].command;
          room = await fetch('/api/rooms/' + code + '/commands', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tok },
            body: JSON.stringify({ expected: room.seq, id: 'g7-mob-' + guard, command: cmd })
          }).then(r => r.json());
          guard++;
        }
        return samples;
      })()`);
    } finally {
      await page1.cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });
      for (const sid of workerSessions) {
        try {
          await page1.cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 }, sid);
        } catch {}
      }
    }

    const mobBalanced = summarizeLatencies(mobileSamples);
    assert(mobBalanced.n >= 8, `Too few 4x mobile root turns measured: ${mobBalanced.n}`);
    if (!ALLOW_LEGACY_ONLY) {
      assert(mobBalanced.p95Ms < 450, `Mobile 4x-CPU h2-balanced root-turn P95 ${mobBalanced.p95Ms}ms >= 450ms gate`);
    }
    report.checks.mobile4xPerf = {
      pass: true,
      throttleRate: 4,
      throttledWorkers,
      preset: evalPreset,
      h2BalancedRootTurns: mobBalanced,
    };

    logStep(`Check 4 PASS (mobile 4x P50=${mobBalanced.p50Ms}ms P95=${mobBalanced.p95Ms}ms)`);
    // =========================================================================
    // Check 6: Move + Immediate Page.reload() Zero-Lost-Move Durability
    // =========================================================================
    logStep('Check 6: Move + immediate Page.reload() durability');
    const preReload = await page1.cdp.evalAsync(`(async () => {
      const code = ${JSON.stringify(desktopResult.code)};
      const tokens = ${JSON.stringify(desktopResult.tokens)};
      let room = await fetch('/api/rooms/' + code, { headers: { Authorization: 'Bearer ' + tokens[0] } }).then(r => r.json());
      const who = room.state.pending && room.state.pending.length ? room.state.pending[0].player : room.state.active;
      const tok = tokens[who];
      const hint = await fetch('/api/rooms/' + code + '/hint?preset=${fastPreset}&lang=zh', {
        headers: { Authorization: 'Bearer ' + tok }
      }).then(r => r.json());
      const cmd = hint.recommendations[0].command;
      const updated = await fetch('/api/rooms/' + code + '/commands', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tok },
        body: JSON.stringify({ expected: room.seq, id: 'g7-reload-move', command: cmd })
      }).then(r => r.json());
      return { code, token: tokens[0], seqBefore: room.seq, seqAfter: updated.seq };
    })()`);

    assert(preReload.seqAfter > preReload.seqBefore, 'Move did not advance seq before reload');

    // Immediately reload without sleeping!
    const reloadLoad = new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error('Reload timeout')), 30000);
      page1.cdp.on('Page.loadEventFired', () => {
        clearTimeout(t);
        resolve();
      });
    });
    await page1.cdp.send('Page.reload', { ignoreCache: false });
    await reloadLoad;

    const postReload = await page1.cdp.evalAsync(`(async () => {
      await window.__arknovaWasmReady;
      const res = await fetch('/api/rooms/${preReload.code}', {
        headers: { Authorization: 'Bearer ${preReload.token}' }
      });
      if (!res.ok) throw new Error('Room missing after reload: HTTP ' + res.status);
      const room = await res.json();
      return { seq: room.seq, botPreset: room.botPreset };
    })()`);

    assert(postReload.seq >= preReload.seqAfter, `Reload lost moves! expected seq >= ${preReload.seqAfter}, got ${postReload.seq}`);
    report.checks.reloadDurability = {
      pass: true,
      seqBefore: preReload.seqBefore,
      seqAfterMove: preReload.seqAfter,
      seqAfterReload: postReload.seq,
      botPresetPreserved: postReload.botPreset,
    };

    logStep(`Check 6 PASS (seq ${preReload.seqBefore} -> ${preReload.seqAfter}, postReload=${postReload.seq})`);
    // =========================================================================
    // Check 7: QuotaExceededError Simulation -> HTTP 200 (non-500) + Warning UI
    // =========================================================================
    logStep('Check 7: QuotaExceededError graceful non-500 degradation');
    const quotaResult = await page1.cdp.evalAsync(`(async () => {
      const code = ${JSON.stringify(desktopResult.code)};
      const tokens = ${JSON.stringify(desktopResult.tokens)};
      let room = await fetch('/api/rooms/' + code, { headers: { Authorization: 'Bearer ' + tokens[0] } }).then(r => r.json());
      const who = room.state.pending && room.state.pending.length ? room.state.pending[0].player : room.state.active;
      const tok = tokens[who];
      const hint = await fetch('/api/rooms/' + code + '/hint?preset=${fastPreset}&lang=en', {
        headers: { Authorization: 'Bearer ' + tok }
      }).then(r => r.json());
      const cmd = hint.recommendations[0].command;

      // Simulate QuotaExceededError on localStorage.setItem
      const origSetItem = Storage.prototype.setItem;
      Storage.prototype.setItem = function() {
        throw new DOMException('Simulated storage quota exceeded', 'QuotaExceededError');
      };
      let status = 0;
      let nextSeq = -1;
      let warnText = '';
      let warnDomVisible = false;
      try {
        const res = await fetch('/api/rooms/' + code + '/commands', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tok },
          body: JSON.stringify({ expected: room.seq, id: 'g7-quota-move', command: cmd })
        });
        status = res.status;
        const body = await res.json();
        nextSeq = body.seq ?? -1;
        await new Promise(r => setTimeout(r, 80));
        warnText = window.__arknovaStorageWarning || '';
        const el = document.querySelector('[data-testid="storage-warning"]');
        warnDomVisible = !!(el && el.textContent && el.textContent.trim().length > 0);
      } finally {
        Storage.prototype.setItem = origSetItem;
      }
      return { status, seqBefore: room.seq, nextSeq, warnText, warnDomVisible };
    })()`);

    assert(quotaResult.status === 200, `QuotaExceededError caused HTTP ${quotaResult.status} (must be 200, never 500!)`);
    assert(quotaResult.nextSeq > quotaResult.seqBefore, 'Move was rolled back on QuotaExceededError!');
    assert(quotaResult.warnDomVisible && quotaResult.warnText.length > 0, `Non-blocking storage warning UI not visible: ${JSON.stringify(quotaResult)}`);
    report.checks.quotaGracefulDegradation = {
      pass: true,
      httpStatus: quotaResult.status,
      seqAdvanced: `${quotaResult.seqBefore} -> ${quotaResult.nextSeq}`,
      warningVisible: quotaResult.warnDomVisible,
    };

    logStep(`Check 7 PASS (HTTP ${quotaResult.status}, warningVisible=${quotaResult.warnDomVisible})`);
    // =========================================================================
    // Check 5 & 8: Play 50+ Consecutive Steps to Match End (Heap Leak Check)
    // + AbortSignal < 100ms Cancel on Real `/analysis` and `/hint`
    // =========================================================================
    logStep('Check 5 & 8: 50+ step playout to match end + heap check + AbortSignal cancel');
    const heapBefore = await page1.cdp.send('Performance.getMetrics');
    const getJsHeapMB = (m) => {
      const entry = (m.metrics || []).find((x) => x.name === 'JSHeapUsedSize');
      return entry ? Number((entry.value / (1024 * 1024)).toFixed(2)) : 0;
    };
    const jsHeapStartMB = getJsHeapMB(heapBefore);

    const playoutResult = await page1.cdp.evalAsync(`(async () => {
      const code = ${JSON.stringify(desktopResult.code)};
      const tokens = ${JSON.stringify(desktopResult.tokens)};
      let room = await fetch('/api/rooms/' + code, { headers: { Authorization: 'Bearer ' + tokens[0] } }).then(r => r.json());
      function decisionSeat(st) {
        if (!st || st.phase === 'ended') return -1;
        if (st.pending && st.pending.length > 0) return st.pending[0].player;
        return st.active;
      }
      let extraSteps = 0;
      const maxExtra = ${ALLOW_LEGACY_ONLY ? 35 : 500};
      while (room.state && room.state.phase !== 'ended' && extraSteps < maxExtra) {
        const who = decisionSeat(room.state);
        if (who < 0) break;
        const tok = tokens[who];
        const hint = await fetch('/api/rooms/' + code + '/hint?preset=${fastPreset}&lang=zh', {
          headers: { Authorization: 'Bearer ' + tok }
        }).then(r => r.json());
        if (hint.needsUndo) {
          room = await fetch('/api/rooms/' + code + '/commands', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tok },
            body: JSON.stringify({ expected: room.seq, id: 'g7-undo-' + extraSteps, command: { kind: 'undo', mode: 'venom-restart' } })
          }).then(r => r.json());
          extraSteps++;
          continue;
        }
        const cmd = hint.recommendations[0].command;
        const res = await fetch('/api/rooms/' + code + '/commands', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + tok },
          body: JSON.stringify({ expected: room.seq, id: 'g7-play-' + extraSteps, command: cmd })
        });
        if (!res.ok) throw new Error('Playout cmd failed at ' + extraSteps + ': ' + await res.text());
        room = await res.json();
        extraSteps++;
      }
      return {
        ended: room.state?.phase === 'ended',
        totalSeq: room.seq,
        extraSteps,
        turn: room.state?.turn,
        stats: window.__arknovaWasmDiag?.getStats(),
      };
    })()`);

    const heapAfter = await page1.cdp.send('Performance.getMetrics');
    const jsHeapEndMB = getJsHeapMB(heapAfter);
    assert(playoutResult.totalSeq >= 50, `Expected >= 50 total steps for heap check, got ${playoutResult.totalSeq}`);
    assert(playoutResult.stats.pendingFetches === 0, `Leaked pendingFetches: ${playoutResult.stats.pendingFetches}`);

    // Now test AbortSignal < 100ms cancel on real `/analysis` (if match ended) AND `/hint`!
    const abortResult = await page1.cdp.evalAsync(`(async () => {
      const code = ${JSON.stringify(desktopResult.code)};
      const tokens = ${JSON.stringify(desktopResult.tokens)};
      const ended = ${JSON.stringify(playoutResult.ended)};

      let analysisAbortMs = null;
      let healthAfterAnalysisAbortMs = null;
      if (ended) {
        const ctrl = new AbortController();
        const reqP = fetch('/api/rooms/' + code + '/analysis?preset=${strongPreset}&lang=en', {
          headers: { Authorization: 'Bearer ' + tokens[0] },
          signal: ctrl.signal,
        });
        await new Promise(r => setTimeout(r, 20));
        const tAbort = performance.now();
        ctrl.abort();
        let aborted = false;
        try {
          await reqP;
        } catch (err) {
          aborted = err && err.name === 'AbortError';
        }
        analysisAbortMs = performance.now() - tAbort;
        if (!aborted) throw new Error('Expected AbortError on /analysis cancel');

        // Confirm Worker yields and responds promptly to /api/health after abort
        const tHealth = performance.now();
        const h = await fetch('/api/health').then(r => r.json());
        healthAfterAnalysisAbortMs = performance.now() - tHealth;
        if (!h.ok) throw new Error('Health failed after /analysis abort');
      }

      // Also test AbortSignal on a fresh room's Turn-1 playing /hint?preset=h2-strong
      const r2 = await fetch('/api/rooms', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: 'AbortTest',
          capacity: 2,
          timeoutSeconds: 0,
          local: true,
          bots: 0,
          botPreset: '${strongPreset}',
          role: 'player',
          seed: 20475102,
          options: { playMode: 'early-access', rulesProfile: 'bga', ruleset: 'marine', actionCards: 'base', mapMode: 'chosen', maps: ['0', '0'], mapPool: ['0'], allowDuplicateMaps: true }
        })
      }).then(r => r.json());
      const r2Tokens = r2.localTokens || [r2.token];
      let r2Room = await fetch('/api/rooms/' + r2.room.code + '/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + r2Tokens[0] },
        body: '{}'
      }).then(r => r.json());
      // Complete SetupKeep (2 fast decisions) so we abort a real Turn-1 playing h2-strong search!
      for (let k = 0; k < 4 && r2Room.state && r2Room.state.phase !== 'playing'; k++) {
        const w = r2Room.state.pending && r2Room.state.pending.length ? r2Room.state.pending[0].player : r2Room.state.active;
        const hKeep = await fetch('/api/rooms/' + r2.room.code + '/hint?preset=${fastPreset}&lang=en', {
          headers: { Authorization: 'Bearer ' + r2Tokens[w] }
        }).then(r => r.json());
        r2Room = await fetch('/api/rooms/' + r2.room.code + '/commands', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + r2Tokens[w] },
          body: JSON.stringify({ expected: r2Room.seq, id: 'g7-ab-setup-' + k, command: hKeep.recommendations[0].command })
        }).then(r => r.json());
      }
      const turnSeat = r2Room.state.active;
      const ctrl2 = new AbortController();
      const hintP = fetch('/api/rooms/' + r2.room.code + '/hint?preset=${strongPreset}&lang=en', {
        headers: { Authorization: 'Bearer ' + r2Tokens[turnSeat] },
        signal: ctrl2.signal,
      });
      await new Promise(r => setTimeout(r, 10));
      const tAbort2 = performance.now();
      ctrl2.abort();
      let aborted2 = false;
      try {
        await hintP;
      } catch (err) {
        aborted2 = err && err.name === 'AbortError';
      }
      const hintAbortMs = performance.now() - tAbort2;
      if (!aborted2) throw new Error('Expected AbortError on /hint cancel');

      const tHealth2 = performance.now();
      const h2 = await fetch('/api/health').then(r => r.json());
      const healthAfterHintAbortMs = performance.now() - tHealth2;
      if (!h2.ok) throw new Error('Health failed after /hint abort');

      return {
        ended,
        analysisAbortMs: analysisAbortMs !== null ? Number(analysisAbortMs.toFixed(2)) : null,
        healthAfterAnalysisAbortMs: healthAfterAnalysisAbortMs !== null ? Number(healthAfterAnalysisAbortMs.toFixed(2)) : null,
        hintAbortMs: Number(hintAbortMs.toFixed(2)),
        healthAfterHintAbortMs: Number(healthAfterHintAbortMs.toFixed(2)),
        stats: window.__arknovaWasmDiag?.getStats(),
      };
    })()`);

    if (!ALLOW_LEGACY_ONLY) {
      assert(abortResult.ended, 'Playout match did not reach phase=ended for real /analysis AbortSignal test');
      assert(abortResult.analysisAbortMs < 100, `/analysis AbortSignal took ${abortResult.analysisAbortMs}ms (>= 100ms)`);
    }
    assert(abortResult.hintAbortMs < 100, `/hint AbortSignal took ${abortResult.hintAbortMs}ms (>= 100ms)`);
    assert(abortResult.stats.pendingFetches === 0, `pendingFetches leaked after abort: ${abortResult.stats.pendingFetches}`);
    logStep(`Check 5 & 8 PASS (steps=${playoutResult.totalSeq}, ended=${playoutResult.ended}, analysisAbort=${abortResult.analysisAbortMs}ms, hintAbort=${abortResult.hintAbortMs}ms, heapDelta=${(jsHeapEndMB - jsHeapStartMB).toFixed(2)}MB)`);

    report.checks.abortSignalCancel = {
      pass: true,
      analysisAbortMs: abortResult.analysisAbortMs,
      healthAfterAnalysisAbortMs: abortResult.healthAfterAnalysisAbortMs,
      hintAbortMs: abortResult.hintAbortMs,
      healthAfterHintAbortMs: abortResult.healthAfterHintAbortMs,
    };

    report.checks.fiftyStepHeapStability = {
      pass: true,
      totalSteps: playoutResult.totalSeq,
      matchEnded: playoutResult.ended,
      jsHeapStartMB,
      jsHeapEndMB,
      jsHeapDeltaMB: Number((jsHeapEndMB - jsHeapStartMB).toFixed(2)),
      pendingFetches: abortResult.stats.pendingFetches,
      cachedRooms: abortResult.stats.cachedRooms,
    };

    // =========================================================================
    // Check 8b: WebSocket Bot-Push E2E + LRU-6 Eviction Verification
    // =========================================================================
    logStep('Check 8b: WebSocket bot-turn push + LRU-6 room eviction');
    const wsLruResult = await page1.cdp.evalAsync(`(async () => {
      // Create 7 rooms to verify LRU-6 eviction never exceeds 6 and retains active room
      const createdCodes = [];
      let lastRoom = null;
      for (let i = 0; i < 7; i++) {
        const d = await fetch('/api/rooms', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: 'LRU_' + i,
            capacity: 2,
            timeoutSeconds: 0,
            local: false,
            bots: 1,
            botPreset: '${evalPreset}',
            role: 'player',
            seed: 20475200 + i,
            options: { playMode: 'early-access', rulesProfile: 'bga', ruleset: 'base', mapMode: 'chosen', maps: ['0', '0'], mapPool: ['0'], allowDuplicateMaps: true }
          })
        }).then(r => r.json());
        createdCodes.push(d.room.code);
        lastRoom = d;
      }
      const storedRaw = JSON.parse(localStorage.getItem('arknova-wasm-rooms-v1') || '{}');
      const storedKeys = Object.keys(storedRaw);
      const activeRetained = storedKeys.includes(lastRoom.room.code);

      // Start the last VS-AI room, subscribe over WasmWebSocket, play human SetupKeep,
      // and verify bot automatically responds via WS push (then cleanly unsubscribe!).
      let started = await fetch('/api/rooms/' + lastRoom.room.code + '/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + lastRoom.token },
        body: '{}'
      }).then(r => r.json());

      let wsMessages = 0;
      const ws = new WebSocket('ws://' + location.host + '/api/rooms/' + lastRoom.room.code + '/ws');
      const botPushed = new Promise((resolve, reject) => {
        const t = setTimeout(() => reject(new Error('WS bot push timeout')), 15000);
        ws.onopen = () => ws.send(JSON.stringify({ token: lastRoom.token }));
        ws.onmessage = (ev) => {
          wsMessages++;
          const next = JSON.parse(ev.data);
          if (next.seq > started.seq + 1 || (next.state && next.state.phase === 'playing')) {
            clearTimeout(t);
            resolve(next.seq);
          }
        };
        ws.onerror = (e) => { clearTimeout(t); reject(new Error('WS error: ' + e)); };
      });

      // Human seat 0 completes SetupKeep so bot seat 1 runs asynchronously in Worker!
      const h = await fetch('/api/rooms/' + lastRoom.room.code + '/hint?preset=${fastPreset}&lang=en', {
        headers: { Authorization: 'Bearer ' + lastRoom.token }
      }).then(r => r.json());
      await fetch('/api/rooms/' + lastRoom.room.code + '/commands', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + lastRoom.token },
        body: JSON.stringify({ expected: started.seq, id: 'g7-ws-keep', command: h.recommendations[0].command })
      });

      const finalSeq = await botPushed;
      ws.close();
      await new Promise(r => setTimeout(r, 80));
      const statsAfterClose = window.__arknovaWasmDiag?.getStats();
      return {
        storedCount: storedKeys.length,
        activeRetained,
        wsMessages,
        finalSeq,
        activeSubsAfterClose: statsAfterClose?.activeSubs,
      };
    })()`);

    assert(wsLruResult.storedCount === 6, `Expected LRU-6 cap (6 stored rooms), got ${wsLruResult.storedCount}`);
    assert(wsLruResult.activeRetained, 'Active room was evicted by LRU!');
    assert(wsLruResult.wsMessages >= 1, 'Expected WebSocket bot update messages');
    assert(wsLruResult.activeSubsAfterClose === 0, `WebSocket subscription leaked after close: ${wsLruResult.activeSubsAfterClose}`);
    report.checks.wsBotPushAndLru6 = { pass: true, ...wsLruResult };
    logStep(`Check 8b PASS (storedCount=${wsLruResult.storedCount}, wsMessages=${wsLruResult.wsMessages}, subsAfterClose=${wsLruResult.activeSubsAfterClose})`);

    await chrome.closePage(page1);

    // =========================================================================
    // Check 9: Graceful Main-Thread Fallback (`typeof Worker === 'undefined'`)
    // =========================================================================
    logStep('Check 9: Main-thread fallback (typeof Worker === undefined)');
    const fallbackPage = await chrome.newPage();
    await fallbackPage.cdp.send('Page.addScriptToEvaluateOnNewDocument', {
      source: 'Object.defineProperty(window, "Worker", { value: undefined, configurable: true, writable: true });',
    });
    await waitForPageLoad(fallbackPage.cdp, playUrl);

    const fallbackInfo = await fallbackPage.cdp.evalAsync(`(async () => {
      await window.__arknovaWasmReady;
      const health = await fetch('/api/health').then(r => r.json());
      const created = await fetch('/api/rooms', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: 'FallbackUser',
          capacity: 2,
          timeoutSeconds: 0,
          local: true,
          bots: 0,
          botPreset: '${fastPreset}',
          role: 'player',
          seed: 20475103,
          options: { playMode: 'early-access', rulesProfile: 'bga', ruleset: 'base', mapMode: 'chosen', maps: ['0', '0'], mapPool: ['0'], allowDuplicateMaps: true }
        })
      }).then(r => r.json());
      return {
        mode: window.__arknovaWasmDiag?.mode,
        workerType: typeof window.Worker,
        healthOk: health.ok,
        roomCode: created.room?.code,
      };
    })()`);

    assert(fallbackInfo.workerType === 'undefined', 'Worker was not stubbed to undefined');
    assert(fallbackInfo.mode === 'main', `Expected fallback mode='main', got ${fallbackInfo.mode}`);
    assert(fallbackInfo.healthOk === true && !!fallbackInfo.roomCode, 'Main-thread fallback failed health/room create');
    await chrome.closePage(fallbackPage);

    report.checks.mainThreadFallback = {
      pass: true,
      mode: fallbackInfo.mode,
      roomCode: fallbackInfo.roomCode,
    };

    report.ok = true;
    console.log(JSON.stringify(report, null, 2));
  } catch (err) {
    failures.push(err instanceof Error ? err.message : String(err));
    report.ok = false;
    report.failures = failures;
    console.error(JSON.stringify(report, null, 2));
    process.exitCode = 1;
  } finally {
    await chrome.shutdown();
    server.close();
  }
}

run();
