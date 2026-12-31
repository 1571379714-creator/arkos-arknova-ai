(() => {
  if (typeof window === 'undefined' || window.__arknovaWasmInstalled) return;
  window.__arknovaWasmInstalled = true;

  const nativeFetch = window.fetch.bind(window);
  const NativeWebSocket = window.WebSocket;

  const STORAGE_KEY = 'arknova-wasm-rooms-v1';
  const STORAGE_META_KEY = 'arknova-wasm-rooms-meta-v1';
  const LOCALE_KEY = 'arknova-locale';
  const MAX_ROOMS = 6;

  // Pre-resolve all asset URLs against window.location.href on the main thread
  // BEFORE spawning the Web Worker so nested routes (e.g. /play under GitHub Pages
  // subpath BASE_PATH=/arkos-arknova-ai) never suffer relative-path 404s.
  const currentScriptUrl =
    document.currentScript && document.currentScript.src ? document.currentScript.src : window.location.href;

  function resolveAssetUrl(raw, fallbackFile) {
    if (raw && typeof raw === 'string') {
      return new URL(raw, window.location.href).href;
    }
    return new URL(fallbackFile, currentScriptUrl).href;
  }

  const absWorkerUrl = resolveAssetUrl(window.__ARKNOVA_WORKER_URL, './wasm-worker.js');
  const absWasmUrl = resolveAssetUrl(window.__ARKNOVA_WASM_URL, './arknova.wasm');
  const absWasmExecUrl = resolveAssetUrl(window.__ARKNOVA_WASM_EXEC_URL, './wasm_exec.js');

  function currentLocale() {
    try {
      const param = new URLSearchParams(window.location.search).get('lang');
      if (param && param.toLowerCase().startsWith('en')) return 'en';
      if (param && param.toLowerCase().startsWith('zh')) return 'zh';
      const saved = window.localStorage.getItem(LOCALE_KEY);
      if (saved === 'en' || saved === 'zh') return saved;
    } catch {
      /* ignore */
    }
    return 'zh';
  }

  function createAbortError() {
    if (typeof DOMException === 'function') {
      return new DOMException('The operation was aborted.', 'AbortError');
    }
    const err = new Error('The operation was aborted.');
    err.name = 'AbortError';
    return err;
  }

  function isQuotaError(err) {
    if (!err) return false;
    const name = String(err.name || '');
    const msg = String(err.message || '');
    return (
      name === 'QuotaExceededError' ||
      name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
      err.code === 22 ||
      err.code === 1014 ||
      /quota/i.test(name) ||
      /quota/i.test(msg)
    );
  }

  // ---- Room cache & LRU-6 write-through localStorage manager ----
  const roomCache = new Map(); // code -> { data: string, updatedAt: number, dirty: boolean }
  let activeRoomCode = '';
  let storageWarningText = '';

  function renderFallbackWarningToast(message) {
    if (typeof document === 'undefined' || !document.body) return;
    let el = document.getElementById('arknova-storage-warning-toast');
    if (!message) {
      if (el) el.remove();
      return;
    }
    if (!el) {
      el = document.createElement('div');
      el.id = 'arknova-storage-warning-toast';
      el.setAttribute('role', 'status');
      el.setAttribute('data-testid', 'storage-warning');
      el.style.cssText =
        'position:fixed;bottom:14px;right:14px;z-index:99998;max-width:420px;padding:10px 14px;border-radius:8px;background:#fff4d6;border:1px solid #d4a64a;color:#5a4114;font-family:system-ui,-apple-system,"Microsoft YaHei",sans-serif;font-size:12px;line-height:1.5;box-shadow:0 6px 22px rgba(24,55,44,0.22);display:flex;align-items:flex-start;gap:10px;';
      document.body.appendChild(el);
    }
    el.innerHTML = '';
    const span = document.createElement('span');
    span.textContent = message;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = '×';
    btn.setAttribute('aria-label', currentLocale() === 'en' ? 'Dismiss warning' : '关闭提示');
    btn.style.cssText =
      'border:0;background:transparent;color:#5a4114;font-size:16px;line-height:1;cursor:pointer;padding:0 2px;flex:none;';
    btn.onclick = () => {
      if (el) el.remove();
    };
    el.appendChild(span);
    el.appendChild(btn);
  }

  function emitStorageWarning(message, code, reason) {
    storageWarningText = message || '';
    window.__arknovaStorageWarning = storageWarningText;
    const ev = new CustomEvent('arknova:storage-warning', {
      cancelable: true,
      detail: { message: storageWarningText, code: code || '', reason: reason || '' },
    });
    const notHandledByUi = window.dispatchEvent(ev);
    if (!storageWarningText) {
      renderFallbackWarningToast('');
    } else if (notHandledByUi) {
      renderFallbackWarningToast(storageWarningText);
    }
  }

  window.__arknovaClearStorageWarning = () => emitStorageWarning('', '', '');

  function readInitialRoomsSnapshot() {
    const snapshot = {};
    let meta = {};
    try {
      const rawMeta = window.localStorage.getItem(STORAGE_META_KEY);
      if (rawMeta) {
        const parsedMeta = JSON.parse(rawMeta);
        if (parsedMeta && typeof parsedMeta === 'object') meta = parsedMeta;
      }
    } catch {
      /* ignore */
    }
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') {
          for (const [code, val] of Object.entries(parsed)) {
            if (typeof val === 'string') {
              const ts = typeof meta[code] === 'number' ? meta[code] : 0;
              roomCache.set(code, { data: val, updatedAt: ts, dirty: false });
              snapshot[code] = val;
            } else if (val && typeof val === 'object' && typeof val.data === 'string') {
              const ts = typeof val.updatedAt === 'number' ? val.updatedAt : typeof meta[code] === 'number' ? meta[code] : 0;
              roomCache.set(code, { data: val.data, updatedAt: ts, dirty: false });
              snapshot[code] = val.data;
            }
          }
        }
      }
    } catch {
      /* ignore corrupt storage */
    }
    return snapshot;
  }

  function evictOldestInactive(keepCode) {
    let oldestKey = null;
    let oldestTs = Infinity;
    for (const [k, v] of roomCache.entries()) {
      if (k === keepCode || k === activeRoomCode) continue;
      const ts = typeof v.updatedAt === 'number' ? v.updatedAt : 0;
      if (ts < oldestTs) {
        oldestTs = ts;
        oldestKey = k;
      }
    }
    if (oldestKey !== null) {
      roomCache.delete(oldestKey);
      return true;
    }
    return false;
  }

  function writeCacheToLocalStorage(keepCode) {
    if (typeof window.localStorage === 'undefined') {
      const msg =
        currentLocale() === 'en'
          ? 'Browser local storage is unavailable; game continues in memory.'
          : '浏览器本地存储不可用，当前对局仅在内存中运行。';
      emitStorageWarning(msg, keepCode, 'unavailable');
      return { ok: false, warning: msg };
    }
    for (;;) {
      const roomsObj = {};
      const metaObj = {};
      for (const [k, v] of roomCache.entries()) {
        roomsObj[k] = v.data;
        metaObj[k] = v.updatedAt;
      }
      try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(roomsObj));
        try {
          window.localStorage.setItem(STORAGE_META_KEY, JSON.stringify(metaObj));
        } catch {
          /* metadata is optional if main save succeeded */
        }
        for (const v of roomCache.values()) {
          v.dirty = false;
        }
        if (storageWarningText) {
          emitStorageWarning('', keepCode, '');
        }
        return { ok: true, warning: '' };
      } catch (err) {
        const quota = isQuotaError(err);
        if (evictOldestInactive(keepCode)) {
          continue;
        }
        const msg = quota
          ? currentLocale() === 'en'
            ? 'Browser storage quota exceeded — your move succeeded in memory. Clear old browser storage to re-enable auto-save.'
            : '浏览器本地存储空间已满，走法已在内存中生效（未回滚）。请清理浏览器缓存以恢复自动存档。'
          : currentLocale() === 'en'
            ? 'Could not write to browser storage — game continues in memory.'
            : '写入浏览器本地存储失败，当前对局仍在内存中正常进行。';
        emitStorageWarning(msg, keepCode, quota ? 'quota' : 'error');
        return { ok: false, warning: msg };
      }
    }
  }

  function persistRoomSync(code, dataStr, updatedAt) {
    if (code) {
      activeRoomCode = code;
      roomCache.set(code, {
        data: String(dataStr || ''),
        updatedAt: typeof updatedAt === 'number' && updatedAt > 0 ? updatedAt : Date.now(),
        dirty: true,
      });
    }
    while (roomCache.size > MAX_ROOMS) {
      if (!evictOldestInactive(code)) break;
    }
    return writeCacheToLocalStorage(code);
  }

  function flushDirtyCache() {
    let hasDirty = false;
    for (const v of roomCache.values()) {
      if (v.dirty) {
        hasDirty = true;
        break;
      }
    }
    if (hasDirty) {
      try {
        writeCacheToLocalStorage(activeRoomCode);
      } catch {
        /* best-effort synchronous flush on pagehide/visibilitychange */
      }
    }
  }

  window.addEventListener('pagehide', flushDirtyCache);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') flushDirtyCache();
  });

  // ---- Boot overlay & lifecycle ----
  let resolveReady;
  let rejectReady;
  let readySettled = false;
  const wasmReady = new Promise((res, rej) => {
    resolveReady = () => {
      if (readySettled) return;
      readySettled = true;
      res();
    };
    rejectReady = (err) => {
      if (readySettled) return;
      readySettled = true;
      rej(err);
    };
  });
  window.__arknovaWasmReady = wasmReady;

  function removeBootOverlay() {
    const el = document.getElementById('arknova-wasm-boot');
    if (el) el.remove();
  }

  function showBootOverlay() {
    if (!document.body || document.getElementById('arknova-wasm-boot')) return;
    const en = currentLocale() === 'en';
    const div = document.createElement('div');
    div.id = 'arknova-wasm-boot';
    div.style.cssText =
      'position:fixed;inset:0;z-index:99999;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;background:rgba(24,55,44,0.92);color:#f7efd6;font-family:system-ui,-apple-system,"Microsoft YaHei",sans-serif;text-align:center;padding:24px;';
    div.innerHTML =
      '<div style="font-size:22px;font-weight:700;letter-spacing:2px;">' +
      (en ? 'ARK NOVA · OFFLINE WASM EDITION' : 'ARK NOVA · 纯静态 WASM 离线版') +
      '</div>' +
      '<div id="arknova-wasm-boot-msg" style="font-size:13px;opacity:0.88;">' +
      (en
        ? 'Loading full rules engine & Arkos-H2 Web Worker AI (1–3s first load, cached locally)…'
        : '正在加载完整规则引擎与 Arkos-H2 后台 AI（首次约 1–3 秒，之后本地缓存秒开）…') +
      '</div>';
    document.body.appendChild(div);
  }

  function showBootFailure(err) {
    const msg = document.getElementById('arknova-wasm-boot-msg');
    const en = currentLocale() === 'en';
    const detail = err && err.message ? err.message : String(err);
    if (msg) {
      msg.textContent = (en ? 'WASM engine failed to start: ' : 'WASM 引擎启动失败：') + detail;
    }
    rejectReady(err instanceof Error ? err : new Error(detail));
  }

  // ---- RPC transport (Web Worker primary + main-thread fallback) ----
  let transportMode = 'worker';
  let worker = null;
  let nextReqId = 0;
  let nextSubId = 0;
  const pendingFetches = new Map(); // reqId -> { resolve, reject, cleanup }
  const activeSubs = new Map(); // subId -> { onMessage, onError }

  function handleFetchRes(reqId, status, headers, body, error) {
    const entry = pendingFetches.get(reqId);
    if (!entry) return;
    pendingFetches.delete(reqId);
    entry.cleanup();
    if (error && !status) {
      entry.reject(new Error(error));
      return;
    }
    entry.resolve({
      status: status || 200,
      headers: headers || { 'Content-Type': 'application/json' },
      body: body || '',
    });
  }

  function handleWsMsg(subId, data) {
    const sub = activeSubs.get(subId);
    if (sub && typeof sub.onMessage === 'function') {
      sub.onMessage(data);
    }
  }

  function handleWsError(subId, errStr) {
    const sub = activeSubs.get(subId);
    if (sub && typeof sub.onError === 'function') {
      sub.onError(new Error(errStr || 'WebSocket subscription error'));
    }
  }

  function sendRpc(msg) {
    if (transportMode === 'worker' && worker) {
      worker.postMessage(msg);
      return;
    }
    const fn = window.__arknovaWasmDispatch;
    if (typeof fn !== 'function') {
      if (msg.type === 'fetch') {
        handleFetchRes(msg.reqId, 0, null, '', 'WASM dispatcher not ready');
      }
      return;
    }
    switch (msg.type) {
      case 'fetch':
        fn('fetch', msg.reqId, msg.method, msg.path, msg.headers || {}, msg.body || '');
        break;
      case 'abort':
        fn('abort', msg.reqId);
        break;
      case 'subscribe':
        fn('subscribe', msg.subId, msg.code, msg.token || '');
        break;
      case 'unsubscribe':
        fn('unsubscribe', msg.subId);
        break;
      default:
        break;
    }
  }

  function loadScriptOnce(url) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = url;
      s.async = false;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error('Failed to load script: ' + url));
      document.head.appendChild(s);
    });
  }

  async function bootMainThreadFallback(roomsSnapshot) {
    transportMode = 'main';
    window.__arknovaWasmMode = 'main';
    window.__arknovaInitialRooms = roomsSnapshot;
    window.__arknovaMainPersist = (code, dataStr, updatedAt) => {
      persistRoomSync(code, dataStr, updatedAt);
    };
    window.__arknovaWorkerFetchRes = (reqId, status, headersObj, bodyStr, errStr) => {
      handleFetchRes(reqId, status, headersObj, bodyStr, errStr);
    };
    window.__arknovaWorkerWsMsg = (subId, dataStr) => {
      handleWsMsg(subId, dataStr);
    };
    window.__arknovaWorkerWsError = (subId, errStr) => {
      handleWsError(subId, errStr);
    };
    window.__arknovaWorkerReady = () => {
      removeBootOverlay();
      resolveReady();
    };

    if (typeof window.Go !== 'function') {
      await loadScriptOnce(absWasmExecUrl);
    }
    if (typeof window.Go !== 'function') {
      throw new Error('Go WASM runtime unavailable on main thread');
    }
    const go = new window.Go();
    const resp = await nativeFetch(absWasmUrl);
    if (!resp.ok) {
      throw new Error('WASM load failed: HTTP ' + resp.status);
    }
    let result;
    if (typeof WebAssembly.instantiateStreaming === 'function') {
      try {
        result = await WebAssembly.instantiateStreaming(resp.clone(), go.importObject);
      } catch {
        const buf = await resp.arrayBuffer();
        result = await WebAssembly.instantiate(buf, go.importObject);
      }
    } else {
      const buf = await resp.arrayBuffer();
      result = await WebAssembly.instantiate(buf, go.importObject);
    }
    go.run(result.instance).catch((err) => showBootFailure(err));
  }

  async function bootWasm() {
    if (document.readyState === 'loading') {
      await new Promise((r) => document.addEventListener('DOMContentLoaded', r, { once: true }));
    }
    showBootOverlay();

    const roomsSnapshot = readInitialRoomsSnapshot();

    if (typeof Worker !== 'undefined') {
      try {
        transportMode = 'worker';
        worker = new Worker(absWorkerUrl);
        worker.onmessage = (event) => {
          const msg = event && event.data;
          if (!msg || typeof msg.type !== 'string') return;
          switch (msg.type) {
            case 'ready':
              removeBootOverlay();
              resolveReady();
              break;
            case 'fatal':
              showBootFailure(new Error(msg.error || 'WASM Worker fatal error'));
              for (const [reqId, entry] of pendingFetches.entries()) {
                pendingFetches.delete(reqId);
                entry.cleanup();
                entry.reject(new Error(msg.error || 'WASM Worker crashed'));
              }
              break;
            case 'fetchRes':
              handleFetchRes(msg.reqId, msg.status, msg.headers, msg.body, msg.error);
              break;
            case 'wsMsg':
              handleWsMsg(msg.subId, msg.data);
              break;
            case 'wsError':
              handleWsError(msg.subId, msg.error);
              break;
            case 'persist': {
              const res = persistRoomSync(msg.code, msg.data, msg.updatedAt);
              worker.postMessage({
                type: 'persistAck',
                seqId: msg.seqId,
                ok: res.ok,
                warning: res.warning || '',
              });
              break;
            }
            default:
              break;
          }
        };
        worker.onerror = (ev) => {
          const errMsg = ev && ev.message ? ev.message : 'Worker load error (' + absWorkerUrl + ')';
          showBootFailure(new Error(errMsg));
        };
        worker.postMessage({
          type: 'init',
          wasmUrl: absWasmUrl,
          wasmExecUrl: absWasmExecUrl,
          roomsSnapshot,
        });
        return;
      } catch (err) {
        // Fallback to main-thread WASM if Worker construction is blocked by environment.
        worker = null;
        try {
          await bootMainThreadFallback(roomsSnapshot);
          return;
        } catch (fallbackErr) {
          showBootFailure(fallbackErr || err);
          return;
        }
      }
    }

    // Environment lacks Web Worker support: graceful main-thread fallback.
    try {
      await bootMainThreadFallback(roomsSnapshot);
    } catch (err) {
      showBootFailure(err);
    }
  }

  // ---- Fetch interception with AbortSignal ----
  function extractApiPath(input) {
    try {
      const raw = typeof input === 'string' ? input : input instanceof Request ? input.url : String(input);
      const u = new URL(raw, window.location.href);
      const idx = u.pathname.indexOf('/api/');
      if (idx === -1) return null;
      return u.pathname.slice(idx) + u.search;
    } catch {
      return null;
    }
  }

  function noteActiveRoomFromPath(apiPath) {
    const m = apiPath.match(/^\/api\/rooms\/([A-Fa-f0-9]{8})(?:\/|$|\?)/);
    if (m) activeRoomCode = m[1].toUpperCase();
  }

  function awaitWithAbort(promise, signal) {
    if (!signal) return promise;
    if (signal.aborted) return Promise.reject(createAbortError());
    return new Promise((resolve, reject) => {
      const onAbort = () => reject(createAbortError());
      signal.addEventListener('abort', onAbort, { once: true });
      promise.then(
        (v) => {
          signal.removeEventListener('abort', onAbort);
          resolve(v);
        },
        (e) => {
          signal.removeEventListener('abort', onAbort);
          reject(e);
        }
      );
    });
  }

  window.fetch = async function patchedFetch(input, init) {
    const apiPath = extractApiPath(input);
    if (!apiPath) {
      return nativeFetch(input, init);
    }

    const signal = (init && init.signal) || (input instanceof Request ? input.signal : null);
    if (signal && signal.aborted) {
      throw createAbortError();
    }

    await awaitWithAbort(wasmReady, signal);
    if (signal && signal.aborted) {
      throw createAbortError();
    }

    noteActiveRoomFromPath(apiPath);

    const method = ((init && init.method) || (input instanceof Request ? input.method : 'GET')).toUpperCase();
    const hdrObj = {};
    const srcHeaders = (init && init.headers) || (input instanceof Request ? input.headers : null);
    if (srcHeaders) {
      new Headers(srcHeaders).forEach((v, k) => {
        hdrObj[k] = v;
      });
    }
    let body = '';
    if (init && init.body !== undefined && init.body !== null) {
      body = typeof init.body === 'string' ? init.body : String(init.body);
    } else if (input instanceof Request && method !== 'GET' && method !== 'HEAD') {
      body = await input.clone().text();
    }

    const reqId = ++nextReqId;
    const res = await new Promise((resolve, reject) => {
      let onAbort = null;
      const cleanup = () => {
        if (signal && onAbort) {
          signal.removeEventListener('abort', onAbort);
          onAbort = null;
        }
      };

      if (signal) {
        onAbort = () => {
          if (pendingFetches.delete(reqId)) {
            cleanup();
            sendRpc({ type: 'abort', reqId });
            reject(createAbortError());
          }
        };
        if (signal.aborted) {
          reject(createAbortError());
          return;
        }
        signal.addEventListener('abort', onAbort, { once: true });
      }

      pendingFetches.set(reqId, { resolve, reject, cleanup });
      sendRpc({
        type: 'fetch',
        reqId,
        method,
        path: apiPath,
        headers: hdrObj,
        body,
      });
    });

    return new Response(res.body, {
      status: res.status,
      headers: res.headers || { 'Content-Type': 'application/json' },
    });
  };

  // ---- WebSocket proxy with clean CONNECTING-stage unsubscribe ----
  class WasmWebSocket {
    constructor(url) {
      this.url = String(url);
      this.readyState = 0; // CONNECTING
      this.onopen = null;
      this.onmessage = null;
      this.onclose = null;
      this.onerror = null;
      this._listeners = { open: [], message: [], close: [], error: [] };
      this._closed = false;
      this._subId = ++nextSubId;
      this._subscribeDispatched = false;

      const m = this.url.match(/\/api\/rooms\/([A-Fa-f0-9]{8})\/ws/);
      this._code = m ? m[1].toUpperCase() : '';
      if (this._code) activeRoomCode = this._code;

      wasmReady
        .then(() => {
          if (this._closed) return;
          this.readyState = 1; // OPEN
          const ev = { type: 'open' };
          if (typeof this.onopen === 'function') this.onopen(ev);
          this._listeners.open.forEach((fn) => fn(ev));
        })
        .catch((err) => {
          if (this._closed) return;
          this.readyState = 3;
          if (typeof this.onerror === 'function') this.onerror(err);
          this._listeners.error.forEach((fn) => fn(err));
        });
    }

    addEventListener(type, fn) {
      if (this._listeners[type]) this._listeners[type].push(fn);
    }

    removeEventListener(type, fn) {
      if (this._listeners[type]) {
        this._listeners[type] = this._listeners[type].filter((f) => f !== fn);
      }
    }

    send(payload) {
      if (this._closed || !this._code) return;
      let token = '';
      try {
        token = JSON.parse(payload).token || '';
      } catch {
        return;
      }
      activeSubs.set(this._subId, {
        onMessage: (data) => {
          if (this._closed) return;
          const ev = { type: 'message', data };
          if (typeof this.onmessage === 'function') this.onmessage(ev);
          this._listeners.message.forEach((fn) => fn(ev));
        },
        onError: (err) => {
          if (this._closed) return;
          if (typeof this.onerror === 'function') this.onerror(err);
          this._listeners.error.forEach((fn) => fn(err));
        },
      });
      wasmReady
        .then(() => {
          if (this._closed) {
            activeSubs.delete(this._subId);
            return;
          }
          this._subscribeDispatched = true;
          sendRpc({
            type: 'subscribe',
            subId: this._subId,
            code: this._code,
            token,
          });
        })
        .catch((err) => {
          activeSubs.delete(this._subId);
          if (this._closed) return;
          if (typeof this.onerror === 'function') this.onerror(err);
          this._listeners.error.forEach((fn) => fn(err));
        });
    }

    close() {
      if (this._closed) return;
      this._closed = true;
      this.readyState = 3;
      activeSubs.delete(this._subId);
      // Always dispatch unsubscribe if subscribe was sent or may be in flight.
      if (this._subscribeDispatched || this._code) {
        wasmReady
          .then(() => {
            sendRpc({ type: 'unsubscribe', subId: this._subId });
          })
          .catch(() => {});
      }
      const ev = { type: 'close' };
      if (typeof this.onclose === 'function') this.onclose(ev);
      this._listeners.close.forEach((fn) => fn(ev));
    }
  }
  WasmWebSocket.CONNECTING = 0;
  WasmWebSocket.OPEN = 1;
  WasmWebSocket.CLOSING = 2;
  WasmWebSocket.CLOSED = 3;

  window.WebSocket = function PatchedWebSocket(url, protocols) {
    if (String(url).includes('/api/rooms/') && String(url).includes('/ws')) {
      return new WasmWebSocket(url);
    }
    return protocols !== undefined ? new NativeWebSocket(url, protocols) : new NativeWebSocket(url);
  };
  Object.assign(window.WebSocket, { CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3 });

  // Read-only diagnostic surface for automated G7 verification.
  window.__arknovaWasmDiag = {
    get mode() {
      return transportMode;
    },
    workerUrl: absWorkerUrl,
    wasmUrl: absWasmUrl,
    wasmExecUrl: absWasmExecUrl,
    getStats() {
      return {
        mode: transportMode,
        pendingFetches: pendingFetches.size,
        activeSubs: activeSubs.size,
        cachedRooms: roomCache.size,
        activeRoomCode,
        storageWarning: storageWarningText,
      };
    },
  };

  void bootWasm();
})();
