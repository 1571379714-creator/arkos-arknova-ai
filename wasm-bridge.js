(() => {
  if (typeof window === 'undefined' || window.__arknovaWasmInstalled) return;
  window.__arknovaWasmInstalled = true;

  const nativeFetch = window.fetch.bind(window);
  const NativeWebSocket = window.WebSocket;

  let resolveReady;
  let rejectReady;
  const wasmReady = new Promise((res, rej) => {
    resolveReady = res;
    rejectReady = rej;
  });
  window.__arknovaWasmReady = wasmReady;
  window.__arknovaWasmOnReady = () => {
    const el = document.getElementById('arknova-wasm-boot');
    if (el) el.remove();
    resolveReady();
  };

  function showBootOverlay() {
    if (document.getElementById('arknova-wasm-boot')) return;
    const div = document.createElement('div');
    div.id = 'arknova-wasm-boot';
    div.style.cssText =
      'position:fixed;inset:0;z-index:99999;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;background:rgba(24,55,44,0.92);color:#f7efd6;font-family:system-ui,-apple-system,"Microsoft YaHei",sans-serif;text-align:center;padding:24px;';
    div.innerHTML =
      '<div style="font-size:22px;font-weight:700;letter-spacing:2px;">ARK NOVA · 纯静态 WASM 离线版</div>' +
      '<div id="arknova-wasm-boot-msg" style="font-size:13px;opacity:0.88;">正在加载完整规则引擎与内置启发式 AI（首次约 1–3 秒，之后本地缓存秒开）…</div>';
    document.body.appendChild(div);
  }

  async function bootWasm() {
    if (document.readyState === 'loading') {
      await new Promise((r) => document.addEventListener('DOMContentLoaded', r, { once: true }));
    }
    showBootOverlay();
    try {
      const wasmUrl = window.__ARKNOVA_WASM_URL || './arknova.wasm';
      const go = new window.Go();
      let result;
      try {
        result = await WebAssembly.instantiateStreaming(nativeFetch(wasmUrl), go.importObject);
      } catch {
        const resp = await nativeFetch(wasmUrl);
        if (!resp.ok) throw new Error('WASM 加载失败: HTTP ' + resp.status);
        const buf = await resp.arrayBuffer();
        result = await WebAssembly.instantiate(buf, go.importObject);
      }
      go.run(result.instance);
    } catch (err) {
      const msg = document.getElementById('arknova-wasm-boot-msg');
      if (msg) msg.textContent = 'WASM 引擎启动失败：' + (err && err.message ? err.message : String(err));
      rejectReady(err);
    }
  }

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

  window.fetch = async function patchedFetch(input, init) {
    const apiPath = extractApiPath(input);
    if (!apiPath) {
      return nativeFetch(input, init);
    }
    await wasmReady;
    const method = (init && init.method) || (input instanceof Request ? input.method : 'GET');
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
    const res = await window.__arknovaWasmFetch(method.toUpperCase(), apiPath, hdrObj, body);
    return new Response(res.body, {
      status: res.status,
      headers: res.headers || { 'Content-Type': 'application/json' },
    });
  };

  class WasmWebSocket {
    constructor(url) {
      this.url = String(url);
      this.readyState = 0; // CONNECTING
      this.onopen = null;
      this.onmessage = null;
      this.onclose = null;
      this.onerror = null;
      this._listeners = { open: [], message: [], close: [], error: [] };
      this._unsub = null;
      this._closed = false;

      const m = this.url.match(/\/api\/rooms\/([A-Fa-f0-9]{8})\/ws/);
      this._code = m ? m[1].toUpperCase() : '';

      wasmReady
        .then(() => {
          if (this._closed) return;
          this.readyState = 1; // OPEN
          const ev = { type: 'open' };
          if (typeof this.onopen === 'function') this.onopen(ev);
          this._listeners.open.forEach((fn) => fn(ev));
        })
        .catch((err) => {
          this.readyState = 3;
          if (typeof this.onerror === 'function') this.onerror(err);
        });
    }
    addEventListener(type, fn) {
      if (this._listeners[type]) this._listeners[type].push(fn);
    }
    removeEventListener(type, fn) {
      if (this._listeners[type]) this._listeners[type] = this._listeners[type].filter((f) => f !== fn);
    }
    send(payload) {
      if (this._closed || !this._code) return;
      let token = '';
      try {
        token = JSON.parse(payload).token || '';
      } catch {
        return;
      }
      wasmReady
        .then(() =>
          window.__arknovaWasmSubscribe(this._code, token, (data) => {
            if (this._closed) return;
            const ev = { type: 'message', data };
            if (typeof this.onmessage === 'function') this.onmessage(ev);
            this._listeners.message.forEach((fn) => fn(ev));
          })
        )
        .then((unsub) => {
          if (this._closed) {
            unsub();
          } else {
            this._unsub = unsub;
          }
        })
        .catch((err) => {
          if (typeof this.onerror === 'function') this.onerror(err);
        });
    }
    close() {
      if (this._closed) return;
      this._closed = true;
      this.readyState = 3;
      if (this._unsub) {
        try {
          this._unsub();
        } catch {}
        this._unsub = null;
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

  void bootWasm();
})();
