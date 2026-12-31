'use strict';

(() => {
  let initialized = false;
  let pendingQueue = [];

  function dispatchToGo(msg) {
    const fn = self.__arknovaWasmDispatch;
    if (typeof fn !== 'function') {
      pendingQueue.push(msg);
      return;
    }
    try {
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
        case 'persistAck':
          fn('persistAck', msg.seqId, !!msg.ok, msg.warning || '');
          break;
        default:
          break;
      }
    } catch (err) {
      if (msg.type === 'fetch') {
        self.postMessage({
          type: 'fetchRes',
          reqId: msg.reqId,
          status: 500,
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ error: err && err.message ? err.message : String(err) }),
          error: err && err.message ? err.message : String(err),
        });
      }
    }
  }

  function flushPending() {
    if (typeof self.__arknovaWasmDispatch !== 'function' || pendingQueue.length === 0) return;
    const queued = pendingQueue;
    pendingQueue = [];
    for (let i = 0; i < queued.length; i++) {
      dispatchToGo(queued[i]);
    }
  }

  async function initWasm(msg) {
    if (initialized) return;
    initialized = true;
    try {
      const wasmUrl = msg.wasmUrl;
      const wasmExecUrl = msg.wasmExecUrl;
      if (!wasmUrl || !wasmExecUrl) {
        throw new Error('Missing pre-resolved wasmUrl or wasmExecUrl');
      }

      self.importScripts(wasmExecUrl);
      if (typeof self.Go !== 'function') {
        throw new Error('Go WASM runtime (wasm_exec.js) did not register self.Go');
      }

      self.__arknovaWasmMode = 'worker';
      self.__arknovaInitialRooms = msg.roomsSnapshot || {};

      self.__arknovaWorkerPersist = (seqId, code, dataStr, updatedAt) => {
        self.postMessage({
          type: 'persist',
          seqId,
          code,
          data: dataStr,
          updatedAt,
        });
      };

      self.__arknovaWorkerFetchRes = (reqId, status, headersObj, bodyStr, errStr) => {
        self.postMessage({
          type: 'fetchRes',
          reqId,
          status,
          headers: headersObj || { 'Content-Type': 'application/json' },
          body: bodyStr || '',
          error: errStr || '',
        });
      };

      self.__arknovaWorkerWsMsg = (subId, dataStr) => {
        self.postMessage({ type: 'wsMsg', subId, data: dataStr });
      };

      self.__arknovaWorkerWsError = (subId, errStr) => {
        self.postMessage({ type: 'wsError', subId, error: errStr || 'subscribe error' });
      };

      self.__arknovaWorkerReady = () => {
        flushPending();
        self.postMessage({ type: 'ready' });
      };

      const go = new self.Go();
      const resp = await fetch(wasmUrl);
      if (!resp.ok) {
        throw new Error('WASM load failed: HTTP ' + resp.status + ' (' + wasmUrl + ')');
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

      // go.run resolves only if Go main() exits unexpectedly.
      go.run(result.instance).catch((err) => {
        self.postMessage({
          type: 'fatal',
          error: 'WASM runtime exited: ' + (err && err.message ? err.message : String(err)),
        });
      });
    } catch (err) {
      self.postMessage({
        type: 'fatal',
        error: err && err.message ? err.message : String(err),
      });
    }
  }

  self.onmessage = (event) => {
    const msg = event && event.data;
    if (!msg || typeof msg.type !== 'string') return;
    if (msg.type === 'init') {
      void initWasm(msg);
      return;
    }
    dispatchToGo(msg);
  };
})();
