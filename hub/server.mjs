// Viet Voice Lab hub: one page to switch between the Vietnamese TTS/STT providers and inputs.
//   node hub/server.mjs            -> http://127.0.0.1:8600
// Registry: hub/providers.json. Providers keep their own servers; the hub proxies to them,
// starts/stops them, lists the pre-generated samples, and pushes live state over SSE (/api/events):
//   status  – provider/server health snapshot (sent when it changes)
//   metrics – host CPU/RAM + RAM per server port, every TICK ms
//   log     – new lines from hub/logs/*.log
//   job     – every TTS/STT request (start / done / error), from any viewer
import http from 'node:http';
import os from 'node:os';
import { readFileSync, existsSync, readdirSync, statSync, openSync, readSync, closeSync, mkdirSync, createReadStream } from 'node:fs';
import { spawn, spawnSync, exec } from 'node:child_process';
import { join, dirname, resolve, relative, extname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const HUB = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HUB, '..');
const PORT = Number(process.env.HUB_PORT || 8600);
const BASH = process.env.HUB_BASH || '/bin/bash';
const TICK = 2000;
const LOGS = join(HUB, 'logs');
mkdirSync(LOGS, { recursive: true });
const sh = promisify(exec);
const cfg = () => JSON.parse(readFileSync(join(HUB, 'providers.json'), 'utf8'));
const procs = new Map(); // key -> { pid, since }
const ENV = { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1', UV_CACHE_DIR: '/home/tuan/workspace/viet-voice/.uv-cache',
  HF_HOME: '/home/tuan/workspace/viet-voice/.hf-cache', TORCH_HOME: '/home/tuan/workspace/viet-voice/.torch-cache' };

const send = (res, code, body, type = 'application/json; charset=utf-8', extra = {}) => {
  const b = typeof body === 'string' || Buffer.isBuffer(body) ? body : JSON.stringify(body);
  res.writeHead(code, { 'content-type': type, ...extra });
  res.end(b);
};
const readBody = (req) => new Promise((ok, bad) => {
  const parts = []; req.on('data', (c) => parts.push(c)); req.on('end', () => ok(Buffer.concat(parts))); req.on('error', bad);
});
async function ping(url, ms = 1500) {
  if (!url) return null;
  try {
    const r = await fetch(url, { signal: AbortSignal.timeout(ms) });
    return r.ok ? (await r.json().catch(() => ({}))) : null;
  } catch { return null; }
}
const portOf = (url) => { try { return Number(new URL(url).port) || null; } catch { return null; } };
const scriptOf = (cmd) => cmd?.split(/\s+/)[0];

// ---------------- SSE ----------------
const clients = new Set();
const last = {}; // last payload per event type, replayed to new clients
function emit(type, data, keep = true) {
  if (keep) last[type] = data;
  const msg = `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
  for (const res of clients) res.write(msg);
}
const jobs = []; // recent jobs, newest last
let jobSeq = 0;
function jobEvent(j) {
  const i = jobs.findIndex((x) => x.id === j.id);
  if (i >= 0) jobs[i] = j; else { jobs.push(j); if (jobs.length > 100) jobs.shift(); }
  emit('job', j, false);
}

// ---------------- samples, processes ----------------
function listWavs(rel) {
  const out = [];
  const skip = new Set(['repo', '.venv', 'venv', 'data', 'rt', 'node_modules', '.git', 'raw']);
  const walk = (d, depth) => {
    if (depth > 4 || !existsSync(d)) return;
    for (const n of readdirSync(d)) {
      const p = join(d, n);
      let s; try { s = statSync(p); } catch { continue; }
      if (s.isDirectory()) { if (!skip.has(n) && !n.startsWith('venv')) walk(p, depth + 1); }
      else if (/\.wav$/i.test(n)) out.push(relative(ROOT, p).split(sep).join('/'));
    }
  };
  walk(join(ROOT, rel), 0);
  return out.sort();
}

function startProc(key, { cmd, args, cwd = ROOT, shell }) {
  if (procs.has(key)) return { already: true };
  const log = openSync(join(LOGS, `${key}.log`), 'a');
  const opts = { cwd, env: ENV, detached: true, stdio: ['ignore', log, log], windowsHide: true };
  const child = shell ? spawn(BASH, ['-c', cmd], opts) : spawn(cmd, args, opts);
  child.on('exit', (code) => { procs.delete(key); emit('log', { src: key, lines: [`[hub] tiến trình thoát (code ${code})`] }, false); refresh(); });
  child.unref();
  procs.set(key, { pid: child.pid, since: Date.now() });
  refresh();
  return { pid: child.pid };
}
async function stopProc(key, port) {
  const p = procs.get(key);
  if (!p) { // started by an earlier hub run or by hand: stop whatever listens on the port
    const pid = port && (await portMem())[port]?.pid;
    if (!pid) return { running: false };
    spawnSync('taskkill', ['/T', '/F', '/PID', String(pid)], { windowsHide: true });
    refresh();
    return { stopped: pid };
  }
  spawnSync('taskkill', ['/T', '/F', '/PID', String(p.pid)], { windowsHide: true });
  procs.delete(key);
  refresh();
  return { stopped: p.pid };
}

// ---------------- status ----------------
async function providers() {
  const c = cfg();
  const tts = await Promise.all(c.tts.map(async (p) => ({
    ...p, port: portOf(p.url), online: !!(await ping(p.health)),
    managed: procs.has(`tts-${p.id}`), since: procs.get(`tts-${p.id}`)?.since ?? null,
    startable: !!p.start && existsSync(join(ROOT, scriptOf(p.start))), sampleFiles: listWavs(p.samples),
  })));
  const servers = {};
  await Promise.all(Object.entries(c.sttServers).map(async ([k, s]) => {
    const h = await ping(`http://127.0.0.1:${s.port}/health`);
    servers[k] = { ...s, online: !!h, loaded: h?.loaded || [], managed: procs.has(`stt-${k}`),
      since: procs.get(`stt-${k}`)?.since ?? null, installed: existsSync(join(ROOT, s.python)) };
  }));
  return { tts, stt: c.stt, sttServers: servers };
}
let refreshing = null;
async function refresh() { // recompute status; push only when it changed
  if (refreshing) return refreshing;
  refreshing = (async () => {
    try {
      const s = await providers();
      if (JSON.stringify(s) !== JSON.stringify(last.status)) emit('status', s);
      return s;
    } finally { refreshing = null; }
  })();
  return refreshing;
}

// ---------------- metrics ----------------
let prevCpu = os.cpus().map((c) => c.times);
async function portMem() { // RAM of the process listening on each local port
  try {
    const [{ stdout: ns }, { stdout: tl }] = await Promise.all([
      sh('netstat -ano -p TCP', { windowsHide: true }), sh('tasklist /FO CSV /NH', { windowsHide: true, maxBuffer: 8 << 20 })]);
    const mem = new Map();
    for (const l of tl.split(/\r?\n/)) {
      const m = l.match(/^"[^"]*","(\d+)","[^"]*","\d+","([\d.,\s]+)\s*K"/);
      if (m) mem.set(m[1], Number(m[2].replace(/[^\d]/g, '')) * 1024);
    }
    const out = {};
    for (const l of ns.split(/\r?\n/)) {
      const m = l.match(/^\s*TCP\s+(?:127\.0\.0\.1|0\.0\.0\.0):(\d+)\s+\S+\s+LISTENING\s+(\d+)/);
      if (m) out[m[1]] = { pid: Number(m[2]), mem: mem.get(m[2]) ?? null };
    }
    return out;
  } catch { return {}; }
}
async function watchedPorts() { // only the ports of configured servers
  const c = cfg(), all = await portMem(), want = [...c.tts.map((p) => portOf(p.url)), ...Object.values(c.sttServers).map((s) => s.port)];
  return Object.fromEntries(want.filter((p) => p && all[p]).map((p) => [p, all[p]]));
}
let dockerState = {}, tickN = 0;
async function docker() {
  try {
    const { stdout } = await sh('docker ps -a --filter name=wyoming --format "{{.Names}}|{{.Status}}"', { windowsHide: true, timeout: 5000 });
    dockerState = Object.fromEntries(stdout.trim().split(/\r?\n/).filter(Boolean).map((l) => l.split('|')));
  } catch { dockerState = { error: 'docker không phản hồi' }; }
}
async function tick() {
  const now = os.cpus().map((c) => c.times);
  let busy = 0, total = 0;
  now.forEach((t, i) => {
    const p = prevCpu[i] || t;
    const d = (k) => t[k] - p[k];
    const all = d('user') + d('nice') + d('sys') + d('idle') + d('irq');
    busy += all - d('idle'); total += all;
  });
  prevCpu = now;
  if (tickN++ % 3 === 0) await docker();
  await refresh();
  if (!clients.size) return;
  emit('metrics', {
    t: Date.now(), cpu: total ? busy / total : 0, memUsed: os.totalmem() - os.freemem(), memTotal: os.totalmem(),
    ports: await watchedPorts(), docker: dockerState,
  });
}

// ---------------- log tail ----------------
const logPos = new Map();
function tailLogs() {
  for (const f of readdirSync(LOGS)) {
    if (!f.endsWith('.log') || f === 'hub.log') continue;
    const p = join(LOGS, f); const size = statSync(p).size;
    const pos = logPos.has(f) ? logPos.get(f) : Math.max(0, size - 4000);
    if (size < pos) { logPos.set(f, 0); continue; }
    if (size === pos) { logPos.set(f, pos); continue; }
    const fd = openSync(p, 'r'); const buf = Buffer.alloc(Math.min(size - pos, 64000));
    readSync(fd, buf, 0, buf.length, pos); closeSync(fd);
    logPos.set(f, pos + buf.length);
    const lines = buf.toString('utf8').split(/\r?\n|\r/).filter((l) => l.trim()).slice(-50);
    if (lines.length && clients.size) emit('log', { src: f.replace(/\.log$/, ''), lines }, false);
  }
}

function testset() {
  const dir = join(ROOT, 'stt-testset');
  if (!existsSync(join(dir, 'refs.tsv'))) return [];
  return readFileSync(join(dir, 'refs.tsv'), 'utf8').trim().split(/\r?\n/).map((l) => {
    const [file, ref] = l.split('\t'); return { file: `stt-testset/${file}`, ref };
  });
}

async function runJob(kind, provider, label, fn) {
  const j = { id: ++jobSeq, kind, provider, label, state: 'running', t0: Date.now() };
  jobEvent(j);
  try {
    const extra = await fn();
    jobEvent({ ...j, ...extra, state: 'done', ms: Date.now() - j.t0 });
  } catch (e) {
    jobEvent({ ...j, state: 'error', error: e.message, ms: Date.now() - j.t0 });
    throw e;
  }
}

// ---------------- HTTP ----------------
const server = http.createServer(async (req, res) => {
  const u = new URL(req.url, 'http://x');
  try {
    if (req.method === 'GET' && (u.pathname === '/' || u.pathname === '/index.html'))
      return send(res, 200, readFileSync(join(HUB, 'index.html')), 'text/html; charset=utf-8');
    if (req.method === 'GET' && u.pathname === '/api/providers') return send(res, 200, await refresh());
    if (req.method === 'GET' && u.pathname === '/api/testset') return send(res, 200, testset());

    if (req.method === 'GET' && u.pathname === '/api/events') {
      res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8', 'cache-control': 'no-cache', connection: 'keep-alive' });
      res.write('retry: 2000\n\n');
      for (const [type, data] of Object.entries(last)) res.write(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`);
      res.write(`event: jobs\ndata: ${JSON.stringify(jobs)}\n\n`);
      clients.add(res);
      const ka = setInterval(() => res.write(': ka\n\n'), 15000);
      req.on('close', () => { clients.delete(res); clearInterval(ka); });
      return;
    }

    if (req.method === 'GET' && u.pathname.startsWith('/files/')) { // only .wav under ROOT
      const p = resolve(ROOT, decodeURIComponent(u.pathname.slice(7)));
      if (!p.startsWith(ROOT + sep) || extname(p).toLowerCase() !== '.wav' || !existsSync(p)) return send(res, 404, { error: 'not found' });
      res.writeHead(200, { 'content-type': 'audio/wav', 'content-length': statSync(p).size });
      return createReadStream(p).pipe(res);
    }

    let m;
    if (req.method === 'POST' && u.pathname === '/api/all/start') {
      const c = cfg(); const started = [];
      for (const p of c.tts) if (p.start && existsSync(join(ROOT, scriptOf(p.start))) && !procs.has(`tts-${p.id}`)) { startProc(`tts-${p.id}`, { cmd: p.start, shell: true }); started.push(p.id); }
      for (const k of Object.keys(c.sttServers)) if (existsSync(join(ROOT, c.sttServers[k].python)) && !procs.has(`stt-${k}`)) { await startStt(k, c); started.push(k); }
      return send(res, 200, { started });
    }
    if (req.method === 'POST' && u.pathname === '/api/all/stop') {
      const c = cfg(), stopped = [];
      for (const p of c.tts) {
        if (p.stop) await sh(p.stop, { windowsHide: true, timeout: 60000 }).catch(() => {});
        if ((await stopProc(`tts-${p.id}`, portOf(p.url))).stopped) stopped.push(p.id);
      }
      for (const [k, v] of Object.entries(c.sttServers)) if ((await stopProc(`stt-${k}`, v.port)).stopped) stopped.push(k);
      return send(res, 200, { stopped });
    }
    if (req.method === 'POST' && (m = u.pathname.match(/^\/api\/(tts|stt)\/([\w-]+)\/(start|stop)$/))) {
      const [, kind, id, action] = m;
      const c = cfg();
      const key = `${kind}-${id}`;
      if (action === 'stop') {
        const stopCmd = kind === 'tts' && c.tts.find((x) => x.id === id)?.stop; // e.g. docker stop for container servers
        if (stopCmd) await sh(stopCmd, { windowsHide: true, timeout: 60000 }).catch(() => {});
        const port = kind === 'tts' ? portOf(c.tts.find((x) => x.id === id)?.url) : c.sttServers[id]?.port;
        return send(res, 200, await stopProc(key, port));
      }
      if (kind === 'tts') {
        const p = c.tts.find((x) => x.id === id);
        if (!p?.start || !existsSync(join(ROOT, scriptOf(p.start)))) return send(res, 400, { error: 'provider này chưa có script khởi động' });
        return send(res, 200, startProc(key, { cmd: p.start, shell: true }));
      }
      if (!c.sttServers[id]) return send(res, 404, { error: 'unknown STT server' });
      return send(res, 200, await startStt(id, c));
    }

    if (req.method === 'GET' && (m = u.pathname.match(/^\/api\/tts\/([\w-]+)\/voices$/))) {
      const p = cfg().tts.find((x) => x.id === m[1]);
      if (!p?.url) return send(res, 404, { error: 'unknown provider' });
      const r = await fetch(new URL('/v1/voices', p.url), { signal: AbortSignal.timeout(5000) });
      if (!r.ok) return send(res, r.status, { error: `server trả ${r.status}` });
      return send(res, 200, normalizeVoices(await r.json()));
    }
    if (req.method === 'POST' && u.pathname === '/api/tts') {
      const { provider, text, voice } = JSON.parse((await readBody(req)).toString('utf8'));
      const p = cfg().tts.find((x) => x.id === provider);
      if (!p?.url) return send(res, 400, { error: 'provider không có server' });
      let out;
      await runJob('tts', p.name, text.slice(0, 80), async () => {
        const t0 = performance.now();
        const r = await fetch(p.url, {
          method: 'POST', headers: { 'content-type': 'application/json' }, signal: AbortSignal.timeout(300000),
          body: JSON.stringify({ model: 'tts', input: text, voice: voice || undefined, response_format: 'wav' }),
        });
        const buf = Buffer.from(await r.arrayBuffer());
        if (!r.ok) throw new Error(buf.toString('utf8').slice(0, 300));
        const ms = Math.round(performance.now() - t0);
        const dur = wavSeconds(buf);
        out = { buf, ms };
        return { audio_s: dur, rtf: dur ? ms / 1000 / dur : null };
      }).catch((e) => { out = { err: e }; });
      if (out.err) return send(res, 502, { error: out.err.message });
      return send(res, 200, out.buf, 'audio/wav', { 'x-elapsed-ms': out.ms });
    }

    if (req.method === 'POST' && u.pathname === '/api/stt') {
      const engine = u.searchParams.get('engine');
      const c = cfg();
      const e = c.stt.find((x) => x.id === engine);
      if (!e) return send(res, 400, { error: 'unknown engine' });
      const s = c.sttServers[e.server];
      const src = u.searchParams.get('file');
      let body;
      if (src) {
        const p = resolve(ROOT, src);
        if (!p.startsWith(ROOT + sep) || !existsSync(p)) return send(res, 404, { error: 'file not found' });
        body = readFileSync(p);
      } else body = await readBody(req);
      let result;
      await runJob('stt', e.name, src ? src.split('/').pop() : 'audio tải lên', async () => {
        const r = await fetch(`http://127.0.0.1:${s.port}/transcribe?engine=${encodeURIComponent(engine)}`, {
          method: 'POST', body, headers: { 'content-type': 'audio/wav' }, signal: AbortSignal.timeout(600000),
        });
        result = await r.json();
        if (!r.ok || result.error) throw new Error(result.error || r.statusText);
        return { audio_s: result.audio_s, rtf: result.ms / 1000 / result.audio_s, text: result.text, load_ms: result.load_ms };
      }).catch((err) => { result = { error: err.cause?.code === 'ECONNREFUSED' ? 'server của engine đang tắt' : err.message }; });
      refresh();
      return send(res, result.error ? 502 : 200, result);
    }
    send(res, 404, { error: 'not found' });
  } catch (e) {
    send(res, 502, { error: e.cause?.code === 'ECONNREFUSED' ? 'server của provider đang tắt' : e.message });
  }
});

async function startStt(id, c) {
  const s = c.sttServers[id];
  if (procs.has(`stt-${id}`)) return { already: true };
  if (s.pre) {
    try { await sh(s.pre, { windowsHide: true, timeout: 60000 }); } catch (e) { throw new Error(`${s.pre}: ${e.message}`); }
  }
  return startProc(`stt-${id}`, {
    cmd: join(ROOT, s.python), args: [join(HUB, 'stt_serve.py'), '--port', String(s.port), '--engines', s.engines],
  });
}

// The provider servers list voices in different shapes; the page gets [{id, label}] + default.
function normalizeVoices(j) {
  const list = Array.isArray(j) ? j : j.data || j.voices || [];
  const voices = list.map((v) => typeof v === 'string' ? { id: v, label: v }
    : { id: v.id ?? v.name, label: [v.name ?? v.id, v.description].filter(Boolean).join(' — ') });
  const def = Array.isArray(j) ? null : j.default ?? null;
  return { voices, default: typeof def === 'string' ? def : def?.id ?? null };
}

function wavSeconds(buf) {
  let off = 12, bps = 0;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4), size = buf.readUInt32LE(off + 4);
    if (id === 'fmt ') bps = buf.readUInt32LE(off + 16);
    if (id === 'data') return bps ? Math.min(size, buf.length - off - 8) / bps : 0;
    off += 8 + size + (size & 1);
  }
  return 0;
}

const shutdown = () => { for (const k of [...procs.keys()]) stopProc(k); process.exit(0); };
process.on('SIGINT', shutdown); process.on('SIGTERM', shutdown);
server.listen(PORT, '127.0.0.1', () => {
  console.log(`hub: http://127.0.0.1:${PORT}`);
  setInterval(() => tick().catch(() => {}), TICK);
  setInterval(tailLogs, 1000);
  refresh();
});
