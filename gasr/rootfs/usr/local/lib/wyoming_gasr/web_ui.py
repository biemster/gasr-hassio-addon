"""Zero-dependency Ingress Web UI for live streaming test, enrollment, and speaker policy."""

import os
import pty
import termios
import base64
import contextlib
import hashlib
import json
import logging
import re
import struct
import subprocess
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from .config import GasrConfig, SpeakerPolicy
from .enrollment import delete_speaker, enroll_wav_bytes, extract_langid, list_speakers

_LOGGER = logging.getLogger(__name__)
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>gasr Voice Console</title>
<style>
  :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
  body { max-width: 780px; margin: 1.5rem auto; padding: 0 1rem; line-height: 1.45; }
  section { border: 1px solid #8884; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1rem; }
  h1, h2 { margin-top: 0; }
  label { display: block; margin: .6rem 0 .25rem; font-weight: 600; }
  input[type=text], input[type=number], textarea {
    width: 100%; box-sizing: border-box; padding: .5rem .65rem;
    border-radius: 6px; border: 1px solid #8886; font-family: inherit; font-size: 1rem;
  }
  textarea { resize: vertical; line-height: 1.4; }
  button {
    padding: .45rem .9rem; border-radius: 6px; border: 1px solid #8886;
    cursor: pointer; margin-right: .4rem; margin-top: .5rem;
  }
  button:disabled { opacity: .5; cursor: not-allowed; }
  .row { display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; margin-top: .4rem; }
  .prompt-box {
    background: #8882; padding: .75rem 1rem; border-radius: 8px;
    margin: .6rem 0; font-style: italic;
  }
  .pill {
    display: inline-flex; align-items: center; gap: .4rem;
    padding: .25rem .6rem; border: 1px solid #8886; border-radius: 999px; margin: .2rem;
  }
  .meta { margin-top: .5rem; font-size: .9rem; opacity: .85; min-height: 1.2em; }
  pre { background: #8882; padding: .6rem; border-radius: 6px; overflow-x: auto; font-size: .85rem; }
  #status { font-weight: 600; margin-top: .6rem; min-height: 1.2em; }
</style>
</head>
<body>
  <h1>gasr Voice Console</h1>

  <section>
    <h2>1. Live Streaming Test (Real-Time Partials)</h2>
    <div class="row">
      <button id="liveStartBtn" type="button">Start Live Test</button>
      <button id="liveStopBtn" type="button" disabled>Stop</button>
      <span id="liveTimer"></span>
    </div>
    <label for="liveBox">Live transcript</label>
    <textarea id="liveBox" rows="4" readonly placeholder="Click 'Start Live Test' and speak — Pass-1 words will stream here in real time..."></textarea>
    <div id="liveMeta" class="meta"></div>
  </section>

  <section>
    <h2>2. Enroll Voice</h2>
    <label for="spName">Speaker name (letters, digits, <code>_</code>, <code>-</code>)</label>
    <input id="spName" type="text" placeholder="e.g. alice" />

    <div class="prompt-box">
      <strong>Read out loud while recording (4&ndash;8 seconds works best):</strong><br />
      &ldquo;Hey Home Assistant, please turn on the living room lights and tell me what the weather forecast will be like tomorrow morning.&rdquo;
    </div>

    <div class="row">
      <button id="startRecBtn" type="button">Start Browser Mic</button>
      <button id="stopRecBtn" type="button" disabled>Stop &amp; Enroll</button>
      <button id="cancelRecBtn" type="button" disabled>Cancel</button>
      <span id="recTimer"></span>
    </div>

    <div class="row">
      <button id="satEnrollBtn" type="button">Enroll via Satellite (Next Utterance)</button>
      <button id="satCancelBtn" type="button" disabled>Cancel Satellite Wait</button>
    </div>

    <div class="row">
      <input id="wavFile" type="file" accept=".wav,audio/wav" />
      <button id="uploadBtn" type="button">Enroll Uploaded WAV</button>
    </div>
    <div id="status"></div>
  </section>

  <section>
    <h2>3. Enrolled Speakers</h2>
    <div id="speakers">Loading...</div>
  </section>

  <section>
    <h2>4. Speaker Policy (Applies Instantly)</h2>
    <label><input id="voiceMatch" type="checkbox" /> Enable <code>--voice-match</code></label>
    <label for="targetSpeaker">Target speaker (<code>--target-speaker</code>, conditions <code>VOICE_CLEANER</code> from frame 0)</label>
    <input id="targetSpeaker" type="text" placeholder="empty = none" />
    <label for="allowedSpeakers">Allowed speakers &mdash; lock-in (comma-separated, empty = allow all)</label>
    <input id="allowedSpeakers" type="text" placeholder="e.g. alice,bob" />
    <label for="blockedSpeakers">Blocked speakers &mdash; lock-out (comma-separated)</label>
    <input id="blockedSpeakers" type="text" placeholder="e.g. guest" />
    <label for="vmThresh">Minimum cosine similarity (<code>--vm-thresh</code>, 0.0&ndash;1.0)</label>
    <input id="vmThresh" type="number" step="0.05" min="0" max="1" value="0.50" />
    <button id="savePolicyBtn" type="button">Save Policy</button>
  </section>

  <section>
    <h2>Active gasr Command</h2>
    <pre id="cmdPreview"></pre>
  </section>

<script>
const statusEl = document.getElementById('status');
const timerEl = document.getElementById('recTimer');
const startBtn = document.getElementById('startRecBtn');
const stopBtn = document.getElementById('stopRecBtn');
const cancelBtn = document.getElementById('cancelRecBtn');
const satBtn = document.getElementById('satEnrollBtn');
const satCancelBtn = document.getElementById('satCancelBtn');

const liveStartBtn = document.getElementById('liveStartBtn');
const liveStopBtn = document.getElementById('liveStopBtn');
const liveTimerEl = document.getElementById('liveTimer');
const liveBox = document.getElementById('liveBox');
const liveMeta = document.getElementById('liveMeta');

let recState = null;
let liveState = null;
let pollTimer = null;
let lastSeenResultSeq = null;

function setStatus(msg) { statusEl.textContent = msg; }

function ensurePolling(active) {
  if (active && !pollTimer) {
    pollTimer = setInterval(refresh, 1500);
  } else if (!active && pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function refresh() {
  const res = await fetch('./api/state');
  const data = await res.json();
  document.getElementById('voiceMatch').checked = !!data.policy.voice_match;
  document.getElementById('targetSpeaker').value = data.policy.target_speaker || '';
  document.getElementById('allowedSpeakers').value = (data.policy.allowed_speakers || []).join(', ');
  document.getElementById('blockedSpeakers').value = (data.policy.blocked_speakers || []).join(', ');
  document.getElementById('vmThresh').value = data.policy.vm_thresh ?? 0.50;
  document.getElementById('cmdPreview').textContent = (data.command || []).join(' ');

  const sat = data.satellite_enroll || {};
  if (sat.last_result && lastSeenResultSeq !== null && sat.last_result.seq !== lastSeenResultSeq) {
    lastSeenResultSeq = sat.last_result.seq;
    if (sat.last_result.ok) {
      const langTxt = sat.last_result.lang ? ` (detected language: ${sat.last_result.lang})` : '';
      setStatus(`Satellite enrolled ${sat.last_result.speaker}${langTxt}!`);
    } else {
      setStatus(`Satellite enrollment failed: ${sat.last_result.error}`);
    }
  } else if (lastSeenResultSeq === null) {
    lastSeenResultSeq = sat.last_result ? sat.last_result.seq : 0;
  }

  if (sat.armed) {
    satBtn.disabled = true;
    satCancelBtn.disabled = false;
    setStatus(`Armed for '${sat.speaker}' (${sat.remaining_s}s left) — speak the prompt to any Home Assistant Voice satellite...`);
    ensurePolling(true);
  } else if (sat.in_progress) {
    satBtn.disabled = true;
    satCancelBtn.disabled = true;
    setStatus(`Processing satellite enrollment for '${sat.in_progress}'...`);
    ensurePolling(true);
  } else {
    satBtn.disabled = false;
    satCancelBtn.disabled = true;
    ensurePolling(false);
  }

  const box = document.getElementById('speakers');
  if (!data.speakers.length) {
    box.textContent = 'No speakers enrolled yet.';
    return;
  }
  box.innerHTML = '';
  for (const sp of data.speakers) {
    const span = document.createElement('span');
    span.className = 'pill';
    span.textContent = sp.lang ? `${sp.name} (${sp.lang}) ` : `${sp.name} `;

    const targetBtn = document.createElement('button');
    targetBtn.type = 'button';
    targetBtn.textContent = 'Target';
    targetBtn.onclick = () => {
      document.getElementById('targetSpeaker').value = sp.name;
      savePolicy();
    };

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.textContent = 'Delete';
    delBtn.onclick = async () => {
      setStatus('Deleting ' + sp.name + '...');
      const r = await fetch('./api/speakers/' + encodeURIComponent(sp.name), { method: 'DELETE' });
      const j = await r.json();
      setStatus(j.ok ? 'Deleted ' + sp.name : 'Error: ' + j.error);
      refresh();
    };

    span.appendChild(targetBtn);
    span.appendChild(delBtn);
    box.appendChild(span);
  }
}

/* ---- Live Streaming Test (WebSocket -> gasr --stdin --jsonl --langid) ---- */
async function teardownLiveMic() {
  if (!liveState) return;
  const st = liveState;
  clearInterval(st.timerId);
  if (st.proc) st.proc.disconnect();
  if (st.src) st.src.disconnect();
  if (st.stream) st.stream.getTracks().forEach(t => t.stop());
  if (st.ctx && st.ctx.state !== 'closed') await st.ctx.close();
  st.proc = null;
  st.src = null;
  st.stream = null;
  st.ctx = null;
  liveTimerEl.textContent = '';
}

function resetLiveButtons() {
  liveStartBtn.disabled = false;
  liveStopBtn.disabled = true;
}

liveStartBtn.onclick = async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    liveMeta.textContent = 'Browser mic requires HTTPS or localhost.';
    return;
  }
  liveBox.value = '';
  liveMeta.textContent = 'Connecting...';
  liveStartBtn.disabled = true;
  liveStopBtn.disabled = false;

  const baseHref = window.location.href.endsWith('/') ? window.location.href : window.location.href + '/';
  const wsUrl = new URL('api/live/ws', baseHref);
  wsUrl.protocol = wsUrl.protocol === 'https:' ? 'wss:' : 'ws:';

  let stream, ctx, ws;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    ctx = new AudioContext();
    await ctx.resume();
    ws = new WebSocket(wsUrl.toString());
    ws.binaryType = 'arraybuffer';
  } catch (err) {
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (ctx && ctx.state !== 'closed') await ctx.close();
    liveMeta.textContent = 'Failed to start: ' + err.message;
    resetLiveButtons();
    return;
  }

  const ratio = ctx.sampleRate / 16000;
  let cursor = 0.0;
  let prevSample = 0.0;
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const startedAt = Date.now();
  const timerId = setInterval(() => {
    liveTimerEl.textContent = ((Date.now() - startedAt) / 1000).toFixed(1) + 's';
  }, 100);

  let committedText = '';
  liveState = { ws, stream, ctx, src, proc, timerId, stopped: false };

  proc.onaudioprocess = e => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const input = e.inputBuffer.getChannelData(0);
    const out = [];
    while (cursor < input.length) {
      const idx = Math.floor(cursor);
      const frac = cursor - idx;
      const s0 = idx < 0 ? prevSample : input[idx];
      const s1 = idx + 1 < input.length ? input[idx + 1] : input[input.length - 1];
      const s = Math.max(-1, Math.min(1, s0 * (1 - frac) + s1 * frac));
      out.push(s < 0 ? s * 0x8000 : s * 0x7fff);
      cursor += ratio;
    }
    cursor -= input.length;
    prevSample = input[input.length - 1];
    if (out.length) {
      ws.send(new Int16Array(out).buffer);
    }
  };

  ws.onopen = () => {
    src.connect(proc);
    proc.connect(ctx.destination);
    liveMeta.textContent = 'Listening — speak now...';
  };

  ws.onmessage = async ev => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }

    if (msg.type === 'partial') {
      const p = msg.text || '';
      liveBox.value = committedText ? (p ? `${committedText} ${p}` : committedText) : p;
      liveMeta.textContent = 'Streaming Pass-1...';
    } else if (msg.type === 'final') {
      const t = msg.text || '';
      if (t) {
        committedText = committedText ? `${committedText} ${t}` : t;
      }
      liveBox.value = committedText;
      const parts = [];
      if (msg.speaker) {
        const cos = msg.speaker_cos != null ? ` (cos=${Number(msg.speaker_cos).toFixed(2)})` : '';
        parts.push(`Speaker: ${msg.speaker}${cos}`);
      }
      if (msg.allowed === false) parts.push('POLICY: BLOCKED');
      if (msg.lang) {
        const pct = msg.lang_prob != null ? ` (${Math.round(Number(msg.lang_prob) * 100)}%)` : '';
        parts.push(`Lang: ${msg.lang}${pct}`);
      }
      if (msg.audio_s != null) parts.push(`Audio: ${Number(msg.audio_s).toFixed(2)}s`);
      if (msg.elapsed_ms != null) parts.push(`Time: ${Number(msg.elapsed_ms).toFixed(0)}ms`);
      if (msg.rtf != null) parts.push(`RTF: ${Number(msg.rtf).toFixed(3)}`);
      liveMeta.textContent = parts.length ? parts.join(' | ') : 'Finalized.';
    } else if (msg.type === 'error') {
      liveMeta.textContent = 'Error: ' + msg.error;
    } else if (msg.type === 'done') {
      await teardownLiveMic();
      liveState = null;
      resetLiveButtons();
    }
  };

  ws.onerror = () => {
    liveMeta.textContent = 'WebSocket error.';
  };

  ws.onclose = async () => {
    await teardownLiveMic();
    liveState = null;
    resetLiveButtons();
  };
};

liveStopBtn.onclick = async () => {
  if (!liveState || liveState.stopped) return;
  liveState.stopped = true;
  liveStopBtn.disabled = true;
  liveMeta.textContent = 'Finalizing Pass-2...';
  const ws = liveState.ws;
  await teardownLiveMic();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ cmd: 'stop' }));
  } else {
    liveState = null;
    resetLiveButtons();
  }
};

/* ---- Speaker Policy & Enrollment ---- */
async function savePolicy() {
  const splitCsv = v => v.split(',').map(x => x.trim()).filter(Boolean);
  const body = {
    voice_match: document.getElementById('voiceMatch').checked,
    target_speaker: document.getElementById('targetSpeaker').value.trim(),
    allowed_speakers: splitCsv(document.getElementById('allowedSpeakers').value),
    blocked_speakers: splitCsv(document.getElementById('blockedSpeakers').value),
    vm_thresh: parseFloat(document.getElementById('vmThresh').value || '0.50')
  };
  const r = await fetch('./api/policy', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  const j = await r.json();
  setStatus(j.ok ? 'Policy saved.' : 'Error: ' + j.error);
  refresh();
}
document.getElementById('savePolicyBtn').onclick = savePolicy;

satBtn.onclick = async () => {
  const name = document.getElementById('spName').value.trim();
  if (!name) { setStatus('Enter a speaker name first.'); return; }
  const r = await fetch('./api/enroll-next?name=' + encodeURIComponent(name), { method: 'POST' });
  const j = await r.json();
  if (!j.ok) {
    setStatus('Error: ' + j.error);
    return;
  }
  await refresh();
};

satCancelBtn.onclick = async () => {
  await fetch('./api/enroll-next', { method: 'DELETE' });
  setStatus('Satellite enrollment cancelled.');
  await refresh();
};

async function enrollWavBytes(buf) {
  const name = document.getElementById('spName').value.trim();
  if (!name) { setStatus('Enter a speaker name first.'); return; }
  setStatus('Enrolling ' + name + ' and running --langid...');
  const r = await fetch('./api/enroll?name=' + encodeURIComponent(name), {
    method: 'POST',
    headers: {'Content-Type': 'audio/wav'},
    body: buf
  });
  const j = await r.json();
  if (j.ok) {
    setStatus(j.lang ? `Enrolled ${name} (detected language: ${j.lang})!` : `Enrolled ${name}!`);
  } else {
    setStatus('Error: ' + j.error);
  }
  refresh();
}

document.getElementById('uploadBtn').onclick = async () => {
  const f = document.getElementById('wavFile').files[0];
  if (!f) { setStatus('Pick a 16 kHz mono WAV file.'); return; }
  await enrollWavBytes(await f.arrayBuffer());
};

function encodeWav16k(samples, srcRate) {
  const ratio = srcRate / 16000;
  const outLen = Math.floor(samples.length / ratio);
  const buf = new ArrayBuffer(44 + outLen * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + outLen * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, 'data'); v.setUint32(40, outLen * 2, true);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] || 0;
    const s1 = samples[idx + 1] ?? s0;
    const s = Math.max(-1, Math.min(1, s0 * (1 - frac) + s1 * frac));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buf;
}

async function cleanupRecorder() {
  if (!recState) return null;
  const state = recState;
  recState = null;
  clearInterval(state.timerId);
  state.proc.disconnect();
  state.src.disconnect();
  state.stream.getTracks().forEach(t => t.stop());
  const sampleRate = state.ctx.sampleRate;
  await state.ctx.close();
  startBtn.disabled = false;
  stopBtn.disabled = true;
  cancelBtn.disabled = true;
  timerEl.textContent = '';
  return { chunks: state.chunks, sampleRate };
}

startBtn.onclick = async () => {
  const name = document.getElementById('spName').value.trim();
  if (!name) { setStatus('Enter a speaker name before recording.'); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('Browser mic requires HTTPS or localhost. Use Satellite Enrollment or WAV upload instead.');
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ctx = new AudioContext();
    await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    proc.onaudioprocess = e => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc);
    proc.connect(ctx.destination);

    const startedAt = Date.now();
    const timerId = setInterval(() => {
      timerEl.textContent = ((Date.now() - startedAt) / 1000).toFixed(1) + 's';
    }, 100);

    recState = { stream, ctx, src, proc, chunks, timerId };
    startBtn.disabled = true;
    stopBtn.disabled = false;
    cancelBtn.disabled = false;
    setStatus('Recording... Read the prompt aloud, then click "Stop & Enroll".');
  } catch (err) {
    setStatus('Mic error: ' + err.message);
  }
};

stopBtn.onclick = async () => {
  const recorded = await cleanupRecorder();
  if (!recorded || !recorded.chunks.length) {
    setStatus('No audio captured.');
    return;
  }
  const total = recorded.chunks.reduce((a, c) => a + c.length, 0);
  const merged = new Float32Array(total);
  let off = 0;
  for (const c of recorded.chunks) { merged.set(c, off); off += c.length; }
  await enrollWavBytes(encodeWav16k(merged, recorded.sampleRate));
};

cancelBtn.onclick = async () => {
  await cleanupRecorder();
  setStatus('Recording cancelled.');
};

refresh();
</script>
</body>
</html>
"""


def _read_exact(rfile, n: int) -> Optional[bytes]:
    if n == 0:
        return b""
    chunks = bytearray()
    while len(chunks) < n:
        part = rfile.read(n - len(chunks))
        if not part:
            return None
        chunks.extend(part)
    return bytes(chunks)


def _read_ws_frame(rfile) -> Optional[Tuple[int, bytes]]:
    header = _read_exact(rfile, 2)
    if header is None:
        return None
    b0, b1 = header[0], header[1]
    opcode = b0 & 0x0F
    masked = (b1 >> 7) & 1
    length = b1 & 0x7F
    if length == 126:
        ext = _read_exact(rfile, 2)
        if ext is None:
            return None
        (length,) = struct.unpack("!H", ext)
    elif length == 127:
        ext = _read_exact(rfile, 8)
        if ext is None:
            return None
        (length,) = struct.unpack("!Q", ext)

    if length > 1_048_576:
        return None

    mask = _read_exact(rfile, 4) if masked else None
    if masked and mask is None:
        return None

    payload = _read_exact(rfile, length)
    if payload is None:
        return None

    if mask is not None:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return opcode, payload


def _send_ws_frame(wfile, lock: threading.Lock, opcode: int, payload: bytes) -> None:
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))

    with lock:
        wfile.write(header)
        if payload:
            wfile.write(payload)
        wfile.flush()


def _send_ws_json(wfile, lock: threading.Lock, payload: dict) -> None:
    with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
        _send_ws_frame(wfile, lock, 0x1, json.dumps(payload).encode("utf-8"))


def start_web_server(
    config: GasrConfig, host: str = "0.0.0.0", port: int = 8099
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            _LOGGER.debug("WebUI: " + fmt, *args)

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle_live_ws(self) -> None:
            ws_key = self.headers.get("Sec-WebSocket-Key")
            if not ws_key:
                self.send_error(HTTPStatus.BAD_REQUEST, "Missing Sec-WebSocket-Key")
                return

            accept = base64.b64encode(
                hashlib.sha1((ws_key.strip() + _WS_MAGIC).encode("ascii")).digest()
            ).decode("ascii")
            self.wfile.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
            )
            self.wfile.flush()
            self.close_connection = True

            ws_lock = threading.Lock()
            policy = config.effective_policy()
            cmd = config.build_command(policy, force_vad=True)
            if "--langid" not in cmd:
                cmd.append("--langid")
            _LOGGER.debug("Live WebSocket test spawning gasr (PTY stdout, --vad): %s", cmd)

            master_fd, slave_fd = pty.openpty()
            with contextlib.suppress(termios.error):
                attrs = termios.tcgetattr(slave_fd)
                attrs[1] &= ~termios.OPOST
                attrs[3] &= ~termios.ECHO
                termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=slave_fd,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    close_fds=True,
                )
            except Exception as err:
                with contextlib.suppress(OSError):
                    os.close(slave_fd)
                    os.close(master_fd)
                _send_ws_json(self.wfile, ws_lock, {"type": "error", "error": str(err)})
                _send_ws_json(self.wfile, ws_lock, {"type": "done"})
                return
            finally:
                with contextlib.suppress(OSError):
                    os.close(slave_fd)

            stderr_lines: list[str] = []

            def read_stderr() -> None:
                assert proc.stderr is not None
                for raw in proc.stderr:
                    line = raw.decode("utf-8", errors="replace").rstrip()
                    if line:
                        stderr_lines.append(line)
                        _LOGGER.debug("Live test gasr stderr: %s", line)

            def handle_json_line(line: str, state: dict) -> None:
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    return
                mtype = msg.get("type")
                if mtype == "partial":
                    text = str(msg.get("pass1") or "").strip()
                    if text != state["last_partial"]:
                        state["last_partial"] = text
                        _send_ws_json(self.wfile, ws_lock, {"type": "partial", "text": text})
                elif mtype == "final":
                    state["last_partial"] = ""
                    speaker = msg.get("speaker")
                    speaker = (
                        speaker.strip()
                        if isinstance(speaker, str) and speaker.strip()
                        else None
                    )
                    cos = msg.get("speaker_cos")
                    allowed = policy.is_speaker_allowed(speaker, cos)
                    lang, lang_prob = extract_langid(msg)
                    _send_ws_json(
                        self.wfile,
                        ws_lock,
                        {
                            "type": "final",
                            "text": str(msg.get("text") or "").strip(),
                            "pass1": str(msg.get("pass1") or "").strip(),
                            "pass2": str(msg.get("pass2") or "").strip(),
                            "speaker": speaker,
                            "speaker_cos": cos,
                            "allowed": allowed,
                            "lang": lang,
                            "lang_prob": lang_prob,
                            "audio_s": msg.get("audio_s"),
                            "elapsed_ms": msg.get("elapsed_ms"),
                            "rtf": msg.get("rtf"),
                        },
                    )

            def read_stdout() -> None:
                state = {"last_partial": ""}
                buf = bytearray()
                try:
                    while True:
                        try:
                            chunk = os.read(master_fd, 4096)
                        except OSError:
                            # EIO on PTY master means the child closed the slave fd
                            break
                        if not chunk:
                            break
                        buf.extend(chunk)
                        while True:
                            nl = buf.find(b"\n")
                            if nl == -1:
                                break
                            line = bytes(buf[:nl]).decode("utf-8", errors="replace").strip()
                            del buf[: nl + 1]
                            if line:
                                handle_json_line(line, state)
                    if buf:
                        line = buf.decode("utf-8", errors="replace").strip()
                        if line:
                            handle_json_line(line, state)
                finally:
                    with contextlib.suppress(OSError):
                        os.close(master_fd)

                rc = proc.wait()
                if rc != 0:
                    err_txt = "; ".join(stderr_lines[-5:]) or f"gasr exited with code {rc}"
                    _send_ws_json(self.wfile, ws_lock, {"type": "error", "error": err_txt})
                _send_ws_json(self.wfile, ws_lock, {"type": "done"})
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    _send_ws_frame(self.wfile, ws_lock, 0x8, b"")

            t_err = threading.Thread(target=read_stderr, daemon=True)
            t_out = threading.Thread(target=read_stdout, daemon=True)
            t_err.start()
            t_out.start()

            try:
                while True:
                    frame = _read_ws_frame(self.rfile)
                    if frame is None:
                        break
                    opcode, payload = frame
                    if opcode == 0x8:  # Close
                        break
                    if opcode == 0x9:  # Ping
                        with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                            _send_ws_frame(self.wfile, ws_lock, 0xA, payload)
                    elif opcode == 0x2:  # Binary 16kHz s16le PCM
                        if proc.stdin is not None and not proc.stdin.closed:
                            try:
                                proc.stdin.write(payload)
                                proc.stdin.flush()
                            except (BrokenPipeError, OSError):
                                pass
                    elif opcode == 0x1:  # Text control
                        try:
                            ctrl = json.loads(payload.decode("utf-8", errors="replace"))
                        except json.JSONDecodeError:
                            ctrl = {}
                        if ctrl.get("cmd") == "stop":
                            if proc.stdin is not None and not proc.stdin.closed:
                                with contextlib.suppress(BrokenPipeError, OSError):
                                    proc.stdin.close()
                            break
            finally:
                if proc.stdin is not None and not proc.stdin.closed:
                    with contextlib.suppress(BrokenPipeError, OSError):
                        proc.stdin.close()
                t_out.join(timeout=60.0)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                t_err.join(timeout=2.0)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/live/ws" and "websocket" in (self.headers.get("Upgrade") or "").lower():
                self._handle_live_ws()
                return

            if path in ("", "/"):
                body = _HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/state":
                policy = config.effective_policy()
                self._send_json(
                    {
                        "speakers": list_speakers(config),
                        "policy": policy.to_dict(),
                        "command": config.build_command(policy),
                        "satellite_enroll": config.enrollment.status(),
                    }
                )
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b""

            if parsed.path == "/api/policy":
                try:
                    raw = json.loads(body.decode("utf-8"))
                    policy = SpeakerPolicy(
                        voice_match=bool(raw.get("voice_match", False)),
                        target_speaker=str(raw.get("target_speaker") or "").strip(),
                        allowed_speakers=[
                            str(s).strip()
                            for s in raw.get("allowed_speakers", [])
                            if str(s).strip()
                        ],
                        blocked_speakers=[
                            str(s).strip()
                            for s in raw.get("blocked_speakers", [])
                            if str(s).strip()
                        ],
                        vm_thresh=float(raw.get("vm_thresh", 0.50)),
                    )
                    config.save_policy(policy)
                    self._send_json({"ok": True})
                except Exception as err:
                    self._send_json({"ok": False, "error": str(err)}, status=400)
                return

            if parsed.path == "/api/enroll-next":
                name = (parse_qs(parsed.query).get("name") or [""])[0].strip()
                if not _NAME_RE.match(name):
                    self._send_json({"ok": False, "error": "Invalid speaker name"}, status=400)
                    return
                state = config.enrollment.arm(name, ttl_seconds=120.0)
                _LOGGER.info("Armed satellite enrollment for %r (120s)", name)
                self._send_json({"ok": True, "satellite_enroll": state})
                return

            if parsed.path == "/api/enroll":
                name = (parse_qs(parsed.query).get("name") or [""])[0].strip()
                if not _NAME_RE.match(name):
                    self._send_json({"ok": False, "error": "Invalid speaker name"}, status=400)
                    return
                try:
                    lang = enroll_wav_bytes(config, name, body)
                    self._send_json({"ok": True, "speaker": name, "lang": lang})
                except ValueError as err:
                    self._send_json({"ok": False, "error": str(err)}, status=400)
                except Exception as err:
                    self._send_json({"ok": False, "error": str(err)}, status=500)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/enroll-next":
                state = config.enrollment.cancel()
                self._send_json({"ok": True, "satellite_enroll": state})
                return

            if path.startswith("/api/speakers/"):
                name = unquote(path.removeprefix("/api/speakers/")).strip()
                if not _NAME_RE.match(name):
                    self._send_json({"ok": False, "error": "Invalid speaker name"}, status=400)
                    return
                try:
                    delete_speaker(config, name)
                    self._send_json({"ok": True})
                except Exception as err:
                    self._send_json({"ok": False, "error": str(err)}, status=500)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _LOGGER.info("Voice enrollment & policy Web UI listening on http://%s:%d", host, port)
    return server
