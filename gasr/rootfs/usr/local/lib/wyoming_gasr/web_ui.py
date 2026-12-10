"""Zero-dependency Ingress Web UI for browser, WAV, and satellite enrollment."""

import json
import logging
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .config import GasrConfig, SpeakerPolicy
from .enrollment import delete_speaker, enroll_wav_bytes, list_speakers

_LOGGER = logging.getLogger(__name__)
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>gasr Voice Enrollment &amp; Policy</title>
<style>
  :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
  body { max-width: 780px; margin: 1.5rem auto; padding: 0 1rem; line-height: 1.45; }
  section { border: 1px solid #8884; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1rem; }
  h1, h2 { margin-top: 0; }
  label { display: block; margin: .6rem 0 .25rem; font-weight: 600; }
  input[type=text], input[type=number] {
    width: 100%; box-sizing: border-box; padding: .45rem .6rem;
    border-radius: 6px; border: 1px solid #8886;
  }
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
  pre { background: #8882; padding: .6rem; border-radius: 6px; overflow-x: auto; font-size: .85rem; }
  #status { font-weight: 600; margin-top: .6rem; min-height: 1.2em; }
</style>
</head>
<body>
  <h1>gasr Voice Enrollment &amp; Access Control</h1>

  <section>
    <h2>1. Enroll Voice</h2>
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
    <h2>2. Enrolled Speakers</h2>
    <div id="speakers">Loading...</div>
  </section>

  <section>
    <h2>3. Speaker Policy (Applies Instantly)</h2>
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

let recState = null;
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

        def do_GET(self) -> None:
            path = urlparse(self.path).path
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
