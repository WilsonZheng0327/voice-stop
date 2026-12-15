#!/usr/bin/env python3
"""Self-check. Rule-layer asserts always run; on macOS, also end-to-end on clips made with `say`
(synthetic voice, so no human-subject data). Run: .venv/bin/python test_voice_stop.py"""
import json
import shutil
import subprocess
import sys
import tempfile
import types
import wave
from pathlib import Path

import numpy as np

import voice_stop as vs

cfg = vs.load_config()
W = lambda *ws: [{"word": w, "conf": 1.0, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, w in enumerate(ws)]

assert vs.classify(W("stop"), cfg)[0] == "STOP"
assert vs.classify(W("stop", "stop"), cfg)[0] == "STOP"
assert vs.classify(W("get", "out"), cfg)[0] == "EGRESS"
assert vs.classify(W("resume"), cfg)[0] == "PROCEED"
assert vs.classify(W("stop", "[unk]"), cfg)[0] is None          # "stop suction"
assert vs.classify(W("hold", "[unk]"), cfg)[0] is None          # "hold this"
assert vs.classify(W("stop", "proceed"), cfg)[0] is None        # mixed
assert vs.classify(W("get"), cfg)[0] is None                    # half a phrase
assert vs.classify(W(*["stop"] * 6), cfg)[0] == "STOP"  # panicked repetition must fire
low = W("stop"); low[0]["conf"] = 0.3
assert vs.classify(low, cfg)[0] is None
# word gaps: "...the suture. Stop!" fires on its own segment, "stop suction" said in one breath does not split
seg = lambda words: [[w["word"] for w in g] for g in vs.segments(words, 0.15)]
ws = [{"word": "[unk]", "start": 0.0, "end": 1.0}, {"word": "stop", "start": 1.2, "end": 1.6},
      {"word": "[unk]", "start": 1.65, "end": 2.0}]
assert seg(ws) == [["[unk]"], ["stop", "[unk]"]]
assert seg([]) == [[]]
print("rule layer: ok")

# denoiser: steady noise drops, a tone that starts later passes, length is kept (an odd last block too)
rng = np.random.default_rng(0); tt = np.arange(vs.RATE * 4) / vs.RATE
x = (rng.normal(0, 1000, len(tt)) + 3000 * np.sin(2 * np.pi * 440 * tt) * (tt > 3)).astype(np.int16).tobytes()
d = vs.Denoiser(over=3.0)
y = np.frombuffer(b"".join(d(x[i:i + 1600]) for i in range(0, len(x), 1600)) + d(x[:100]), np.int16).astype(float)
assert len(y) == len(tt), len(y)
assert y[vs.RATE:3 * vs.RATE].std() < 600 and 1800 < y[int(3.2 * vs.RATE):].std() < 2500
print("denoiser: ok")

# config: case is normalized, a phrase in two intents or a word the model lacks fails loudly at startup
cfgfile = Path(tempfile.mkdtemp()) / "c.json"
def cfg_with(intents):
    cfgfile.write_text(json.dumps({**{k: v for k, v in cfg.items() if k not in ("phrases", "max_phrase_words")},
                                   "intents": intents}))
    return vs.load_config(cfgfile)
assert "stop" in cfg_with({"STOP": ["STOP"]})["phrases"]
for bad in ({"A": ["stop"], "B": ["stop"]}, {"A": ["zzqxv"]}):
    try:
        vs.make_recognizer(cfg_with(bad))
        raise AssertionError(f"accepted bad config {bad}")
    except ValueError:
        pass

# a mic that stops delivering audio must crash, not hang
class DeadStream:
    def __init__(self, **kw): self.device = "fake"
    def __enter__(self): return self
    def __exit__(self, *a): pass
sys.modules["sounddevice"] = types.SimpleNamespace(RawInputStream=DeadStream)
try:
    next(vs.mic_blocks())
    raise AssertionError("dead mic did not raise")
except RuntimeError:
    pass
del sys.modules["sounddevice"]
print("config + dead mic: ok")

if not shutil.which("say"):
    sys.exit(0)

CASES = {  # spoken text -> expected intent (None = must not fire)
    "Stop!": "STOP", "Hold.": "STOP", "Halt!": "STOP", "Wait!": "STOP",
    "Pause.": "STOP", "Freeze!": "STOP", "Stop, stop!": "STOP",
    "Proceed.": "PROCEED", "Continue.": "PROCEED", "Resume.": "PROCEED",
    "Clear!": "EGRESS", "Get out!": "EGRESS", "Back off!": "EGRESS",
    "Stop suction.": None, "Stop [[slnc 100]] suction.": None,  # short pause must not split it
    "Hold this.": None, "Hold the retractor here.": None,
    "Wait for me.": None, "I think it would not be good to stop.": None,
    "Can you pass the clamp?": None, "Let's continue with the next step.": None,
}
tmp = Path(tempfile.mkdtemp())
fails = []
for i, (text, want) in enumerate(CASES.items()):
    aiff, wav = tmp / f"{i}.aiff", tmp / f"{i}.wav"
    subprocess.run(["say", "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
    events = []
    vs.run(vs.wav_blocks(wav), events.append, cfg)
    got = events[0]["intent"] if events else None
    lat = f"{events[0]['latency_s']:.2f}s" if events else ""
    print(f"{'ok  ' if got == want else 'FAIL'} {text!r:45} -> {got} {lat}")
    if got != want:
        fails.append(text)
assert not fails, fails
print("end-to-end: ok")

# Whole streams: several utterances in a row, with room noise between them (seconds).
def clip(text):
    aiff, wav = tmp / "s.aiff", tmp / "s.wav"
    subprocess.run(["say", "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
    return np.frombuffer(wave.open(str(wav)).readframes(10**8), np.int16)
noise = lambda s: np.random.default_rng(1).normal(0, 25, int(s * vs.RATE)).astype(np.int16)
def stream_intents(*parts):
    a = np.concatenate([clip(p) if isinstance(p, str) else noise(p) for p in parts]).tobytes()
    events = []
    vs.run(((0.0, a[i:i + 1600]) for i in range(0, len(a), 1600)), events.append, cfg)
    return [e["intent"] for e in events]
STREAMS = [
    ((1, "Stop!", 1, "Proceed.", 1, "Stop suction.", 1, "Stop!", 1), ["STOP", "PROCEED", "STOP"]),
    ((1, "Can you pass the clamp?", 0.35, "Stop!", 1), ["STOP"]),   # stop right after other speech
    ((1, "Stop stop stop stop stop!", 1), ["STOP"]),                # panicked repetition
    ((1, "Stop! [[slnc 350]] Stop! [[slnc 350]] Stop!", 1), ["STOP"] * 3),
]
for parts, want in STREAMS:
    got = stream_intents(*parts)
    print(f"{'ok  ' if got == want else 'FAIL'} {parts} -> {got}")
    assert got == want, (parts, got)
print("streams: ok")
