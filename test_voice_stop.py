#!/usr/bin/env python3
"""Self-check. Rule-layer asserts always run; on macOS, also end-to-end on clips made with `say`
(synthetic voice, so no human-subject data). Run: .venv/bin/python test_voice_stop.py"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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
assert vs.classify(W("stop", "stop", "stop", "stop", "stop", "stop"), cfg)[0] is None  # too long
low = W("stop"); low[0]["conf"] = 0.3
assert vs.classify(low, cfg)[0] is None
print("rule layer: ok")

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
