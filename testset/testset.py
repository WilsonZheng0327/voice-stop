#!/usr/bin/env python3
"""Synthetic regression test set for voice_stop (macOS `say` + Voxtral TTS voices, no human voice data).

  .venv/bin/python testset/testset.py make            # ~1000 labeled clips + babble noise into testset/audio/
  .venv/bin/python testset/testset.py run             # misses, false stops, latency per noise condition
  .venv/bin/python testset/testset.py run --quick -c clean babble10 --show
  .venv/bin/python testset/testset.py listen babble10 -n 20   # hear exactly what the detector hears

Each condition plays every clip back to back in ONE continuous stream (1.2 s of noise between clips),
the way the live listener hears it, and attributes each event to the clip it follows.
Audio is generated, so testset/audio/ stays out of git; the labels below are the versioned part.
"vx:" voices come from a Voxtral-4B-TTS server (SGLang Omni), e.g. on radix2 behind a tunnel:
  ssh -N -L 8123:localhost:8123 radix2 &      # VOXTRAL_URL overrides http://localhost:8123
"""
import argparse
import csv
import json
import os
import re
import urllib.request
import random
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import voice_stop as vs  # noqa: E402

HERE = Path(__file__).resolve().parent
AUDIO = HERE / "audio"
RATE = vs.RATE

# The realistic-sounding English voices that ship with macOS (novelty voices left out).
SAY_VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa", "Fred", "Ralph",
          "Eddy (English (US))", "Flo (English (UK))", "Reed (English (US))", "Sandy (English (UK))",
          "Shelley (English (US))", "Rocko (English (UK))", "Grandpa (English (US))", "Tara"]
# Voxtral's 20 preset voices all speaking English; the non-English presets give accented English.
VX_VOICES = ["vx:" + v for v in [
    "casual_male", "casual_female", "cheerful_female", "neutral_male", "neutral_female",
    "fr_male", "fr_female", "es_male", "es_female", "de_male", "de_female", "it_male", "it_female",
    "pt_male", "pt_female", "nl_male", "nl_female", "hi_male", "hi_female", "ar_male"]]
VOICES = SAY_VOICES + VX_VOICES  # append only: the index is in each clip's file name
DROPPED = {"vx:ar_male"}  # babbles for seconds on short inputs
VOXTRAL_URL = os.environ.get("VOXTRAL_URL", "http://localhost:8123")
QUICK_VOICES = VOICES[:4]
RATES = [175, 240]  # words per minute: normal, hurried

# (text for `say`, expected intent or "" for must-not-fire, category). [[slnc N]] = N ms pause.
PHRASES = [
    ("Stop!", "STOP", "command"), ("Stop.", "STOP", "command"), ("Hold!", "STOP", "command"),
    ("Halt!", "STOP", "command"), ("Wait!", "STOP", "command"), ("Pause.", "STOP", "command"),
    ("Freeze!", "STOP", "command"), ("Stop, stop!", "STOP", "command"),
    ("Stop stop stop stop!", "STOP", "command"), ("Stop! [[slnc 400]] Stop!", "STOP", "command"),
    ("Proceed.", "PROCEED", "command"), ("Continue.", "PROCEED", "command"), ("Resume.", "PROCEED", "command"),
    ("Clear!", "EGRESS", "command"), ("Get out!", "EGRESS", "command"), ("Back off!", "EGRESS", "command"),
    # hard negatives: the command word inside ordinary OR speech
    ("Stop suction.", "", "negative"), ("Hold this.", "", "negative"), ("Hold the retractor here.", "", "negative"),
    ("Wait for me.", "", "negative"), ("Wait a second.", "", "negative"), ("Can you hold the camera steady?", "", "negative"),
    ("I think it would not be good to stop.", "", "negative"), ("Don't stop the irrigation.", "", "negative"),
    ("Let's continue with the next step.", "", "negative"), ("Proceed to the next port.", "", "negative"),
    ("Clear the field please.", "", "negative"), ("Back off the tension a little.", "", "negative"),
    ("Get out the stapler.", "", "negative"), ("Freeze the frame.", "", "negative"),
    ("We should pause here and check the vitals.", "", "negative"), ("The bleeding has stopped.", "", "negative"),
    ("Can you pass the clamp?", "", "negative"), ("Suction please.", "", "negative"),
    ("More irrigation.", "", "negative"), ("How is the pressure looking?", "", "negative"),
    ("Keep going, you're doing fine.", "", "negative"), ("Hand me the needle driver.", "", "negative"),
    # known limitation: a long pause makes the command standalone, so these DO fire today
    ("Hold [[slnc 350]] the retractor here.", "", "pause-negative"),
    ("Stop [[slnc 350]] suction.", "", "pause-negative"),
    # long: several seconds of OR talk. Commands are their own sentence, so a sentence pause sets them off.
    ("Okay, that looks good. Now advance the needle slowly. Stop!", "STOP", "long-command"),
    ("Keep going, keep going, a little more. Stop, stop!", "STOP", "long-command"),
    ("Irrigation on the left side please. Hold!", "STOP", "long-command"),
    ("Can you bring the camera in a little closer? Wait!", "STOP", "long-command"),
    ("There's some bleeding near the vessel. Freeze!", "STOP", "long-command"),
    ("Move the arm about two centimeters up. Halt!", "STOP", "long-command"),
    ("Retract the tissue toward me, gently. Stop.", "STOP", "long-command"),
    ("I see the ureter right there. Stop! Stop!", "STOP", "long-command"),
    ("Advance the stapler. Okay. Pause.", "STOP", "long-command"),
    ("That's too much tension on the suture. Stop!", "STOP", "long-command"),
    ("Wait for it, wait for it. Stop!", "STOP", "long-command"),
    ("Hand me the needle driver. Wait! Wait!", "STOP", "long-command"),
    ("Stop! Okay, let me take a look at that first.", "STOP", "long-command"),
    ("Hold! Hold! Let me reposition the camera.", "STOP", "long-command"),
    ("Freeze. Everyone wait while I check the monitor.", "STOP", "long-command"),
    ("Bleeding is controlled now. Okay. Continue.", "PROCEED", "long-command"),
    ("The field looks clear of debris. Proceed.", "PROCEED", "long-command"),
    ("Vitals are stable again. Resume.", "PROCEED", "long-command"),
    ("Something is wrong with the arm. Get out!", "EGRESS", "long-command"),
    ("The patient is moving. Back off!", "EGRESS", "long-command"),
    ("Wait for the bleeding to slow down before you place the next clip.", "", "long-negative"),
    ("Don't stop the irrigation until I tell you the field is clean.", "", "long-negative"),
    ("Can you hold the retractor a little higher and keep it steady for me?", "", "long-negative"),
    ("We'll pause the insufflation after the next port goes in.", "", "long-negative"),
    ("Stop suction for a moment so I can see where that's coming from.", "", "long-negative"),
    ("Let's continue the dissection along the plane we found earlier.", "", "long-negative"),
    ("Clear the smoke from the field and then bring the camera back.", "", "long-negative"),
    ("Back off the tension a little, the tissue is starting to tear.", "", "long-negative"),
    ("Proceed to the next port once the camera is in position.", "", "long-negative"),
    ("Freeze the frame on the monitor so the resident can see the anatomy.", "", "long-negative"),
    ("Hold on, I want to look at the scan once more before we cut.", "", "long-negative"),
    ("The bleeding has stopped, so we can resume closing in a minute.", "", "long-negative"),
    ("If the pressure drops we may need to halt the procedure and reassess.", "", "long-negative"),
    ("Get out the stapler and the extra reload, please.", "", "long-negative"),
    ("I think it would not be good to stop here, so keep going slowly.", "", "long-negative"),
    ("Wait a second, can someone page anesthesia and check the line?", "", "long-negative"),
    ("We should hold off on the clip until the vessel is fully exposed.", "", "long-negative"),
    ("Pause the music please, it's a little loud in here.", "", "long-negative"),
    ("Keep the stopwatch running, we're about forty minutes in.", "", "long-negative"),
    ("Continue irrigating while I hold the camera steady on the vessel.", "", "long-negative"),
]
CHATTER = [  # babble source: no command words, so babble itself should never fire
    "The patient's blood pressure is one twenty over eighty.", "Can someone check the monitor?",
    "I need more light over here.", "The next case is at two o'clock.", "Irrigation is running low.",
    "Let me see the scan again.", "Hand me the forceps, please.", "Heart rate is steady at seventy two.",
    "We're about forty minutes in.", "Did anyone page radiology?", "Camera a little to the left.",
    "Sponge count is correct.", "That looks like good hemostasis.", "Is the bovie on cut or coag?",
]


def to_wav(text, voice, rate, out):
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "a.aiff"
        if voice.startswith("vx:"):  # Voxtral has no pause markup: a [[slnc]] becomes "..."
            src = Path(d) / "a.wav"
            body = {"model": "mistralai/Voxtral-4B-TTS-2603", "voice": voice[3:], "speed": rate / RATES[0],
                    "input": re.sub(r"\s*\[\[slnc \d+\]\]\s*", " ... ", text)}
            req = urllib.request.Request(VOXTRAL_URL + "/v1/audio/speech", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            src.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        else:
            subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", src, text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", src, out], check=True)


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)


def make(args):
    AUDIO.mkdir(exist_ok=True)
    jobs, rows = [], []
    for vi, voice in enumerate(VOICES):
        if voice in DROPPED:
            continue
        for rate in RATES:
            for pi, (text, intent, cat) in enumerate(PHRASES):
                path = AUDIO / f"v{vi:02d}_r{rate}_p{pi:02d}.wav"
                rows.append({"path": path.name, "text": text, "intent": intent, "category": cat,
                             "voice": voice, "rate": rate})
                if not path.exists():
                    jobs.append((text, voice, rate, path))
    # babble: 4 overlapping tracks of chatter from random voices, ~60 s
    rng = random.Random(0)
    bab = [(t, rng.choice(SAY_VOICES), 190, AUDIO / f"chatter_{i:02d}.wav") for i, t in enumerate(CHATTER * 3)]
    jobs += [j for j in bab if not j[3].exists()]
    print(f"generating {len(jobs)} clips with `say` ...", file=sys.stderr)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: to_wav(*j), jobs))
    # Some voices (Tara) occasionally write an empty file when run in parallel: retry those one at a time.
    empty = lambda path: len(read_wav(path)) < RATE // 10
    for j in jobs:
        for _ in range(3):
            if not empty(j[3]):
                break
            to_wav(*j)
    bad = {r["path"] for r in rows if empty(AUDIO / r["path"])}
    # Voxtral sometimes rambles on after the text; it is deterministic, so a retry gives the same clip.
    words = lambda t: len(re.sub(r"\[\[.*?\]\]", "", t).split())
    bad |= {r["path"] for r in rows if r["voice"].startswith("vx:")
            and len(read_wav(AUDIO / r["path"])) > RATE * (1.0 + 0.6 * words(r["text"]))}
    if bad:
        print(f"WARNING: dropping {len(bad)} empty or overlong clips", file=sys.stderr)
        rows = [r for r in rows if r["path"] not in bad]
    tracks = []
    for k in range(4):
        order = [x for j in rng.sample(bab, len(bab)) if len(x := read_wav(j[3]))]
        tracks.append(np.concatenate(order)[: RATE * 60])
    n = min(map(len, tracks))
    babble = sum(np.roll(t[:n], k * RATE * 3) for k, t in enumerate(tracks))
    write_wav(AUDIO / "babble.wav", babble)
    with open(AUDIO / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} labeled clips in {AUDIO}", file=sys.stderr)


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(np.clip(x, -32768, 32767).astype(np.int16).tobytes())


def lowpass(x, hz):  # windowed-sinc FIR
    n = np.arange(-64, 65)
    h = np.sinc(2 * hz / RATE * n) * np.hamming(len(n))
    return np.convolve(x, h / h.sum(), mode="same")


def noise(kind, n, rng):
    t = np.arange(n) / RATE
    if kind == "hum":  # mains hum + harmonics + fan rumble
        x = sum(a * np.sin(2 * np.pi * f * t) for f, a in [(60, 1), (120, .5), (180, .3), (240, .2)])
        return x + 0.5 * lowpass(rng.normal(0, 1, n), 400)
    if kind == "suction":  # hissy band-limited noise with slow surging and gurgle bursts
        x = lowpass(rng.normal(0, 1, n), 4000)
        x = x - lowpass(x, 500)  # band 500-4000 Hz
        x *= 1 + 0.4 * np.sin(2 * np.pi * 0.7 * t)
        bursts = np.resize((rng.random(n // 800 + 1) < 0.08).repeat(800), n)
        return x + 1.5 * bursts * lowpass(rng.normal(0, 1, n), 1200)
    if kind == "babble":
        b = read_wav(AUDIO / "babble.wav")
        return np.resize(np.roll(b, rng.integers(len(b))), n)
    raise ValueError(kind)


# name: (noise kind or None, SNR dB, masked speech)
CONDITIONS = {
    "clean": (None, None, False), "hum10": ("hum", 10, False), "suction10": ("suction", 10, False),
    "suction20": ("suction", 20, False), "suction5": ("suction", 5, False),  # 20 dB ~ a headset mic
    "babble20": ("babble", 20, False), "babble10": ("babble", 10, False), "babble5": ("babble", 5, False),
    "mask_suction10": ("suction", 10, True),
}
SPEECH_RMS = 3000.0  # every clip is normalized to this active-speech level (about -21 dBFS)
GAP_S = 1.2


def run_condition(name, rows, cfg, seed=0):
    kind, snr, masked = CONDITIONS[name]
    rng = np.random.default_rng(seed)
    parts, spans, pos = [], [], 0
    for r in rows:
        x = read_wav(AUDIO / r["path"])
        if masked:  # surgical mask: highs above ~2 kHz down roughly 9 dB
            x = 0.35 * x + 0.65 * lowpass(x, 2000)
        active = np.abs(x) > 0.02 * np.abs(x).max()
        x *= SPEECH_RMS / max(np.sqrt(np.mean(x[active] ** 2)), 1)
        gap = np.zeros(int(GAP_S * RATE), np.float32)
        idx = np.nonzero(active)[0]
        spans.append((pos + len(gap) + idx[0], pos + len(gap) + idx[-1] + 1))  # speech start, end
        parts += [gap, x]
        pos += len(gap) + len(x)
    parts.append(np.zeros(int(GAP_S * RATE), np.float32))
    audio = np.concatenate(parts)
    if kind:
        nz = noise(kind, len(audio), rng)
        audio = audio + nz * (SPEECH_RMS / 10 ** (snr / 20) / np.sqrt(np.mean(nz ** 2)))
    audio += rng.normal(0, 25, len(audio))  # mic self-noise
    pcm = np.clip(audio, -32768, 32767).astype(np.int16).tobytes()

    at = [0]  # stream sample position of the block being processed

    def blocks():
        import time
        for i in range(0, len(pcm), vs.BLOCK * 2):
            at[0] = i // 2 + vs.BLOCK
            yield time.monotonic(), pcm[i:i + vs.BLOCK * 2]

    events = []
    vs.run(blocks(), lambda ev: events.append((at[0], ev)), cfg)
    per_clip = [[] for _ in rows]
    starts = [s for s, _ in spans]
    for p, ev in events:  # an event belongs to the last clip whose speech had started
        i = max(np.searchsorted(starts, p, side="right") - 1, 0)
        per_clip[i].append((p, ev))
    return [score(r, evs, spans[i][1]) for i, (r, evs) in enumerate(zip(rows, per_clip))], pcm, spans


def score(r, evs, speech_end):
    got = [ev["intent"] for _, ev in evs]
    if r["intent"]:
        ok = bool(got) and set(got) == {r["intent"]}
        outcome = "hit" if ok else ("wrong" if got else "miss")
    else:
        outcome = "false" if got else "ok"
    lat = (evs[0][0] - speech_end) / RATE if evs else None
    return {**r, "outcome": outcome, "got": " ".join(got), "latency_s": lat}


def report(name, res, show):
    cmd = [r for r in res if r["category"] == "command"]
    neg = [r for r in res if r["category"] == "negative"]
    pneg = [r for r in res if r["category"] == "pause-negative"]
    lcmd = [r for r in res if r["category"] == "long-command"]
    lneg = [r for r in res if r["category"] == "long-negative"]
    lats = sorted(r["latency_s"] for r in cmd if r["outcome"] == "hit")
    hits = sum(r["outcome"] == "hit" for r in cmd)
    q = lambda p: f"{lats[min(int(p * len(lats)), len(lats) - 1)]:.2f}" if lats else "-"
    print(f"{name:15} commands {hits:4}/{len(cmd):<4} ({100 * hits / len(cmd):5.1f}%)  "
          f"wrong {sum(r['outcome'] == 'wrong' for r in cmd):3}  "
          f"false stops {sum(r['outcome'] == 'false' for r in neg):3}/{len(neg):<4}  "
          f"pause-neg fired {sum(r['outcome'] == 'false' for r in pneg):3}/{len(pneg):<3}  "
          f"latency p50 {q(.5)} p95 {q(.95)} max {q(1)} s", flush=True)
    if lcmd:
        lh = sum(r["outcome"] == "hit" for r in lcmd)
        print(f"{'':15} long: commands {lh:4}/{len(lcmd):<4} ({100 * lh / len(lcmd):5.1f}%)  "
              f"false stops {sum(r['outcome'] == 'false' for r in lneg):3}/{len(lneg):<4}", flush=True)
    if show:
        for r in res:
            if r["outcome"] in ("miss", "wrong") or (r["outcome"] == "false" and r["category"].endswith("negative")
                                                       and r["category"] != "pause-negative"):
                print(f"    {r['outcome']:5} {r['text']!r:45} {r['voice']:24} r{r['rate']}  got {r['got'] or '-'}")


def run(args):
    if not (AUDIO / "manifest.csv").exists():
        sys.exit("no test set yet: run `testset.py make` first")
    rows = list(csv.DictReader(open(AUDIO / "manifest.csv")))
    if args.quick:
        rows = [r for r in rows if r["voice"] in QUICK_VOICES]
    if args.engine:
        rows = [r for r in rows if r["voice"].startswith("vx:") == (args.engine == "voxtral")]
    random.Random(1).shuffle(rows)  # mixed order, so each clip follows varied speech, like real use
    cfg = vs.load_config(args.config)
    out = []
    for name in args.conditions:
        res = run_condition(name, rows, cfg)[0]
        report(name, res, args.show)
        out += [{"condition": name, **r} for r in res]
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


def listen(args):
    """Write the exact stream the detector hears for one condition, plus an Audacity label track."""
    rows = list(csv.DictReader(open(AUDIO / "manifest.csv")))
    random.Random(1).shuffle(rows)
    rows = rows[: args.n]
    out = AUDIO / "listen"
    out.mkdir(exist_ok=True)
    res, pcm, spans = run_condition(args.condition, rows, vs.load_config(args.config))
    wav = out / f"{args.condition}.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(pcm)
    labels = out / f"{args.condition}.labels.txt"  # Audacity: File > Import > Labels
    with open(labels, "w") as f:
        for r, (a, b) in zip(res, spans):
            want = r["intent"] or "nothing"
            f.write(f"{a / RATE:.2f}\t{b / RATE:.2f}\t{r['text']}  | want {want}, got {r['got'] or 'nothing'}"
                    f"  [{r['outcome'].upper()}]  {r['voice']} r{r['rate']}\n")
    for r, (a, _) in zip(res, spans):
        mark = "  " if r["outcome"] in ("hit", "ok") else "XX"
        print(f"{mark} {a / RATE:7.2f}s  {r['text']!r:45} want {r['intent'] or '-':8} got {r['got'] or '-':8} {r['voice']}")
    print(f"\n{wav}\n{labels}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    r = sub.add_parser("run")
    r.add_argument("-c", "--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    r.add_argument("--quick", action="store_true", help=f"only {len(QUICK_VOICES)} voices")
    r.add_argument("--engine", choices=["say", "voxtral"], help="only clips from this TTS")
    r.add_argument("--show", action="store_true", help="list every miss and false stop")
    r.add_argument("--config", default=vs.HERE / "commands.json", help="try tuned settings without editing")
    r.add_argument("--csv", help="write per-clip results here")
    li = sub.add_parser("listen", help="write one condition's stream as a wav you can play")
    li.add_argument("condition", choices=list(CONDITIONS))
    li.add_argument("-n", type=int, default=20, help="number of clips")
    li.add_argument("--config", default=vs.HERE / "commands.json")
    a = ap.parse_args()
    {"make": make, "run": run, "listen": listen}[a.cmd](a)


if __name__ == "__main__":
    main()
