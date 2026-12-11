#!/usr/bin/env python3
"""Voice stop listener: fires only on standalone command utterances ("Stop!", not "stop suction").

Pipeline: mic -> Vosk endpointer (VAD) -> Vosk ASR constrained to the command grammar + [unk]
-> rule: utterance must be nothing but phrases of one intent -> event sink (ROS 2 / stdout / callback).
"""
import argparse
import collections
import json
import queue
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import vosk

HERE = Path(__file__).parent
RATE = 16000
BLOCK = 800  # 50 ms
DEFAULT_MODEL = HERE / "models" / "vosk-model-small-en-us-0.15"
LOG_FILE = None  # set by --log; debug lines go to stderr and here


def log(msg):
    line = time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}  {msg}"
    print(line, file=sys.stderr, flush=True)
    if LOG_FILE:
        LOG_FILE.write(line + "\n")
        LOG_FILE.flush()


def load_config(path=HERE / "commands.json"):
    cfg = json.loads(Path(path).read_text())
    cfg["phrases"] = {p: intent for intent, ps in cfg["intents"].items() for p in ps}
    cfg["max_phrase_words"] = max(len(p.split()) for p in cfg["phrases"])
    return cfg


def classify(words, cfg):
    """words: Vosk word dicts (word, conf, start, end). Returns (intent, reason)."""
    toks = [w["word"] for w in words]
    if not toks:
        return None, "empty"
    if "[unk]" in toks:
        return None, "non-command words"
    if min(w["conf"] for w in words) < cfg["min_conf"]:
        return None, "low confidence"
    if words[-1]["end"] - words[0]["start"] > cfg["max_utterance_s"]:
        return None, "too long"
    intents, i = set(), 0
    while i < len(toks):  # greedy longest-phrase parse
        for n in range(cfg["max_phrase_words"], 0, -1):
            p = " ".join(toks[i:i + n])
            if len(toks[i:i + n]) == n and p in cfg["phrases"]:
                intents.add(cfg["phrases"][p])
                i += n
                break
        else:
            return None, "not a command phrase"
    if len(intents) > 1:
        return None, "mixed intents"
    return intents.pop(), "ok"


def make_recognizer(cfg, model_path=DEFAULT_MODEL):
    vosk.SetLogLevel(-1)
    grammar = sorted(cfg["phrases"]) + ["[unk]"]
    rec = vosk.KaldiRecognizer(vosk.Model(str(model_path)), RATE, json.dumps(grammar))
    rec.SetWords(True)
    # t_start_max, t_end (trailing silence that closes an utterance), t_max.
    # vosk 0.3.44 (latest macOS wheel) lacks this; run() then ends utterances early with its own energy VAD.
    if hasattr(rec, "SetEndpointerDelays"):
        rec.SetEndpointerDelays(5.0, cfg["endpoint_silence_s"], 10.0)
    return rec


def run(blocks, on_event, cfg, model_path=DEFAULT_MODEL, verbose=False):
    """blocks: iterable of (wall_time_at_block_end, int16 mono 16 kHz bytes)."""
    rec = make_recognizer(cfg, model_path)
    pos = 0.0  # stream seconds at end of current block
    quiet = 0.0  # seconds of trailing silence
    recent = collections.deque(maxlen=100)  # last 5 s of block RMS, for the noise floor
    loud_pos = 0.0  # stream seconds at the end of the last non-silent block = end of speech
    for wall, data in blocks:
        dur = len(data) / 2 / RATE
        pos += dur
        # Energy VAD. Noise floor = 10th percentile of the last 5 s, so it follows steady noise but not speech.
        # Digital-zero blocks (mic warm-up, wav padding) are left out so they can't pin the floor at 0.
        # ponytail: energy VAD; swap in Silero VAD if OR noise (suction, voices) keeps it "loud".
        rms = float(np.sqrt(np.mean(np.frombuffer(data, np.int16).astype(np.float32) ** 2)))
        if rms >= 1:
            recent.append(rms)
        floor = float(np.percentile(recent, 10)) if recent else 0.0
        quiet = quiet + dur if rms < max(floor * cfg["silence_ratio"], 50) else 0.0
        if not quiet:
            if verbose and pos - loud_pos > cfg["endpoint_silence_s"] + dur:
                log(f"speech start      rms {rms:.0f}, noise floor {floor:.0f}")
            loud_pos = pos
        if rec.AcceptWaveform(data):  # Kaldi's own endpoint (slow on vosk 0.3.44, ~0.5-0.8 s)
            words = json.loads(rec.Result()).get("result", [])
        elif quiet >= cfg["endpoint_silence_s"] and _only_commands(rec, cfg):
            words = json.loads(rec.FinalResult()).get("result", [])  # fire early, resets rec
        else:
            continue
        intent, reason = classify(words, cfg)
        if intent:
            # latency = silence waited (stream time) + compute/queueing delay since this block arrived
            latency = (pos - loud_pos) + (time.monotonic() - wall)
            ev = {"intent": intent, "text": " ".join(w["word"] for w in words),
                  "conf": round(min(w["conf"] for w in words), 2),
                  "latency_s": round(latency, 3), "t": time.time()}
            on_event(ev)
        if verbose and words:
            heard = " ".join(f"{w['word']}({w['conf']:.2f})" for w in words if w["word"] != "[unk]")
            n = sum(w["word"] == "[unk]" for w in words)
            what = (heard or "-") + (f" + {n} other word(s)" if n else "")
            how = "early, after short silence" if quiet >= cfg["endpoint_silence_s"] else "Kaldi endpoint"
            log(f"FIRED {intent:7}   {what}  latency {latency:.2f}s ({how})" if intent
                else f"ignored           {what}  [{reason}]")


def _only_commands(rec, cfg):
    toks = json.loads(rec.PartialResult()).get("partial", "").split()
    return bool(toks) and "[unk]" not in toks


def with_transcript(blocks, model_path=DEFAULT_MODEL):
    """Pass blocks through unchanged while a second, unrestricted recognizer logs the full transcript.
    Runs in its own thread so the trigger path never waits on it."""
    q = queue.Queue()

    def work():
        rec = vosk.KaldiRecognizer(vosk.Model(str(model_path)), RATE)
        while True:
            data = q.get()
            if data is None or rec.AcceptWaveform(data):
                text = json.loads(rec.Result() if data else rec.FinalResult()).get("text", "")
                if text:
                    log(f'transcript        "{text}"')
            if data is None:
                return

    t = threading.Thread(target=work, daemon=True)
    t.start()
    for wall, data in blocks:
        q.put(data)
        yield wall, data
    q.put(None)  # end of input (wav): let the transcript catch up
    t.join()


def mic_blocks(device=None):
    import sounddevice as sd
    q = queue.Queue()
    cb = lambda data, frames, t, status: q.put((time.monotonic(), bytes(data)))
    with sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, device=device,
                           channels=1, dtype="int16", callback=cb):
        print("listening... (Ctrl-C to quit)", file=sys.stderr, flush=True)
        while True:
            yield q.get()


def wav_blocks(path):
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2), \
            f"{path}: need 16 kHz mono int16"
        # 1 s each side of quiet noise (rms ~25, what a MacBook mic reads in a quiet room), as a live stream has
        pad = np.random.default_rng(0).normal(0, 25, RATE).astype(np.int16).tobytes()
        audio = pad + w.readframes(w.getnframes()) + pad
    for i in range(0, len(audio), BLOCK * 2):
        yield time.monotonic(), audio[i:i + BLOCK * 2]


def make_sink(kind, topic):
    if kind == "auto":
        try:
            import rclpy  # noqa: F401
            kind = "ros"
        except ImportError:
            kind = "stdout"
    if kind == "ros":
        # ponytail: std_msgs/String with JSON payload until the team picks a topic/message type
        import rclpy
        from std_msgs.msg import String
        rclpy.init()
        pub = rclpy.create_node("voice_stop").create_publisher(String, topic, 10)
        return lambda ev: pub.publish(String(data=json.dumps(ev)))
    return lambda ev: print(json.dumps(ev), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav", help="process a 16 kHz mono wav instead of the mic")
    ap.add_argument("--device", help="input device name or index (see: python -m sounddevice)")
    ap.add_argument("--config", default=HERE / "commands.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sink", choices=["auto", "ros", "stdout"], default="auto")
    ap.add_argument("--topic", default="/voice_stop/command")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="log speech start, every fired/ignored decision with confidences and latency")
    ap.add_argument("-t", "--transcript", action="store_true",
                    help="also log a full transcript from a second recognizer (implies -v)")
    ap.add_argument("--log", help="also append debug lines to this file")
    a = ap.parse_args()
    global LOG_FILE
    if a.log:
        LOG_FILE = open(a.log, "a")
    a.verbose = a.verbose or a.transcript or bool(a.log)
    device = int(a.device) if a.device and a.device.isdigit() else a.device
    blocks = wav_blocks(a.wav) if a.wav else mic_blocks(device)
    if a.transcript:
        blocks = with_transcript(blocks, a.model)
    try:
        run(blocks, make_sink(a.sink, a.topic), load_config(a.config), a.model, a.verbose)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
