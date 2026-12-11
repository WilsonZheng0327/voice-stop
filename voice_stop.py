#!/usr/bin/env python3
"""Voice stop listener: fires only on standalone command utterances ("Stop!", not "stop suction").

Pipeline: mic -> Vosk endpointer (VAD) -> Vosk ASR constrained to the command grammar + [unk]
-> rule: utterance must be nothing but phrases of one intent -> event sink (ROS 2 / stdout / callback).
"""
import argparse
import json
import queue
import sys
import time
import wave
from pathlib import Path

import numpy as np
import vosk

HERE = Path(__file__).parent
RATE = 16000
BLOCK = 800  # 50 ms
DEFAULT_MODEL = HERE / "models" / "vosk-model-small-en-us-0.15"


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
    floor, quiet = 100.0, 0.0  # noise-floor RMS estimate, seconds of trailing silence
    loud_pos = 0.0  # stream seconds at the end of the last non-silent block = end of speech
    for wall, data in blocks:
        dur = len(data) / 2 / RATE
        pos += dur
        # Energy VAD with an adaptive noise floor: drops at once, rises slowly with steady noise.
        # ponytail: energy VAD; swap in Silero VAD if OR noise (suction, voices) keeps it "loud".
        rms = float(np.sqrt(np.mean(np.frombuffer(data, np.int16).astype(np.float32) ** 2)))
        floor = rms if rms < floor else floor + 0.001 * (rms - floor)
        quiet = quiet + dur if rms < max(floor * cfg["silence_ratio"], 50) else 0.0
        if not quiet:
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
            on_event({"intent": intent, "text": " ".join(w["word"] for w in words),
                      "conf": round(min(w["conf"] for w in words), 2),
                      "latency_s": round(latency, 3),
                      "t": time.time()})
        elif verbose and words:
            heard = " ".join(f"{w['word']}({w['conf']:.2f})" for w in words if w["word"] != "[unk]")
            n = sum(w["word"] == "[unk]" for w in words)
            print(f"  ignored: {heard or '-'}" + (f" + {n} other word(s)" if n else "") + f"  [{reason}]",
                  file=sys.stderr, flush=True)


def _only_commands(rec, cfg):
    toks = json.loads(rec.PartialResult()).get("partial", "").split()
    return bool(toks) and "[unk]" not in toks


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
        pad = b"\0" * RATE * 2  # 1 s of silence each side, as a live mic stream would have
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
    ap.add_argument("-v", "--verbose", action="store_true", help="print ignored utterances")
    a = ap.parse_args()
    device = int(a.device) if a.device and a.device.isdigit() else a.device
    blocks = wav_blocks(a.wav) if a.wav else mic_blocks(device)
    try:
        run(blocks, make_sink(a.sink, a.topic), load_config(a.config), a.model, a.verbose)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
