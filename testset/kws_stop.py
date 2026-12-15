"""Keyword-spotter detectors with the same run(blocks, on_event, cfg) interface as voice_stop.run,
plus the standalone-command check, so testset.run_condition can score them unchanged.

Standalone check (both spotters): the energy VAD (after the same Denoiser) cuts speech into pieces at
silences >= cfg["piece_gap_s"]. A piece fires its keyword's intent when it closes, if every detection in it
has one intent and the piece is no longer than cfg["max_kw_s"] per detection: "Stop!" fires,
"stop suction" (a piece too long for one keyword) does not.
"""
import collections, time
import numpy as np
import voice_stop as vs

KW = {"stop": "STOP", "hold": "STOP", "halt": "STOP", "wait": "STOP", "pause": "STOP", "freeze": "STOP",
      "proceed": "PROCEED", "continue": "PROCEED", "resume": "PROCEED",
      "clear": "EGRESS", "get out": "EGRESS", "back off": "EGRESS"}


def standalone(blocks, detect, on_event, cfg):
    """detect(int16 bytes) -> list of keyword strings detected in this block.
    Spotters report a word up to cfg["kw_lag_s"] after it ends, so a closed piece is judged only after that."""
    den = vs.Denoiser(over=cfg["denoise"]) if cfg.get("denoise") else None
    lag = cfg.get("kw_lag_s", 0.6)
    recent = collections.deque(maxlen=100)
    pos, quiet, cur, closed = 0.0, 0.0, None, []
    for wall, data in blocks:
        if den:
            data = den(data)
            if not data:
                continue
        dur = len(data) / 2 / vs.RATE
        pos += dur
        x = np.frombuffer(data, np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(x ** 2)))
        if rms >= 1:
            recent.append(rms)
        floor = float(np.percentile(recent, 10)) if recent else 0.0
        if rms >= max(floor * cfg["silence_ratio"], 50):
            if cur is None:
                cur = {"start": pos - dur, "dets": []}
            cur["end"], quiet = pos, 0.0
        else:
            quiet += dur
            if cur is not None and quiet >= cfg["piece_gap_s"]:
                closed.append(cur)
                cur = None
        for k in detect(data):  # credit the open piece, else the latest piece that ended within the lag
            target = cur or next((c for c in reversed(closed) if pos - c["end"] <= lag), None)
            if target is not None:
                target["dets"].append(KW[k])
        while closed and pos - closed[0]["end"] >= lag:
            c = closed.pop(0)
            d = c["dets"]
            if d and len(set(d)) == 1 and c["end"] - c["start"] <= cfg["max_kw_s"] * len(d):
                on_event({"intent": d[0], "latency_s": round(pos - c["end"] + time.monotonic() - wall, 3)})


def sherpa_run(blocks, on_event, cfg):
    import sherpa_onnx as so
    d = cfg["sherpa_dir"]
    kws = so.KeywordSpotter(tokens=f"{d}/tokens.txt", encoder=f"{d}/encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
                            decoder=f"{d}/decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
                            joiner=f"{d}/joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
                            keywords_file=cfg["sherpa_keywords"], num_threads=1,
                            keywords_score=cfg.get("kw_score", 1.0), keywords_threshold=cfg.get("kw_threshold", 0.25))
    s = kws.create_stream()

    def detect(data):
        s.accept_waveform(vs.RATE, np.frombuffer(data, np.int16).astype(np.float32) / 32768)
        out = []
        while kws.is_ready(s):
            kws.decode_stream(s)
            r = kws.get_result(s)
            if r:
                out.append(r.replace("_", " ").lower())
                kws.reset_stream(s)
        return out
    standalone(blocks, detect, on_event, cfg)


def oww_run(blocks, on_event, cfg):
    """openWakeWord's front end (melspec + speech embedding) with our own MLP head (train_oww.py)."""
    from openwakeword.utils import AudioFeatures
    z = np.load(cfg["oww_head"])
    ws = [z[f"arr_{i}"] for i in range(6)]
    names = [str(k) for k in z["kws"]]
    af, buf, last = AudioFeatures(), b"", None

    def head(e):
        h = np.maximum(ws[0] @ e + ws[1], 0)
        h = np.maximum(ws[2] @ h + ws[3], 0)
        o = ws[4] @ h + ws[5]
        p = np.exp(o - o.max())
        return p / p.sum()

    def detect(data):
        nonlocal buf, last
        buf += data
        out = []
        while len(buf) >= 2560:  # 80 ms steps, as openWakeWord runs
            af(np.frombuffer(buf[:2560], np.int16))
            buf = buf[2560:]
            p = head(af.get_features(16).reshape(-1))
            k = int(p[:-1].argmax())
            hot = names[k] if p[k] >= cfg.get("oww_threshold", 0.5) else None
            if hot and hot != last:  # rising edge = one detection
                out.append(hot)
            last = hot
        return out
    standalone(blocks, detect, on_event, cfg)
