"""Synthetic training clips for the openWakeWord-style head: Piper LibriTTS-R (904 speakers), 16 kHz int16 .npy.
positives/<kw>.npy: the keyword alone; negatives.npy: OR talk and look-alike single words with no keyword."""
import io, wave, random, sys
import numpy as np
from multiprocessing import Pool
from scipy.signal import resample_poly
from piper import PiperVoice, SynthesisConfig

KWS = ["stop", "hold", "halt", "wait", "pause", "freeze", "proceed", "continue", "resume", "clear", "get out", "back off"]
LOOKALIKE = ["top", "shop", "drop", "stock", "spot", "old", "cold", "gold", "fold", "told", "salt", "hall", "fault",
             "weight", "date", "gate", "late", "paws", "cause", "pass", "breeze", "please", "trees", "free",
             "succeed", "proceeds", "concede", "contain", "continent", "consume", "assume", "resumé", "clean",
             "ear", "near", "clever", "gotten", "good out", "get up", "get on", "about", "back up", "back on",
             "coffee", "scoff", "okay", "yes", "no", "right", "left", "up", "down", "more", "less", "good", "fine",
             "suction", "clamp", "camera", "irrigation", "scissors", "needle", "thanks", "sure", "there", "here"]
TALK = ["The patient's blood pressure is one twenty over eighty.", "Can someone check the monitor?",
        "I need more light over here.", "The next case is at two o'clock.", "Irrigation is running low.",
        "Let me see the scan again.", "Hand me the forceps, please.", "Heart rate is steady at seventy two.",
        "We're about forty minutes in.", "Did anyone page radiology?", "Camera a little to the left.",
        "Sponge count is correct.", "That looks like good hemostasis.", "Is the bovie on cut or coag?",
        "Bring the light down a little.", "Can you turn the music down?", "Give me the bipolar.",
        "Let's get a picture of that.", "The margins look clean.", "We'll close in layers.",
        "Can I get some saline?", "Retract a bit more toward me.", "Nice and slow with the needle.",
        "That's the ureter, keep away from it.", "How much blood loss so far?", "Anesthesia, are we okay?",
        "Zoom in on the vessel.", "Rotate the scope a little.", "Okay, looks good from here.",
        "The tissue is pretty friable.", "Let's switch to the other port.", "I'll take the scissors now.",
        "Suction please.", "More irrigation.", "Keep going, you're doing fine.", "Thank you, that's perfect."]


def synth(job):
    text, spk, ls, seed = job
    v = VOICE
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        v.synthesize_wav(text, w, SynthesisConfig(speaker_id=spk, length_scale=ls, noise_scale=0.667,
                                                     noise_w_scale=0.8))
    buf.seek(0)
    with wave.open(buf) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    return resample_poly(x, 160, 441).astype(np.int16)


def init():
    global VOICE
    VOICE = PiperVoice.load("piper/en_US-libritts_r-medium.onnx")


def jobs(texts, n, rng):
    return [(rng.choice(texts), rng.randrange(904), rng.uniform(0.75, 1.3), i) for i in range(n)]


if __name__ == "__main__":
    n_pos, n_neg = int(sys.argv[1]), int(sys.argv[2])
    rng = random.Random(0)
    with Pool(32, initializer=init) as pool:
        for kw in KWS:
            texts = [kw.capitalize() + p for p in ("!", ".", "", "?")] + [f"{kw.capitalize()}, {kw}!"]
            np.save(f"data/pos_{kw.replace(' ', '_')}.npy",
                    np.array(pool.map(synth, jobs(texts, n_pos, rng), chunksize=8), dtype=object), allow_pickle=True)
            print(kw, flush=True)
        neg = pool.map(synth, jobs([w.capitalize() + "." for w in LOOKALIKE], n_neg // 2, rng) +
                       jobs(TALK, n_neg // 2, rng), chunksize=8)
        np.save("data/neg.npy", np.array(neg, dtype=object), allow_pickle=True)
    print("done")
