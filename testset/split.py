# Dev/held-out split: tune on dev only, score held-out once. Held-out = these voices OR these phrases.
"""Score a config on the dev or held-out split. usage: testset/split.py dev|test [key=value ...] [-c cond ...]"""
import sys, csv, json, random
from pathlib import Path; VS = str(Path(__file__).resolve().parent.parent)
sys.path[:0] = [VS, VS + "/testset"]
import voice_stop as vs, testset as ts
HOLD_VOICES = {"Tessa", "Fred", "Shelley (English (US))", "Tara",
               "vx:es_female", "vx:de_male", "vx:neutral_female", "vx:hi_male"}
HOLD_PHRASES = {"Wait!", "Clear!", "Hold this.", "Freeze the frame.", "Can you hold the camera steady?",
                "There's some bleeding near the vessel. Freeze!", "Advance the stapler. Okay. Pause.",
                "The patient is moving. Back off!", "Hold! Hold! Let me reposition the camera.",
                "Hold on, I want to look at the scan once more before we cut.",
                "Pause the music please, it's a little loud in here.",
                "Wait for the bleeding to slow down before you place the next clip.",
                "Clear the smoke from the field and then bring the camera back."}
args = sys.argv[1:]
split = args.pop(0)
conds = ["clean", "suction10", "babble10", "mask_suction10"]
if "-c" in args:
    i = args.index("-c"); conds = args[i + 1:]; args = args[:i]
cfg = vs.load_config()
for kv in args:
    k, v = kv.split("=", 1)
    try:
        cfg[k] = json.loads(v)
    except ValueError:  # bare strings: paths, engine names
        cfg[k] = v
if cfg.get("engine") in ("sherpa", "oww"):  # keyword spotters, see kws_stop.py
    import kws_stop
    vs.run = getattr(kws_stop, cfg["engine"] + "_run")
if "model" in cfg:
    vs.run.__defaults__ = (VS + "/models/" + cfg["model"], False)
rows = list(csv.DictReader(open(ts.AUDIO / "manifest.csv")))
held = lambda r: r["voice"] in HOLD_VOICES or r["text"] in HOLD_PHRASES
rows = [r for r in rows if held(r) == (split == "test")]
random.Random(1).shuffle(rows)
print(split, len(rows), "clips", " ".join(args) or "baseline")
SHARDS = cfg.pop("shards", 1)  # independent streams scored in parallel; 1 = one stream, as testset.py run


def shard(job):
    c, k = job
    return ts.run_condition(c, rows[k::SHARDS], cfg, seed=k)[0]


from multiprocessing import Pool
pool = Pool(SHARDS) if SHARDS > 1 else None
for c in conds:
    res = sum(pool.map(shard, [(c, k) for k in range(SHARDS)]), []) if pool else ts.run_condition(c, rows, cfg)[0]
    m = {}
    for cat in ("command", "long-command"):
        g = [r for r in res if r["category"] == cat]; m[cat] = 100 * sum(r["outcome"] == "hit" for r in g) / len(g)
    for cat in ("negative", "long-negative"):
        g = [r for r in res if r["category"] == cat]; m[cat] = 100 * sum(r["outcome"] == "false" for r in g) / len(g)
    lat = sorted(r["latency_s"] for r in res if r["outcome"] == "hit" and r["category"] == "command")
    print(f"  {c:15} cmd {m['command']:5.1f}  long-cmd {m['long-command']:5.1f}  | false: neg {m['negative']:5.1f}  long-neg {m['long-negative']:5.1f}"
          f"  | lat p95 {lat[int(.95 * len(lat))]:.2f}", flush=True)
