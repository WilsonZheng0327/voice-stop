"""Train our own openWakeWord-style head: openWakeWord's frozen melspec + speech-embedding front end, and a small
MLP over the last 16 embeddings (1.28 s) with 12 keyword classes + "none". No pretrained wake-word models used.
Training data: Piper synthetic clips + DEV split of the test set only (held-out voices/phrases never seen)."""
import csv, random, re, sys
import numpy as np, torch
from pathlib import Path; R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / "testset")]
import testset as ts, split_rows
from openwakeword.utils import AudioFeatures

KWS = ["stop", "hold", "halt", "wait", "pause", "freeze", "proceed", "continue", "resume", "clear", "get out", "back off"]
N = 32000  # 2 s windows
rng = np.random.default_rng(0)


def words(t):
    return re.sub(r"\[\[.*?\]\]|[^a-z ]", " ", t.lower()).split()


def label(text):  # keyword class of a pure-command text, None if it isn't one
    t = " ".join(words(text))
    for k in sorted(KWS, key=len, reverse=True):
        t = t.replace(k, k.replace(" ", "_"))
    toks = t.split()
    return KWS.index(toks[0].replace("_", " ")) if toks and all(x.replace("_", " ") in KWS for x in toks) \
        and len(set(toks)) == 1 else None


pos, neg = [], []
for i, k in enumerate(KWS):
    pos += [(x, i) for x in np.load(f"data/pos_{k.replace(' ', '_')}.npy", allow_pickle=True)]
neg += list(np.load("data/neg.npy", allow_pickle=True))
dev = split_rows.rows("dev")
for r in dev:
    x = ts.read_wav(ts.AUDIO / r["path"]).astype(np.int16)
    if r["category"] == "command" and label(r["text"]) is not None:
        pos += [(x, label(r["text"]))] * 3  # our dev voices are closer to the test domain: weight them up
    elif not any(k in " ".join(words(r["text"])) for k in KWS):
        neg.append(x)
neg += [ts.read_wav(ts.AUDIO / f"chatter_{i:02d}.wav").astype(np.int16) for i in range(42)]
print(len(pos), "positives", len(neg), "negatives", flush=True)

NOISE = {k: ts.noise(k, ts.RATE * 60, rng) for k in ("hum", "suction", "babble")}


def window(x, end_pad):
    """2 s window whose speech ends end_pad samples before the window end, plus random noise."""
    x = x.astype(np.float32)
    w = np.zeros(N, np.float32)
    x = x[-(N - end_pad):]
    w[N - end_pad - len(x):N - end_pad] = x
    act = np.abs(x) > 0.02 * (np.abs(x).max() + 1)
    w *= 3000 / max(np.sqrt(np.mean(x[act] ** 2)) if act.any() else 1, 1) * rng.uniform(0.3, 2)
    snr = rng.choice([None, 30, 20, 15, 10, 5, 0])
    if snr is not None:
        nz = NOISE[rng.choice(list(NOISE))]
        o = rng.integers(len(nz) - N)
        nz = nz[o:o + N]
        w += nz * (3000 / 10 ** (snr / 20) / np.sqrt(np.mean(nz ** 2)))
    w += rng.normal(0, 25, N)
    return np.clip(w, -32768, 32767).astype(np.int16)


X, Y = [], []
for _ in range(2):  # two random augmentations of every clip
    for x, k in pos:
        X.append(window(x, int(rng.integers(0, 4000)))); Y.append(k)
    for x in neg:
        X.append(window(x, int(rng.integers(0, 16000)))); Y.append(len(KWS))
for _ in range(4000):  # noise only
    X.append(window(np.zeros(10, np.int16), 0)); Y.append(len(KWS))
X, Y = np.array(X), np.array(Y)
print("embedding", X.shape, flush=True)
af = AudioFeatures(ncpu=32)
E = af.embed_clips(X, batch_size=512, ncpu=32)[:, -16:, :].reshape(len(X), -1).astype(np.float32)
print("embeddings", E.shape, flush=True)

dev_t = torch.tensor(E).cuda(), torch.tensor(Y).cuda()
perm = torch.randperm(len(Y))
va, tr = perm[:len(Y) // 10], perm[len(Y) // 10:]
net = torch.nn.Sequential(torch.nn.Linear(E.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                          torch.nn.Linear(256, 128), torch.nn.ReLU(), torch.nn.Linear(128, len(KWS) + 1)).cuda()
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
w = torch.ones(len(KWS) + 1).cuda(); w[-1] = 3.0  # false stops cost: weight "none" up
for ep in range(60):
    net.train()
    for b in tr[torch.randperm(len(tr))].split(1024):
        loss = torch.nn.functional.cross_entropy(net(dev_t[0][b]), dev_t[1][b], weight=w)
        opt.zero_grad(); loss.backward(); opt.step()
    if ep % 10 == 9:
        net.eval()
        with torch.no_grad():
            p = net(dev_t[0][va]).argmax(1)
        acc = (p == dev_t[1][va]).float().mean().item()
        fp = ((p != len(KWS)) & (dev_t[1][va] == len(KWS))).float().sum().item() / (dev_t[1][va] == len(KWS)).sum().item()
        print(f"epoch {ep + 1} loss {loss.item():.3f} val acc {acc:.3f} val false-keyword rate {fp:.3f}", flush=True)
np.savez("oww_head.npz", *[p.detach().cpu().numpy() for p in net.parameters()], kws=np.array(KWS))
print("saved oww_head.npz")
