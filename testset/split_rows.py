"""The dev/held-out rows of testset/split.py, importable without running it."""
import csv, re
import testset as ts
src = open(ts.HERE / "split.py").read()
exec(re.search(r"HOLD_VOICES = .*?\n(?=args)", src, re.S).group(0))


def rows(split):
    held = lambda r: r["voice"] in HOLD_VOICES or r["text"] in HOLD_PHRASES
    return [r for r in csv.DictReader(open(ts.AUDIO / "manifest.csv")) if held(r) == (split == "test")]
