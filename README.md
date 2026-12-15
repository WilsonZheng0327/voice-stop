# voice-stop

Always-on, offline listener that emits an event when someone says a **standalone** command word:
"Stop!" fires, "stop suction" or "I think it would not be good to stop" does not.
Runs as its own process, separate from the speech LLM. No internet.

## Run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv vosk sounddevice numpy
# model (~40 MB), unzip into models/
curl -LO https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip && unzip vosk-model-small-en-us-0.15.zip -d models
.venv/bin/python voice_stop.py -v          # talk to it; -v logs every decision (fired/ignored + why)
.venv/bin/python voice_stop.py -t --log debug.log   # also log a full transcript, and save the log
.venv/bin/python test_voice_stop.py        # self-check (rule layer + synthetic `say` clips on macOS)
```

Debug log (stderr, `-v` / `-t`), one timestamped line per event:

```
01:21:38.922  speech start      rms 375, noise floor 0
01:21:38.928  ignored           stop(1.00) + 1 other word(s)  [non-command words]
01:21:39.290  transcript        "stop section"
```

The detector itself only knows the command words (everything else is `[unk]`), so `-t` runs a second,
unrestricted recognizer in its own thread purely for the transcript. It never affects triggering or latency,
and its lines arrive a few hundred ms after the decision.

Output is one JSON line per command:

```json
{"intent": "STOP", "text": "stop", "conf": 0.97, "latency_s": 0.41, "t": 1765432100.1}
```

`--sink ros` (auto-selected when `rclpy` imports) publishes the same JSON as `std_msgs/String`
on `--topic` (default `/voice_stop/command`). As a library: `voice_stop.run(voice_stop.mic_blocks(), my_callback, voice_stop.load_config())`.

## Test set

Synthetic, so no human voice data: 1,275 clips from 16 macOS `say` voices at 2 speaking rates. They cover
16 commands, 22 hard negatives ("stop suction", "freeze the frame", "please" next to a pause…) and 2 known-limit
cases with a long pause. Each noise condition plays every clip back to back in one continuous stream, as the live mic
would hear it. Noise is mixed at run time: mains hum, suction (band noise with surges and gurgle bursts), and babble
(overlapping synthetic chatter), with a surgical-mask muffle option. Audio (~60 MB) is generated, not committed.

```bash
.venv/bin/python testset/testset.py make                      # ~4 min, once
.venv/bin/python testset/testset.py run                       # ~2 min, all conditions
.venv/bin/python testset/testset.py run --quick -c clean babble10 --show   # quick, list every failure
.venv/bin/python testset/testset.py run --config tuned.json   # compare a tuning without editing commands.json
.venv/bin/python testset/testset.py listen babble10 -n 20     # wav of what the detector hears + Audacity labels
```

Clean clips are in `testset/audio/` and labeled in `testset/audio/manifest.csv` (file, text spoken, expected intent,
category, voice, rate).

Baseline (commit with this README), commands caught / false stops on 700 hard negatives:

| condition      | commands caught | false stops | latency p50 / p95 |
|----------------|-----------------|-------------|-------------------|
| clean          | 98.0%           | 58          | 0.32 / 0.34 s     |
| hum 10 dB      | 97.1%           | 67          | 0.16 / 0.27 s     |
| suction 20 dB  | 90.8%           | 135         | 0.25 / 0.32 s     |
| suction 10 dB  | 67.7%           | 164         | 0.20 / 0.29 s     |
| suction 5 dB   | 43.2%           | 165         | 0.14 / 0.25 s     |
| babble 20 dB   | 95.3%           | 57          | 0.24 / 0.32 s     |
| babble 10 dB   | 50.5%           | 79          | 0.20 / 0.31 s     |
| babble 5 dB    | 19.2%           | 78          | 0.14 / 0.27 s     |
| mask + suction 10 dB | 54.2%     | 199         | 0.21 / 0.29 s     |

Latency is from the end of the clean speech to the event. In noise the word's quiet tail is masked, so it reads lower.
Takeaway: fine in a quiet room, poor below ~20 dB SNR. A close-talk mic and a real keyword spotter are the next levers.

**Update 2026-12-15** (test set now also has 19 Voxtral voices and 40 long OR phrases). Word-gap split + noise
suppression (`word_gap_s` 0.15, `denoise` 3.0), scored on held-out voices and phrases never used for tuning
(1,956 clips). Commands caught (short / long phrase), false stops (short / long negatives):

| condition      | before: caught | after: caught | before: false | after: false | after: latency p95 |
|----------------|----------------|---------------|---------------|--------------|--------------------|
| clean          | 91.9 / 59.1%   | 91.9 / 88.9%  | 7.1 / 1.1%    | 13.0 / 6.7%  | 0.40 s |
| suction 10 dB  | 64.6 / 62.0%   | 73.9 / 79.3%  | 32.9 / 31.1%  | 29.4 / 21.9% | 0.90 s |
| babble 10 dB   | 49.4 / 36.3%   | 53.1 / 42.9%  | 16.6 / 14.4%  | 17.9 / 14.2% | 0.47 s |
| mask + suction 10 dB | 49.4 / 47.5% | 65.2 / 63.5% | 32.7 / 39.1% | 34.9 / 26.2% | 0.89 s |

Keyword spotters, same held-out set, same standalone check and noise suppression (`testset/kws_stop.py`,
evaluation only, not wired in). Commands caught (short / long), false stops (short / long negatives):

| condition | Vosk (tuned) | sherpa-onnx KWS 3.3M | openWakeWord front end + our head |
|-----------|--------------|----------------------|-----------------------------------|
| clean         | 91.6 / 88.7%, false 12.0 / 6.4% | 44.9 / 61.8%, false 28.4 / 9.0% | 47.8 / 55.0%, false 25.8 / 15.4% |
| suction 10 dB | 75.0 / 75.5%, false 30.0 / 23.2% | 24.7 / 45.4%, false 19.9 / 15.2% | 19.1 / 30.5%, false 19.1 / 18.2% |
| babble 10 dB  | 53.9 / 44.1%, false 15.6 / 14.2% | 34.8 / 42.2%, false 36.9 / 39.9% | 22.8 / 33.7%, false 35.5 / 33.9% |
| mask + suction | 66.0 / 62.9%, false 32.3 / 25.7% | 20.2 / 35.4%, false 19.1 / 15.7% | 23.6 / 28.8%, false 17.2 / 18.2% |

Latency p95: Vosk 0.4-0.9 s, the spotters 0.7-1.25 s. sherpa-onnx alone misses short words in clean audio
("halt" 1 of 16). The openWakeWord head (`testset/kws/`) is trained on Piper LibriTTS-R synthetic speech plus the
dev split only; it has no real-speech negatives. Neither beats Vosk, so Vosk stays.

Tried and dropped: the 0.22 lgraph Vosk model (no better in suction, worse in babble), `min_conf` 0.8/0.9
(loses commands, barely cuts false stops), firing on partial results mid-utterance (worse recall and latency).

## How it works

0. **Noise suppression** (`denoise`, over-subtraction factor; 0 = off). Streaming spectral subtraction against a
   per-frequency noise floor (10th percentile of the last 3 s), 25 ms extra delay. Helps steady noise like suction.
1. **Endpointing / VAD.** An energy VAD (threshold `silence_ratio` × noise floor, the 10th-percentile RMS of the last 5 s)
   ends an utterance at any pause of `endpoint_silence_s` (0.3 s), so "…pass the clamp. Stop!" splits and fires.
   Kaldi's own endpointer (~0.5-0.8 s; not tunable on vosk 0.3.44 for macOS) is the fallback when noise never drops.
   Synthetic tests: a 100-150 ms pause next to a command doesn't split the sentence; 250 ms does.
2. **Constrained ASR.** Vosk small English model, decoding only against the phrases in `commands.json` plus `[unk]`.
   Any word that isn't a command comes out as `[unk]`.
3. **Rule layer** (`classify`). Fires only if the whole utterance is command phrases of a single intent,
   every word's confidence is at least `min_conf`. So `stop [unk]` is rejected, and "stop stop stop stop" fires.
   With `word_gap_s`, an utterance is first split wherever its words are that far apart, and each piece is judged on
   its own: "…on the suture. Stop!" fires even when the pause before "Stop" is too short to end the utterance.
   Cost: "stop … suction" with a small hesitation can now fire. A command followed by more talk ("Stop! Okay, let
   me…") fires only when the utterance ends.
   At startup, a phrase in two intents or a word the model doesn't know is an error (Vosk would silently drop it).
4. **Sink.** ROS 2 publisher, stdout, or your callback.

Intents follow the team's stop protocol: `STOP` (stop/hold/halt/wait/pause/freeze → PAUSED, robot says "Stopping"),
`PROCEED` (proceed/continue/resume → Operating, "Proceeding"). `EGRESS` (clear / get out / back off) is added for
DARPA Gate 2B and isn't in that protocol yet. The robot side owns the state machine and the spoken confirmation;
this node only reports what it heard. Edit `commands.json` when DARPA's official list lands.

`latency_s` is measured from the end of speech (last loud 50 ms block) to the event: silence waited plus compute, about 0.3 s.
Gate 2B allows 2 s end to end for the full freeze, so the robot's braking time comes out of the same budget.

## Constraints honored

- Fully local; Vosk/Kaldi (Alpha Cephei), not an Alibaba or Baidu model (1260H rule).
- No other people's voice data. Tests use macOS `say` (synthetic) and your own voice.

## Open questions

- **The pause is the whole trick.** "Standalone" means a pause of ~0.25 s or more on both sides. So
  "hold … the retractor" or "good to … stop" with that pause fires a STOP. This leans toward stopping on purpose:
  a missed stop fails Gate 2B, while a false stop only pauses the robot. Tune `endpoint_silence_s` with real voices.
- **Fails loudly:** a mic that stops delivering audio crashes the process after 2 s (run it under a supervisor that
  restarts it), 3 s of all-zero audio (mic access denied) logs a warning, and so do dropped-audio overflows and
  `--sink auto` falling back to stdout when ROS 2 isn't sourced.
- **No state machine here.** Every standalone command is published, including repeats; the robot side must treat
  STOP as idempotent and decide whether PROCEED is valid in its current state.
- **OR noise** (masks, suction, ~7 voices) is untested. Next steps if it struggles: a dedicated close-talk mic,
  a real VAD (Silero, ONNX) gating Vosk, and testing with recorded OR-like noise (no human speech recordings).
- **Crosstalk:** a bystander saying "wait!" will stop the robot. Probably the desired safety bias, but worth confirming with the team.
- **"Clear"** is common OR speech ("clear the field"). As a standalone it fires EGRESS; confirm the phrase with the team.
- **ROS 2 topic and message type** are TBD; JSON-in-`std_msgs/String` is a placeholder. Packaging as a ROS 2 package
  for the team's robot stack is a small wrapper once that's decided.
- **Bigger models** (Vosk 0.22 lgraph, sherpa-onnx keyword spotter, whisper.cpp) only if the small model misses too much.
