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

## How it works

1. **Endpointing / VAD.** An energy VAD (threshold `silence_ratio` × noise floor, the 10th-percentile RMS of the last 5 s)
   ends an utterance at any pause of `endpoint_silence_s` (0.3 s), so "…pass the clamp. Stop!" splits and fires.
   Kaldi's own endpointer (~0.5-0.8 s; not tunable on vosk 0.3.44 for macOS) is the fallback when noise never drops.
   Synthetic tests: a 100-150 ms pause next to a command doesn't split the sentence; 250 ms does.
2. **Constrained ASR.** Vosk small English model, decoding only against the phrases in `commands.json` plus `[unk]`.
   Any word that isn't a command comes out as `[unk]`.
3. **Rule layer** (`classify`). Fires only if the whole utterance is command phrases of a single intent,
   every word's confidence is at least `min_conf`. So `stop [unk]` is rejected, and "stop stop stop stop" fires.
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
