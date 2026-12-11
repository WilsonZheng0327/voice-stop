# voice-stop

Always-on, offline listener that emits an event when someone says a **standalone** command word:
"Stop!" fires, "stop suction" or "I think it would not be good to stop" does not.
Runs as its own process, separate from the speech LLM. No internet.

## Run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv vosk sounddevice numpy
# model (~40 MB), unzip into models/
curl -LO https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip && unzip vosk-model-small-en-us-0.15.zip -d models
.venv/bin/python voice_stop.py -v          # talk to it; -v also prints what it ignored
.venv/bin/python test_voice_stop.py        # self-check (rule layer + synthetic `say` clips on macOS)
```

Output is one JSON line per command:

```json
{"intent": "STOP", "text": "stop", "conf": 0.97, "latency_s": 0.41, "t": 1765432100.1}
```

`--sink ros` (auto-selected when `rclpy` imports) publishes the same JSON as `std_msgs/String`
on `--topic` (default `/voice_stop/command`). As a library: `voice_stop.run(voice_stop.mic_blocks(), my_callback, voice_stop.load_config())`.

## How it works

1. **Endpointing / VAD.** An energy VAD with an adaptive noise floor (`silence_ratio` × floor) ends an utterance
   after `endpoint_silence_s` (0.3 s) of quiet, but only if Vosk's partial result so far is nothing but command
   words. Everything else waits for Kaldi's own endpointer (~0.5-0.8 s; vosk 0.3.44 on macOS can't tune it).
   Synthetic tests: a 100 ms pause in "stop … suction" doesn't split it; 200 ms does.
2. **Constrained ASR.** Vosk small English model, decoding only against the phrases in `commands.json` plus `[unk]`.
   Any word that isn't a command comes out as `[unk]`.
3. **Rule layer** (`classify`). Fires only if the whole utterance is command phrases of a single intent,
   every word's confidence is at least `min_conf`, and it lasts at most `max_utterance_s`. So `stop [unk]` is rejected.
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

- **The pause is the whole trick.** "Stop … suction" with a gap over ~0.2 s fires on "stop".
  `endpoint_silence_s` trades latency against this; 0.3 s is tuned on synthetic speech only, so retune with real voices.
- **OR noise** (masks, suction, ~7 voices) is untested. Next steps if it struggles: a dedicated close-talk mic,
  a real VAD (Silero, ONNX) gating Vosk, and testing with recorded OR-like noise (no human speech recordings).
- **Crosstalk:** a bystander saying "wait!" will stop the robot. Probably the desired safety bias, but worth confirming with the team.
- **"Clear"** is common OR speech ("clear the field"). As a standalone it fires EGRESS; confirm the phrase with the team.
- **ROS 2 topic and message type** are TBD; JSON-in-`std_msgs/String` is a placeholder. Packaging as a ROS 2 package
  for the team's robot stack is a small wrapper once that's decided.
- **Bigger models** (Vosk 0.22 lgraph, sherpa-onnx keyword spotter, whisper.cpp) only if the small model misses too much.
