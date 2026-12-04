# Streak Cut backend

Python 3.13. Engine = vendored NeonClipping (MIT) in `app/engine/`, wrapped later by our worker.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -t .             # 150 tests, no network or API key needed
```

Optional AI titles/hooks: set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`). Without a key the engine uses its
heuristic path. `STREAKCUT_LLM=off` disables it even if a key is set.

Speech model: default `medium`. Set `STREAKCUT_ASR_MODEL` (`tiny|base|small|medium|large-v3|large-v3-turbo`), `STREAKCUT_ASR_BEAM`
(default 5; lower = faster), `STREAKCUT_CPU=1` to force CPU. Models are downloaded on first use into `data/models/`.

Pick the default from real numbers on your machine:
```bash
python scripts/bench_asr.py path/to/video.mp4 --seconds 60 --models small medium large-v3-turbo --beams 5 1
```

Do not commit media: `data/` is git-ignored.
