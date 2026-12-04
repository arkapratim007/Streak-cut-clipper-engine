"""Benchmark speech models on YOUR machine, so the default model is chosen from real numbers.

    cd backend
    python scripts/bench_asr.py path/to/video.mp4                       # first 60 s, models small/medium/large-v3-turbo
    python scripts/bench_asr.py video.mp4 --seconds 120 --models small medium --beams 5 1
    python scripts/bench_asr.py video.mp4 --cpu                          # force CPU (what you get without a working GPU)

The first run of each model downloads it (small ~0.5 GB, medium ~1.5 GB, large-v3-turbo ~1.6 GB); that time is NOT counted:
"load" is only reported, "speed" uses the transcription time alone. Use a clip that has speech, ideally your real content.
speed = audio seconds processed per second of work (higher is faster; 1.0 = real time).
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def bench(video, seconds, models, beams, language, data_dir, model_factory=None, out=print):
    from app.pipeline import transcribe as T
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / 'clip.wav'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(video), '-t', str(seconds), '-vn', '-ac', '1',
                        '-ar', '16000', str(wav)], check=True)
        for model in models:
            for beam in beams:
                marks = {}

                def progress(fraction, message, marks=marks):
                    if fraction == 0.0:
                        marks['start'] = time.time()          # model loaded, transcription begins

                t0 = time.time()
                try:
                    result = T.transcribe_audio(wav, seconds, model=model, language=language, beam_size=beam,
                                                data_dir=data_dir, progress=progress, model_factory=model_factory)
                except Exception as error:
                    out(f'{model:>16} beam {beam}: FAILED ({type(error).__name__}: {str(error)[:120]})')
                    continue
                end = time.time()
                work = max(1e-6, end - marks.get('start', t0))
                rows.append((model, beam, result.device, marks.get('start', t0) - t0, work, seconds / work,
                             len(result.words), result.text()[:90]))
    out(f'\n{"model":>16} {"beam":>4} {"device":>6} {"load s":>7} {"work s":>7} {"speed":>6} {"words":>6}  sample')
    for model, beam, device, load, work, speed, words, sample in rows:
        out(f'{model:>16} {beam:>4} {device:>6} {load:>7.1f} {work:>7.1f} {speed:>5.1f}x {words:>6}  {sample!r}')
    if rows:
        out('\nA 60-minute video would take about: ' + ', '.join(
            f'{m}/beam{b}: {3600 / s / 60:.0f} min' for m, b, _, _, _, s, _, _ in rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('video')
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--models', nargs='+', default=['small', 'medium', 'large-v3-turbo'])
    parser.add_argument('--beams', nargs='+', type=int, default=[5])
    parser.add_argument('--language', default='auto')
    parser.add_argument('--cpu', action='store_true', help='force CPU')
    parser.add_argument('--data-dir', default=str(Path(__file__).resolve().parents[1] / 'data'))
    args = parser.parse_args()
    if args.cpu:
        import os
        os.environ['STREAKCUT_CPU'] = '1'
    if not Path(args.video).exists():
        sys.exit(f'File not found: {args.video}')
    bench(args.video, args.seconds, args.models, args.beams, args.language, Path(args.data_dir))


if __name__ == '__main__':
    main()
