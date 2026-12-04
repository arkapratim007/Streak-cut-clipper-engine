"""Transcription (PRD FR-04): a full-video, timestamped transcript stored with the project.

Two sources, same output shape (`Transcript`):
  * YouTube's own word-timed captions: no speech model, about a second for hours of video (optional, YouTube URLs only);
  * faster-whisper, run once over the whole audio: GPU if CUDA works, otherwise CPU, with real progress and cancel.

Model size is a setting (default `medium`). The engine's GPU-then-CPU loader, repeat-collapse and Hinglish helpers are
reused from `app.engine.captions`; the whole-file logic and the cache are ours, because the engine's own `transcribe()`
is windowed and caches by file name (`source.mp4` is the same name in every project).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from app.pipeline.ingest import Cancelled, SourceInfo, classify_url

SCHEMA_VERSION = 1
DEFAULT_MODEL = 'medium'
MODEL_CHOICES = ('tiny', 'base', 'small', 'medium', 'large-v3', 'large-v3-turbo')
MODEL_ALIASES = {'turbo': 'large-v3-turbo'}
TRANSCRIPT_FILE = 'transcript.json'
MIN_CAPTION_WORDS = 20          # fewer words than this from YouTube captions: don't trust them, run Whisper


class TranscribeError(Exception):
    """Safe to show to the user; `code` is stable for the API."""
    code = 'transcribe_error'


Progress = Callable[[Optional[float], str], None]
Cancel = Callable[[], bool]


def _noop(fraction, message):
    return None


# ----------------------------------------------------------------------------------------------- data

@dataclass
class Transcript:
    language: str
    duration: float
    model: str                      # whisper model name, or 'youtube-captions'
    engine: str                     # 'whisper' | 'youtube'
    device: str = ''                # 'cuda' | 'cpu' | '' (captions)
    words: list = field(default_factory=list)       # [{start, end, text}] seconds, relative to the source file
    segments: list = field(default_factory=list)    # [{start, end, text}]
    fingerprint: dict = field(default_factory=dict)
    offset: float = 0.0             # seconds into the original video when only a part was downloaded

    def text(self) -> str:
        return ' '.join(s['text'] for s in self.segments) if self.segments else ' '.join(w['text'] for w in self.words)

    def to_dict(self) -> dict:
        return {'schema': SCHEMA_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> 'Transcript':
        data = dict(data)
        if data.pop('schema', None) != SCHEMA_VERSION:
            raise ValueError('unknown transcript schema')
        return cls(**data)


def save_transcript(transcript: Transcript, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def load_transcript(path: Path | str) -> Optional[Transcript]:
    """The stored transcript, or None if missing, unreadable or from another schema version."""
    try:
        return Transcript.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError, KeyError):
        return None


# ----------------------------------------------------------------------------------------------- settings

def resolve_model(name: Optional[str] = None) -> str:
    """Canonical model name from an argument, STREAKCUT_ASR_MODEL, or the default. Only known models are allowed."""
    chosen = (name or os.environ.get('STREAKCUT_ASR_MODEL') or DEFAULT_MODEL).strip().lower()
    chosen = MODEL_ALIASES.get(chosen, chosen)
    if chosen not in MODEL_CHOICES:
        raise TranscribeError(f'Unknown speech model "{chosen}". Choose one of: {", ".join(MODEL_CHOICES)}.')
    return chosen


def resolve_language(language: Optional[str]) -> Optional[str]:
    """None = auto-detect. 'hinglish' = Hindi speech written in Roman letters. Otherwise a 2-3 letter ISO code."""
    value = (language or '').strip().lower()
    if value in ('', 'auto'):
        return None
    if value == 'hinglish' or re.fullmatch(r'[a-z]{2,3}', value):
        return value
    raise TranscribeError(f'Unknown language "{language}". Use "auto", "hinglish" or an ISO code such as "en" or "hi".')


def resolve_beam(beam_size=None) -> int:
    try:
        beam = int(beam_size if beam_size is not None else os.environ.get('STREAKCUT_ASR_BEAM', 5))
    except (TypeError, ValueError):
        beam = 5
    return min(10, max(1, beam))


def _spec(model: str) -> str:
    from app.engine import captions
    if model == 'large-v3-turbo':
        return captions._turbo_spec()              # repairs a half-downloaded snapshot
    if model == 'large-v3':
        return captions.large_v3()                  # reuse a local snapshot when there is one
    return model


# ----------------------------------------------------------------------------------------------- helpers

def group_segments(words: list, max_gap: float = .8, max_words: int = 14, max_span: float = 10.0) -> list:
    """Sentence-like segments from words alone (YouTube captions have no segments)."""
    segments, current = [], []

    def flush():
        if current:
            segments.append({'start': current[0]['start'], 'end': current[-1]['end'],
                             'text': ' '.join(w['text'] for w in current)})
            current.clear()

    for word in words:
        if current:
            gap = word['start'] - current[-1]['end']
            ended = current[-1]['text'].endswith(('.', '?', '!', '।'))
            if gap > max_gap or ended or len(current) >= max_words or word['end'] - current[0]['start'] > max_span:
                flush()
        current.append(word)
    flush()
    return segments


def extract_audio(source: Path | str, wav: Path | str, cancel: Cancel = lambda: False) -> None:
    """16 kHz mono WAV for Whisper. Works for mp4/mkv/webm/mov alike."""
    if cancel():
        raise Cancelled('Transcription cancelled.')
    try:
        result = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(source), '-vn', '-ac', '1', '-ar', '16000',
                                 str(wav)], capture_output=True, text=True, timeout=3600, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as error:
        raise TranscribeError('Could not read the audio from this video.') from error
    if result.returncode != 0:
        raise TranscribeError('Could not read the audio from this video. ' + result.stderr[-200:])


def _fingerprint(path: Path, model: str, language, beam: int, engine: str) -> dict:
    stat = path.stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'model': model, 'language': language or 'auto',
            'beam': beam, 'engine': engine}


# ----------------------------------------------------------------------------------------------- whisper

def transcribe_audio(wav: Path | str, duration: float, *, model: str = DEFAULT_MODEL, language: Optional[str] = None,
                     beam_size: Optional[int] = None, data_dir: Path | str, progress: Progress = _noop,
                     cancel: Cancel = lambda: False, model_factory=None) -> Transcript:
    """Run faster-whisper over a whole WAV. Models are cached under `data_dir/models` (shared by all projects).

    `model_factory` replaces `faster_whisper.WhisperModel` (used by tests).
    """
    from app.engine import captions
    model = resolve_model(model)
    language = resolve_language(language)
    beam = resolve_beam(beam_size)
    if os.environ.get('STREAKCUT_CPU') == '1':
        os.environ['NEONCLIPPING_CPU'] = '1'
    if model_factory is None:
        from faster_whisper import WhisperModel as model_factory
    spec = _spec(model)
    progress(None, f'Loading the "{model}" speech model (the first use downloads it)')
    with captions.LOCK:                                    # one transcription at a time: the model is heavy
        loaded = captions.MODELS.get((spec, id(model_factory)))
        if loaded is None:
            loaded = captions.MODELS[(spec, id(model_factory))] = captions._load(model_factory, spec, Path(data_dir))
        if cancel():
            raise Cancelled('Transcription cancelled.')
        progress(0.0, 'Transcribing')
        roman = language == 'hinglish'
        segments, info = loaded.transcribe(
            str(wav), beam_size=beam, language='hi' if roman else language,
            initial_prompt=captions.DEVA_PROMPT if language in ('hi', 'hinglish') else None,
            word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
        tagged = []
        for index, segment in enumerate(segments):         # a generator: the work happens here, so progress is real
            if cancel():
                raise Cancelled('Transcription cancelled.')
            for w in segment.words or []:
                text = w.word.strip()
                if roman:
                    text = captions.ascii_fold(captions.to_hinglish(text)).strip()
                if text and w.end > w.start:
                    tagged.append({'start': round(max(0.0, w.start), 3), 'end': round(min(duration, w.end), 3),
                                   'text': text, 'seg': index})
            if duration > 0:
                progress(min(.99, segment.end / duration), f'Transcribed {segment.end / 60:.1f} of {duration / 60:.1f} min')
    tagged = [w for w in captions.collapse_repeats(tagged) if w['end'] > w['start']]
    by_segment: dict = {}
    for w in tagged:
        by_segment.setdefault(w.pop('seg'), []).append(w)
    segs = [{'start': ws[0]['start'], 'end': ws[-1]['end'], 'text': ' '.join(x['text'] for x in ws)}
            for _, ws in sorted(by_segment.items())]
    device = str(getattr(getattr(loaded, 'model', None), 'device', '') or 'unknown')
    progress(1.0, 'Transcript ready')
    return Transcript(language=str(getattr(info, 'language', '') or (language or 'auto')), duration=float(duration),
                      model=model, engine='whisper', device=device, words=tagged, segments=segs)


# ----------------------------------------------------------------------------------------------- YouTube captions

def from_youtube(url: str, *, duration: Optional[float] = None, offset: float = 0.0, ydl_factory=None) -> Optional[Transcript]:
    """YouTube's own word-timed captions, or None for any reason at all (the caller then runs Whisper)."""
    try:
        platform, cleaned = classify_url(url)
        if platform != 'youtube':
            return None
        from app.engine import captions_yt
        if ydl_factory is None:
            from app.engine import ytdl
            ydl_factory = ytdl.YDL
        options = {'quiet': True, 'no_warnings': True, 'skip_download': True, 'noplaylist': True,
                   'socket_timeout': 12, 'retries': 1}
        with ydl_factory(options) as ydl:
            info = ydl.extract_info(cleaned, download=False) or {}
        words = captions_yt.from_info(info)
        if not words:
            return None
        if duration:                                       # only part of the video was downloaded
            words = captions_yt.window(words, offset, offset + duration)
        else:
            words = [dict(w) for w in words]
        words = [w for w in words if w['end'] > w['start']]
        if len(words) < MIN_CAPTION_WORDS:
            return None
        return Transcript(language=str(info.get('language') or 'auto'), duration=float(duration or info.get('duration') or 0),
                          model='youtube-captions', engine='youtube', words=words, segments=group_segments(words),
                          offset=float(offset))
    except Exception:                                      # network, parsing, missing captions: all mean "use Whisper"
        return None


# ----------------------------------------------------------------------------------------------- orchestration

def transcribe_source(source: SourceInfo, project_dir: Path | str, *, data_dir: Path | str, model: Optional[str] = None,
                      language: Optional[str] = None, beam_size: Optional[int] = None, prefer_captions: bool = True,
                      progress: Progress = _noop, cancel: Cancel = lambda: False, model_factory=None,
                      ydl_factory=None) -> Transcript:
    """The project's transcript: reuse the stored one if nothing changed, else captions, else Whisper.

    Writes `project_dir/transcript.json`. Raises TranscribeError or Cancelled.
    """
    project_dir = Path(project_dir)
    path = Path(source.path)
    if not path.exists():
        raise TranscribeError('The source video file is missing.')
    if not source.has_audio:
        raise TranscribeError('This video has no audio track, so it cannot be transcribed.')
    model = resolve_model(model)
    lang = resolve_language(language)
    beam = resolve_beam(beam_size)

    use_captions = (prefer_captions and source.source_type == 'youtube' and bool(source.url) and lang != 'hinglish')
    engine = 'youtube' if use_captions else 'whisper'
    stored = load_transcript(project_dir / TRANSCRIPT_FILE)
    wanted = _fingerprint(path, model, lang, beam, engine)
    acceptable = [wanted, _fingerprint(path, model, lang, beam, 'whisper')]    # a stored Whisper result is as good
    if stored and any(_same(stored.fingerprint, fp) for fp in acceptable):
        progress(1.0, 'Transcript already available')
        return stored

    if use_captions:
        progress(None, 'Looking for YouTube captions')
        result = from_youtube(source.url, duration=source.duration, offset=source.offset, ydl_factory=ydl_factory)
        wrong_language = bool(lang) and result is not None and not str(result.language).lower().startswith(lang)
        if result is not None and not wrong_language:
            result.fingerprint = wanted
            save_transcript(result, project_dir / TRANSCRIPT_FILE)
            progress(1.0, 'Transcript ready (YouTube captions)')
            return result
        wanted = _fingerprint(path, model, lang, beam, 'whisper')       # fall through to Whisper

    work = project_dir / '_transcribe'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        progress(None, 'Preparing audio')
        wav = work / 'audio.wav'
        extract_audio(path, wav, cancel)
        result = transcribe_audio(wav, source.duration, model=model, language=lang, beam_size=beam, data_dir=data_dir,
                                  progress=progress, cancel=cancel, model_factory=model_factory)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    result.fingerprint = wanted
    result.offset = float(source.offset)
    save_transcript(result, project_dir / TRANSCRIPT_FILE)
    return result


def _same(stored: dict, wanted: dict) -> bool:
    return bool(stored) and all(stored.get(k) == v for k, v in wanted.items())
