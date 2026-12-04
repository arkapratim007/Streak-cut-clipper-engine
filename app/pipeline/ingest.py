"""Source ingestion (PRD FR-02): validate a source, fetch metadata, download a URL or accept a local upload.

Everything here is plain Python with no web-framework or database dependency, so the API layer and the worker can
both call it. Long-running calls take a `progress(fraction, message)` callback and a `cancel()` predicate.

URL rules, quality formats and the remux/re-encode fallback are adapted from NeonClipping's `standalone.py` (MIT).
Files are stored project-scoped (PRD 13.2): the caller passes the project's source directory.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Optional
from urllib.parse import urlparse

# ----------------------------------------------------------------------------------------------- errors

class IngestError(Exception):
    """Base class. `code` is stable for the API/UI; the message is safe to show to the user."""
    code = 'ingest_error'


class InvalidSource(IngestError):
    code = 'invalid_source'


class UnsupportedFile(IngestError):
    code = 'unsupported_file'


class FileTooLarge(IngestError):
    code = 'file_too_large'


class TooLong(IngestError):
    code = 'too_long'

    def __init__(self, duration: float, title: str = ''):
        self.duration, self.title = duration, title
        super().__init__(f'This video is {duration / 3600:.1f} hours long. Pick the part you need '
                         f'(up to {MAX_RANGE // 3600} hours) instead of downloading all of it.')


class Cancelled(IngestError):
    code = 'cancelled'


class DownloadFailed(IngestError):
    code = 'download_failed'


# ----------------------------------------------------------------------------------------------- constants

SOURCE_HEIGHTS = (360, 480, 720, 1080, 1440, 2160)
DEFAULT_SOURCE_HEIGHT = 1080
LONG_SECONDS = int(os.environ.get('STREAKCUT_LONG_SECONDS', '7200'))   # longer than this is never downloaded whole
MAX_RANGE = 7200                                                       # longest part importable at once (seconds)
UPLOAD_EXTENSIONS = ('.mp4', '.mov', '.mkv', '.webm', '.m4v')
CHUNK = 4 * 1024 * 1024
MAX_URL_LENGTH = 2048


def max_upload_bytes() -> int:
    """Upload cap, default 10 GiB. Override with STREAKCUT_MAX_UPLOAD_GB."""
    try:
        gigabytes = float(os.environ.get('STREAKCUT_MAX_UPLOAD_GB', '10'))
    except ValueError:
        gigabytes = 10.0
    return int(max(0.001, gigabytes) * 1024 ** 3)


HOSTS = {
    'youtu.be': 'youtube', 'youtube.com': 'youtube', 'www.youtube.com': 'youtube', 'm.youtube.com': 'youtube',
    'twitch.tv': 'twitch', 'www.twitch.tv': 'twitch', 'clips.twitch.tv': 'twitch',
    'kick.com': 'kick', 'www.kick.com': 'kick',
}


# ----------------------------------------------------------------------------------------------- data

@dataclass
class MediaInfo:
    duration: float
    width: int
    height: int
    has_audio: bool
    video_codec: str
    size_bytes: int


@dataclass
class SourceInfo:
    path: str
    source_type: str            # youtube | twitch | kick | local
    duration: float
    width: int
    height: int
    has_audio: bool
    size_bytes: int
    url: str = ''
    title: str = ''
    uploader: str = ''
    original_name: str = ''
    offset: float = 0.0         # seconds into the original video when only a part was downloaded

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RemoteMeta:
    platform: str
    url: str
    title: str
    duration: float
    uploader: str
    is_live: bool


Progress = Callable[[Optional[float], str], None]
Cancel = Callable[[], bool]


def _noop_progress(fraction, message):
    return None


# ----------------------------------------------------------------------------------------------- URL validation

def classify_url(url: str) -> tuple[str, str]:
    """Return (platform, cleaned_url) for a supported video URL, or raise InvalidSource.

    Only http(s) URLs on the YouTube / Twitch / Kick hosts above, with no credentials and no custom port, are accepted.
    This is the guard against untrusted URLs reaching yt-dlp (PRD section 15).
    """
    if not isinstance(url, str):
        raise InvalidSource('Paste a full YouTube, Twitch or Kick video URL.')
    cleaned = url.strip()
    if not cleaned or len(cleaned) > MAX_URL_LENGTH or re.search(r'[\x00-\x20\x7f]', cleaned):
        raise InvalidSource('Paste a full YouTube, Twitch or Kick video URL.')
    try:
        parsed = urlparse(cleaned)
        host = (parsed.hostname or '').lower()
        port = parsed.port
    except ValueError:
        raise InvalidSource('Paste a full YouTube, Twitch or Kick video URL.')
    if (parsed.scheme not in ('http', 'https') or parsed.username or parsed.password
            or port not in (None, 80, 443) or host not in HOSTS):
        raise InvalidSource('Paste a full YouTube, Twitch or Kick video URL.')
    return HOSTS[host], cleaned


def parse_range(start, end) -> Optional[tuple[float, float]]:
    """(start, end) in seconds, or None when no part was requested. Raises InvalidSource with a readable message."""
    if start in (None, '') and end in (None, ''):
        return None
    try:
        a = float(start or 0)
        b = float(end)
    except (TypeError, ValueError):
        raise InvalidSource('Start and end must be numbers of seconds.')
    if not (math.isfinite(a) and math.isfinite(b)) or a < 0 or b <= a:
        raise InvalidSource('End must be after start.')
    if b - a > MAX_RANGE:
        raise InvalidSource(f'Pick at most {MAX_RANGE // 3600} hours at once.')
    return a, b


def source_height(value) -> int:
    """Validated download cap. Anything unknown falls back to 1080p."""
    try:
        height = int(value)
    except (TypeError, ValueError):
        return DEFAULT_SOURCE_HEIGHT
    return height if height in SOURCE_HEIGHTS else DEFAULT_SOURCE_HEIGHT


def source_format(height) -> str:
    """yt-dlp format string for a source up to `height` pixels tall (H.264 up to 1080p, VP9/AV1 above)."""
    h = source_height(height)
    # Never fall back to a progressive mp4 early: YouTube's ready-made mp4 stops at 720p.
    if h > 1080:
        return f'bv*[height<={h}]+ba/b[height<={h}]/b'
    return f'bv*[height<={h}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={h}]+ba/b[height<={h}]/b'


# ----------------------------------------------------------------------------------------------- local files

_RESERVED = {'con', 'prn', 'aux', 'nul', *(f'com{i}' for i in range(1, 10)), *(f'lpt{i}' for i in range(1, 10))}


def sanitize_filename(name: str, limit: int = 80) -> str:
    """A display-safe file name: base name only, ASCII-safe characters, never empty, no Windows device names.

    The stored file is always called `source.<ext>`; this is only for showing the original name.
    """
    base = re.split(r'[\\/]', str(name or ''))[-1]
    stem, dot, ext = base.rpartition('.')
    if not dot:
        stem, ext = base, ''
    stem = re.sub(r'[^A-Za-z0-9._-]+', '_', stem).strip('._-')[:limit] or 'video'
    if stem.lower() in _RESERVED:
        stem = '_' + stem
    ext = re.sub(r'[^A-Za-z0-9]', '', ext)[:8].lower()
    return f'{stem}.{ext}' if ext else stem


def probe(path: Path | str) -> MediaInfo:
    """ffprobe a media file. Raises UnsupportedFile if it is not a playable video."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            raise ValueError(result.stderr[-200:])
        data = json.loads(result.stdout)
        streams = data.get('streams', [])
        video = next(s for s in streams if s.get('codec_type') == 'video' and s.get('width') and s.get('height'))
        duration = float(data['format']['duration'])
    except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError):
        raise UnsupportedFile('That file is not a playable video.')
    if not math.isfinite(duration) or duration <= 0:
        raise UnsupportedFile('That video has no usable duration.')
    return MediaInfo(
        duration=round(duration, 3), width=int(video['width']), height=int(video['height']),
        has_audio=any(s.get('codec_type') == 'audio' for s in streams),
        video_codec=str(video.get('codec_name', '')), size_bytes=Path(path).stat().st_size)


def save_upload(stream: BinaryIO, directory: Path | str, filename: str, *, max_bytes: Optional[int] = None,
                progress: Progress = _noop_progress, cancel: Cancel = lambda: False) -> SourceInfo:
    """Write an uploaded video to `directory/source.<ext>` and validate it. Nothing is left behind on failure.

    `stream` is any binary file-like object with `.read(n)` (FastAPI's UploadFile.file works).
    """
    directory = Path(directory)
    original = sanitize_filename(filename)
    ext = Path(original).suffix.lower()
    if ext not in UPLOAD_EXTENSIONS:
        raise UnsupportedFile(f'Upload an {", ".join(UPLOAD_EXTENSIONS)} file.')
    limit = max_upload_bytes() if max_bytes is None else int(max_bytes)
    directory.mkdir(parents=True, exist_ok=True)
    incoming = directory / f'incoming{ext}'            # validated under this name before it replaces the old source
    target = directory / f'source{ext}'
    written = 0
    try:
        with incoming.open('wb') as out:
            while True:
                chunk = stream.read(CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > limit:
                    raise FileTooLarge(f'That file is larger than the {limit / 1024 ** 3:.1f} GB upload limit.')
                if cancel():
                    raise Cancelled('Upload cancelled.')
                out.write(chunk)
                progress(None, f'Uploaded {written / 1048576:.0f} MB')
        if written == 0:
            raise UnsupportedFile('That file is empty.')
        info = probe(incoming)                          # raises UnsupportedFile for non-video content
    except BaseException:
        incoming.unlink(missing_ok=True)                # the project's previous source (if any) is untouched
        raise
    for old in directory.glob('source.*'):              # now replace any earlier source for this project
        old.unlink(missing_ok=True)
    incoming.replace(target)
    return SourceInfo(path=str(target), source_type='local', duration=info.duration, width=info.width,
                      height=info.height, has_audio=info.has_audio, size_bytes=info.size_bytes,
                      title=Path(original).stem, original_name=original)


# ----------------------------------------------------------------------------------------------- remote sources

def _ydl_factory():
    from app.engine import ytdl     # imported lazily: pulls in yt-dlp
    return ytdl.YDL


def fetch_metadata(url: str, *, ydl_factory=None) -> RemoteMeta:
    """Title / duration / uploader without downloading. Raises InvalidSource or DownloadFailed."""
    platform, cleaned = classify_url(url)
    factory = ydl_factory or _ydl_factory()
    options = {'quiet': True, 'no_warnings': True, 'skip_download': True, 'socket_timeout': 12,
               'retries': 1, 'noplaylist': True}
    try:
        with factory(options) as ydl:
            info = ydl.extract_info(cleaned, download=False) or {}
    except Exception as error:                          # yt-dlp raises many types; all mean "could not read it"
        raise DownloadFailed(_explain(error, platform)) from error
    return RemoteMeta(platform=platform, url=cleaned, title=str(info.get('title') or '')[:200],
                      duration=float(info.get('duration') or 0), uploader=str(info.get('uploader') or '')[:80],
                      is_live=bool(info.get('is_live')))


def _explain(error: BaseException, platform: str = '') -> str:
    text = str(error)
    try:
        from app.engine import ytdl
        if platform == 'youtube' and ytdl.is_blocked(text):
            return ('YouTube asked for a sign-in check and blocked this download. Wait and retry, or upload the '
                    'video file instead.')
    except Exception:
        pass
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)                        # colour codes
    text = re.split(r';\s*please report this issue', text)[0]             # yt-dlp boilerplate
    text = re.sub(r'^(ERROR:\s*)?(\[[\w:]+\]\s*)?', '', text.strip())
    return 'Could not download this video. ' + text[:250]


def download(url: str, directory: Path | str, *, height=DEFAULT_SOURCE_HEIGHT, window=None,
             progress: Progress = _noop_progress, cancel: Cancel = lambda: False, ydl_factory=None) -> SourceInfo:
    """Download a supported URL into `directory/source.mp4` (resumable by re-calling: an identical request is reused).

    `window` = (start, end) seconds downloads only that part, and `SourceInfo.offset` records where it starts.
    Raises InvalidSource, TooLong, Cancelled or DownloadFailed.
    """
    platform, cleaned = classify_url(url)
    h = source_height(height)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    window = tuple(window) if window else None
    target = directory / 'source.mp4'
    request = directory / 'source.request.json'
    wanted = {'url': cleaned, 'height': h, 'window': list(window) if window else None}

    meta = None
    if request.exists() and target.exists():                           # same request already satisfied (job retry)
        try:
            saved = json.loads(request.read_text(encoding='utf-8'))
            if saved.get('request') == wanted:
                info = probe(target)
                meta = saved.get('meta', {})
                return _source_info(target, info, platform, cleaned, meta, window)
        except (OSError, ValueError, IngestError):
            pass

    factory = ydl_factory or _ydl_factory()
    if cancel():
        raise Cancelled('Download cancelled.')
    if not window:
        progress(None, 'Checking video length')
        remote = fetch_metadata(cleaned, ydl_factory=factory)
        meta = {'title': remote.title, 'uploader': remote.uploader}
        if remote.is_live:
            raise InvalidSource('Live streams are not supported yet. Use a finished video or VOD.')
        if remote.duration > LONG_SECONDS:
            raise TooLong(remote.duration, remote.title)
    work = directory / '_download'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()

    def hook(event):
        if cancel():
            raise Cancelled('Download cancelled.')
        if event.get('status') == 'downloading':
            got = event.get('downloaded_bytes') or 0
            total = event.get('total_bytes') or event.get('total_bytes_estimate') or 0
            speed = event.get('speed') or 0
            message = f'Downloading {got / 1048576:.0f}' + (f' / {total / 1048576:.0f}' if total else '') + ' MB'
            if speed:
                message += f' · {speed / 1048576:.1f} MB/s'
            progress(min(1.0, got / total) if total else None, message)
        elif event.get('status') == 'finished':
            progress(None, 'Merging source video')

    options = {'noplaylist': True, 'format': source_format(h), 'outtmpl': str(work / 'source.%(ext)s'),
               'merge_output_format': 'mp4', 'socket_timeout': 15, 'retries': 2, 'fragment_retries': 2,
               'extractor_retries': 1, 'progress_hooks': [hook], 'quiet': True, 'no_warnings': True}
    if window:
        from yt_dlp.utils import download_range_func
        options['download_ranges'] = download_range_func(None, [window])
    try:
        with factory(options) as ydl:
            ydl.download([cleaned])
        downloaded = next((p for p in sorted(work.iterdir()) if p.suffix in ('.mp4', '.mkv', '.webm')), None)
        if downloaded is None:
            raise DownloadFailed('The download produced no playable file. Upload the video file instead.')
        target.unlink(missing_ok=True)
        _to_mp4(downloaded, target, cancel)
        info = probe(target)
    except IngestError:
        target.unlink(missing_ok=True)
        raise
    except Exception as error:
        target.unlink(missing_ok=True)
        if cancel():
            raise Cancelled('Download cancelled.') from error
        raise DownloadFailed(_explain(error, platform)) from error
    finally:
        shutil.rmtree(work, ignore_errors=True)
    request.write_text(json.dumps({'request': wanted, 'meta': meta or {}}), encoding='utf-8')
    return _source_info(target, info, platform, cleaned, meta or {}, window)


def _source_info(path: Path, info: MediaInfo, platform: str, url: str, meta: dict, window) -> SourceInfo:
    return SourceInfo(path=str(path), source_type=platform, duration=info.duration, width=info.width,
                      height=info.height, has_audio=info.has_audio, size_bytes=info.size_bytes, url=url,
                      title=meta.get('title', ''), uploader=meta.get('uploader', ''),
                      offset=float(window[0]) if window else 0.0)


def _to_mp4(source: Path, target: Path, cancel: Cancel) -> None:
    """Move an .mp4 into place; remux mkv/webm without re-encoding, re-encoding only if the remux fails."""
    if source.suffix == '.mp4':
        shutil.move(str(source), str(target))
        return
    attempts = (
        ['-c', 'copy'],
        ['-c:v', 'libx264', '-preset', 'fast', '-crf', '22', '-c:a', 'aac'],
    )
    last = ''
    for codec in attempts:
        if cancel():
            raise Cancelled('Download cancelled.')
        result = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(source), *codec, '-movflags', '+faststart',
                                 str(target)], capture_output=True, text=True, timeout=3600, stdin=subprocess.DEVNULL)
        if result.returncode == 0:
            return
        last = result.stderr[-300:]
        target.unlink(missing_ok=True)
    raise DownloadFailed('Could not convert the downloaded video. ' + last)
