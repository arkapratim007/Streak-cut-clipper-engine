"""Ingestion tests. Real ffmpeg/ffprobe for media; a fake yt-dlp for downloads (no network needed)."""
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from app.pipeline import ingest
from app.pipeline.ingest import (Cancelled, DownloadFailed, FileTooLarge, InvalidSource, TooLong, UnsupportedFile)

TMP = Path(tempfile.mkdtemp(prefix='streakcut-ingest-'))
VIDEO = TMP / 'tiny.mp4'
SILENT = TMP / 'silent.mp4'
MKV = TMP / 'tiny.mkv'


def setUpModule():
    base = ['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=160x90:rate=10:duration=2']
    subprocess.run([*base, '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', str(VIDEO)], check=True)
    subprocess.run([*base, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(SILENT)], check=True)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(VIDEO), '-c', 'copy', str(MKV)], check=True)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class UrlValidation(unittest.TestCase):
    def test_accepts_supported_hosts(self):
        cases = {
            'https://www.youtube.com/watch?v=abc123': 'youtube', 'https://youtu.be/abc123': 'youtube',
            'http://m.youtube.com/watch?v=x': 'youtube', 'https://www.twitch.tv/videos/123456': 'twitch',
            'https://clips.twitch.tv/SomeClip': 'twitch', 'https://kick.com/video/abc': 'kick',
            '  https://youtu.be/abc  ': 'youtube', 'HTTPS://WWW.YOUTUBE.COM/watch?v=a': 'youtube',
            'https://youtube.com:443/watch?v=a': 'youtube',
        }
        for url, platform in cases.items():
            self.assertEqual(ingest.classify_url(url)[0], platform, url)

    def test_strips_whitespace(self):
        self.assertEqual(ingest.classify_url('  https://youtu.be/a  ')[1], 'https://youtu.be/a')

    def test_rejects_unsafe_or_unsupported(self):
        bad = [
            '', '   ', None, 123, 'youtube.com/watch?v=a', 'javascript:alert(1)', 'file:///etc/passwd',
            'ftp://youtube.com/a', 'http://localhost/video', 'http://127.0.0.1:8000/x', 'https://evil.com/?u=youtube.com',
            'https://youtube.com.evil.com/watch', 'https://evil.com/https://youtu.be/a', 'https://user:pw@youtu.be/a',
            'https://user@youtu.be/a', 'https://youtu.be:8080/a', 'https://youtube.com./watch?v=a',
            'https://vimeo.com/123', 'https://youtu.be/a\nhttps://evil.com', 'https://youtu.be/a b',
            'https://youtu.be/' + 'a' * 3000, 'https://[::1]/video', 'https://youtu.be:99999/a',
        ]
        for url in bad:
            with self.assertRaises(InvalidSource, msg=repr(url)[:60]):
                ingest.classify_url(url)


class RangeAndQuality(unittest.TestCase):
    def test_range(self):
        self.assertIsNone(ingest.parse_range(None, None))
        self.assertIsNone(ingest.parse_range('', ''))
        self.assertEqual(ingest.parse_range(10, 70), (10.0, 70.0))
        self.assertEqual(ingest.parse_range(None, 60), (0.0, 60.0))
        for start, end in [(10, 5), (5, 5), (-1, 5), ('a', 5), (0, 'x'), (0, float('inf')), (0, float('nan')), (0, 7201), (1, None)]:
            with self.assertRaises(InvalidSource, msg=f'{start},{end}'):
                ingest.parse_range(start, end)

    def test_height_and_format(self):
        self.assertEqual(ingest.source_height(720), 720)
        for odd in (None, 'abc', 999, 0, -1):
            self.assertEqual(ingest.source_height(odd), 1080)
        self.assertIn('vcodec^=avc1', ingest.source_format(1080))      # H.264 up to 1080p
        self.assertNotIn('avc1', ingest.source_format(2160))
        self.assertIn('height<=2160', ingest.source_format(2160))


class Filenames(unittest.TestCase):
    def test_sanitize(self):
        s = ingest.sanitize_filename
        self.assertEqual(s('../../etc/passwd.mp4'), 'passwd.mp4')
        self.assertEqual(s('C:\\Users\\me\\My Clip (1).MP4'), 'My_Clip_1.mp4')
        self.assertEqual(s(''), 'video')
        self.assertEqual(s(None), 'video')
        self.assertEqual(s('....mp4'), 'video.mp4')
        self.assertEqual(s('CON.mp4'), '_CON.mp4')
        self.assertEqual(s('नमस्ते.mp4'), 'video.mp4')
        self.assertLessEqual(len(s('a' * 500 + '.mp4')), 80 + 4)
        self.assertEqual(s('noext'), 'noext')
        self.assertNotIn('/', s('a/b/c.mp4'))


class Probe(unittest.TestCase):
    def test_probe_video_with_audio(self):
        info = ingest.probe(VIDEO)
        self.assertEqual((info.width, info.height), (160, 90))
        self.assertTrue(info.has_audio)
        self.assertAlmostEqual(info.duration, 2.0, delta=.3)
        self.assertEqual(info.video_codec, 'h264')

    def test_probe_silent_video(self):
        self.assertFalse(ingest.probe(SILENT).has_audio)

    def test_probe_rejects_non_video(self):
        text = TMP / 'notes.mp4'
        text.write_text('hello, not a video')
        with self.assertRaises(UnsupportedFile):
            ingest.probe(text)
        with self.assertRaises(UnsupportedFile):
            ingest.probe(TMP / 'missing.mp4')


class Upload(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=TMP))

    def files(self):
        return sorted(p.name for p in self.dir.iterdir())

    def test_valid_upload(self):
        seen = []
        info = ingest.save_upload(io.BytesIO(VIDEO.read_bytes()), self.dir, 'My Stream (final).mp4',
                                  progress=lambda f, m: seen.append(m))
        self.assertEqual(self.files(), ['source.mp4'])
        self.assertEqual(info.source_type, 'local')
        self.assertEqual(info.original_name, 'My_Stream_final.mp4')
        self.assertEqual(info.title, 'My_Stream_final')
        self.assertEqual((info.width, info.height), (160, 90))
        self.assertTrue(info.has_audio)
        self.assertTrue(seen and seen[0].startswith('Uploaded'))

    def test_keeps_real_extension(self):
        info = ingest.save_upload(io.BytesIO(MKV.read_bytes()), self.dir, 'clip.mkv')
        self.assertEqual(Path(info.path).name, 'source.mkv')

    def test_rejects_wrong_extension(self):
        for name in ('virus.exe', 'notes.txt', 'noextension', 'clip.mp4.exe', ''):
            with self.assertRaises(UnsupportedFile, msg=name):
                ingest.save_upload(io.BytesIO(VIDEO.read_bytes()), self.dir, name)
        self.assertEqual(self.files(), [])

    def test_rejects_fake_video_and_leaves_nothing(self):
        with self.assertRaises(UnsupportedFile):
            ingest.save_upload(io.BytesIO(b'this is plain text'), self.dir, 'fake.mp4')
        with self.assertRaises(UnsupportedFile):
            ingest.save_upload(io.BytesIO(b''), self.dir, 'empty.mp4')
        self.assertEqual(self.files(), [])

    def test_size_limit(self):
        with self.assertRaises(FileTooLarge):
            ingest.save_upload(io.BytesIO(VIDEO.read_bytes()), self.dir, 'big.mp4', max_bytes=1000)
        self.assertEqual(self.files(), [])

    def test_failed_upload_keeps_previous_source(self):
        ingest.save_upload(io.BytesIO(VIDEO.read_bytes()), self.dir, 'first.mp4')
        before = (self.dir / 'source.mp4').read_bytes()
        with self.assertRaises(UnsupportedFile):
            ingest.save_upload(io.BytesIO(b'garbage'), self.dir, 'second.mp4')
        self.assertEqual(self.files(), ['source.mp4'])
        self.assertEqual((self.dir / 'source.mp4').read_bytes(), before)

    def test_reupload_replaces_source_even_with_other_extension(self):
        ingest.save_upload(io.BytesIO(VIDEO.read_bytes()), self.dir, 'a.mp4')
        ingest.save_upload(io.BytesIO(MKV.read_bytes()), self.dir, 'b.mkv')
        self.assertEqual(self.files(), ['source.mkv'])

    def test_cancel_leaves_nothing(self):
        with self.assertRaises(Cancelled):
            ingest.save_upload(io.BytesIO(VIDEO.read_bytes()), self.dir, 'a.mp4', cancel=lambda: True)
        self.assertEqual(self.files(), [])

    def test_hostile_filename_cannot_escape_directory(self):
        info = ingest.save_upload(io.BytesIO(VIDEO.read_bytes()), self.dir, '../../../evil.mp4')
        self.assertEqual(Path(info.path).parent, self.dir)
        self.assertFalse((TMP.parent / 'evil.mp4').exists())


class FakeYDL:
    """Stands in for yt-dlp. Class attributes control behaviour per test."""
    calls = []
    duration = 100
    is_live = False
    produce = VIDEO
    fail = None
    cancel_after_event = None

    def __init__(self, options):
        self.options = options

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        FakeYDL.calls.append('info')
        if FakeYDL.fail == 'info':
            raise RuntimeError('ERROR: Video unavailable')
        return {'title': 'Big Stream VOD', 'duration': FakeYDL.duration, 'uploader': 'Streamer', 'is_live': FakeYDL.is_live}

    def download(self, urls):
        FakeYDL.calls.append('download')
        if FakeYDL.fail == 'download':
            raise RuntimeError('HTTP Error 403: Forbidden')
        for hook in self.options['progress_hooks']:
            hook({'status': 'downloading', 'downloaded_bytes': 50, 'total_bytes': 100, 'speed': 1048576})
        out = Path(self.options['outtmpl'].replace('%(ext)s', FakeYDL.produce.suffix.lstrip('.')))
        if FakeYDL.fail != 'nofile':
            shutil.copy(FakeYDL.produce, out)
        for hook in self.options['progress_hooks']:
            hook({'status': 'finished'})


class Download(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=TMP))
        FakeYDL.calls, FakeYDL.duration, FakeYDL.is_live = [], 100, False
        FakeYDL.produce, FakeYDL.fail = VIDEO, None

    def run_download(self, url='https://www.youtube.com/watch?v=abc', **kw):
        return ingest.download(url, self.dir, ydl_factory=FakeYDL, **kw)

    def test_success(self):
        seen = []
        info = self.run_download(progress=lambda f, m: seen.append((f, m)))
        self.assertEqual(info.source_type, 'youtube')
        self.assertEqual(info.title, 'Big Stream VOD')
        self.assertEqual(info.uploader, 'Streamer')
        self.assertEqual(Path(info.path), self.dir / 'source.mp4')
        self.assertEqual(info.offset, 0.0)
        self.assertTrue(any(f == .5 for f, _ in seen))
        self.assertTrue(any('MB' in m for _, m in seen))
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ['source.mp4', 'source.request.json'])  # work dir cleaned

    def test_identical_request_is_reused(self):
        first = self.run_download()
        FakeYDL.calls.clear()
        second = self.run_download()
        self.assertEqual(FakeYDL.calls, [])
        self.assertEqual(second.title, first.title)
        self.run_download(height=720)                       # different quality is a different request
        self.assertIn('download', FakeYDL.calls)

    def test_invalid_url_never_reaches_downloader(self):
        with self.assertRaises(InvalidSource):
            self.run_download('https://evil.com/a')
        self.assertEqual(FakeYDL.calls, [])

    def test_too_long_asks_for_a_range(self):
        FakeYDL.duration = 9000
        with self.assertRaises(TooLong) as caught:
            self.run_download()
        self.assertEqual(caught.exception.duration, 9000)
        self.assertEqual(FakeYDL.calls, ['info'])
        self.assertEqual(list(self.dir.glob('source*')), [])

    def test_window_skips_length_check_and_records_offset(self):
        FakeYDL.duration = 90000
        info = self.run_download(window=(600, 1200))
        self.assertEqual(FakeYDL.calls, ['download'])
        self.assertEqual(info.offset, 600.0)

    def test_live_streams_rejected(self):
        FakeYDL.is_live = True
        with self.assertRaises(InvalidSource):
            self.run_download()

    def test_mkv_is_remuxed_to_mp4(self):
        FakeYDL.produce = MKV
        info = self.run_download()
        self.assertEqual(Path(info.path).name, 'source.mp4')
        self.assertEqual(ingest.probe(info.path).video_codec, 'h264')

    def test_cancel_before_start(self):
        with self.assertRaises(Cancelled):
            self.run_download(cancel=lambda: True)
        self.assertEqual(FakeYDL.calls, [])

    def test_cancel_during_download_cleans_up(self):
        state = {'n': 0}

        def cancel():
            state['n'] += 1
            return state['n'] > 2          # allow the pre-checks, then cancel inside the progress hook
        with self.assertRaises(Cancelled):
            self.run_download(cancel=cancel)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_download_error_is_reported_without_leftovers(self):
        FakeYDL.fail = 'download'
        with self.assertRaises(DownloadFailed) as caught:
            self.run_download('https://www.twitch.tv/videos/123')
        self.assertIn('403', str(caught.exception))              # non-YouTube: plain error detail
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_youtube_block_gets_a_helpful_message(self):
        FakeYDL.fail = 'download'
        with self.assertRaises(DownloadFailed) as caught:
            self.run_download()
        self.assertIn('upload the video file', str(caught.exception))

    def test_metadata_error(self):
        FakeYDL.fail = 'info'
        with self.assertRaises(DownloadFailed):
            self.run_download()

    def test_no_file_produced(self):
        FakeYDL.fail = 'nofile'
        with self.assertRaises(DownloadFailed):
            self.run_download()

    def test_corrupt_download_is_rejected(self):
        bad = TMP / 'corrupt.mp4'
        bad.write_text('not video')
        FakeYDL.produce = bad
        with self.assertRaises(UnsupportedFile):
            self.run_download()
        self.assertEqual(list(self.dir.glob('source*')), [])

    def test_request_file_is_valid_json(self):
        self.run_download()
        saved = json.loads((self.dir / 'source.request.json').read_text())
        self.assertEqual(saved['request']['height'], 1080)


if __name__ == '__main__':
    unittest.main()
