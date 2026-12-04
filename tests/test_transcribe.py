"""Transcription tests. A fake model mimics faster-whisper's API; real ffmpeg is used for audio extraction."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from app.engine import captions
from app.pipeline import transcribe as T
from app.pipeline.ingest import Cancelled, SourceInfo, probe

TMP = Path(tempfile.mkdtemp(prefix='streakcut-transcribe-'))
VIDEO = TMP / 'speech.mp4'
SILENT = TMP / 'silent.mp4'


def setUpModule():
    base = ['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=160x90:rate=10:duration=20']
    subprocess.run([*base, '-f', 'lavfi', '-i', 'sine=frequency=440:duration=20', '-c:v', 'libx264', '-pix_fmt',
                    'yuv420p', '-c:a', 'aac', str(VIDEO)], check=True)
    subprocess.run([*base, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(SILENT)], check=True)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def word(text, start, end):
    return NS(word=' ' + text, start=start, end=end)


def segment(*words):
    return NS(start=words[0].start, end=words[-1].end, words=list(words), text=' '.join(w.word.strip() for w in words))


class FakeModel:
    """Looks like faster_whisper.WhisperModel. `script` is a list of segments; `calls` records transcribe() kwargs."""
    script = []
    language = 'en'
    instances = 0
    calls = []
    on_segment = None

    def __init__(self, spec, **kwargs):
        FakeModel.instances += 1
        self.spec, self.kwargs = spec, kwargs
        self.model = NS(device='cpu')

    def transcribe(self, audio, **kwargs):
        FakeModel.calls.append({'audio': audio, **kwargs})

        def generate():
            for index, seg in enumerate(FakeModel.script):
                if FakeModel.on_segment:
                    FakeModel.on_segment(index)
                yield seg
        return generate(), NS(language=FakeModel.language)


def reset_fake(script=None, language='en'):
    captions.MODELS.clear()
    FakeModel.script = script if script is not None else [
        segment(word('Hello', 0.5, 0.9), word('everyone', 0.95, 1.5)),
        segment(word('this', 5.0, 5.2), word('is', 5.2, 5.3), word('crazy', 5.3, 6.0)),
    ]
    FakeModel.language, FakeModel.instances, FakeModel.calls, FakeModel.on_segment = language, 0, [], None


def source(path=VIDEO, **kw):
    info = probe(path)
    base = dict(path=str(path), source_type='local', duration=info.duration, width=info.width, height=info.height,
                has_audio=info.has_audio, size_bytes=info.size_bytes)
    base.update(kw)
    return SourceInfo(**base)


class Settings(unittest.TestCase):
    def test_model_resolution(self):
        with mock.patch.dict('os.environ', {}, clear=True):
            self.assertEqual(T.resolve_model(), 'medium')
            self.assertEqual(T.resolve_model('Turbo'), 'large-v3-turbo')
            self.assertEqual(T.resolve_model(' SMALL '), 'small')
        with mock.patch.dict('os.environ', {'STREAKCUT_ASR_MODEL': 'small'}):
            self.assertEqual(T.resolve_model(), 'small')
            self.assertEqual(T.resolve_model('base'), 'base')            # argument beats environment

    def test_only_known_models_are_allowed(self):
        for bad in ('../../etc/passwd', 'someone/evil-model', 'large', 'C:\\models\\x', 'medium; rm -rf /'):
            with self.assertRaises(T.TranscribeError, msg=bad):
                T.resolve_model(bad)

    def test_language_resolution(self):
        self.assertIsNone(T.resolve_language(None))
        self.assertIsNone(T.resolve_language('Auto'))
        self.assertEqual(T.resolve_language('EN'), 'en')
        self.assertEqual(T.resolve_language('hinglish'), 'hinglish')
        for bad in ('english', 'e', '../x', 'hi-IN'):
            with self.assertRaises(T.TranscribeError):
                T.resolve_language(bad)

    def test_beam(self):
        self.assertEqual(T.resolve_beam(), 5)
        self.assertEqual(T.resolve_beam(0), 1)
        self.assertEqual(T.resolve_beam(99), 10)
        self.assertEqual(T.resolve_beam('abc'), 5)


class Segments(unittest.TestCase):
    def test_group_by_gap_punctuation_and_length(self):
        def w(t, a, b):
            return {'start': a, 'end': b, 'text': t}
        words = [w('hello', 0, .4), w('there.', .5, .9), w('next', 1.0, 1.4), w('one', 1.5, 1.9),
                 w('after', 5.0, 5.4), w('pause', 5.5, 5.9)]
        groups = T.group_segments(words)
        self.assertEqual([g['text'] for g in groups], ['hello there.', 'next one', 'after pause'])
        long = [w(f'w{i}', i * .1, i * .1 + .09) for i in range(30)]
        self.assertTrue(all(len(g['text'].split()) <= 14 for g in T.group_segments(long)))
        self.assertEqual(T.group_segments([]), [])


class WhisperPath(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp(dir=TMP))
        self.data = Path(tempfile.mkdtemp(dir=TMP))
        reset_fake()

    def run_t(self, src=None, **kw):
        kw.setdefault('model_factory', FakeModel)
        return T.transcribe_source(src or source(), self.project, data_dir=self.data, **kw)

    def test_basic_transcript_shape(self):
        t = self.run_t()
        self.assertEqual(t.engine, 'whisper')
        self.assertEqual(t.model, 'medium')
        self.assertEqual(t.language, 'en')
        self.assertEqual(t.device, 'cpu')
        self.assertEqual([w['text'] for w in t.words], ['Hello', 'everyone', 'this', 'is', 'crazy'])
        self.assertEqual([s['text'] for s in t.segments], ['Hello everyone', 'this is crazy'])
        self.assertEqual(t.segments[1]['start'], 5.0)
        self.assertTrue(all(w['end'] > w['start'] for w in t.words))
        self.assertNotIn('seg', t.words[0])

    def test_whisper_is_called_with_expected_settings(self):
        self.run_t(model='small', language='en', beam_size=2)
        call = FakeModel.calls[0]
        self.assertTrue(call['word_timestamps'])
        self.assertTrue(call['vad_filter'])
        self.assertEqual((call['beam_size'], call['language']), (2, 'en'))
        self.assertTrue(call['audio'].endswith('audio.wav'))
        self.assertEqual(FakeModel.instances, 1)

    def test_model_cached_under_data_dir_and_loaded_once(self):
        self.run_t()
        (self.project / T.TRANSCRIPT_FILE).unlink()
        self.run_t()
        self.assertEqual(FakeModel.instances, 1)                         # same model object reused
        self.assertEqual(Path(captions.MODELS[next(iter(captions.MODELS))].kwargs['download_root']), self.data / 'models')

    def test_saved_and_reused(self):
        first = self.run_t()
        self.assertTrue((self.project / T.TRANSCRIPT_FILE).exists())
        FakeModel.calls.clear()
        second = self.run_t()
        self.assertEqual(FakeModel.calls, [])                            # no second Whisper run
        self.assertEqual(second.words, first.words)

    def test_changing_model_language_or_file_invalidates_cache(self):
        self.run_t()
        for change in ({'model': 'small'}, {'language': 'en'}, {'beam_size': 1}):
            FakeModel.calls.clear()
            self.run_t(**change)
            self.assertEqual(len(FakeModel.calls), 1, change)
            self.run_t(**change)                                          # and now that setting is cached
            self.assertEqual(len(FakeModel.calls), 1, change)

    def test_modified_source_invalidates_cache(self):
        copy = TMP / 'copy.mp4'
        shutil.copy(VIDEO, copy)
        self.run_t(source(copy))
        with copy.open('ab') as f:
            f.write(b'\0')
        FakeModel.calls.clear()
        self.run_t(source(copy))
        self.assertEqual(len(FakeModel.calls), 1)

    def test_corrupt_stored_transcript_is_ignored(self):
        (self.project / T.TRANSCRIPT_FILE).write_text('{not json')
        self.assertIsNone(T.load_transcript(self.project / T.TRANSCRIPT_FILE))
        t = self.run_t()
        self.assertEqual(len(t.words), 5)
        (self.project / T.TRANSCRIPT_FILE).write_text(json.dumps({'schema': 999}))
        self.assertIsNone(T.load_transcript(self.project / T.TRANSCRIPT_FILE))

    def test_progress_is_real_and_monotonic(self):
        seen = []
        self.run_t(progress=lambda f, m: seen.append(f))
        fractions = [f for f in seen if f is not None]
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(fractions[-1], 1.0)
        self.assertTrue(any(0 < f < 1 for f in fractions))

    def test_cancel_during_transcription_stops_and_cleans_up(self):
        stop = {'now': False}
        FakeModel.on_segment = lambda i: stop.update(now=True) if i == 0 else None
        with self.assertRaises(Cancelled):
            self.run_t(cancel=lambda: stop['now'])
        self.assertFalse((self.project / T.TRANSCRIPT_FILE).exists())
        self.assertFalse((self.project / '_transcribe').exists())

    def test_cancel_before_start(self):
        with self.assertRaises(Cancelled):
            self.run_t(cancel=lambda: True)
        self.assertEqual(FakeModel.instances, 0)

    def test_silent_video_is_rejected_clearly(self):
        with self.assertRaises(T.TranscribeError) as caught:
            self.run_t(source(SILENT))
        self.assertIn('no audio', str(caught.exception))

    def test_missing_source(self):
        with self.assertRaises(T.TranscribeError):
            self.run_t(source(path=TMP / 'gone.mp4', has_audio=True, duration=5, width=1, height=1) if False else
                       SourceInfo(path=str(TMP / 'gone.mp4'), source_type='local', duration=5, width=1, height=1,
                                  has_audio=True, size_bytes=1))

    def test_no_speech_gives_empty_but_valid_transcript(self):
        reset_fake(script=[])
        t = self.run_t()
        self.assertEqual((t.words, t.segments), ([], []))
        self.assertEqual(T.load_transcript(self.project / T.TRANSCRIPT_FILE).words, [])

    def test_word_times_are_clamped_and_bad_words_dropped(self):
        reset_fake(script=[segment(word('ok', 1.0, 1.4), word('', 1.5, 1.6), word('zero', 2.0, 2.0),
                                   word('late', 19.5, 99.0))])
        t = self.run_t()
        self.assertEqual([w['text'] for w in t.words], ['ok', 'late'])
        self.assertLessEqual(t.words[-1]['end'], t.duration)

    def test_whisper_loops_are_collapsed(self):
        reset_fake(script=[segment(*[word('chal', i * .3, i * .3 + .25) for i in range(8)])])
        self.assertEqual(len(self.run_t().words), 3)

    def test_hinglish_uses_hindi_model_settings_and_romanises(self):
        reset_fake(script=[segment(word('यह', 1.0, 1.3), word('मस्त', 1.4, 1.8))], language='hi')
        t = self.run_t(language='hinglish')
        self.assertEqual(FakeModel.calls[0]['language'], 'hi')
        self.assertIn('गेमप्ले', FakeModel.calls[0]['initial_prompt'])
        self.assertTrue(all(w['text'].isascii() for w in t.words))
        self.assertTrue(t.words)

    def test_temp_files_are_removed(self):
        self.run_t()
        self.assertEqual(sorted(p.name for p in self.project.iterdir()), [T.TRANSCRIPT_FILE])

    def test_unknown_model_fails_before_any_work(self):
        with self.assertRaises(T.TranscribeError):
            self.run_t(model='../../evil')
        self.assertEqual(FakeModel.instances, 0)


def caption_words(count=40):
    return [{'start': round(i * .4, 2), 'end': round(i * .4 + .3, 2), 'text': f'w{i}'} for i in range(count)]


class FakeYDL:
    info = {'language': 'en', 'duration': 20}

    def __init__(self, options):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=False):
        if FakeYDL.info is None:
            raise RuntimeError('network down')
        return FakeYDL.info


class CaptionsPath(unittest.TestCase):
    def setUp(self):
        self.project = Path(tempfile.mkdtemp(dir=TMP))
        self.data = Path(tempfile.mkdtemp(dir=TMP))
        reset_fake()
        FakeYDL.info = {'language': 'en', 'duration': 20}

    def yt(self, **kw):
        return source(source_type='youtube', url='https://www.youtube.com/watch?v=abc', **kw)

    def run_t(self, src, words, **kw):
        with mock.patch('app.engine.captions_yt.from_info', return_value=words):
            return T.transcribe_source(src, self.project, data_dir=self.data, model_factory=FakeModel,
                                       ydl_factory=FakeYDL, **kw)

    def test_youtube_captions_used_without_whisper(self):
        t = self.run_t(self.yt(), caption_words())
        self.assertEqual((t.engine, t.model), ('youtube', 'youtube-captions'))
        self.assertEqual(FakeModel.instances, 0)
        self.assertEqual(FakeModel.calls, [])
        self.assertTrue(t.segments)
        self.assertEqual(len(t.words), 40)

    def test_captions_cached_on_second_call(self):
        self.run_t(self.yt(), caption_words())
        with mock.patch('app.engine.captions_yt.from_info', side_effect=AssertionError('should not be called')):
            again = T.transcribe_source(self.yt(), self.project, data_dir=self.data, ydl_factory=FakeYDL)
        self.assertEqual(again.engine, 'youtube')

    def test_prefer_captions_false_forces_whisper(self):
        t = self.run_t(self.yt(), caption_words(), prefer_captions=False)
        self.assertEqual(t.engine, 'whisper')

    def test_local_files_never_use_captions(self):
        t = self.run_t(source(), caption_words())
        self.assertEqual(t.engine, 'whisper')

    def test_no_captions_falls_back_to_whisper(self):
        t = self.run_t(self.yt(), None)
        self.assertEqual(t.engine, 'whisper')

    def test_too_few_caption_words_falls_back(self):
        t = self.run_t(self.yt(), caption_words(5))
        self.assertEqual(t.engine, 'whisper')

    def test_network_error_falls_back(self):
        FakeYDL.info = None
        t = self.run_t(self.yt(), caption_words())
        self.assertEqual(t.engine, 'whisper')

    def test_fallback_whisper_result_is_cached_not_recomputed(self):
        self.run_t(self.yt(), None)
        FakeModel.calls.clear()
        self.run_t(self.yt(), None)
        self.assertEqual(FakeModel.calls, [])

    def test_language_mismatch_falls_back(self):
        t = self.run_t(self.yt(), caption_words(), language='hi')
        self.assertEqual(t.engine, 'whisper')

    def test_hinglish_skips_captions(self):
        FakeYDL.info = {'language': 'hi', 'duration': 20}
        t = self.run_t(self.yt(), caption_words(), language='hinglish')
        self.assertEqual(t.engine, 'whisper')

    def test_partial_download_uses_only_its_window(self):
        words = caption_words(100)                      # 0..39.6 s of captions, video part is 10 s starting at 12 s
        t = self.run_t(self.yt(offset=12.0, duration=10.0), words)
        self.assertEqual(t.offset, 12.0)
        self.assertGreaterEqual(min(w['start'] for w in t.words), 0)
        self.assertLessEqual(max(w['end'] for w in t.words), 10.01)
        self.assertEqual(t.words[0]['text'], 'w30')    # 12 / 0.4

    def test_non_youtube_url_returns_none(self):
        self.assertIsNone(T.from_youtube('https://www.twitch.tv/videos/1', ydl_factory=FakeYDL))
        self.assertIsNone(T.from_youtube('https://evil.com/x', ydl_factory=FakeYDL))


if __name__ == '__main__':
    unittest.main()
