"""LLM provider: no real network and no API key needed."""
import json, unittest, urllib.error
from app.engine import llm_provider, smart
from app.engine.llm_provider import GeminiProvider, ProviderError, get_provider


def reply(payload, status=200):
    body = json.dumps({'candidates': [{'content': {'parts': [{'text': json.dumps(payload)}]}}]}).encode()
    return status, body


class Transport:
    """Plays back a list of (status, body) answers and records each request."""
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []
    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class Fake:
    name, model = 'fake', 'x'
    def __init__(self, payload):
        self.payload = payload
    def generate_json(self, prompt, max_tokens=250, temperature=.25):
        return self.payload


class Selection(unittest.TestCase):
    def test_no_key_means_no_provider(self):
        self.assertIsNone(get_provider(env={}))

    def test_smart_uses_heuristics_when_unconfigured(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(smart._model())
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'k'}, clear=True):
            self.assertIsInstance(smart._model(), GeminiProvider)

    def test_key_enables_gemini_and_kill_switch_wins(self):
        provider = get_provider(env={'GEMINI_API_KEY': 'k', 'GEMINI_MODEL': 'my-model'})
        self.assertIsInstance(provider, GeminiProvider)
        self.assertEqual(provider.model, 'my-model')
        self.assertIsNone(get_provider(env={'GEMINI_API_KEY': 'k', 'STREAKCUT_LLM': 'off'}))
        self.assertIsInstance(get_provider(env={'GOOGLE_API_KEY': 'k'}), GeminiProvider)

    def test_explicit_key_beats_environment(self):
        self.assertIsInstance(get_provider(api_key='abc', env={}), GeminiProvider)


class Gemini(unittest.TestCase):
    def test_request_shape_and_parsing(self):
        transport = Transport(reply({'score': 7}))
        provider = GeminiProvider('SECRET', 'm1', transport=transport)
        self.assertEqual(provider.generate_json('hello', 100, .3), {'score': 7})
        url, headers, body = transport.calls[0]
        self.assertIn('/models/m1:generateContent', url)
        self.assertEqual(headers['x-goog-api-key'], 'SECRET')
        self.assertNotIn('SECRET', url)
        self.assertEqual(body['generationConfig']['responseMimeType'], 'application/json')
        self.assertEqual(body['generationConfig']['temperature'], .3)
        self.assertGreaterEqual(body['generationConfig']['maxOutputTokens'], 1024)
        self.assertEqual(body['contents'][0]['parts'][0]['text'], 'hello')

    def test_retries_rate_limit_then_succeeds(self):
        sleeps = []
        transport = Transport((429, b''), (503, b''), reply({'ok': 1}))
        provider = GeminiProvider('k', transport=transport, sleep=sleeps.append)
        self.assertEqual(provider.generate_json('p'), {'ok': 1})
        self.assertEqual(len(transport.calls), 3)
        self.assertEqual(len(sleeps), 2)

    def test_gives_up_without_leaking_the_key(self):
        provider = GeminiProvider('TOPSECRET', transport=Transport((500, b''), (500, b''), (500, b'')), sleep=lambda s: None)
        with self.assertRaises(ProviderError) as caught:
            provider.generate_json('p')
        self.assertNotIn('TOPSECRET', str(caught.exception))
        self.assertIn('500', str(caught.exception))

    def test_client_errors_are_not_retried(self):
        transport = Transport((400, b''))
        with self.assertRaises(ProviderError):
            GeminiProvider('k', transport=transport, sleep=lambda s: None).generate_json('p')
        self.assertEqual(len(transport.calls), 1)

    def test_network_errors_are_retried_then_reported(self):
        transport = Transport(urllib.error.URLError('down'), urllib.error.URLError('down'), urllib.error.URLError('down'))
        with self.assertRaises(ProviderError):
            GeminiProvider('k', transport=transport, sleep=lambda s: None).generate_json('p')
        self.assertEqual(len(transport.calls), 3)

    def test_blocked_or_garbled_answers_raise(self):
        for raw in (b'{}', b'not json', json.dumps({'candidates': [{'content': {'parts': [{'text': 'plain words'}]}}]}).encode(),
                    json.dumps({'candidates': [{'content': {'parts': [{'text': '[1,2]'}]}}]}).encode()):
            with self.assertRaises(ProviderError):
                GeminiProvider('k', transport=Transport((200, raw))).generate_json('p')


class SmartKeepsItsSafetyChecks(unittest.TestCase):
    """The anti-hallucination checks are independent of which provider answers."""
    def test_good_answer_is_kept(self):
        out = smart._judge(Fake({'score': 8, 'title': 'Keys in pocket', 'hook': 'The keys were in his pocket?!',
                                 'evidence': 'keys were in my pocket', 'kind': 'humour'}),
                           'Honestly the keys were in my pocket the whole time.')
        self.assertEqual(out['score'], 8)
        self.assertEqual(out['kind'], 'humour')
        self.assertTrue(out['evidence'])

    def test_unsupported_evidence_falls_back_to_a_real_line(self):
        out = smart._judge(Fake({'score': 9, 'hook': 'He won a million', 'evidence': 'a million dollars', 'kind': 'story'}),
                           'I found my keys under the chair after searching.')
        self.assertNotIn('million', out['hook'])
        self.assertEqual(out['evidence'], '')

    def test_score_is_clamped_and_unknown_kind_is_other(self):
        out = smart._judge(Fake({'score': 99, 'hook': '', 'evidence': '', 'kind': 'nonsense'}), 'I found my keys under the chair.')
        self.assertEqual(out['score'], 10)
        self.assertEqual(out['kind'], 'other')

    def test_heading_rejects_invented_numbers(self):
        text = 'I found my keys under the chair after searching for an hour.'
        hook = smart._heading(Fake({'hook': 'He searched 500 hours', 'evidence': 'found my keys'}), text)
        self.assertNotIn('500', hook)
        good = smart._heading(Fake({'hook': 'Keys under the chair?!', 'evidence': 'found my keys under the chair'}), text)
        self.assertEqual(good, 'Keys under the chair?!')

    def test_smart_has_no_local_llm_left(self):
        import pathlib
        for name in ('smart.py', 'llm_provider.py'):
            source = pathlib.Path(__file__).resolve().parent.parent.joinpath('app', 'engine', name).read_text(encoding='utf-8').lower()
            if name == 'smart.py':
                self.assertNotIn('ollama', source)
            self.assertNotIn('11434', source)


if __name__ == '__main__':
    unittest.main()
