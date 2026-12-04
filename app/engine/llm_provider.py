"""Optional hosted-LLM provider (Gemini). Replaces the old local Ollama backend.

The engine works without any LLM: when `get_provider()` returns None, callers
keep the heuristic path (activity/audio score, real-sentence hooks).

A provider has one job: turn a prompt into a JSON object.
    provider.generate_json(prompt, max_tokens, temperature) -> dict
Everything that makes the answer trustworthy (evidence-quote check, no invented
numbers, fallback hook) lives in `smart.py` and is independent of the provider.

Configuration (environment, or pass explicit arguments to `get_provider`):
    GEMINI_API_KEY  (or GOOGLE_API_KEY)   enables the provider
    GEMINI_MODEL                          defaults to DEFAULT_MODEL
    STREAKCUT_LLM=off                     force-disable even if a key is set

Only transcript text is sent. No audio, video or frames leave the machine.
The API key is sent in a header and never appears in errors or logs.
"""
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = 'gemini-2.5-flash'   # override with GEMINI_MODEL; model names change over time
ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
RETRY_STATUS = (429, 500, 502, 503, 504)


class ProviderError(Exception):
    """Any failure talking to the LLM. Callers treat this like 'no LLM' for that item."""


class LLMProvider:
    name = 'none'
    model = ''

    def generate_json(self, prompt, max_tokens=250, temperature=.25):
        raise NotImplementedError

    def __str__(self):
        return f'{self.name}:{self.model}'


def _default_transport(url, headers, body, timeout):
    request = urllib.request.Request(url, body, headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()


class GeminiProvider(LLMProvider):
    name = 'gemini'

    def __init__(self, api_key, model=None, timeout=60, retries=2, transport=None, sleep=time.sleep):
        if not api_key:
            raise ValueError('A Gemini API key is required.')
        self._key = api_key
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout
        self.retries = retries
        self._transport = transport or _default_transport
        self._sleep = sleep

    def _request(self, prompt, max_tokens, temperature):
        url = ENDPOINT.format(model=self.model)
        headers = {'Content-Type': 'application/json', 'x-goog-api-key': self._key}
        body = json.dumps({
            'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
            'generationConfig': {
                'temperature': temperature,
                # Some Gemini models spend part of this budget on internal reasoning,
                # so never go below 1024 or the JSON can come back cut off.
                'maxOutputTokens': max(int(max_tokens), 1024),
                'responseMimeType': 'application/json',
            },
        }).encode()
        return url, headers, body

    def generate_json(self, prompt, max_tokens=250, temperature=.25):
        url, headers, body = self._request(prompt, max_tokens, temperature)
        last = 'unknown error'
        for attempt in range(self.retries + 1):
            try:
                status, raw = self._transport(url, headers, body, self.timeout)
            except urllib.error.HTTPError as error:
                status, raw = error.code, b''
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                status, raw = 0, b''
                last = f'network error ({type(error).__name__})'
            if status == 200:
                return self._parse(raw)
            if status:
                last = f'HTTP {status}'
            if status in RETRY_STATUS or status == 0:
                if attempt < self.retries:
                    self._sleep(min(8, 1.5 * 2 ** attempt))
                    continue
            break
        raise ProviderError(f'Gemini request failed: {last}')

    @staticmethod
    def _parse(raw):
        try:
            data = json.loads(raw)
            candidate = data['candidates'][0]
            text = ''.join(part.get('text', '') for part in candidate['content']['parts'])
            result = json.loads(text)
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError('Gemini returned an unreadable or blocked response.')
        if not isinstance(result, dict):
            raise ProviderError('Gemini did not return a JSON object.')
        return result


def get_provider(api_key=None, model=None, env=None):
    """Return a provider, or None when no LLM is configured (the normal, supported case)."""
    env = os.environ if env is None else env
    if str(env.get('STREAKCUT_LLM', '')).strip().lower() in ('off', '0', 'false', 'none'):
        return None
    key = api_key or env.get('GEMINI_API_KEY') or env.get('GOOGLE_API_KEY')
    if not key:
        return None
    return GeminiProvider(key, model or env.get('GEMINI_MODEL') or None)
