"""Direct Groq REST integration. No provider selector or inference fallback."""
import email.utils
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request

import psutil

from .editorial import Analysis, OperationalError, PROMPT


def build_request(text, published):
    ids = [a['id'] for a in published]
    if not ids or len(ids) != len(set(ids)):
        raise OperationalError('Evidence must contain unique published IDs')
    schema = Analysis.model_json_schema()
    schema['$defs']['Component']['properties']['evidence_ids']['items']['enum'] = ids
    # Keep local Pydantic length validation even if the wire subset omits it.
    schema['properties']['assessments'].pop('minItems', None)
    schema['$defs']['Component']['properties']['reason'].pop('minLength', None)
    # Version ingestion IDs are internal provenance, not valid evidence IDs.
    # Project without mutating state or removing any version/text/chronology.
    histories = [{'id': article['id'], 'versions': [
        {key: version[key] for key in ('arrival', 'text', 'relationship', 'targets') if key in version}
        for version in article['versions']]} for article in published]
    return {
        'model': 'openai/gpt-oss-20b', 'reasoning_effort': 'low',
        'include_reasoning': False, 'temperature': 0, 'stream': False,
        'max_completion_tokens': 2048,
        'messages': [{'role': 'system', 'content': PROMPT},
                     {'role': 'user', 'content': json.dumps({
                         'published_histories': histories, 'incoming_text': text}, ensure_ascii=False)}],
        'response_format': {'type': 'json_schema', 'json_schema': {
            'name': 'editorial_analysis', 'strict': True, 'schema': schema}}}


def validate_response(raw, published):
    choice = raw['choices'][0]
    if choice['finish_reason'] != 'stop' or choice['message'].get('refusal'):
        raise OperationalError('Incomplete or refused output')
    analysis = Analysis.model_validate_json(choice['message']['content'])
    known = {a['id'] for a in published}
    for component in analysis.assessments:
        ids = component.evidence_ids
        if len(set(ids)) != len(ids) or not set(ids) <= known:
            raise OperationalError('Invalid published evidence IDs')
        if component.relationship != 'INDEPENDENT_STORY' and not ids:
            raise OperationalError('Relationship requires published evidence')
    return analysis


def retry_seconds(value):
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except (ValueError, TypeError):
        try:
            return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            return None


def rate_limit_details(headers, body):
    """Whitelisted limit values/codes only; never raw provider prose or IDs."""
    details={}
    for key,value in headers.items():
        if key in {'x-ratelimit-limit-requests','x-ratelimit-limit-tokens',
                   'x-ratelimit-remaining-requests','x-ratelimit-remaining-tokens',
                   'x-ratelimit-reset-requests','x-ratelimit-reset-tokens'} and re.fullmatch(r'[0-9.hms]{1,48}',value):
            details[key]=value
    delay=retry_seconds(headers.get('retry-after'))
    if delay is not None:details['retry_after_seconds']=delay
    try:
        error=json.loads(body).get('error',{})
        message=error.get('message','')
        for field,allowed in (
            ('type',{'tokens','invalid_request_error','rate_limit_error'}),
            ('code',{'rate_limit_exceeded','context_length_exceeded','request_too_large','payload_too_large'}),
        ):
            value=error.get(field)
            if isinstance(value,str) and value in allowed:
                details['provider_error_'+field]=value
        if isinstance(message,str):
            if re.search(r'tokens per minute|\bTPM\b',message,re.I):
                details['provider_limit_kind']='tokens_per_minute'
            elif re.search(r'context length',message,re.I):
                details['provider_limit_kind']='context_tokens'
            for name,value in re.findall(r'\b(Limit|Used|Requested)\s*[:=]?\s*(\d[\d,]*)',message,re.I):
                details['provider_'+name.lower()]=int(value.replace(',',''))
    except (ValueError,TypeError,AttributeError):
        pass
    return details


class GroqReasoner:
    def __init__(self):
        if not os.environ.get('GROQ_API_KEY', '').strip():
            raise OperationalError('GROQ_API_KEY is unavailable')
        if os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b') != 'openai/gpt-oss-20b':
            raise OperationalError('Only openai/gpt-oss-20b is permitted')
        if os.getenv('GROQ_REASONING_EFFORT', 'low') != 'low':
            raise OperationalError('Only low reasoning effort is configured')
        self.records = []

    def assess(self, text, published):
        return self._assess(text, published)

    def _assess(self, text, published):
        return self.complete(build_request(text, published), lambda raw: validate_response(raw, published))

    def complete(self, payload, validator, *, task='editorial'):
        """Shared Groq transport/recovery for editorial and translation requests."""
        record = {'task': task, 'request': payload, 'attempts': [], 'valid': False, 'wait_seconds': 0.0}
        self.records.append(record)
        started = time.perf_counter()
        stop = threading.Event()
        peaks = []
        def monitor():
            while not stop.is_set():
                peaks.append(psutil.Process().memory_info().rss)
                stop.wait(.1)
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        try:
            for attempt in range(3):
                request = urllib.request.Request(
                    'https://api.groq.com/openai/v1/chat/completions',
                    data=json.dumps(payload, ensure_ascii=False).encode(),
                    headers={'Authorization': 'Bearer ' + os.environ['GROQ_API_KEY'],
                             'Content-Type': 'application/json', 'User-Agent': 'football-editorial-assessment/1'})
                api_start = time.perf_counter()
                try:
                    response = urllib.request.urlopen(request, timeout=60)
                except urllib.error.HTTPError as error:
                    headers = {k.lower(): v for k, v in error.headers.items()
                               if k.lower().startswith('x-ratelimit-') or k.lower() == 'retry-after'}
                    entry = {'status': error.code, 'headers': headers,
                             'api_seconds': time.perf_counter() - api_start}
                    record['attempts'].append(entry)
                    quota={}
                    if error.code in {413,429}:
                        try:
                            quota=rate_limit_details(headers,error.read())
                        except (OSError,ValueError):
                            pass
                        entry['quota_details']=quota
                    error.close()
                    delay = retry_seconds(headers.get('retry-after'))
                    # Wait only after an actual recoverable HTTP error. Never
                    # retry earlier than Retry-After; long horizons fail cleanly.
                    exhausted = headers.get('x-ratelimit-remaining-requests') == '0'
                    recoverable = error.code in {408, 429, 500, 502, 503, 504}
                    if delay is None:
                        delay = float(2 ** attempt)
                    if recoverable and not exhausted and attempt < 2 and delay <= 60:
                        time.sleep(delay)
                        record['wait_seconds'] += delay
                        continue
                    suffix='; quota='+json.dumps(quota,sort_keys=True) if quota else ''
                    if error.code==413:
                        # Post-response diagnostics only: never reject or alter a request locally.
                        context={'request_bytes':len(request.data)}
                        if task=='editorial':
                            incoming=json.loads(payload['messages'][1]['content'])
                            histories=incoming['published_histories']
                            context.update(candidate_articles=len(histories),
                                           accepted_versions=sum(len(a['versions']) for a in histories))
                        entry['request_context']=context
                        suffix+='; request='+json.dumps(context,sort_keys=True)
                    raise OperationalError(f'Groq HTTP {error.code}; no editorial decision'+suffix) from None
                except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                    reason_type = type(getattr(error, 'reason', error)).__name__
                    record['attempts'].append({'status': None, 'error_type':type(error).__name__,
                                               'reason_type':reason_type,
                                               'api_seconds':time.perf_counter()-api_start})
                    if attempt < 2:
                        delay = float(2 ** attempt)
                        time.sleep(delay)
                        record['wait_seconds'] += delay
                        continue
                    raise OperationalError('Groq transport failure: ' + type(error).__name__ + ' (' + reason_type + ')') from None
                with response:
                    headers = {k.lower(): v for k, v in response.headers.items()
                               if k.lower().startswith('x-ratelimit-') or k.lower() == 'retry-after'}
                    raw = json.load(response)
                record['attempts'].append({'status': 200, 'headers': headers,
                                           'api_seconds': time.perf_counter() - api_start})
                record['response'] = raw
                analysis = validator(raw)
                record['analysis'] = analysis.model_dump()
                record['valid'] = True
                return analysis
        except OperationalError as error:
            record['error'] = str(error)
            raise
        except Exception as error:
            # Do not log request/exception reprs that may contain credentials.
            record['error'] = type(error).__name__
            raise OperationalError('Groq request or validation failed: ' + type(error).__name__) from None
        finally:
            stop.set()
            monitor_thread.join()
            record['seconds'] = time.perf_counter() - started
            record['sampled_peak_rss_bytes'] = max(peaks, default=0)
            record['retries'] = max(0, len(record['attempts']) - 1)
            record['rate_limit_events'] = sum(a['status'] == 429 for a in record['attempts'])
