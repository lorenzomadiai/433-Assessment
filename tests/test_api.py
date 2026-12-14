"""HTTP integration tests: real engine/client/validation, fake encoder and transport."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import io
import json
from pathlib import Path
import threading
import urllib.error

from fastapi.testclient import TestClient
import numpy as np
import pytest

from news_editor.api import DEFAULT_CORPUS, create_app
from news_editor.editorial import Engine, OperationalError, PROMPT
from news_editor.groq_client import GroqReasoner, build_request, validate_response


ORIGINAL = [{'id':'base','text':'Original story'}]


def assessment(relationship='REDUNDANT', ids=None):
    return {'relationship':relationship,'evidence_ids':['base'] if ids is None else ids,
            'reason':'Synthetic HTTP integration fixture'}


class Encoder:
    def __init__(self):
        self.cache = {}
        self.encoded = Counter()
        self.vectors = {}
        self.fail_text = None
        self.block_text = None
        self.started = threading.Event()
        self.release = threading.Event()

    def encode(self, texts):
        for text in dict.fromkeys(texts):
            if text in self.cache:
                continue
            if text == self.block_text:
                self.started.set()
                if not self.release.wait(timeout=5):
                    raise RuntimeError('Test encoder was not released')
            if text == self.fail_text:
                raise RuntimeError('Synthetic encoder failure')
            self.cache[text] = np.array(self.vectors.get(text,[1.,0.]),dtype=np.float32)
            self.encoded[text] += 1
        return np.stack([self.cache[t] for t in texts]) if texts else np.empty((0,2),dtype=np.float32)


class GroqHTTP:
    def __init__(self):
        self.responses = deque()
        self.payloads = []
        self.called = threading.Event()
        self.lock = threading.Lock()

    def __call__(self, request, timeout):
        payload = json.loads(request.data)
        with self.lock:
            self.payloads.append(payload)
            self.called.set()
            if not self.responses:
                raise AssertionError('Unexpected Groq request in test')
            result = self.responses.popleft()
        if callable(result):
            result = result(payload)
        if isinstance(result,Exception):
            raise result
        if isinstance(result,list):
            result = {'choices':[{'finish_reason':'stop','message':{
                'content':json.dumps({'assessments':result})}}],
                'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15}}
        response = io.BytesIO(json.dumps(result).encode())
        response.headers = {}
        return response


def snapshot(engine):
    return copy.deepcopy((engine.articles,engine.review_queue,engine.arrival))


def histories(payload):
    return json.loads(payload['messages'][1]['content'])['published_histories']


@pytest.fixture
def service(tmp_path,monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY','synthetic-test-key-not-a-secret')
    monkeypatch.setenv('GROQ_MODEL','openai/gpt-oss-20b')
    monkeypatch.setenv('GROQ_REASONING_EFFORT','low')
    monkeypatch.setenv('TRANSFER_ARTICLE_LIMIT','20')
    backend = GroqHTTP()
    monkeypatch.setattr('urllib.request.urlopen',backend)
    sleeps = []
    monkeypatch.setattr('news_editor.groq_client.time.sleep',sleeps.append)
    encoder = Encoder()
    engine = Engine(encoder,GroqReasoner(),.45)
    path = tmp_path/'news.csv'
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','text'])
        writer.writeheader();writer.writerows(ORIGINAL)
    app = create_app(engine_factory=lambda:engine,corpus_path=path)
    with TestClient(app) as client:
        yield client,engine,encoder,backend,sleeps


def test_dedup_contract_and_read_only_state(service):
    client,engine,encoder,backend,sleeps=service
    before=snapshot(engine);original_vector=encoder.cache['Original story'].copy()
    backend.responses.append([assessment()])
    response=client.post('/dedup',json={'text':'A paraphrase'})
    assert response.status_code==200
    assert response.json()=={'is_duplicate':True,'matched_ids':['base'],'reason':'Synthetic HTTP integration fixture'}
    assert snapshot(engine)==before
    np.testing.assert_array_equal(encoder.cache['Original story'],original_vector)
    assert len(backend.payloads)==1 and sleeps==[]
    payload=backend.payloads[0]
    assert payload['model']=='openai/gpt-oss-20b' and payload['reasoning_effort']=='low'
    schema=payload['response_format']['json_schema']
    assert schema['strict'] is True
    assert schema['schema']['$defs']['Component']['properties']['evidence_ids']['items']['enum']==['base']


def test_publish_then_dedup_uses_new_article_and_cached_embedding(service):
    client,engine,encoder,backend,sleeps=service
    text='  New independent story\n'
    backend.responses.append([assessment('INDEPENDENT_STORY',[])])
    response=client.post('/publish',json={'id':'new','text':text})
    assert response.status_code==200 and response.json()=={'decision':'publish','matched_ids':[],'reason':'Synthetic HTTP integration fixture'}
    assert encoder.encoded[text]==1
    assert engine.articles[-1]['versions'][0]['text']==text
    assert [a['id'] for a in engine.articles]==['base','new']
    backend.responses.append([assessment('REDUNDANT',['new'])])
    before=snapshot(engine)
    response=client.post('/dedup',json={'text':text})
    assert response.json()=={'is_duplicate':True,'matched_ids':['new'],'reason':'Synthetic HTTP integration fixture'}
    assert snapshot(engine)==before and encoder.encoded[text]==1
    assert [a['id'] for a in histories(backend.payloads[-1])]==['base','new']
    assert sleeps==[]


def test_update_preserves_versions_and_retrieves_an_older_version(service):
    client,engine,encoder,backend,_=service
    encoder.vectors.update({'Progress':[.6,.8],'Old-only query':[.8,-.6]})
    backend.responses.append([assessment('SAME_STORY_NEW_INFORMATION')])
    response=client.post('/publish',json={'id':'arrival','text':'Progress'})
    assert response.json()=={'decision':'update','matched_ids':['base'],'reason':'Synthetic HTTP integration fixture'}
    assert encoder.encoded['Progress']==1
    assert [v['source_id'] for v in engine.articles[0]['versions']]==['base','arrival']
    assert set(encoder.cache)>={'Original story','Progress'}
    # Query cosine against newest version is 0, but against original is .8.
    backend.responses.append([assessment()])
    response=client.post('/dedup',json={'text':'Old-only query'})
    assert response.json()=={'is_duplicate':True,'matched_ids':['base'],'reason':'Synthetic HTTP integration fixture'}
    assert len(histories(backend.payloads[-1])[0]['versions'])==2


def test_sequential_restatement_is_evaluated_against_accepted_history(service):
    client,engine,encoder,backend,_=service
    backend.responses.append([assessment('SAME_STORY_NEW_INFORMATION')])
    client.post('/publish',json={'id':'first','text':'Accepted progression'})
    backend.responses.append([assessment()])
    response=client.post('/publish',json={'id':'second','text':'Same progression restated'})
    assert response.json()=={'decision':'skip','matched_ids':['base'],'reason':'Synthetic HTTP integration fixture'}
    assert len(histories(backend.payloads[-1])[0]['versions'])==2
    assert len(engine.articles[0]['versions'])==2 and engine.arrival==2


def test_review_is_external_skip_and_never_accepted_evidence(service):
    client,engine,encoder,backend,_=service
    backend.responses.append([assessment('MATERIAL_CONTRADICTION')])
    response=client.post('/publish',json={'id':'conflict','text':'Conflicting claim'})
    assert response.json()=={'decision':'skip','matched_ids':['base'],'reason':'Material contradiction detected; the claims require review: Synthetic HTTP integration fixture'}
    assert len(engine.review_queue)==1 and len(engine.articles[0]['versions'])==1
    backend.responses.append([assessment('MATERIAL_CONTRADICTION')])
    before=snapshot(engine)
    response=client.post('/dedup',json={'text':'Another conflict'})
    assert response.json()=={'is_duplicate':False,'matched_ids':[],'reason':'Material contradiction detected; the claims require review: Synthetic HTTP integration fixture'}
    assert snapshot(engine)==before
    assert [a['id'] for a in histories(backend.payloads[-1])]==['base']
    assert all('source_id' not in v for a in histories(backend.payloads[-1]) for v in a['versions'])
    assert [v['source_id'] for a in engine.articles for v in a['versions']]==['base']


def test_mixed_component_priority_is_derived_by_existing_engine(service):
    client,engine,_,backend,_=service
    backend.responses.append([assessment('INDEPENDENT_STORY',[]),assessment('MATERIAL_CONTRADICTION')])
    response=client.post('/publish',json={'id':'mixed','text':'Multiple components'})
    assert response.json()=={'decision':'skip','matched_ids':['base'],'reason':'Material contradiction detected; the claims require review: Synthetic HTTP integration fixture'}
    assert len(engine.articles)==1 and len(engine.review_queue)==1


def test_idempotent_source_retry_and_conflicting_reuse(service):
    client,engine,encoder,backend,_=service
    backend.responses.append([assessment('SAME_STORY_NEW_INFORMATION')])
    article={'id':'arrival','text':'Progress'}
    assert client.post('/publish',json=article).json()['decision']=='update'
    before=snapshot(engine)
    assert client.post('/publish',json=article).json()=={'decision':'skip','matched_ids':['base'],'reason':'This source ID and original text were already accepted.'}
    assert client.post('/publish',json=dict(article,text='Different text')).status_code==409
    assert snapshot(engine)==before and len(backend.payloads)==1
    assert encoder.encoded['Progress']==1


def test_replace_rebuilds_cache_resets_histories_and_review(service):
    client,engine,encoder,backend,_=service
    backend.responses.extend([[assessment('SAME_STORY_NEW_INFORMATION')],[assessment('MATERIAL_CONTRADICTION')]])
    client.post('/publish',json={'id':'u','text':'Progress'})
    client.post('/publish',json={'id':'r','text':'Conflict'})
    old_cache=encoder.cache
    response=client.put('/corpus',json={'articles':[{'id':'replacement','text':'Fresh text'}]})
    assert response.status_code==200 and response.json()=={'status':'ok','count':1}
    assert encoder.cache is not old_cache and set(encoder.cache)=={'Fresh text'}
    assert engine.review_queue=={} and engine.arrival==0
    assert engine.articles==[{'id':'replacement','versions':[{
        'source_id':'replacement','arrival':0,'text':'Fresh text','relationship':'initial'}]}]
    assert len(backend.payloads)==2  # Replacement never invokes Groq.


def test_empty_corpus_and_first_publication_need_no_groq(service):
    client,engine,encoder,backend,_=service
    assert client.put('/corpus',json={'articles':[]}).json()=={'status':'ok','count':0}
    assert client.post('/dedup',json={'text':'First story'}).json()=={'is_duplicate':False,'matched_ids':[],'reason':'No related accepted articles met the retrieval threshold.'}
    assert client.post('/publish',json={'id':'first','text':'First story'}).json()=={'decision':'publish','matched_ids':[],'reason':'No related accepted articles met the retrieval threshold.'}
    assert encoder.encoded['First story']==1 and backend.payloads==[]


def test_large_articles_and_all_versions_reach_groq_untruncated(service):
    client,engine,encoder,backend,sleeps=service
    original='Original long text: '+('ñ\n'*75000)
    incoming='Incoming long text: '+('football '*25000)
    assert client.put('/corpus',json={'articles':[{'id':'base','text':original}]}).status_code==200
    backend.responses.append([assessment('SAME_STORY_NEW_INFORMATION')])
    assert client.post('/publish',json={'id':'long','text':incoming}).json()['decision']=='update'
    first=json.loads(backend.payloads[-1]['messages'][1]['content'])
    assert first['incoming_text']==incoming
    assert first['published_histories'][0]['versions'][0]['text']==original
    backend.responses.append([assessment()])
    assert client.post('/dedup',json={'text':incoming}).status_code==200
    assert [v['text'] for v in histories(backend.payloads[-1])[0]['versions']]==[original,incoming]
    assert encoder.encoded[incoming]==1 and sleeps==[]


def test_multiple_update_targets_keep_stable_ids_and_independent_version_copies(service):
    client,engine,_,backend,_=service
    client.put('/corpus',json={'articles':ORIGINAL+[{'id':'other','text':'Other initial story'}]})
    backend.responses.append([assessment('SAME_STORY_NEW_INFORMATION',['base','other'])])
    response=client.post('/publish',json={'id':'incoming','text':'Progress covering both'})
    assert response.json()=={'decision':'update','matched_ids':['base','other'],'reason':'Synthetic HTTP integration fixture'}
    assert [a['id'] for a in engine.articles]==['base','other']
    versions=[a['versions'][-1] for a in engine.articles]
    assert versions[0]==versions[1] and versions[0] is not versions[1]
    assert all(v['targets']==['base','other'] for v in versions)


@pytest.mark.parametrize('method,path,payload',[
    ('post','/dedup',{}),('post','/dedup',{'text':''}),('post','/dedup',{'text':' \n'}),
    ('post','/dedup',{'text':12}),('post','/dedup',{'text':None}),('post','/dedup',{'text':'ok','extra':1}),
    ('post','/publish',{'text':'ok'}),('post','/publish',{'id':'x'}),
    ('post','/publish',{'id':'','text':'ok'}),('post','/publish',{'id':' \t','text':'ok'}),
    ('post','/publish',{'id':1,'text':'ok'}),('post','/publish',{'id':'x','text':False}),
    ('put','/corpus',{}),('put','/corpus',{'articles':None}),('put','/corpus',{'articles':{}}),
    ('put','/corpus',{'articles':[{'id':'x','text':'a'},{'id':'x','text':'b'}]}),
    ('put','/corpus',{'articles':[{'id':'x','text':' \n'}]}),
    ('put','/corpus',{'articles':[{'id':'x','text':'a','extra':True}]}),
])
def test_request_validation_is_422_and_does_not_mutate(service,method,path,payload):
    client,engine,_,backend,_=service
    before=snapshot(engine)
    assert getattr(client,method)(path,json=payload).status_code==422
    assert snapshot(engine)==before and backend.payloads==[]


def test_invalid_json_and_wrong_http_method(service):
    client,engine,_,backend,_=service
    assert client.post('/publish',content='{',headers={'Content-Type':'application/json'}).status_code==422
    assert client.get('/publish').status_code==405
    assert backend.payloads==[]


@pytest.mark.parametrize('raw',[
    {'choices':[{'finish_reason':'stop','message':{'content':'not JSON'}}]},
    {'choices':[{'finish_reason':'length','message':{'content':'{}'}}]},
    {'choices':[{'finish_reason':'stop','message':{'content':'{"assessments":[]}'}}]},
    {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'assessments':[assessment(ids=['unknown'])]})}}]},
    {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'assessments':[assessment()], 'extra':True})}}]},
])
@pytest.mark.parametrize('endpoint',['dedup','publish'])
def test_invalid_provider_output_is_503_not_an_editorial_decision(service,raw,endpoint):
    client,engine,_,backend,_=service
    backend.responses.append(raw)
    before=snapshot(engine)
    response=client.post('/'+endpoint,json={'text':'Incoming','id':'new'} if endpoint=='publish' else {'text':'Incoming'})
    assert response.status_code==503
    assert set(response.json())=={'detail'}
    assert 'Incoming' not in response.text and 'synthetic-test-key' not in response.text
    assert snapshot(engine)==before


def test_corpus_encoder_failure_restores_old_cache_and_all_state(service):
    client,engine,encoder,backend,_=service
    backend.responses.append([assessment('MATERIAL_CONTRADICTION')])
    client.post('/publish',json={'id':'r','text':'Conflict'})
    before=snapshot(engine);old_cache=encoder.cache;old_keys=set(old_cache)
    encoder.fail_text='Fail halfway'
    response=client.put('/corpus',json={'articles':[
        {'id':'a','text':'Encoded before failure'},{'id':'b','text':'Fail halfway'}]})
    assert response.status_code==503 and snapshot(engine)==before
    assert encoder.cache is old_cache and set(encoder.cache)==old_keys


def test_query_encoder_failure_is_503_and_state_unchanged(service):
    client,engine,encoder,backend,_=service
    encoder.fail_text='Failed query';before=snapshot(engine)
    assert client.post('/publish',json={'id':'x','text':'Failed query'}).status_code==503
    assert client.post('/dedup',json={'text':'Failed query'}).status_code==503
    assert snapshot(engine)==before and backend.payloads==[]


def test_failure_after_reasoning_before_publish_commit_keeps_state(service,monkeypatch):
    client,engine,encoder,backend,_=service
    original_encode=encoder.encode
    seen=[]
    def fail_commit(texts):
        if texts==['Progress']:
            seen.append(1)
            if len(seen)==2:
                raise RuntimeError('Synthetic commit preparation failure')
        return original_encode(texts)
    monkeypatch.setattr(encoder,'encode',fail_commit)
    backend.responses.append([assessment('SAME_STORY_NEW_INFORMATION')])
    before=snapshot(engine)
    assert client.post('/publish',json={'id':'x','text':'Progress'}).status_code==503
    assert snapshot(engine)==before and len(backend.payloads)==1


@pytest.mark.parametrize('status',[401,429,503])
def test_actual_http_errors_are_bounded_and_do_not_mutate(service,status,caplog):
    client,engine,_,backend,sleeps=service
    def failure(payload):
        return urllib.error.HTTPError('https://api.groq.com',status,'Synthetic provider failure',{},io.BytesIO())
    attempts=1 if status==401 else 3
    backend.responses.extend([failure]*attempts)
    before=snapshot(engine)
    response=client.post('/publish',json={'id':'x','text':'Incoming'})
    assert response.status_code==503 and snapshot(engine)==before
    assert len(backend.payloads)==attempts
    assert sleeps==([] if status==401 else [1,2])
    assert f'Groq HTTP {status}; no editorial decision' in caplog.text


def test_operational_logs_reveal_status_without_provider_body_or_secret(service,caplog):
    client,engine,_,backend,_=service
    sensitive='synthetic-test-key-not-a-secret sensitive provider body'
    backend.responses.append(urllib.error.HTTPError('https://api.groq.com',401,sensitive,{},
        io.BytesIO(json.dumps({'error':{'message':sensitive}}).encode())))
    before=snapshot(engine)
    response=client.post('/dedup',json={'text':'Sensitive incoming text'})
    assert response.status_code==503 and snapshot(engine)==before
    assert 'Groq HTTP 401' in caplog.text
    assert sensitive not in caplog.text and 'Sensitive incoming text' not in caplog.text
    assert 'Groq HTTP' not in response.text


@pytest.mark.parametrize('operation',['publish','dedup'])
def test_413_logs_safe_provider_limits_and_actual_request_context_without_retry(service,caplog,operation):
    client,engine,_,backend,sleeps=service
    sensitive='PRIVATE SOURCE and sensitive provider organization ID'
    body={'error':{'message':sensitive+' Tokens per minute (TPM): Limit 8,000, Requested 9,260.',
                   'type':'tokens','code':'rate_limit_exceeded'}}
    backend.responses.append(urllib.error.HTTPError('https://api.groq.com',413,'Too large',{},
        io.BytesIO(json.dumps(body).encode())))
    before=snapshot(engine)
    payload={'text':'Incoming'}
    if operation=='publish':payload['id']='new'
    result=client.post('/'+operation,json=payload)
    assert result.status_code==503 and set(result.json())=={'detail'}
    assert snapshot(engine)==before and sleeps==[] and len(backend.payloads)==1
    assert 'Groq HTTP 413; no editorial decision' in caplog.text
    assert '8000' in caplog.text and '9260' in caplog.text and 'tokens_per_minute' in caplog.text
    assert sensitive not in caplog.text and 'PRIVATE' not in result.text
    attempt=engine.reasoner.records[-1]['attempts'][0]
    assert attempt['quota_details']['provider_error_code']=='rate_limit_exceeded'
    assert attempt['request_context']['candidate_articles']==1
    assert attempt['request_context']['accepted_versions']==1
    assert attempt['request_context']['request_bytes']>0


@pytest.mark.parametrize('body',[b'<html>PRIVATE upstream response</html>',
    b'{"error":{"message":"PRIVATE","type":"PRIVATE","code":"PRIVATE"}}'])
def test_413_diagnostics_do_not_expose_unstructured_body_or_unrecognized_codes(service,caplog,body):
    client,engine,_,backend,sleeps=service
    backend.responses.append(urllib.error.HTTPError('https://api.groq.com',413,'Too large',{},io.BytesIO(body)))
    before=snapshot(engine)
    assert client.post('/dedup',json={'text':'Incoming'}).status_code==503
    assert 'PRIVATE' not in caplog.text and 'request_bytes' in caplog.text
    assert snapshot(engine)==before and sleeps==[] and len(backend.payloads)==1


def test_transport_log_reports_cause_type_without_sensitive_reason(service,caplog):
    import ssl
    client,engine,_,backend,_=service
    def failure(payload):
        return urllib.error.URLError(ssl.SSLCertVerificationError('sensitive transport reason'))
    backend.responses.extend([failure]*3)
    before=snapshot(engine)
    response=client.post('/dedup',json={'text':'Incoming'})
    assert response.status_code==503 and snapshot(engine)==before
    assert 'SSLCertVerificationError' in caplog.text
    assert 'sensitive transport reason' not in caplog.text


def test_recoverable_error_then_success_commits_once(service):
    client,engine,_,backend,sleeps=service
    backend.responses.extend([urllib.error.HTTPError('https://api.groq.com',503,'Transient',{'Retry-After':'2'},io.BytesIO()),
                              [assessment('SAME_STORY_NEW_INFORMATION')]])
    response=client.post('/publish',json={'id':'x','text':'Incoming'})
    assert response.json()=={'decision':'update','matched_ids':['base'],'reason':'Synthetic HTTP integration fixture'}
    assert len(engine.articles[0]['versions'])==2 and engine.arrival==1
    assert sleeps==[2] and len(backend.payloads)==2


def test_concurrent_same_source_is_published_once(service):
    client,engine,encoder,backend,_=service
    backend.responses.append([assessment('INDEPENDENT_STORY',[])])
    barrier=threading.Barrier(2)
    def publish():
        barrier.wait(timeout=3)
        return client.post('/publish',json={'id':'same','text':'New story'})
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses=[f.result(timeout=5) for f in [pool.submit(publish),pool.submit(publish)]]
    assert all(r.status_code==200 for r in responses)
    assert sorted(r.json()['decision'] for r in responses)==['publish','skip']
    assert len(engine.articles)==2 and engine.arrival==1
    assert encoder.encoded['New story']==1 and len(backend.payloads)==1


def test_concurrent_updates_see_previous_committed_history(service):
    client,engine,_,backend,_=service
    backend.responses.extend([[assessment('SAME_STORY_NEW_INFORMATION')]]*2)
    barrier=threading.Barrier(2)
    def publish(ident):
        barrier.wait(timeout=3)
        return client.post('/publish',json={'id':ident,'text':'Progress '+ident})
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses=[f.result(timeout=5) for f in [pool.submit(publish,'a'),pool.submit(publish,'b')]]
    assert all(r.json()=={'decision':'update','matched_ids':['base'],'reason':'Synthetic HTTP integration fixture'} for r in responses)
    assert [len(histories(p)[0]['versions']) for p in backend.payloads]==[1,2]
    assert [v['arrival'] for v in engine.articles[0]['versions']]==[0,1,2]
    assert {v['source_id'] for v in engine.articles[0]['versions']}=={'base','a','b'}


@pytest.mark.parametrize('fail',[False,True])
def test_replace_and_dedup_are_atomic_under_concurrency(service,fail):
    client,engine,encoder,backend,_=service
    encoder.block_text='Replacement A'
    encoder.fail_text='Replacement B' if fail else None
    old_cache=encoder.cache
    backend.responses.append([assessment('REDUNDANT',['base' if fail else 'a'])])
    with ThreadPoolExecutor(max_workers=2) as pool:
        replacement=pool.submit(client.put,'/corpus',json={'articles':[
            {'id':'a','text':'Replacement A'},{'id':'b','text':'Replacement B'}]})
        try:
            assert encoder.started.wait(timeout=3)
            query=pool.submit(client.post,'/dedup',json={'text':'Query'})
            assert not backend.called.wait(timeout=.05)
        finally:
            encoder.release.set()
        replace_response=replacement.result(timeout=5)
        assert replace_response.status_code==(503 if fail else 200)
        if not fail:assert replace_response.json()=={'status':'ok','count':2}
        assert query.result(timeout=5).json()=={'is_duplicate':True,'matched_ids':['base' if fail else 'a'],'reason':'Synthetic HTTP integration fixture'}
    assert [a['id'] for a in histories(backend.payloads[-1])]==(['base'] if fail else ['a','b'])
    assert (encoder.cache is old_cache)==fail


def test_startup_uses_supplied_csv_once_and_shutdown_clears_state(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY','synthetic-startup-key')
    encoder=Encoder();engine=Engine(encoder,GroqReasoner(),.45)
    created=[]
    def factory():
        created.append(1)
        return engine
    app=create_app(engine_factory=factory)
    assert not created and not hasattr(app.state,'engine')
    with TestClient(app) as client:
        with DEFAULT_CORPUS.open(encoding='utf-8',newline='') as stream:
            original=list(csv.DictReader(stream))
        assert len(engine.articles)==len(original)==118
        assert [a['versions'][0]['text'] for a in engine.articles]==[a['text'] for a in original]
        assert all(count==1 for count in encoder.encoded.values())
        assert client.get('/openapi.json').status_code==200
        assert client.get('/docs').status_code==200
        assert created==[1]
    assert app.state.engine is None


def test_default_factory_loads_embedding_model_only_during_startup(monkeypatch,tmp_path):
    from news_editor import application
    monkeypatch.setenv('GROQ_API_KEY','synthetic-startup-key')
    monkeypatch.setenv('EMBEDDING_MODEL','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    monkeypatch.setenv('SIMILARITY_THRESHOLD','.45')
    created=[]
    def encoder_factory():
        created.append(Encoder())
        return created[-1]
    monkeypatch.setattr(application,'Embedder',encoder_factory)
    path=tmp_path/'empty.csv';path.write_text('id,text\n',encoding='utf-8')
    app=create_app(corpus_path=path)
    assert created==[]
    with TestClient(app) as client:
        assert len(created)==1
        english='The club has officially appointed its new head coach.'
        client.post('/dedup',json={'text':english})
        client.post('/publish',json={'id':'first','text':english})
        client.put('/corpus',json={'articles':[]})
        assert len(created)==1 and created[0].encoded[english]==1


@pytest.mark.parametrize('kind',['missing','bad_csv','encoding'])
def test_failed_startup_never_exposes_partial_corpus(monkeypatch,tmp_path,kind):
    monkeypatch.setenv('GROQ_API_KEY','synthetic-startup-key')
    encoder=Encoder();engine=Engine(encoder,GroqReasoner(),.45)
    path=tmp_path/'news.csv'
    if kind=='bad_csv':path.write_text('id,text\nbase,\n',encoding='utf-8')
    if kind=='encoding':
        path.write_text('id,text\nbase,Fail\n',encoding='utf-8');encoder.fail_text='Fail'
    app=create_app(engine_factory=lambda:engine,corpus_path=path)
    with pytest.raises(Exception):
        with TestClient(app):pass
    assert not hasattr(app.state,'engine') and engine.articles==[]


def test_model_history_projection_preserves_every_version_without_mutating_provenance():
    text='Full original text with a literal source_id and test_002.\n'+('ñ '*10000)
    published=[{'id':'test_001','versions':[
        {'source_id':'test_001','arrival':1,'text':text,'relationship':'initial'},
        {'source_id':'test_002','arrival':7,'text':'Complete fee update\n','relationship':'accepted_update','targets':['test_001']},
        {'source_id':'another-source','arrival':9,'text':'Later full development','relationship':'accepted_update','targets':['test_001']},
    ]}]
    before=copy.deepcopy(published)
    payload=build_request('Query',published)
    sent=histories(payload)
    expected=copy.deepcopy(before)
    for version in expected[0]['versions']:version.pop('source_id')
    assert sent==expected and published==before
    assert [v['arrival'] for v in sent[0]['versions']]==[1,7,9]
    assert sent[0]['versions'][0]['text']==text  # Source text itself is never rewritten.
    assert payload['messages'][0]['content']==PROMPT
    assert payload['response_format']['json_schema']['strict'] is True
    assert payload['response_format']['json_schema']['schema']['$defs']['Component']['properties']['evidence_ids']['items']['enum']==['test_001']


def test_shared_update_source_is_hidden_but_only_stable_evidence_ids_validate():
    published=[{'id':stable,'versions':[
        {'source_id':stable,'arrival':0,'text':'Original '+stable,'relationship':'initial'},
        {'source_id':'shared-ingestion-id','arrival':2,'text':'Shared update','relationship':'accepted_update','targets':['stable-a','stable-b']},
    ]} for stable in ['stable-a','stable-b']]
    payload=build_request('Query',published)
    assert all('source_id' not in v for a in histories(payload) for v in a['versions'])
    assert all(a['versions'][1]['source_id']=='shared-ingestion-id' for a in published)
    assert payload['response_format']['json_schema']['schema']['$defs']['Component']['properties']['evidence_ids']['items']['enum']==['stable-a','stable-b']
    def raw(ids):
        return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'assessments':[assessment(ids=ids)]})}}]}
    assert validate_response(raw(['stable-a','stable-b']),published).assessments[0].evidence_ids==['stable-a','stable-b']
    with pytest.raises(OperationalError,match='Invalid published evidence IDs'):
        validate_response(raw(['shared-ingestion-id']),published)


def test_signing_update_and_dedup_workflow_keeps_source_ids_internal(service):
    client,engine,encoder,backend,_=service
    signing='Harbor FC have officially announced the signing of Norwegian midfielder Erik Solberg on a four-year contract until 2030.'
    update='Harbor FC have confirmed that Norwegian midfielder Erik Solberg, who signed a contract until 2030, joined the club for a transfer fee of €18 million plus €3 million in performance-related bonuses.'
    backend.responses.extend([
        [assessment('INDEPENDENT_STORY',[])],
        [assessment('REDUNDANT',['test_001'])],
        [assessment('SAME_STORY_NEW_INFORMATION',['test_001'])],
        [assessment('REDUNDANT',['test_001'])],
    ])
    assert client.post('/publish',json={'id':'test_001','text':signing}).json()=={'decision':'publish','matched_ids':[],'reason':'Synthetic HTTP integration fixture'}
    assert client.post('/dedup',json={'text':'Norwegian midfielder Erik Solberg has joined Harbor FC, signing a contract that runs until 2030.'}).json()=={'is_duplicate':True,'matched_ids':['test_001'],'reason':'Synthetic HTTP integration fixture'}
    assert client.post('/publish',json={'id':'test_002','text':update}).json()=={'decision':'update','matched_ids':['test_001'],'reason':'Synthetic HTTP integration fixture'}
    before=snapshot(engine)
    response=client.post('/dedup',json={'text':'Harbor FC paid €18 million for Erik Solberg, with a further €3 million in potential performance bonuses.'})
    assert response.status_code==200 and response.json()=={'is_duplicate':True,'matched_ids':['test_001'],'reason':'Synthetic HTTP integration fixture'}
    assert snapshot(engine)==before
    stored=next(a for a in engine.articles if a['id']=='test_001')
    sent=next(a for a in histories(backend.payloads[-1]) if a['id']=='test_001')
    assert [v['source_id'] for v in stored['versions']]==['test_001','test_002']
    assert [v['text'] for v in sent['versions']]==[signing,update]
    assert [v['arrival'] for v in sent['versions']]==[1,2]
    assert all('source_id' not in v for p in backend.payloads for a in histories(p) for v in a['versions'])
    assert 'test_002' not in backend.payloads[-1]['messages'][1]['content']
    assert encoder.encoded[signing]==encoder.encoded[update]==1
    assert client.post('/publish',json={'id':'test_002','text':update}).json()=={'decision':'skip','matched_ids':['test_001'],'reason':'This source ID and original text were already accepted.'}
    assert snapshot(engine)==before and len(backend.payloads)==4


@pytest.mark.parametrize('upstream_status',[200,400])
def test_invalid_version_id_citation_is_never_repaired_or_accepted(service,upstream_status):
    client,engine,_,backend,_=service
    backend.responses.append([assessment('SAME_STORY_NEW_INFORMATION')])
    assert client.post('/publish',json={'id':'source-update','text':'Accepted new information'}).json()['decision']=='update'
    invalid={'assessments':[assessment('REDUNDANT',['source-update'])]}
    if upstream_status==200:
        backend.responses.append({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(invalid)}}]})
    else:
        backend.responses.append(urllib.error.HTTPError('https://api.groq.com',400,'Bad generation',{},
            io.BytesIO(json.dumps({'error':{'code':'json_validate_failed','failed_generation':json.dumps(invalid)}}).encode())))
    before=snapshot(engine)
    response=client.post('/dedup',json={'text':'Accepted information restated'})
    assert response.status_code==503 and set(response.json())=={'detail'}
    assert snapshot(engine)==before
    assert backend.payloads[-1]['response_format']['json_schema']['schema']['$defs']['Component']['properties']['evidence_ids']['items']['enum']==['base']
    assert engine.articles[0]['versions'][-1]['source_id']=='source-update'


@pytest.mark.parametrize('operation', ['publish', 'dedup'])
@pytest.mark.parametrize('winner,decision,duplicate', [
    ('REDUNDANT','skip',True),
    ('SAME_STORY_NEW_INFORMATION','update',False),
    ('INDEPENDENT_STORY','publish',False),
    ('MATERIAL_CONTRADICTION','skip',False),
])
def test_response_reason_follows_winning_assessments(service,operation,winner,decision,duplicate):
    client,engine,_,backend,sleeps=service
    priority=['REDUNDANT','SAME_STORY_NEW_INFORMATION','INDEPENDENT_STORY','MATERIAL_CONTRADICTION']
    assessments=[dict(assessment(item),reason='Losing reason must not appear.')
                 for item in priority[:priority.index(winner)]]
    assessments += [dict(assessment(winner),reason=' First relevant reason.\n'),
                    dict(assessment(winner),reason='First relevant reason.'),
                    dict(assessment(winner),reason='Second relevant reason.')]
    backend.responses.append(assessments)
    before=snapshot(engine)
    body={'text':'A synthetic multi-component article'}
    if operation=='publish':body['id']='incoming'
    response=client.post('/'+operation,json=body)
    assert response.status_code==200
    expected='First relevant reason. Second relevant reason.'
    if winner=='MATERIAL_CONTRADICTION':
        expected='Material contradiction detected; the claims require review: '+expected
    assert response.json()['reason']==expected
    if operation=='publish':
        assert response.json()['decision']==decision
        assert response.json()['matched_ids']==([] if decision=='publish' else ['base'])
    else:
        assert response.json()['is_duplicate']==duplicate
        assert response.json()['matched_ids']==(['base'] if duplicate else [])
        assert snapshot(engine)==before
    assert len(backend.payloads)==1 and sleeps==[]
    payload=backend.payloads[0]
    assert payload['messages'][0]['content']==PROMPT
    assert set(payload['response_format']['json_schema']['schema']['properties'])=={'assessments'}
    assert set(payload['response_format']['json_schema']['schema']['$defs']['Component']['properties'])=={'relationship','evidence_ids','reason'}


def test_long_response_reason_is_bounded_without_changing_full_analysis(service):
    client,engine,_,backend,_=service
    full='The fee conflicts with the accepted account. '*40
    backend.responses.append([dict(assessment('MATERIAL_CONTRADICTION'),reason=full)])
    response=client.post('/publish',json={'id':'conflict','text':'Conflicting fee'})
    assert response.status_code==200
    assert len(response.json()['reason'])<=600 and response.json()['reason'].endswith('...')
    queued=next(iter(engine.review_queue.values()))
    assert queued['analysis']['assessments'][0]['reason']==full
    assert len(backend.payloads)==1


def test_whitespace_model_reason_has_nonblank_system_fallback(service):
    client,engine,_,backend,_=service
    backend.responses.append([dict(assessment(),reason=' \n\t')])
    before=snapshot(engine)
    response=client.post('/dedup',json={'text':'A repeated story'})
    assert response.status_code==200
    assert response.json()['reason']=='The material information is already covered by accepted articles.'
    assert snapshot(engine)==before


def test_openapi_exposes_reason_only_on_editorial_responses(service):
    client,*_=service
    schemas=client.get('/openapi.json').json()['components']['schemas']
    for name in ('DedupResponse','PublishResponse'):
        assert 'reason' in schemas[name]['required']
        assert schemas[name]['properties']['reason']['type']=='string'
    assert 'reason' not in schemas['CorpusResponse']['properties']
