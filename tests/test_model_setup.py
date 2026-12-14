"""Incomplete caches must fail before tokenizer/model fallback is possible."""
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from news_editor import model_setup
from news_editor.model_setup import ModelSetupError, REQUIRED_FILES, validate_snapshot


def complete_files(root):
    for name in REQUIRED_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fixture')
    return root


@pytest.mark.parametrize('missing', REQUIRED_FILES)
def test_missing_required_model_file_is_reported(tmp_path, missing):
    complete_files(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(ModelSetupError, match='incomplete') as failure:
        validate_snapshot(tmp_path)
    assert missing in str(failure.value)
    assert 'model_setup --force' in str(failure.value)


def test_empty_file_is_not_accepted(tmp_path):
    complete_files(tmp_path)
    (tmp_path / 'tokenizer.json').write_bytes(b'')
    with pytest.raises(ModelSetupError, match='tokenizer.json'):
        validate_snapshot(tmp_path)


def test_incomplete_cache_fails_before_loading_model(tmp_path, monkeypatch):
    from news_editor import retrieval
    complete_files(tmp_path)
    (tmp_path / 'tokenizer.json').unlink()
    def cached(*args, **kwargs):
        assert kwargs['local_files_only'] is True
        assert kwargs['allow_patterns'] == list(REQUIRED_FILES)
        return str(tmp_path)
    monkeypatch.setattr(model_setup, 'snapshot_download', cached)
    monkeypatch.setattr(retrieval, 'SentenceTransformer', lambda *a, **k: pytest.fail('Must not load incomplete snapshot'))
    with pytest.raises(ModelSetupError, match='tokenizer.json'):
        retrieval.Embedder()


def test_missing_snapshot_has_setup_instructions(monkeypatch):
    def absent(*args, **kwargs):
        assert kwargs['local_files_only'] is True
        assert kwargs['allow_patterns'] == list(REQUIRED_FILES)
        raise LocalEntryNotFoundError('Not cached')
    monkeypatch.setattr(model_setup, 'snapshot_download', absent)
    with pytest.raises(ModelSetupError, match='model_setup --force'):
        model_setup.cached_snapshot()


@pytest.mark.parametrize('length,dimension', [(512, 384), (128, 768)])
def test_unexpected_model_configuration_is_rejected(tmp_path, monkeypatch, length, dimension):
    from news_editor import retrieval
    complete_files(tmp_path)
    monkeypatch.setattr(model_setup, 'snapshot_download', lambda *a, **k: str(tmp_path))
    class Model:
        max_seq_length = length
        def get_sentence_embedding_dimension(self):return dimension
    monkeypatch.setattr(retrieval, 'SentenceTransformer', lambda *a, **k: Model())
    with pytest.raises(ModelSetupError, match='configuration differs'):
        retrieval.Embedder()


@pytest.mark.parametrize('force', [False, True])
def test_setup_downloads_pinned_required_files_and_validates(tmp_path, monkeypatch, force):
    complete_files(tmp_path)
    calls = []
    def download(*args, **kwargs):
        calls.append((args, kwargs))
        return str(tmp_path)
    monkeypatch.setattr(model_setup, 'snapshot_download', download)
    monkeypatch.setattr('sys.argv', ['model_setup'] + (['--force'] if force else []))
    model_setup.main()
    assert calls == [((model_setup.MODEL,), {'revision': model_setup.REVISION,
                     'allow_patterns': list(REQUIRED_FILES), 'force_download': force})]
