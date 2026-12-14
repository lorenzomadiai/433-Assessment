"""Download and validate the pinned embedding snapshot before serving requests."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
REQUIRED_FILES = (
    'config.json', 'config_sentence_transformers.json', 'modules.json',
    'sentence_bert_config.json', 'special_tokens_map.json', 'tokenizer.json',
    'tokenizer_config.json', 'model.safetensors', '1_Pooling/config.json',
)


class ModelSetupError(RuntimeError):
    pass


def validate_snapshot(snapshot):
    snapshot = Path(snapshot)
    missing = [name for name in REQUIRED_FILES
               if not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0]
    if missing:
        raise ModelSetupError(
            'Embedding model cache is incomplete. Missing or empty files: '
            + ', '.join(missing)
            + '. Use a short HF_HOME path and run python -m news_editor.model_setup --force.'
        )
    return snapshot


def cached_snapshot():
    try:
        snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                     allow_patterns=list(REQUIRED_FILES))
    except LocalEntryNotFoundError:
        raise ModelSetupError(
            'Pinned embedding model cache is missing or incomplete. Use a short HF_HOME path '
            'and run python -m news_editor.model_setup --force.'
        ) from None
    return validate_snapshot(snapshot)


def main():
    parser = argparse.ArgumentParser(description='Prepare the pinned MiniLM model cache.')
    parser.add_argument('--force', action='store_true', help='Redownload files to repair an incomplete cache.')
    args = parser.parse_args()
    snapshot = snapshot_download(MODEL, revision=REVISION,
                                 allow_patterns=list(REQUIRED_FILES), force_download=args.force)
    validate_snapshot(snapshot)
    print('Embedding model ready: ' + str(snapshot))


if __name__ == '__main__':
    main()
