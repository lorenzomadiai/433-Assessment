"""HTTP contracts over the existing editorial engine; no semantic decisions here."""
from collections.abc import Callable
from contextlib import asynccontextmanager
import csv
import logging
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, model_validator

from .application import create_engine
from .editorial import Engine, OperationalError
from .text_normalization import EmptyEditorialText
from .transfers import TransferFeed, TransferHub

logger = logging.getLogger(__name__)
DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / 'data' / 'news.csv'


def nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError('Must contain non-whitespace characters')
    return value  # Validate without rewriting source IDs or article text.


NonBlank = Annotated[str, AfterValidator(nonblank)]


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class DedupRequest(Contract):
    text: NonBlank


class ArticleRequest(DedupRequest):
    id: NonBlank


class CorpusRequest(Contract):
    articles: list[ArticleRequest]

    @model_validator(mode='after')
    def unique_ids(self):
        ids = [article.id for article in self.articles]
        if len(set(ids)) != len(ids):
            raise ValueError('Corpus article IDs must be unique')
        return self


class DedupResponse(Contract):
    is_duplicate: bool
    matched_ids: list[str]
    reason: NonBlank


class PublishResponse(Contract):
    decision: Literal['publish', 'update', 'skip']
    matched_ids: list[str]
    reason: NonBlank


class CorpusResponse(Contract):
    status: Literal['ok']
    count: int


def get_engine(request: Request) -> Engine:
    engine = getattr(request.app.state, 'engine', None)
    if engine is None:
        raise HTTPException(503, detail='The editorial engine is not initialized')
    return engine


SharedEngine = Annotated[Engine, Depends(get_engine)]


def invoke(operation: str, function: Callable, *args):
    """Keep runtime failures outside the successful editorial response contracts."""
    try:
        return function(*args)
    except Exception as exc:
        if isinstance(exc, EmptyEditorialText):
            raise HTTPException(422, detail='Article has no textual content after presentation normalization') from None
        # Engine retains this check for all callers, not just HTTP clients.
        if operation == 'publish' and isinstance(exc, ValueError) and exc.args == ('Source ID reused with different text',):
            raise HTTPException(409, detail='Article ID already belongs to different source text') from None
        # OperationalError messages are generated/sanitized by our Groq client;
        # they contain status/type/check failures, never provider bodies or text.
        # Unexpected exceptions remain type-only: their messages may be sensitive.
        if isinstance(exc, OperationalError):
            logger.error('Editorial operation %s failed (%s): %s', operation, type(exc).__name__, str(exc))
        else:
            logger.error('Editorial operation %s failed (%s)', operation, type(exc).__name__)
        raise HTTPException(503, detail='Editorial processing is unavailable; no editorial decision was produced') from None


def create_app(*, engine_factory: Callable[[], Engine] | None = None,
               corpus_path: Path | None = None) -> FastAPI:
    """Factory arguments support isolated tests; production uses the Groq engine."""
    factory = engine_factory or create_engine
    path = corpus_path if corpus_path is not None else DEFAULT_CORPUS

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # No model loads or corpus state are created at module import time.
        try:
            transfer_limit=int(os.getenv('TRANSFER_ARTICLE_LIMIT','20'))
            if transfer_limit < 0:
                raise ValueError
        except ValueError:
            raise OperationalError('TRANSFER_ARTICLE_LIMIT must be a nonnegative integer (0 means full corpus)') from None
        engine = factory()
        with path.open(encoding='utf-8', newline='') as stream:
            corpus = CorpusRequest(articles=list(csv.DictReader(stream)))
        engine.replace([article.model_dump() for article in corpus.articles])
        # Publish state only after the complete initial corpus has encoded.
        app.state.engine = engine
        app.state.transfer_hub = TransferHub(engine,article_limit=transfer_limit or None)
        try:
            yield
        finally:
            app.state.engine = None
            app.state.transfer_hub = None

    app = FastAPI(title='Football News Editorial API', version='1.0.0', lifespan=lifespan)

    @app.get('/transfers', response_model=TransferFeed, summary='List transfer-news article IDs',
             description='Return stable IDs of transfer-related accepted articles. Demo default: 20 most recently accepted or updated articles, including complete histories; initial ties use corpus order. Results are cached by text. TRANSFER_ARTICLE_LIMIT=0 enables the full corpus. No player, club or status filters. Classification failures return 503 without partial results.')
    def transfers(request: Request, engine: SharedEngine):
        if request.query_params:
            raise HTTPException(422,detail='This endpoint does not accept query parameters')
        try:
            return request.app.state.transfer_hub.get()
        except Exception as exc:
            if isinstance(exc, OperationalError):
                # As for mandatory endpoints, these messages are generated by
                # our client/validators, without source text or provider bodies.
                logger.error('Transfer feature unavailable (%s): %s',type(exc).__name__,str(exc))
            else:
                logger.error('Transfer feature unavailable (%s)',type(exc).__name__)
            raise HTTPException(503,detail='Transfer classification unavailable; no complete article list was produced') from None

    @app.post('/dedup', response_model=DedupResponse)
    def dedup(payload: DedupRequest, engine: SharedEngine):
        return invoke('dedup', engine.dedup, payload.text)

    @app.post('/publish', response_model=PublishResponse)
    def publish(payload: ArticleRequest, engine: SharedEngine):
        return invoke('publish', engine.publish, payload.model_dump())

    @app.put('/corpus', response_model=CorpusResponse)
    def replace_corpus(payload: CorpusRequest, engine: SharedEngine):
        articles = [article.model_dump() for article in payload.articles]
        invoke('corpus', engine.replace, articles)
        return {'status': 'ok', 'count': len(articles)}

    return app


app = create_app()
