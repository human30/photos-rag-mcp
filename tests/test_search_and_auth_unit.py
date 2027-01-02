"""Offline tests for search-mode handling, sparse fallback, and REST audit identity."""
from __future__ import annotations

import array
import asyncio
import contextlib
import hashlib
import logging
import pathlib
import sys
import tomllib

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import photos_rag_common  # noqa: E402
import server  # noqa: E402

UUID = "AAAAAAAA-1111-4111-8111-AAAAAAAAAAAA"
QVEC = array.array("f", [1.0] + [0.0] * (server.EMBED_DIM - 1))
VECTOR_BRANCHES = {
    "hybrid": ["txt_emb", "img_emb"],
    "dense": ["txt_emb", "img_emb"],
    "vector": ["txt_emb", "img_emb"],
    "vector_txt": ["txt_emb"],
    "vector_img": ["img_emb"],
}


class FakePool:
    """Serves as pool, connection, and cursor; returns one matching asset for every branch."""

    def __init__(self) -> None:
        self.sql: list[str] = []

    @contextlib.contextmanager
    def acquire(self):
        yield self

    cursor = acquire

    def setinputsizes(self, **kwargs: object) -> None:
        return None

    def execute(self, sql: str, binds: object = None, **kwargs: object) -> None:
        self.sql.append(sql)

    def fetchall(self) -> list[tuple]:
        if "SCORE(1)" in self.sql[-1] or "VECTOR_DISTANCE" in self.sql[-1]:
            return [(UUID, 0.5)]
        return [(UUID, "photo") + (None,) * 15]


class FakeEmbedder:
    def __init__(self, vec=None, warn: str | None = None) -> None:
        self.result = (vec, warn)
        self.calls = 0

    async def embed(self, text: str):
        self.calls += 1
        return self.result


@pytest.fixture
def backend(monkeypatch):
    def install(embedder: FakeEmbedder, text_index: bool = True) -> FakeEmbedder:
        db = object.__new__(server.PhotosDB)
        db.pool = FakePool()
        db.refresh_indexes = lambda force=False: server.IndexState(text_index=text_index)
        monkeypatch.setattr(server.STATE, "db", db)
        monkeypatch.setattr(server.STATE, "thumbs", object())
        monkeypatch.setattr(server.STATE, "embedder", embedder)
        return embedder

    return install


def _search(**kwargs):
    return asyncio.run(server._exec_search(query="부산 바다", **kwargs))


@pytest.mark.parametrize("mode", server.SEARCH_MODES)
def test_modes_with_embedding_available(backend, mode) -> None:
    emb = backend(FakeEmbedder(QVEC))
    res = _search(mode=mode)
    expected = list(VECTOR_BRANCHES.get(mode, []))
    if mode in ("hybrid", "text", "sparse"):
        expected.insert(0, "text")
    assert res["branches_used"] == expected
    assert res["degraded"] is False and res["warnings"] == [] and res["count"] == 1
    assert emb.calls == (0 if mode in server.SPARSE_MODES else 1)


@pytest.mark.parametrize("mode", list(VECTOR_BRANCHES))
def test_vector_modes_fall_back_to_sparse(backend, mode) -> None:
    backend(FakeEmbedder(None, "embed_timeout"))
    res = _search(mode=mode)
    assert res["branches_used"] == ["text"]
    assert res["retrieval_mode"] == "sparse_only"
    assert res["degraded"] is True and res["count"] == 1
    assert res["warnings"][0] == "embed_timeout"
    assert ("vector_unavailable_sparse_fallback" in res["warnings"]) == (mode != "hybrid")


def test_fallback_reports_missing_text_index(backend) -> None:
    backend(FakeEmbedder(None, "gemini_unconfigured"), text_index=False)
    res = _search(mode="dense")
    assert res["count"] == 0 and res["degraded"] is True
    assert "text_index_unavailable" in res["warnings"]


@pytest.mark.parametrize("mode", server.SEARCH_MODES)
def test_blank_query_browses_without_embedding(backend, mode) -> None:
    emb = backend(FakeEmbedder(QVEC))
    res = asyncio.run(server._exec_search(query="  ", mode=mode))
    assert res["branches_used"] == ["filter_only"] and emb.calls == 0


def test_mode_normalization() -> None:
    assert server.normalize_search_mode(" Vector_TXT ") == "vector_txt"
    assert server.normalize_search_mode(None) == server.normalize_search_mode(" ") == "hybrid"
    with pytest.raises(ValueError, match="Unsupported mode"):
        server.normalize_search_mode("bogus")


@pytest.fixture
def rest_app(monkeypatch):
    for key in ("DB_USER", "DB_PASSWORD", "DSN", "WALLET_DIR", "WALLET_PASSWORD", "API_TOKEN"):
        monkeypatch.setenv(f"PHOTOS_RAG_{key}", "unused")
    monkeypatch.setenv("PHOTOS_RAG_PORT", "28300")
    verifiers = {p: hashlib.sha256(f"tok-{p}".encode()).hexdigest() for p in ("alpha", "beta")}
    monkeypatch.setattr(server.STATE, "token_verifiers", verifiers)
    return server.create_app()[0]


def _get(app, *requests: tuple[str, dict[str, str]]) -> list[httpx.Response]:
    async def run():
        transport = httpx.ASGITransport(app=app)  # does not run lifespan, so no DB is opened
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            return await asyncio.gather(*[client.get(u, headers=h) for u, h in requests])

    return asyncio.run(run())


def _auth(principal: str) -> dict[str, str]:
    return {"Authorization": f"Bearer tok-{principal}"}


def test_unsupported_mode_never_reaches_embedder(backend, rest_app) -> None:
    emb = backend(FakeEmbedder(QVEC))
    (resp,) = _get(rest_app, ("/v1/photos/search?q=sea&mode=bogus", _auth("alpha")))
    assert resp.status_code == 400
    assert "Unsupported mode" in resp.json()["detail"]["message"]
    with pytest.raises(ToolError, match="HTTP 400: Unsupported mode"):
        asyncio.run(
            server.mcp_server._tool_manager.get_tool("photo_search").fn(query="sea", mode="bogus")
        )
    assert emb.calls == 0


def test_rest_audit_log_records_principal(backend, rest_app, caplog) -> None:
    backend(FakeEmbedder(QVEC))
    url = "/v1/photos/search?q=sea"
    with caplog.at_level(logging.INFO, logger="photos-rag-mcp"):
        responses = _get(
            rest_app, (url, _auth("alpha")), (url, _auth("beta")), (url, _auth("wrong")), (url, {})
        )
    assert [r.status_code for r in responses] == [200, 200, 401, 401]
    audited = sorted(
        (m.split("principal=")[1].split()[0], m.split("status=")[1].split()[0])
        for m in caplog.messages
        if m.startswith("audit ")
    )
    assert audited == [("alpha", "200"), ("anonymous", "401"), ("anonymous", "401"), ("beta", "200")]


def test_version_matches_pyproject() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == photos_rag_common.__version__
