"""Offline unit tests for photos-rag-mcp (no Oracle ADB or network required)."""
from __future__ import annotations

import asyncio
import hashlib
import io
import math
import pathlib
import sqlite3
import sys
import threading

import httpx
import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import server  # noqa: E402


def _make_synthetic_thumbs_db(tmp_path: pathlib.Path, uuids: list[str]) -> pathlib.Path:
    db_path = tmp_path / "thumbs_test.sqlite"
    con = sqlite3.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE thumbs (
            uuid TEXT PRIMARY KEY,
            webp BLOB NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            bytes INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            source_tier TEXT NOT NULL
        )
        """
    )
    colors = [(220, 80, 60), (60, 160, 220), (90, 200, 110), (200, 180, 60)]
    for i, u in enumerate(uuids):
        img = Image.new("RGB", (320, 240), colors[i % len(colors)])
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=80)
        blob = buf.getvalue()
        con.execute(
            "INSERT INTO thumbs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (u, blob, 320, 240, len(blob), hashlib.sha256(blob).hexdigest(), "synthetic"),
        )
    con.commit()
    con.close()
    return db_path


def test_normalize_uuid() -> None:
    valid = "123e4567-e89b-12d3-a456-426614174000"
    assert server._normalize_uuid(valid) == valid.upper()
    assert server._normalize_uuid(f"  {valid.upper()}  ") == valid.upper()
    assert server._normalize_uuid("not-a-uuid") is None
    assert server._normalize_uuid("../etc/passwd") is None
    assert server._normalize_uuid("") is None
    assert server._normalize_uuid(None) is None


def test_verify_bearer_constant_time() -> None:
    old = server.STATE.token_verifiers
    tok_a_hash = hashlib.sha256(b"tok-ok").hexdigest()
    server.STATE.token_verifiers = {
        "alpha": f"{tok_a_hash}",
        "beta": hashlib.sha256(b"tok-beta").hexdigest(),
    }
    try:
        assert server._verify_bearer("Bearer tok-ok") is True
        assert server._verify_bearer_principal("Bearer tok-ok") == "alpha"
        assert server._verify_bearer_principal("Bearer tok-beta") == "beta"
        assert server._verify_bearer("Bearer tok-bad") is False
        assert server._verify_bearer("Basic dXNlcjpwYXNz") is False
        assert server._verify_bearer("Bearer ") is False
        assert server._verify_bearer(None) is False
        server.STATE.token_verifiers = {}
        assert server._verify_bearer("Bearer tok-ok") is False
    finally:
        server.STATE.token_verifiers = old


def test_load_token_verifiers_and_duplicate_auth_header(tmp_path: pathlib.Path) -> None:
    tok_file = tmp_path / "tokens.json"
    raw_hex = hashlib.sha256(b"p1-val").hexdigest()
    tok_file.write_text(
        f'{{"client-a": "sha256:{raw_hex}", "client-b": "p2-val"}}',
        encoding="utf-8",
    )
    verifiers = server._load_token_verifiers({"PHOTOS_RAG_TOKENS_FILE": str(tok_file)})
    assert verifiers["client-a"] == raw_hex
    assert verifiers["client-b"] == hashlib.sha256(b"p2-val").hexdigest()

    called = {"count": 0}

    async def dummy_target(scope, receive, send):
        called["count"] += 1

    old = server.STATE.token_verifiers
    server.STATE.token_verifiers = verifiers
    try:
        mw = server.McpBearerAuthASGI(dummy_target)
        statuses: list[int] = []

        async def _run_case(headers):
            statuses.clear()

            async def send(msg):
                if msg.get("type") == "http.response.start":
                    statuses.append(msg["status"])

            async def recv():
                return {"type": "http.request", "body": b""}

            await mw({"type": "http", "headers": headers}, recv, send)
            return list(statuses)

        # Duplicate Authorization header MUST return 401
        res_dup = asyncio.run(
            _run_case(
                [
                    (b"authorization", b"Bearer p1-val"),
                    (b"authorization", b"Bearer p2-val"),
                ]
            )
        )
        assert res_dup == [401]
        assert called["count"] == 0

        # Single valid Authorization header passes through
        res_ok = asyncio.run(_run_case([(b"authorization", b"Bearer p1-val")]))
        assert res_ok == []
        assert called["count"] == 1
    finally:
        server.STATE.token_verifiers = old


def test_build_oracle_text_query_sanitizes() -> None:
    q = server.build_oracle_text_query("태국 사원 {AND} travel\\2021")
    assert q is not None
    assert "{" in q and "}" in q
    assert "\\" not in q
    assert "AND" not in [part.strip(" {}") for part in q.split(",")]
    assert server.build_oracle_text_query("   ") is None
    assert server.build_oracle_text_query("and or not") is None
    # Single-char Korean & >64-char token edge cases
    assert server.build_oracle_text_query("꽃 바다") == "{꽃} , {바다}"
    assert server.build_oracle_text_query("산 여행") == "{산} , {여행}"
    assert server.build_oracle_text_query("꽃 --") == "{꽃}"
    assert server.build_oracle_text_query("a" * 130) is None
    assert server.build_oracle_text_query("가" * 130) is None


def test_extract_gentle_hints() -> None:
    yr, mt, hints = server.extract_gentle_hints(
        "2024년 부산 영상만 찾아줘",
        year=None,
        year_min=None,
        year_max=None,
        media_type=None,
    )
    assert yr == 2024
    assert mt == "video"
    assert hints == {"year": 2024, "media_type": "video"}

    yr2, mt2, hints2 = server.extract_gentle_hints(
        "2024년 사진만",
        year=2023,
        year_min=None,
        year_max=None,
        media_type=None,
    )
    assert yr2 == 2023
    assert mt2 == "photo"
    assert hints2 == {"media_type": "photo"}


def test_normalize_vector_guards_zero_and_bad_dims() -> None:
    zero = np.zeros(server.EMBED_DIM, dtype=np.float32)
    assert server._normalize_vector(zero) is None

    nan_vec = np.ones(server.EMBED_DIM, dtype=np.float32)
    nan_vec[0] = float("nan")
    assert server._normalize_vector(nan_vec) is None

    wrong_dim = np.ones(128, dtype=np.float32)
    assert server._normalize_vector(wrong_dim) is None

    valid = np.full(server.EMBED_DIM, 2.0, dtype=np.float32)
    out = server._normalize_vector(valid)
    assert out is not None
    assert len(out) == server.EMBED_DIM
    norm = float(np.linalg.norm(np.asarray(out, dtype=np.float32)))
    assert math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)

    # float64 norm avoids overflow on huge finite float32 elements
    huge = np.zeros(server.EMBED_DIM, dtype=np.float32)
    huge[0] = np.float32(1e20)
    out_huge = server._normalize_vector(huge)
    assert out_huge is not None
    assert math.isclose(out_huge[0], 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_compute_allowed_hosts_and_thumb_url(monkeypatch) -> None:
    hosts = server._compute_allowed_hosts(
        28300,
        allowed_hosts_env="custom.example.org:28300, photos.example.net ",
        public_base="https://photos.example.com/photos-rag",
    )
    assert "127.0.0.1:28300" in hosts
    assert "localhost:28300" in hosts
    assert "[::1]:28300" in hosts
    assert "custom.example.org:28300" in hosts
    assert "photos.example.net" in hosts
    assert "photos.example.com" in hosts
    assert "photos.example.com:443" in hosts
    assert len(hosts) == len({h.lower() for h in hosts})

    monkeypatch.delenv("PHOTOS_RAG_PUBLIC_BASE", raising=False)
    assert server._thumb_url("ABC") == "/v1/photos/thumb/ABC"
    monkeypatch.setenv("PHOTOS_RAG_PUBLIC_BASE", "https://photos.example.com/photos-rag/")
    assert server._thumb_url("ABC") == "https://photos.example.com/photos-rag/v1/photos/thumb/ABC"


def test_gdrive_urls() -> None:
    dl, view = server._gdrive_urls("1AbCdEfGhIjKlMnOp")
    assert dl == "https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOp"
    assert view == "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view"
    assert server._gdrive_urls("bad/id") == (None, None)
    assert server._gdrive_urls(None) == (None, None)


def test_thumbs_store_render_and_contact_sheet(tmp_path: pathlib.Path) -> None:
    uuids = [
        "11111111-1111-1111-1111-111111111111",
        "22222222-2222-2222-2222-222222222222",
        "33333333-3333-3333-3333-333333333333",
        "44444444-4444-4444-4444-444444444444",
    ]
    db_path = _make_synthetic_thumbs_db(tmp_path, uuids)
    store = server.ThumbsStore(str(db_path))
    try:
        assert store.count() == 4
        webp_data, webp_mime, _ = store.render_thumb(uuids[0], fmt="webp")
        assert webp_mime == "image/webp" and webp_data[:4] == b"RIFF"

        jpg_data, jpg_mime, _ = store.render_thumb(uuids[0], fmt="jpeg", max_side=160)
        assert jpg_mime == "image/jpeg" and jpg_data[:2] == b"\xff\xd8"
        with Image.open(io.BytesIO(jpg_data)) as im:
            assert max(im.size) <= 160

        png_data, png_mime, _ = store.render_thumb(uuids[0], fmt="png", max_side=120)
        assert png_mime == "image/png" and png_data[:8] == b"\x89PNG\r\n\x1a\n"

        items = [
            {"uuid": u, "orig_date": f"2025-0{i+1}-01T12:00:00+09:00", "caption_ko": f"sample {i+1}"}
            for i, u in enumerate(uuids)
        ]
        sheet_bytes, legend = store.render_contact_sheet(items, cols=2, tile_size=256, labels=True)
        assert sheet_bytes[:2] == b"\xff\xd8"
        assert len(legend) == 4
        assert legend[0]["index"] == 1 and legend[0]["uuid"] == uuids[0]
        with Image.open(io.BytesIO(sheet_bytes)) as sheet_img:
            assert sheet_img.format == "JPEG"
            assert sheet_img.size[0] > 500 and sheet_img.size[1] > 500
    finally:
        store.close()


def test_thumbs_store_cross_thread_close(tmp_path: pathlib.Path) -> None:
    uuids = ["11111111-1111-1111-1111-111111111111"]
    db_path = _make_synthetic_thumbs_db(tmp_path, uuids)
    store = server.ThumbsStore(str(db_path))
    worker_result: list[int] = []

    def _worker() -> None:
        worker_result.append(store.count())

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=5)
    assert worker_result == [1]
    assert len(store._conns) == 1
    # Closing from main thread must succeed cleanly without ProgrammingError
    store.close()
    assert len(store._conns) == 0


def test_query_embedder_single_flight() -> None:
    async def _run() -> None:
        emb = server.QueryEmbedder("dummy-test-val")
        calls = {"n": 0}
        vec_vals = [1.0] + [0.0] * (server.EMBED_DIM - 1)

        async def _fake_stream(method, url, headers=None, json=None):
            raise AssertionError("stream should be patched via context manager")

        class _FakeResp:
            status_code = 200

            async def __aenter__(self):
                calls["n"] += 1
                await asyncio.sleep(0.05)
                return self

            async def __aexit__(self, *args):
                return False

            async def aiter_bytes(self):
                import json as _json

                yield _json.dumps({"embedding": {"values": vec_vals}}).encode("utf-8")

        emb._client.stream = lambda *a, **kw: _FakeResp()  # type: ignore[method-assign]
        try:
            results = await asyncio.gather(*[emb.embed("same query") for _ in range(10)])
        finally:
            await emb.close()
        assert calls["n"] == 1
        assert all(vec is not None and warn is None for vec, warn in results)

    asyncio.run(_run())
