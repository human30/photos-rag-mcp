#!/usr/bin/env python3
"""Zero-PHI Fail-Closed FastAPI + Streamable HTTP MCP daemon for photos-rag-mcp."""
from __future__ import annotations

import array
import asyncio
import base64
import collections
import contextvars
import datetime
import faulthandler
import hashlib
import hmac
import io
import json
import logging
import math
import os
import pathlib
import re
import signal
import socket
import sqlite3
import sys
import threading
import time
import urllib.parse
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import oracledb
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from mcp import types as mcp_types
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from PIL import Image, ImageDraw, ImageFont, ImageOps

from photos_rag_common import __version__
from photos_rag_common import normalize_uuid as _normalize_uuid

# Return CLOB columns directly as Python str instead of LOB locators.
oracledb.defaults.fetch_lobs = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("photos-rag-mcp")

# Reserved / operator words that can break Oracle Text CONTAINS syntax.
CTX_RESERVED = frozenset(
    {
        "and",
        "or",
        "not",
        "near",
        "minus",
        "accum",
        "equiv",
        "within",
        "about",
        "bt",
        "nt",
        "rt",
        "pt",
        "tt",
        "syn",
        "md",
        "sdata",
        "mdata",
        "fuzzy",
        "soundex",
        "definescore",
        "definemerge",
        "sqe",
        "transform",
        "weight",
    }
)
TEXT_INDEX_NAME = "IDX_PHOTO_ASSET_SEARCH_DOC"
TXT_IVF_INDEX_NAME = "IDX_PHOTO_VECTOR_TXT_IVF"
IMG_IVF_INDEX_NAME = "IDX_PHOTO_VECTOR_IMG_IVF"

GEMINI_EMBED_MODEL = "gemini-embedding-2"
GEMINI_EMBED_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_EMBED_MODEL}:embedContent"
)
EMBED_DIM = 1536
EMBED_TIMEOUT_S = 2.5
EMBED_CACHE_MAX = 512
RRF_K = 60.0
CAND_LIMIT = 60
INDEX_TTL_S = 60.0
STATS_TTL_S = 60.0
THUMBS_COUNT_TTL_S = 300.0
DEFAULT_PUBLIC_BASE = ""
SPARSE_MODES = ("text", "sparse")
SEARCH_MODES = ("hybrid", *SPARSE_MODES, "dense", "vector", "vector_txt", "vector_img")

FONT_CANDIDATES = (
    "/usr/share/fonts/google-noto-vf/NotoSansMono[wght].ttf",
    "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
    "/usr/share/fonts/redhat-vf/RedHatMono[wght].ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
)

COMPACT_COLS = (
    "a.uuid, a.media_type, a.orig_date, a.width, a.height, a.duration_sec, "
    "a.is_favorite, a.place_name, a.admin_region, a.albums_json, "
    "a.people_text, a.cats_text, a.caption_ko, a.keywords_text, "
    "a.quality_score, a.top500_rank, a.gdrive_orig_id"
)

FULL_COLS = (
    "a.uuid, a.media_type, a.orig_filename, a.orig_date, a.orig_year, a.orig_month, "
    "a.width, a.height, a.duration_sec, a.is_favorite, a.lat, a.lon, "
    "a.place_name, a.admin_region, a.albums_json, a.people_text, a.cats_text, "
    "a.caption_ko, a.keywords_text, a.scene, a.mood, a.season, "
    "a.ocr_text, a.transcript_text, a.audio_events_text, "
    "a.quality_score, a.top500_rank, a.year_best_rank, "
    "a.gdrive_orig_id, a.gdrive_thumb_pack_id, a.thumb_sha256, a.updated_at"
)


def normalize_search_mode(raw: str | None) -> str:
    """Canonicalize a REST/MCP search mode; blank means hybrid, unknown raises ValueError."""
    mode = (raw or "").strip().lower() or "hybrid"
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unsupported mode; use one of: {', '.join(SEARCH_MODES)}")
    return mode


def _parse_albums(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if x is not None and str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if x is not None and str(x).strip()]
        except Exception:
            pass
        return [p.strip() for p in s.split(",") if p.strip()]
    return []


def _escape_like(val: str) -> str:
    return val.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _gdrive_urls(gid: str | None) -> tuple[str | None, str | None]:
    if not gid:
        return None, None
    s = str(gid).strip()
    if not s or not re.match(r"^[A-Za-z0-9_-]{8,128}$", s):
        return None, None
    return (
        f"https://drive.google.com/uc?export=download&id={s}",
        f"https://drive.google.com/file/d/{s}/view",
    )


def _public_base() -> str:
    return os.environ.get("PHOTOS_RAG_PUBLIC_BASE", DEFAULT_PUBLIC_BASE).strip().rstrip("/")


def _thumb_url(uuid_val: str) -> str:
    base = _public_base()
    if base:
        return f"{base}/v1/photos/thumb/{uuid_val}"
    return f"/v1/photos/thumb/{uuid_val}"


def _compact_row_to_dict(
    row: tuple[Any, ...],
    *,
    score: float | None = None,
    matched_branches: list[str] | None = None,
    distances: dict[str, float] | None = None,
) -> dict[str, Any]:
    (
        uuid_val,
        media_type,
        orig_date,
        width,
        height,
        duration_sec,
        is_favorite,
        place_name,
        admin_region,
        albums_json,
        people_text,
        cats_text,
        caption_ko,
        keywords_text,
        quality_score,
        top500_rank,
        gdrive_orig_id,
    ) = row
    dl_url, view_url = _gdrive_urls(gdrive_orig_id)
    item: dict[str, Any] = {
        "uuid": uuid_val,
        "score": round(float(score), 6) if score is not None else None,
        "matched_branches": matched_branches or [],
        "orig_date": orig_date,
        "media_type": media_type,
        "width": int(width) if width is not None else None,
        "height": int(height) if height is not None else None,
        "duration_sec": float(duration_sec) if duration_sec is not None else None,
        "is_favorite": bool(is_favorite),
        "place_name": place_name,
        "admin_region": admin_region,
        "albums": _parse_albums(albums_json),
        "people_text": people_text,
        "cats_text": cats_text,
        "caption_ko": caption_ko,
        "keywords_text": keywords_text,
        "quality_score": round(float(quality_score), 5) if quality_score is not None else None,
        "top500_rank": int(top500_rank) if top500_rank is not None else None,
        "gdrive_orig_id": gdrive_orig_id,
        "gdrive_orig_url": dl_url,
        "gdrive_view_url": view_url,
        "thumb_url": _thumb_url(uuid_val),
    }
    if distances:
        item["distances"] = {k: round(float(v), 5) for k, v in distances.items()}
    return item


def _full_row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    (
        uuid_val,
        media_type,
        orig_filename,
        orig_date,
        orig_year,
        orig_month,
        width,
        height,
        duration_sec,
        is_favorite,
        lat,
        lon,
        place_name,
        admin_region,
        albums_json,
        people_text,
        cats_text,
        caption_ko,
        keywords_text,
        scene,
        mood,
        season,
        ocr_text,
        transcript_text,
        audio_events_text,
        quality_score,
        top500_rank,
        year_best_rank,
        gdrive_orig_id,
        gdrive_thumb_pack_id,
        thumb_sha256,
        updated_at,
    ) = row
    dl_url, view_url = _gdrive_urls(gdrive_orig_id)
    return {
        "uuid": uuid_val,
        "media_type": media_type,
        "orig_filename": orig_filename,
        "orig_date": orig_date,
        "orig_year": int(orig_year) if orig_year is not None else None,
        "orig_month": int(orig_month) if orig_month is not None else None,
        "width": int(width) if width is not None else None,
        "height": int(height) if height is not None else None,
        "duration_sec": float(duration_sec) if duration_sec is not None else None,
        "is_favorite": bool(is_favorite),
        "lat": float(lat) if lat is not None else None,
        "lon": float(lon) if lon is not None else None,
        "place_name": place_name,
        "admin_region": admin_region,
        "albums": _parse_albums(albums_json),
        "people_text": people_text,
        "cats_text": cats_text,
        "caption_ko": caption_ko,
        "keywords_text": keywords_text,
        "scene": scene,
        "mood": mood,
        "season": season,
        "ocr_text": ocr_text,
        "transcript_text": transcript_text,
        "audio_events_text": audio_events_text,
        "quality_score": round(float(quality_score), 5) if quality_score is not None else None,
        "top500_rank": int(top500_rank) if top500_rank is not None else None,
        "year_best_rank": int(year_best_rank) if year_best_rank is not None else None,
        "gdrive_orig_id": gdrive_orig_id,
        "gdrive_orig_url": dl_url,
        "gdrive_view_url": view_url,
        "gdrive_thumb_pack_id": gdrive_thumb_pack_id,
        "thumb_sha256": thumb_sha256,
        "thumb_url": _thumb_url(uuid_val),
        "updated_at": updated_at.isoformat() if hasattr(updated_at, "isoformat") else (str(updated_at) if updated_at else None),
    }


def build_oracle_text_query(query: str) -> str | None:
    """Sanitize Korean/English tokens into a safe Oracle Text ACCUM query."""
    if not query:
        return None
    terms: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"[A-Za-z0-9가-힣._-]+", query[:2000]):
        clean = match.group(0).strip("._-")
        if not clean or len(clean) > 64:
            continue
        if len(clean) < 2 and not re.match(r"^[가-힣]$", clean):
            continue
        low = clean.lower()
        if low in CTX_RESERVED:
            continue
        safe = re.sub(r"[{}]", "", clean).replace("\\", "")
        if not safe:
            continue
        if low not in seen:
            seen.add(low)
            terms.append("{" + safe + "}")
            if len(terms) >= 12:
                break
    if not terms:
        return None
    return " , ".join(terms)


def extract_gentle_hints(
    query: str,
    *,
    year: int | None,
    year_min: int | None,
    year_max: int | None,
    media_type: str | None,
) -> tuple[int | None, str | None, dict[str, Any]]:
    """Conservative Korean filter hints; only fires on unambiguous explicit tokens."""
    hints: dict[str, Any] = {}
    hint_year = year
    hint_media = media_type
    if year is None and year_min is None and year_max is None and query:
        m = re.search(r"(?:^|\s)(19\d{2}|20\d{2})\s*년(?=$|\s|[.,!?]|에|의|도)", query)
        if m:
            hint_year = int(m.group(1))
            hints["year"] = hint_year
    if media_type is None and query:
        if re.search(r"(?:^|\s)(?:동?영상만|비디오만)(?=$|\s|[.,!?])", query):
            hint_media = "video"
            hints["media_type"] = "video"
        elif re.search(r"(?:^|\s)사진만(?=$|\s|[.,!?])", query):
            hint_media = "photo"
            hints["media_type"] = "photo"
    return hint_year, hint_media, hints


def _normalize_vector(vals: Any) -> array.array | None:
    try:
        arr = np.asarray(vals, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim != 1 or arr.shape[0] != EMBED_DIM:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    arr = np.ascontiguousarray(arr / norm, dtype=np.float32)
    out = array.array("f")
    out.frombytes(arr.tobytes())
    return out


EMBED_MAX_RESPONSE_BYTES = 262_144


class QueryEmbedder:
    """Async Gemini embedding-2 client with 2.5s timeout, single-flight dedup, and 512-entry LRU cache."""

    def __init__(self, api_key: str):
        self._api_key = api_key.strip()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(EMBED_TIMEOUT_S, connect=1.5),
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
        self._cache: collections.OrderedDict[str, array.array] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._inflight: dict[str, asyncio.Task[tuple[array.array | None, str | None]]] = {}
        self._hits = 0
        self._misses = 0

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def cache_stats(self) -> dict[str, int]:
        with self._lock:
            return {"size": len(self._cache), "hits": self._hits, "misses": self._misses}

    async def _fetch_embed(self, norm_key: str) -> tuple[array.array | None, str | None]:
        try:
            async with self._client.stream(
                "POST",
                GEMINI_EMBED_URL,
                headers={
                    "x-goog-api-key": self._api_key,
                    "content-type": "application/json",
                },
                json={
                    "content": {"parts": [{"text": norm_key[:2000]}]},
                    "outputDimensionality": EMBED_DIM,
                },
            ) as resp:
                if resp.status_code != 200:
                    return None, f"embed_http_{resp.status_code}"
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > EMBED_MAX_RESPONSE_BYTES:
                        return None, "embed_response_too_large"
                    chunks.append(chunk)
                data = json.loads(b"".join(chunks).decode("utf-8"))
            vals = data.get("embedding", {}).get("values") if isinstance(data, dict) else None
            vec = _normalize_vector(vals)
            if vec is None:
                return None, "embed_invalid_or_zero_norm"
            with self._lock:
                self._cache[norm_key] = vec
                self._cache.move_to_end(norm_key)
                while len(self._cache) > EMBED_CACHE_MAX:
                    self._cache.popitem(last=False)
            return vec, None
        except httpx.TimeoutException:
            return None, "embed_timeout"
        except httpx.HTTPError:
            return None, "embed_http_error"
        except Exception:
            return None, "embed_error"

    async def embed(self, text: str) -> tuple[array.array | None, str | None]:
        if not self._api_key:
            return None, "gemini_unconfigured"
        norm_key = " ".join((text or "").strip().split())
        if not norm_key:
            return None, "empty_query"
        with self._lock:
            cached = self._cache.get(norm_key)
            if cached is not None:
                self._cache.move_to_end(norm_key)
                self._hits += 1
                return cached, None
            self._misses += 1

        task = self._inflight.get(norm_key)
        if task is None:
            task = asyncio.create_task(self._fetch_embed(norm_key))
            self._inflight[norm_key] = task

            def _cleanup(_: asyncio.Task[Any], key: str = norm_key, ref: asyncio.Task[Any] = task) -> None:
                if self._inflight.get(key) is ref:
                    self._inflight.pop(key, None)

            task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def close(self) -> None:
        tasks = list(self._inflight.values())
        self._inflight.clear()
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._client.aclose()


class ThumbsStore:
    """Thread-safe read-only SQLite thumbnail reader."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        resolved = pathlib.Path(db_path).resolve()
        if not resolved.is_file():
            raise RuntimeError("Thumbnail database not found")
        self._uri = f"file:{urllib.parse.quote(str(resolved))}?mode=ro&immutable=1"
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._count_lock = threading.Lock()
        self._closed = False
        self._count_cache: tuple[float, int] = (0.0, 0)
        self._font_path: str | None = next(
            (p for p in FONT_CANDIDATES if pathlib.Path(p).is_file()), None
        )

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Thumbnail store is closed")
                conn = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
                self._conns.append(conn)
            self._local.conn = conn
        return conn

    def count(self) -> int:
        now = time.monotonic()
        ts, val = self._count_cache
        if ts > 0 and (now - ts) < THUMBS_COUNT_TTL_S:
            return val
        with self._count_lock:
            now = time.monotonic()
            ts, val = self._count_cache
            if ts > 0 and (now - ts) < THUMBS_COUNT_TTL_S:
                return val
            conn = self._get_conn()
            cnt = int(conn.execute("SELECT COUNT(*) FROM thumbs").fetchone()[0])
            self._count_cache = (now, cnt)
            return cnt

    def get_webp(self, uuid_val: str) -> tuple[bytes, int, int, str] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT webp, width, height, sha256 FROM thumbs WHERE uuid = ?",
            (uuid_val,),
        ).fetchone()
        if not row:
            return None
        return bytes(row[0]), int(row[1]), int(row[2]), str(row[3])

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] | None = getattr(
            self._local, "fonts", None
        )
        if cache is None:
            cache = {}
            self._local.fonts = cache
        cached = cache.get(size)
        if cached is not None:
            return cached
        if self._font_path:
            try:
                f = ImageFont.truetype(self._font_path, size)
                cache[size] = f
                return f
            except Exception:
                pass
        f = ImageFont.load_default()
        cache[size] = f
        return f

    @staticmethod
    def _to_rgb(img: Image.Image) -> Image.Image:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (24, 24, 28))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        if img.mode != "RGB":
            return img.convert("RGB")
        return img

    def render_thumb(
        self, uuid_val: str, fmt: str = "webp", max_side: int | None = None
    ) -> tuple[bytes, str, str] | None:
        row = self.get_webp(uuid_val)
        if row is None:
            return None
        webp_bytes, w, h, sha256 = row
        fmt_low = (fmt or "webp").strip().lower()
        if fmt_low == "jpg":
            fmt_low = "jpeg"
        if fmt_low not in ("webp", "jpeg", "png"):
            raise ValueError("Unsupported format; use webp, jpeg, or png")
        if max_side is not None:
            max_side = max(64, min(1024, int(max_side)))

        if fmt_low == "webp" and (max_side is None or max(w, h) <= max_side):
            return webp_bytes, "image/webp", sha256

        with Image.open(io.BytesIO(webp_bytes)) as raw_img:
            rgb = self._to_rgb(raw_img)
        if max_side is not None and max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if fmt_low == "jpeg":
            rgb.save(buf, format="JPEG", quality=85, optimize=True)
            mime = "image/jpeg"
        elif fmt_low == "png":
            rgb.save(buf, format="PNG", optimize=False)
            mime = "image/png"
        else:
            rgb.save(buf, format="WEBP", quality=82)
            mime = "image/webp"
        etag = f"{sha256}-{fmt_low}-{max_side or 'orig'}"
        return buf.getvalue(), mime, etag

    def render_contact_sheet(
        self,
        items: list[dict[str, Any]],
        *,
        cols: int = 4,
        tile_size: int = 384,
        labels: bool = True,
    ) -> tuple[bytes, list[dict[str, Any]]]:
        cols = max(1, min(8, int(cols)))
        tile_size = max(128, min(640, int(tile_size)))
        pad = 6
        label_h = max(22, tile_size // 14) if labels else 0
        cell_w = tile_size
        cell_h = tile_size + label_h
        actual_cols = min(cols, max(1, len(items)))
        rows = (len(items) + actual_cols - 1) // actual_cols
        canvas_w = pad + actual_cols * (cell_w + pad)
        canvas_h = pad + rows * (cell_h + pad)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        font = self._get_font(max(11, min(18, tile_size // 26))) if labels else None

        legend: list[dict[str, Any]] = []
        for idx, meta in enumerate(items, start=1):
            u = meta["uuid"]
            r_idx = (idx - 1) // actual_cols
            c_idx = (idx - 1) % actual_cols
            x0 = pad + c_idx * (cell_w + pad)
            y0 = pad + r_idx * (cell_h + pad)
            draw.rectangle((x0, y0, x0 + cell_w - 1, y0 + cell_h - 1), fill=(36, 36, 42))

            row = self.get_webp(u)
            if row is not None:
                webp_bytes = row[0]
                with Image.open(io.BytesIO(webp_bytes)) as raw_img:
                    rgb = self._to_rgb(raw_img)
                rgb.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
                ox = x0 + (tile_size - rgb.width) // 2
                oy = y0 + (tile_size - rgb.height) // 2
                canvas.paste(rgb, (ox, oy))
            else:
                if font is not None:
                    draw.text((x0 + 10, y0 + tile_size // 2 - 8), "NO THUMB", fill=(180, 180, 190), font=font)

            if labels and font is not None:
                ly = y0 + tile_size
                draw.rectangle((x0, ly, x0 + cell_w - 1, ly + label_h - 1), fill=(18, 18, 22))
                date_str = str(meta.get("orig_date") or "")[:10] or "unknown"
                lbl = f"#{idx} {date_str} {u[:8]}"
                draw.text((x0 + 6, ly + max(2, (label_h - 16) // 2)), lbl, fill=(235, 235, 240), font=font)

            cap = meta.get("caption_ko") or ""
            legend.append(
                {
                    "index": idx,
                    "uuid": u,
                    "orig_date": meta.get("orig_date"),
                    "caption_ko": cap[:80] if isinstance(cap, str) else "",
                }
            )

        out = io.BytesIO()
        canvas.save(out, format="JPEG", quality=82, optimize=True)
        return out.getvalue(), legend

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conns = list(self._conns)
            self._conns.clear()
        for c in conns:
            try:
                c.close()
            except sqlite3.Error as exc:
                log.warning("Failed to close thumbnail DB: %s", type(exc).__name__)
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")


def _configure_oracle_session(conn: oracledb.Connection, _requested_tag: str | None) -> None:
    conn.call_timeout = 30000


@dataclass
class IndexState:
    checked_at: float = 0.0
    text_index: bool = False
    txt_ivf: bool = False
    img_ivf: bool = False


class PhotosDB:
    """Thread-safe Oracle ADB pool with auto-detected indexes and hybrid RRF search."""

    def __init__(self, env: dict[str, str]):
        self.pool = oracledb.create_pool(
            user=env["PHOTOS_RAG_DB_USER"],
            password=env["PHOTOS_RAG_DB_PASSWORD"],
            dsn=env["PHOTOS_RAG_DSN"],
            config_dir=env["PHOTOS_RAG_WALLET_DIR"],
            wallet_location=env["PHOTOS_RAG_WALLET_DIR"],
            wallet_password=env["PHOTOS_RAG_WALLET_PASSWORD"],
            min=1,
            max=4,
            increment=1,
            getmode=oracledb.POOL_GETMODE_TIMEDWAIT,
            wait_timeout=2000,
            session_callback=_configure_oracle_session,
        )
        self._idx_lock = threading.Lock()
        self._idx = IndexState()
        self._stats_lock = threading.Lock()
        self._stats_cache: tuple[float, dict[str, Any]] = (0.0, {})
        self._health_lock = threading.Lock()
        self._health_cache: tuple[float, dict[str, Any]] = (0.0, {})

    def refresh_indexes(self, force: bool = False) -> IndexState:
        now = time.monotonic()
        with self._idx_lock:
            if not force and self._idx.checked_at > 0 and (now - self._idx.checked_at) < INDEX_TTL_S:
                return IndexState(
                    checked_at=self._idx.checked_at,
                    text_index=self._idx.text_index,
                    txt_ivf=self._idx.txt_ivf,
                    img_ivf=self._idx.img_ivf,
                )
        text_ok = False
        txt_ivf = False
        img_ivf = False
        with self.pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT index_name, index_type, status, domidx_status, domidx_opstatus
                      FROM user_indexes
                     WHERE index_name IN (:n1, :n2, :n3)
                    """,
                    n1=TEXT_INDEX_NAME,
                    n2=TXT_IVF_INDEX_NAME,
                    n3=IMG_IVF_INDEX_NAME,
                )
                for idx_name, idx_type, status, dom_status, dom_opstatus in cur.fetchall():
                    if idx_name == TEXT_INDEX_NAME:
                        text_ok = (
                            status == "VALID"
                            and (dom_status is None or dom_status == "VALID")
                            and (dom_opstatus is None or dom_opstatus == "VALID")
                        )
                    elif idx_name == TXT_IVF_INDEX_NAME:
                        txt_ivf = status == "VALID" and (idx_type == "VECTOR")
                    elif idx_name == IMG_IVF_INDEX_NAME:
                        img_ivf = status == "VALID" and (idx_type == "VECTOR")
        state = IndexState(checked_at=now, text_index=text_ok, txt_ivf=txt_ivf, img_ivf=img_ivf)
        with self._idx_lock:
            self._idx = state
        return state

    def health_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._health_lock:
            ts, cached = self._health_cache
            if ts > 0 and (now - ts) < 30.0:
                return dict(cached)
            with self.pool.acquire() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM PHOTO_ASSET")
                    asset_count = int(cur.fetchone()[0])
                    cur.execute("SELECT COUNT(*) FROM PHOTO_VECTOR")
                    vector_count = int(cur.fetchone()[0])
            idx = self.refresh_indexes(force=False)
            snap = {
                "db_ok": True,
                "asset_count": asset_count,
                "vector_count": vector_count,
                "indexes": {
                    "text_index": idx.text_index,
                    "txt_ivf": idx.txt_ivf,
                    "img_ivf": idx.img_ivf,
                },
            }
            self._health_cache = (time.monotonic(), snap)
            return dict(snap)

    @staticmethod
    def _build_where(
        *,
        media_type: str | None = None,
        year: int | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        month: int | None = None,
        is_favorite: bool | None = None,
        album: str | None = None,
        person: str | None = None,
        cat: str | None = None,
        admin_region: str | None = None,
        scene: str | None = None,
        mood: str | None = None,
        season: str | None = None,
        min_quality: float | None = None,
        has_gps: bool | None = None,
    ) -> tuple[str, dict[str, Any]]:
        clauses: list[str] = ["1 = 1"]
        binds: dict[str, Any] = {}
        if media_type:
            clauses.append("LOWER(a.media_type) = LOWER(:f_media_type)")
            binds["f_media_type"] = media_type.strip()
        if year is not None:
            clauses.append("a.orig_year = :f_year")
            binds["f_year"] = int(year)
        if year_min is not None:
            clauses.append("a.orig_year >= :f_year_min")
            binds["f_year_min"] = int(year_min)
        if year_max is not None:
            clauses.append("a.orig_year <= :f_year_max")
            binds["f_year_max"] = int(year_max)
        if month is not None:
            clauses.append("a.orig_month = :f_month")
            binds["f_month"] = int(month)
        if is_favorite is not None:
            clauses.append("a.is_favorite = :f_fav")
            binds["f_fav"] = 1 if is_favorite else 0
        if album:
            clauses.append("LOWER(DBMS_LOB.SUBSTR(a.albums_json, 4000, 1)) LIKE :f_album ESCAPE '\\'")
            binds["f_album"] = f"%{_escape_like(album.strip().lower())}%"
        if person:
            clauses.append("LOWER(a.people_text) LIKE :f_person ESCAPE '\\'")
            binds["f_person"] = f"%{_escape_like(person.strip().lower())}%"
        if cat:
            clauses.append("LOWER(a.cats_text) LIKE :f_cat ESCAPE '\\'")
            binds["f_cat"] = f"%{_escape_like(cat.strip().lower())}%"
        if admin_region:
            clauses.append("LOWER(a.admin_region) LIKE :f_region ESCAPE '\\'")
            binds["f_region"] = f"%{_escape_like(admin_region.strip().lower())}%"
        if scene:
            clauses.append("LOWER(a.scene) LIKE :f_scene ESCAPE '\\'")
            binds["f_scene"] = f"%{_escape_like(scene.strip().lower())}%"
        if mood:
            clauses.append("LOWER(a.mood) LIKE :f_mood ESCAPE '\\'")
            binds["f_mood"] = f"%{_escape_like(mood.strip().lower())}%"
        if season:
            clauses.append("LOWER(a.season) LIKE :f_season ESCAPE '\\'")
            binds["f_season"] = f"%{_escape_like(season.strip().lower())}%"
        if min_quality is not None:
            clauses.append("a.quality_score >= :f_min_q")
            binds["f_min_q"] = float(min_quality)
        if has_gps is True:
            clauses.append("a.lat IS NOT NULL AND a.lon IS NOT NULL")
        elif has_gps is False:
            clauses.append("(a.lat IS NULL OR a.lon IS NULL)")
        return " AND ".join(clauses), binds

    def _fetch_compact_map(
        self, cur: oracledb.Cursor, uuids: list[str]
    ) -> dict[str, tuple[Any, ...]]:
        if not uuids:
            return {}
        placeholders = ",".join(f":u{i}" for i in range(len(uuids)))
        binds = {f"u{i}": u for i, u in enumerate(uuids)}
        cur.execute(
            f"SELECT {COMPACT_COLS} FROM PHOTO_ASSET a WHERE a.uuid IN ({placeholders})",
            binds,
        )
        return {row[0]: row for row in cur.fetchall()}

    def search_sync(
        self,
        *,
        query: str,
        qvec: array.array | None,
        embed_warning: str | None,
        limit: int = 20,
        mode: str = "hybrid",
        media_type: str | None = None,
        year: int | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        month: int | None = None,
        is_favorite: bool | None = None,
        album: str | None = None,
        person: str | None = None,
        cat: str | None = None,
        admin_region: str | None = None,
        scene: str | None = None,
        mood: str | None = None,
        season: str | None = None,
        min_quality: float | None = None,
        has_gps: bool | None = None,
    ) -> dict[str, Any]:
        limit = max(1, min(100, int(limit)))
        mode_low = normalize_search_mode(mode)

        eff_year, eff_media, hints = extract_gentle_hints(
            query,
            year=year,
            year_min=year_min,
            year_max=year_max,
            media_type=media_type,
        )
        where_sql, common_binds = self._build_where(
            media_type=eff_media,
            year=eff_year,
            year_min=year_min,
            year_max=year_max,
            month=month,
            is_favorite=is_favorite,
            album=album,
            person=person,
            cat=cat,
            admin_region=admin_region,
            scene=scene,
            mood=mood,
            season=season,
            min_quality=min_quality,
            has_gps=has_gps,
        )

        # Any vector-capable mode degrades to sparse search when the query has no embedding.
        vector_unavailable = (
            mode_low not in SPARSE_MODES and qvec is None and bool((query or "").strip())
        )
        use_text = mode_low in ("hybrid", *SPARSE_MODES) or vector_unavailable
        use_txt_vec = mode_low in ("hybrid", "dense", "vector", "vector_txt") and qvec is not None
        use_img_vec = mode_low in ("hybrid", "dense", "vector", "vector_img") and qvec is not None

        idx = self.refresh_indexes(force=False)
        warnings: list[str] = []
        if embed_warning and mode_low not in SPARSE_MODES:
            warnings.append(embed_warning)
        if vector_unavailable and mode_low != "hybrid":
            warnings.append("vector_unavailable_sparse_fallback")

        branch_ranks: dict[str, list[tuple[str, float]]] = {}
        branches_used: list[str] = []
        ctx_expr = build_oracle_text_query(query) if use_text else None
        cand_lim = max(CAND_LIMIT, limit)

        with self.pool.acquire() as conn:
            with conn.cursor() as cur:
                # Branch 1: Oracle Text (sparse, Korean morph lexer)
                if use_text and ctx_expr:
                    if not idx.text_index:
                        warnings.append("text_index_unavailable")
                    else:
                        t_binds = dict(common_binds)
                        t_binds["tq"] = ctx_expr
                        t_binds["clim"] = cand_lim
                        try:
                            cur.execute(
                                f"""
                                SELECT a.uuid, SCORE(1) AS sc
                                  FROM PHOTO_ASSET a
                                 WHERE {where_sql}
                                   AND CONTAINS(a.search_doc, :tq, 1) > 0
                                 ORDER BY sc DESC
                                 FETCH FIRST :clim ROWS ONLY
                                """,
                                t_binds,
                            )
                            rows = [(r[0], float(r[1])) for r in cur.fetchall() if r[0]]
                            branch_ranks["text"] = rows
                            branches_used.append("text")
                        except oracledb.DatabaseError as exc:
                            err_obj = exc.args[0] if exc.args else None
                            err_code = getattr(err_obj, "full_code", None) or getattr(err_obj, "code", None)
                            code_str = str(err_code or "")
                            if code_str.startswith(("DPY-", "ORA-03113", "ORA-03114", "ORA-03135", "ORA-12541", "ORA-12514")):
                                log.warning("Oracle connection error in text branch: code=%s", code_str)
                                raise
                            log.warning("Oracle Text branch error: code=%s", code_str or type(exc).__name__)
                            warnings.append("text_query_error")

                # Branch 2: txt_emb cosine vector search
                if use_txt_vec and qvec is not None:
                    v_binds = dict(common_binds)
                    v_binds["qvec"] = qvec
                    v_binds["clim"] = cand_lim
                    if idx.txt_ivf:
                        sql = f"""
                            SELECT a.uuid, VECTOR_DISTANCE(v.txt_emb, :qvec, COSINE) AS dist
                              FROM PHOTO_VECTOR v
                              JOIN PHOTO_ASSET a ON a.uuid = v.uuid
                             WHERE {where_sql}
                               AND v.txt_emb IS NOT NULL
                             ORDER BY dist ASC
                             FETCH APPROX FIRST :clim ROWS ONLY
                        """
                    else:
                        sql = f"""
                            SELECT /*+ NO_INDEX(v) */ a.uuid, VECTOR_DISTANCE(v.txt_emb, :qvec, COSINE) AS dist
                              FROM PHOTO_VECTOR v
                              JOIN PHOTO_ASSET a ON a.uuid = v.uuid
                             WHERE {where_sql}
                               AND v.txt_emb IS NOT NULL
                             ORDER BY dist ASC
                             FETCH FIRST :clim ROWS ONLY
                        """
                    with conn.cursor() as vcur:
                        vcur.setinputsizes(qvec=oracledb.DB_TYPE_VECTOR)
                        vcur.execute(sql, v_binds)
                        rows = [
                            (r[0], float(r[1]))
                            for r in vcur.fetchall()
                            if r[0] and r[1] is not None and math.isfinite(float(r[1]))
                        ]
                    branch_ranks["txt_emb"] = rows
                    branches_used.append("txt_emb")

                # Branch 3: img_emb cosine vector search
                if use_img_vec and qvec is not None:
                    v_binds = dict(common_binds)
                    v_binds["qvec"] = qvec
                    v_binds["clim"] = cand_lim
                    if idx.img_ivf:
                        sql = f"""
                            SELECT a.uuid, VECTOR_DISTANCE(v.img_emb, :qvec, COSINE) AS dist
                              FROM PHOTO_VECTOR v
                              JOIN PHOTO_ASSET a ON a.uuid = v.uuid
                             WHERE {where_sql}
                               AND v.img_emb IS NOT NULL
                             ORDER BY dist ASC
                             FETCH APPROX FIRST :clim ROWS ONLY
                        """
                    else:
                        sql = f"""
                            SELECT /*+ NO_INDEX(v) */ a.uuid, VECTOR_DISTANCE(v.img_emb, :qvec, COSINE) AS dist
                              FROM PHOTO_VECTOR v
                              JOIN PHOTO_ASSET a ON a.uuid = v.uuid
                             WHERE {where_sql}
                               AND v.img_emb IS NOT NULL
                             ORDER BY dist ASC
                             FETCH FIRST :clim ROWS ONLY
                        """
                    with conn.cursor() as vcur:
                        vcur.setinputsizes(qvec=oracledb.DB_TYPE_VECTOR)
                        vcur.execute(sql, v_binds)
                        rows = [
                            (r[0], float(r[1]))
                            for r in vcur.fetchall()
                            if r[0] and r[1] is not None and math.isfinite(float(r[1]))
                        ]
                    branch_ranks["img_emb"] = rows
                    branches_used.append("img_emb")

                # Filter-only browse if query is blank or no branch available
                if not branches_used and not (query or "").strip():
                    b_binds = dict(common_binds)
                    b_binds["lim"] = limit
                    cur.execute(
                        f"""
                        SELECT {COMPACT_COLS}
                          FROM PHOTO_ASSET a
                         WHERE {where_sql}
                         ORDER BY a.orig_date DESC NULLS LAST, a.uuid ASC
                         FETCH FIRST :lim ROWS ONLY
                        """,
                        b_binds,
                    )
                    items = [_compact_row_to_dict(r) for r in cur.fetchall()]
                    return {
                        "query": query,
                        "mode_requested": mode_low,
                        "branches_used": ["filter_only"],
                        "hints_applied": hints,
                        "warnings": warnings,
                        "count": len(items),
                        "results": items,
                    }

                # Fuse via RRF (k=60)
                rrf_scores: dict[str, float] = {}
                matched: dict[str, list[str]] = {}
                dists: dict[str, dict[str, float]] = {}
                for b_name, ranked in branch_ranks.items():
                    for rank_idx, (u, raw_val) in enumerate(ranked, start=1):
                        rrf_scores[u] = rrf_scores.get(u, 0.0) + (1.0 / (RRF_K + rank_idx))
                        matched.setdefault(u, []).append(b_name)
                        if b_name != "text":
                            dists.setdefault(u, {})[b_name] = raw_val

                top_uuids = [
                    u
                    for u, _ in sorted(
                        rrf_scores.items(), key=lambda kv: (-kv[1], kv[0])
                    )[:limit]
                ]
                meta_map = self._fetch_compact_map(cur, top_uuids)

        results = [
            _compact_row_to_dict(
                meta_map[u],
                score=rrf_scores[u],
                matched_branches=matched.get(u, []),
                distances=dists.get(u),
            )
            for u in top_uuids
            if u in meta_map
        ]
        has_vec = ("txt_emb" in branches_used) or ("img_emb" in branches_used)
        has_txt = "text" in branches_used
        if has_vec and has_txt:
            retrieval_mode = "hybrid_rrf"
        elif has_vec:
            retrieval_mode = "vector_only"
        elif has_txt:
            retrieval_mode = "sparse_only"
        else:
            retrieval_mode = "empty"
        degraded = vector_unavailable or bool(embed_warning and mode_low not in SPARSE_MODES)
        return {
            "query": query,
            "mode_requested": mode_low,
            "retrieval_mode": retrieval_mode,
            "degraded": degraded,
            "branches_used": branches_used,
            "hints_applied": hints,
            "warnings": warnings,
            "count": len(results),
            "results": results,
        }

    def asset_exists(self, uuid_val: str) -> bool:
        with self.pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM PHOTO_ASSET WHERE uuid = :u",
                    u=uuid_val,
                )
                return cur.fetchone() is not None

    def get_asset(self, uuid_val: str) -> dict[str, Any] | None:
        with self.pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {FULL_COLS} FROM PHOTO_ASSET a WHERE a.uuid = :u",
                    u=uuid_val,
                )
                row = cur.fetchone()
        if not row:
            return None
        return _full_row_to_dict(row)

    def get_assets_ordered(self, uuids: list[str]) -> list[dict[str, Any]]:
        if not uuids:
            return []
        with self.pool.acquire() as conn:
            with conn.cursor() as cur:
                meta_map = self._fetch_compact_map(cur, uuids)
        return [_compact_row_to_dict(meta_map[u]) for u in uuids if u in meta_map]

    def similar_sync(
        self,
        uuid_val: str,
        *,
        limit: int = 20,
        modality: str = "image",
        same_year_only: bool = False,
        exclude_self: bool = True,
    ) -> dict[str, Any] | None:
        limit = max(1, min(100, int(limit)))
        mod = (modality or "image").strip().lower()
        if mod in ("img", "visual"):
            mod = "image"
        elif mod in ("txt", "semantic"):
            mod = "text"
        if mod not in ("image", "text", "both"):
            raise ValueError("Unsupported modality; use image, text, or both")

        idx = self.refresh_indexes(force=False)
        with self.pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.uuid, a.orig_year, v.txt_emb, v.img_emb
                      FROM PHOTO_ASSET a
                      LEFT JOIN PHOTO_VECTOR v ON v.uuid = a.uuid
                     WHERE a.uuid = :u
                    """,
                    u=uuid_val,
                )
                anchor = cur.fetchone()
                if not anchor:
                    return None
                _, anchor_year, raw_txt, raw_img = anchor
                txt_vec = _normalize_vector(raw_txt) if raw_txt is not None else None
                img_vec = _normalize_vector(raw_img) if raw_img is not None else None

                clauses: list[str] = ["1 = 1"]
                base_binds: dict[str, Any] = {}
                if same_year_only and anchor_year is not None:
                    clauses.append("a.orig_year = :ay")
                    base_binds["ay"] = int(anchor_year)
                if exclude_self:
                    clauses.append("a.uuid <> :self_u")
                    base_binds["self_u"] = uuid_val
                where_sql = " AND ".join(clauses)

                want_cols: list[tuple[str, array.array | None, bool]] = []
                if mod == "image":
                    want_cols.append(("img_emb", img_vec, idx.img_ivf))
                elif mod == "text":
                    want_cols.append(("txt_emb", txt_vec, idx.txt_ivf))
                else:
                    want_cols.append(("img_emb", img_vec, idx.img_ivf))
                    want_cols.append(("txt_emb", txt_vec, idx.txt_ivf))

                branch_ranks: dict[str, list[tuple[str, float]]] = {}
                branches_used: list[str] = []
                warnings: list[str] = []
                cand_lim = max(CAND_LIMIT, limit) if mod == "both" else limit

                for col_name, vec, use_ivf in want_cols:
                    if vec is None:
                        warnings.append(f"anchor_{col_name}_missing_or_zero_norm")
                        continue
                    v_binds = dict(base_binds)
                    v_binds["qvec"] = vec
                    v_binds["clim"] = cand_lim
                    if use_ivf:
                        sql = f"""
                            SELECT a.uuid, VECTOR_DISTANCE(v.{col_name}, :qvec, COSINE) AS dist
                              FROM PHOTO_VECTOR v
                              JOIN PHOTO_ASSET a ON a.uuid = v.uuid
                             WHERE {where_sql}
                               AND v.{col_name} IS NOT NULL
                             ORDER BY dist ASC
                             FETCH APPROX FIRST :clim ROWS ONLY
                        """
                    else:
                        sql = f"""
                            SELECT /*+ NO_INDEX(v) */ a.uuid, VECTOR_DISTANCE(v.{col_name}, :qvec, COSINE) AS dist
                              FROM PHOTO_VECTOR v
                              JOIN PHOTO_ASSET a ON a.uuid = v.uuid
                             WHERE {where_sql}
                               AND v.{col_name} IS NOT NULL
                             ORDER BY dist ASC
                             FETCH FIRST :clim ROWS ONLY
                        """
                    with conn.cursor() as vcur:
                        vcur.setinputsizes(qvec=oracledb.DB_TYPE_VECTOR)
                        vcur.execute(sql, v_binds)
                        rows = [
                            (r[0], float(r[1]))
                            for r in vcur.fetchall()
                            if r[0] and r[1] is not None and math.isfinite(float(r[1]))
                        ]
                    branch_ranks[col_name] = rows
                    branches_used.append(col_name)

                if not branches_used:
                    return {
                        "anchor_uuid": uuid_val,
                        "modality": mod,
                        "branches_used": [],
                        "warnings": warnings,
                        "count": 0,
                        "results": [],
                    }

                if mod == "both" and len(branches_used) > 1:
                    rrf_scores: dict[str, float] = {}
                    matched: dict[str, list[str]] = {}
                    dists: dict[str, dict[str, float]] = {}
                    for b_name, ranked in branch_ranks.items():
                        for rank_idx, (u, d) in enumerate(ranked, start=1):
                            rrf_scores[u] = rrf_scores.get(u, 0.0) + (1.0 / (RRF_K + rank_idx))
                            matched.setdefault(u, []).append(b_name)
                            dists.setdefault(u, {})[b_name] = d
                    top_uuids = [
                        u for u, _ in sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
                    ]
                    scores_map = rrf_scores
                else:
                    b_name = branches_used[0]
                    ranked = branch_ranks[b_name][:limit]
                    top_uuids = [u for u, _ in ranked]
                    matched = {u: [b_name] for u, _ in ranked}
                    dists = {u: {b_name: d} for u, d in ranked}
                    scores_map = {u: round(max(0.0, 1.0 - d), 6) for u, d in ranked}

                meta_map = self._fetch_compact_map(cur, top_uuids)

        results = [
            _compact_row_to_dict(
                meta_map[u],
                score=scores_map[u],
                matched_branches=matched.get(u, []),
                distances=dists.get(u),
            )
            for u in top_uuids
            if u in meta_map
        ]
        return {
            "anchor_uuid": uuid_val,
            "modality": mod,
            "same_year_only": same_year_only,
            "branches_used": branches_used,
            "warnings": warnings,
            "count": len(results),
            "results": results,
        }

    def stats_sync(self, *, thumbs_count: int | None = None) -> dict[str, Any]:
        now = time.monotonic()
        with self._stats_lock:
            ts, cached = self._stats_cache
            if ts > 0 and (now - ts) < STATS_TTL_S and cached:
                out = dict(cached)
                if thumbs_count is not None:
                    out["thumbs_count"] = thumbs_count
                return out

        with self.pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*),
                           SUM(CASE WHEN is_favorite = 1 THEN 1 ELSE 0 END),
                           SUM(CASE WHEN lat IS NOT NULL AND lon IS NOT NULL THEN 1 ELSE 0 END),
                           SUM(CASE WHEN gdrive_orig_id IS NOT NULL THEN 1 ELSE 0 END)
                      FROM PHOTO_ASSET
                    """
                )
                total, favs, with_gps, gdrive_synced = (int(x or 0) for x in cur.fetchone())
                cur.execute("SELECT COUNT(*) FROM PHOTO_VECTOR")
                vec_count = int(cur.fetchone()[0])

                cur.execute(
                    "SELECT media_type, COUNT(*) FROM PHOTO_ASSET GROUP BY media_type ORDER BY COUNT(*) DESC"
                )
                by_type = {str(r[0]): int(r[1]) for r in cur.fetchall() if r[0] is not None}

                cur.execute(
                    "SELECT orig_year, COUNT(*) FROM PHOTO_ASSET WHERE orig_year IS NOT NULL GROUP BY orig_year ORDER BY orig_year DESC"
                )
                by_year = {str(int(r[0])): int(r[1]) for r in cur.fetchall()}

                cur.execute(
                    """
                    SELECT admin_region, COUNT(*) AS cnt
                      FROM PHOTO_ASSET
                     WHERE admin_region IS NOT NULL
                     GROUP BY admin_region
                     ORDER BY cnt DESC
                     FETCH FIRST 15 ROWS ONLY
                    """
                )
                top_regions = [{"name": str(r[0]), "count": int(r[1])} for r in cur.fetchall()]

                cat_counter: collections.Counter[str] = collections.Counter()
                people_counter: collections.Counter[str] = collections.Counter()
                cur.execute(
                    "SELECT cats_text, people_text FROM PHOTO_ASSET WHERE cats_text IS NOT NULL OR people_text IS NOT NULL"
                )
                for c_txt, p_txt in cur.fetchall():
                    if c_txt:
                        for tok in re.split(r"[,;|/]+", str(c_txt)):
                            t = tok.strip()
                            if t:
                                cat_counter[t] += 1
                    if p_txt:
                        for tok in re.split(r"[,;|/]+", str(p_txt)):
                            t = tok.strip()
                            if t:
                                people_counter[t] += 1

                cur.execute(
                    "SELECT meta_key, meta_val, updated_at FROM PHOTO_SYNC_META ORDER BY meta_key"
                )
                sync_meta: dict[str, Any] = {}
                for mk, mv, upd in cur.fetchall():
                    val_str = str(mv) if mv is not None else ""
                    if len(val_str) > 500:
                        val_str = val_str[:500] + "..."
                    sync_meta[str(mk)] = {
                        "value": val_str,
                        "updated_at": upd.isoformat() if hasattr(upd, "isoformat") else str(upd),
                    }

        idx = self.refresh_indexes(force=False)
        data = {
            "total_assets": total,
            "vector_rows": vec_count,
            "thumbs_count": thumbs_count,
            "by_media_type": by_type,
            "by_year": by_year,
            "favorites": favs,
            "with_gps": with_gps,
            "gps_coverage_pct": round((with_gps * 100.0 / total), 2) if total > 0 else 0.0,
            "gdrive_orig_synced": gdrive_synced,
            "top_cats": [{"name": k, "count": v} for k, v in cat_counter.most_common(15)],
            "top_people": [{"name": k, "count": v} for k, v in people_counter.most_common(15)],
            "top_regions": top_regions,
            "indexes": {
                "text_index": idx.text_index,
                "txt_ivf": idx.txt_ivf,
                "img_ivf": idx.img_ivf,
            },
            "sync_meta": sync_meta,
        }
        if total > 0:
            with self._stats_lock:
                self._stats_cache = (now, data)
        return dict(data)

    def close(self) -> None:
        log.info("Closing Oracle connection pool")
        try:
            self.pool.close(force=False)
            log.info("Oracle connection pool closed cleanly")
        except oracledb.Error as exc:
            log.warning("Graceful Oracle pool close failed (%s); forcing close", type(exc).__name__)
            try:
                self.pool.close(force=True)
                log.info("Oracle connection pool force-closed")
            except oracledb.Error as exc2:
                log.warning("Forced Oracle pool close failed: %s", type(exc2).__name__)


CURRENT_PRINCIPAL: contextvars.ContextVar[str] = contextvars.ContextVar(
    "photos_rag_principal", default="anonymous"
)
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _normalize_token_verifier(raw: str) -> str:
    s = (raw or "").strip()
    if not s or not s.isascii():
        raise RuntimeError("Token verifier must be non-empty ASCII")
    if s.startswith("sha256:"):
        digest = s[7:].strip().lower()
        if not HEX64_RE.match(digest):
            raise RuntimeError("Invalid sha256 token verifier format")
        return digest
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def _load_token_verifiers(env: dict[str, str]) -> dict[str, str]:
    verifiers: dict[str, str] = {}
    tokens_file = env.get("PHOTOS_RAG_TOKENS_FILE", "").strip()
    if tokens_file:
        p = pathlib.Path(tokens_file).expanduser()
        if not p.is_file():
            raise RuntimeError(f"Missing PHOTOS_RAG_TOKENS_FILE: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise RuntimeError("PHOTOS_RAG_TOKENS_FILE must be a JSON object")
        for principal, raw_val in data.items():
            pid = str(principal).strip()
            if not pid or not isinstance(raw_val, str):
                raise RuntimeError("Invalid principal entry in PHOTOS_RAG_TOKENS_FILE")
            verifiers[pid] = _normalize_token_verifier(raw_val)

    tokens_json = env.get("PHOTOS_RAG_TOKENS_JSON", "").strip()
    if tokens_json:
        data = json.loads(tokens_json)
        if not isinstance(data, dict):
            raise RuntimeError("PHOTOS_RAG_TOKENS_JSON must be a JSON object")
        for principal, raw_val in data.items():
            pid = str(principal).strip()
            if not pid or not isinstance(raw_val, str):
                raise RuntimeError("Invalid principal entry in PHOTOS_RAG_TOKENS_JSON")
            verifiers[pid] = _normalize_token_verifier(raw_val)

    single_tok = env.get("PHOTOS_RAG_API_TOKEN", "").strip()
    if single_tok and not verifiers:
        verifiers["default"] = _normalize_token_verifier(single_tok)

    if not verifiers:
        raise RuntimeError(
            "No API tokens configured (set PHOTOS_RAG_TOKENS_FILE, PHOTOS_RAG_TOKENS_JSON, or PHOTOS_RAG_API_TOKEN)"
        )
    return verifiers


@dataclass
class AppState:
    token_verifiers: dict[str, str] = field(default_factory=dict)
    port: int = 28300
    db: PhotosDB | None = None
    thumbs: ThumbsStore | None = None
    embedder: QueryEmbedder | None = None
    sheet_sem: asyncio.Semaphore | None = None


STATE = AppState()


def _verify_bearer_principal(authorization: str | None) -> str | None:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    presented = authorization[7:].strip()
    if not presented or not presented.isascii() or not STATE.token_verifiers:
        return None
    digest = hashlib.sha256(presented.encode("ascii")).hexdigest()
    matched: str | None = None
    for principal_id, expected_hex in STATE.token_verifiers.items():
        if hmac.compare_digest(digest, expected_hex):
            matched = principal_id
    return matched


def _verify_bearer(authorization: str | None) -> bool:
    return _verify_bearer_principal(authorization) is not None


def require_auth(request: Request) -> str:
    auth_values = request.headers.getlist("authorization")
    if len(auth_values) != 1:
        raise HTTPException(
            status_code=401,
            detail={"code": "UNAUTHORIZED", "message": "Invalid or missing Bearer token"},
        )
    principal = _verify_bearer_principal(auth_values[0])
    if principal is None:
        raise HTTPException(
            status_code=401,
            detail={"code": "UNAUTHORIZED", "message": "Invalid or missing Bearer token"},
        )
    # A ContextVar set here (threadpool copy) would never reach the audit middleware;
    # request.state lives in the shared ASGI scope.
    request.state.principal = principal
    return principal


def _require_state() -> tuple[PhotosDB, ThumbsStore, QueryEmbedder]:
    if STATE.db is None or STATE.thumbs is None or STATE.embedder is None:
        raise HTTPException(
            status_code=503,
            detail={"code": "SERVICE_UNAVAILABLE", "message": "Backend not ready"},
        )
    return STATE.db, STATE.thumbs, STATE.embedder


def _not_found() -> HTTPException:
    return HTTPException(
        status_code=404,
        detail={"code": "NOT_FOUND", "message": "Asset not found"},
    )


async def _exec_search(
    *,
    query: str,
    limit: int = 20,
    media_type: str | None = None,
    year: int | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    month: int | None = None,
    is_favorite: bool | None = None,
    album: str | None = None,
    person: str | None = None,
    cat: str | None = None,
    admin_region: str | None = None,
    scene: str | None = None,
    mood: str | None = None,
    season: str | None = None,
    min_quality: float | None = None,
    has_gps: bool | None = None,
    mode: str = "hybrid",
) -> dict[str, Any]:
    # Reject bad modes before the query can reach the paid embedding API.
    mode_low = normalize_search_mode(mode)
    db, _, embedder = _require_state()
    qvec: array.array | None = None
    embed_warn: str | None = None
    if mode_low not in SPARSE_MODES and (query or "").strip():
        qvec, embed_warn = await embedder.embed(query)
    import asyncio

    return await asyncio.to_thread(
        db.search_sync,
        query=query,
        qvec=qvec,
        embed_warning=embed_warn,
        limit=limit,
        mode=mode_low,
        media_type=media_type,
        year=year,
        year_min=year_min,
        year_max=year_max,
        month=month,
        is_favorite=is_favorite,
        album=album,
        person=person,
        cat=cat,
        admin_region=admin_region,
        scene=scene,
        mood=mood,
        season=season,
        min_quality=min_quality,
        has_gps=has_gps,
    )


async def _exec_contact_sheet(
    raw_uuids: list[str],
    cols: int = 4,
    tile_size: int = 384,
    labels: bool = True,
) -> tuple[bytes, list[dict[str, Any]], int] | None:
    db, thumbs, _ = _require_state()
    seen: set[str] = set()
    clean_uuids: list[str] = []
    for raw in raw_uuids:
        u = _normalize_uuid(raw)
        if u and u not in seen:
            seen.add(u)
            clean_uuids.append(u)
        if len(clean_uuids) >= 24:
            break
    if not clean_uuids:
        return None
    import asyncio

    items = await asyncio.to_thread(db.get_assets_ordered, clean_uuids)
    if not items:
        return None
    sem = STATE.sheet_sem
    if sem is not None:
        try:
            await asyncio.wait_for(sem.acquire(), timeout=10.0)
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=503,
                detail={"code": "BUSY", "message": "Contact sheet renderer busy"},
            ) from None
    try:
        jpeg_bytes, legend = await asyncio.to_thread(
            thumbs.render_contact_sheet,
            items,
            cols=cols,
            tile_size=tile_size,
            labels=labels,
        )
    finally:
        if sem is not None:
            sem.release()
    skipped = len(raw_uuids) - len(items)
    return jpeg_bytes, legend, max(0, skipped)


def _build_mcp_server() -> MCPServer:
    mcp = MCPServer(
        "photos-rag",
        instructions=(
            "Zero-PHI fail-closed personal safe photo archive search (Oracle ADB 23ai hybrid "
            "Korean Oracle Text + Gemini embedding-2 RRF + SQLite thumbnails). "
            "Only canonical SAFE live-visible assets are reachable; absent or quarantined UUIDs return not found."
        ),
    )

    @mcp.tool()
    async def photo_search(
        query: str,
        limit: int = 20,
        media_type: str | None = None,
        year: int | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        month: int | None = None,
        is_favorite: bool | None = None,
        album: str | None = None,
        person: str | None = None,
        cat: str | None = None,
        admin_region: str | None = None,
        scene: str | None = None,
        mood: str | None = None,
        season: str | None = None,
        min_quality: float | None = None,
        has_gps: bool | None = None,
        mode: str = "hybrid",
    ) -> str:
        """3-way hybrid RRF search (Korean Oracle Text + txt_emb + img_emb) across SAFE photos."""
        try:
            res = await _exec_search(
                query=query,
                limit=limit,
                media_type=media_type,
                year=year,
                year_min=year_min,
                year_max=year_max,
                month=month,
                is_favorite=is_favorite,
                album=album,
                person=person,
                cat=cat,
                admin_region=admin_region,
                scene=scene,
                mood=mood,
                season=season,
                min_quality=min_quality,
                has_gps=has_gps,
                mode=mode,
            )
            return json.dumps(res, ensure_ascii=False, separators=(",", ":"))
        except ValueError as exc:
            raise ToolError(f"HTTP 400: {exc}") from None
        except Exception as exc:
            log.warning("photo_search error: %s", type(exc).__name__)
            raise ToolError(f"HTTP 503: {type(exc).__name__}") from None

    @mcp.tool()
    async def photo_contact_sheet(
        uuids: list[str],
        cols: int = 4,
        tile_size: int = 384,
        labels: bool = True,
    ) -> list[mcp_types.ImageContent | mcp_types.TextContent]:
        """Render a labeled JPEG contact sheet (max 24 UUIDs) plus JSON index legend."""
        if not uuids:
            raise ToolError("HTTP 400: uuids must not be empty")
        try:
            out = await _exec_contact_sheet(uuids, cols=cols, tile_size=tile_size, labels=labels)
        except Exception as exc:
            log.warning("photo_contact_sheet error: %s", type(exc).__name__)
            raise ToolError(f"HTTP 503: {type(exc).__name__}") from None
        if out is None:
            raise ToolError("HTTP 404: Asset not found")
        jpeg_bytes, legend, skipped = out
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        caption = json.dumps(
            {"count": len(legend), "skipped": skipped, "items": legend},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return [
            mcp_types.ImageContent(type="image", data=b64, mime_type="image/jpeg"),
            mcp_types.TextContent(type="text", text=caption),
        ]

    @mcp.tool()
    async def photo_similar(
        uuid: str,
        limit: int = 20,
        modality: str = "image",
        same_year_only: bool = False,
        exclude_self: bool = True,
    ) -> str:
        """Cosine similarity search using an anchor photo's stored img_emb, txt_emb, or both."""
        import asyncio

        u = _normalize_uuid(uuid)
        if not u:
            raise ToolError("HTTP 404: Asset not found")
        db, _, _ = _require_state()
        try:
            res = await asyncio.to_thread(
                db.similar_sync,
                u,
                limit=limit,
                modality=modality,
                same_year_only=same_year_only,
                exclude_self=exclude_self,
            )
        except ValueError as exc:
            raise ToolError(f"HTTP 400: {exc}") from None
        except Exception as exc:
            log.warning("photo_similar error: %s", type(exc).__name__)
            raise ToolError(f"HTTP 503: {type(exc).__name__}") from None
        if res is None:
            raise ToolError("HTTP 404: Asset not found")
        return json.dumps(res, ensure_ascii=False, separators=(",", ":"))

    @mcp.tool()
    async def photo_get(
        uuid: str,
        include_image: bool = False,
        max_side: int = 1024,
    ) -> list[mcp_types.TextContent | mcp_types.ImageContent]:
        """Get full SAFE metadata for one photo UUID; optionally include JPEG thumbnail."""
        import asyncio

        u = _normalize_uuid(uuid)
        if not u:
            raise ToolError("HTTP 404: Asset not found")
        db, thumbs, _ = _require_state()
        try:
            meta = await asyncio.to_thread(db.get_asset, u)
        except Exception as exc:
            log.warning("photo_get error: %s", type(exc).__name__)
            raise ToolError(f"HTTP 503: {type(exc).__name__}") from None
        if meta is None:
            raise ToolError("HTTP 404: Asset not found")
        blocks: list[mcp_types.TextContent | mcp_types.ImageContent] = [
            mcp_types.TextContent(
                type="text",
                text=json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
            )
        ]
        if include_image:
            try:
                rendered = await asyncio.to_thread(thumbs.render_thumb, u, "jpeg", max_side)
            except Exception as exc:
                log.warning("photo_get image error: %s", type(exc).__name__)
                rendered = None
            if rendered is not None:
                img_bytes, mime, _ = rendered
                b64 = base64.b64encode(img_bytes).decode("ascii")
                blocks.insert(
                    0,
                    mcp_types.ImageContent(type="image", data=b64, mime_type=mime),
                )
        return blocks

    @mcp.tool()
    async def photo_stats() -> str:
        """Archive summary stats: counts by type/year, favorites, GPS, Drive sync, top tags."""
        import asyncio

        db, thumbs, _ = _require_state()
        try:
            t_cnt = await asyncio.to_thread(thumbs.count)
            stats = await asyncio.to_thread(db.stats_sync, thumbs_count=t_cnt)
        except Exception as exc:
            log.warning("photo_stats error: %s", type(exc).__name__)
            raise ToolError(f"HTTP 503: {type(exc).__name__}") from None
        return json.dumps(stats, ensure_ascii=False, separators=(",", ":"))

    return mcp


mcp_server = _build_mcp_server()


def _compute_allowed_hosts(
    port: int,
    allowed_hosts_env: str | None = None,
    public_base: str | None = None,
) -> list[str]:
    hosts: list[str] = [
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        f"[::1]:{port}",
    ]
    raw_hosts = (
        allowed_hosts_env
        if allowed_hosts_env is not None
        else os.environ.get("PHOTOS_RAG_ALLOWED_HOSTS", "")
    )
    for item in raw_hosts.split(","):
        h = item.strip()
        if h:
            hosts.append(h)

    base = (public_base if public_base is not None else _public_base()).strip()
    if base:
        parsed = urllib.parse.urlparse(base)
        hostname = parsed.hostname
        if hostname:
            host_fmt = f"[{hostname}]" if ":" in hostname else hostname
            hosts.append(host_fmt)
            if parsed.port is not None:
                hosts.append(f"{host_fmt}:{parsed.port}")
            elif parsed.scheme == "https":
                hosts.append(f"{host_fmt}:443")
            elif parsed.scheme == "http":
                hosts.append(f"{host_fmt}:80")

    deduped: list[str] = []
    seen: set[str] = set()
    for h in hosts:
        key = h.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(h)
    return deduped


def _build_mcp_http_app(
    port: int,
    allowed_hosts_env: str | None = None,
    public_base: str | None = None,
) -> Any:
    return mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=_compute_allowed_hosts(
                port,
                allowed_hosts_env=allowed_hosts_env,
                public_base=public_base,
            ),
        ),
    )


class McpBearerAuthASGI:
    """Constant-time multi-principal Bearer token auth wrapper around Streamable HTTP /mcp."""

    def __init__(self, target_app: Any):
        self.target_app = target_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        t0 = time.monotonic()
        auth_values = [
            v.decode("latin1")
            for k, v in (scope.get("headers") or ())
            if k.lower() == b"authorization"
        ]
        principal = _verify_bearer_principal(auth_values[0]) if len(auth_values) == 1 else None
        if principal is None:
            body = json.dumps(
                {"detail": {"code": "UNAUTHORIZED", "message": "Invalid or missing Bearer token"}}
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            log.info("audit principal=unauthorized route=/mcp status=401 ms=%.1f", (time.monotonic() - t0) * 1000.0)
            return

        status_holder = {"code": 200}

        async def _send_wrap(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                status_holder["code"] = int(message.get("status", 200))
            await send(message)

        token_ctx = CURRENT_PRINCIPAL.set(principal)
        try:
            await self.target_app(scope, receive, _send_wrap)
        finally:
            CURRENT_PRINCIPAL.reset(token_ctx)
            log.info(
                "audit principal=%s route=/mcp status=%d ms=%.1f",
                principal,
                status_holder["code"],
                (time.monotonic() - t0) * 1000.0,
            )


class RootDispatcherASGI:
    """Dispatch /mcp and /mcp/ directly to Streamable HTTP without 307 redirects."""

    def __init__(self, fastapi_app: Any, mcp_auth_app: Any):
        self.fastapi_app = fastapi_app
        self.mcp_auth_app = mcp_auth_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") in ("/mcp", "/mcp/"):
            if scope.get("path") == "/mcp/":
                scope = dict(scope)
                scope["path"] = "/mcp"
                scope["raw_path"] = b"/mcp"
            await self.mcp_auth_app(scope, receive, send)
            return
        await self.fastapi_app(scope, receive, send)


def _load_required_env() -> dict[str, str]:
    required = [
        "PHOTOS_RAG_DB_USER",
        "PHOTOS_RAG_DB_PASSWORD",
        "PHOTOS_RAG_DSN",
        "PHOTOS_RAG_WALLET_DIR",
        "PHOTOS_RAG_WALLET_PASSWORD",
    ]
    env = dict(os.environ)
    missing = [k for k in required if not env.get(k)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {missing}")
    if not (
        env.get("PHOTOS_RAG_TOKENS_FILE", "").strip()
        or env.get("PHOTOS_RAG_TOKENS_JSON", "").strip()
        or env.get("PHOTOS_RAG_API_TOKEN", "").strip()
    ):
        raise RuntimeError(
            "Missing token configuration (set PHOTOS_RAG_TOKENS_FILE, PHOTOS_RAG_TOKENS_JSON, or PHOTOS_RAG_API_TOKEN)"
        )
    env.setdefault("PHOTOS_RAG_PORT", "28300")
    env.setdefault("PHOTOS_RAG_THUMBS_DB", "./thumbs_safe.sqlite")
    return env


def create_app() -> tuple[RootDispatcherASGI, int]:
    env = _load_required_env()
    port = int(env["PHOTOS_RAG_PORT"])
    mcp_http_app = _build_mcp_http_app(port)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        STATE.token_verifiers = _load_token_verifiers(env)
        STATE.port = port
        STATE.sheet_sem = asyncio.Semaphore(2)
        async with AsyncExitStack() as stack:
            STATE.thumbs = ThumbsStore(env["PHOTOS_RAG_THUMBS_DB"])
            stack.callback(STATE.thumbs.close)
            STATE.embedder = QueryEmbedder(env.get("GEMINI_API_KEY", ""))
            stack.push_async_callback(STATE.embedder.close)
            STATE.db = PhotosDB(env)
            stack.callback(STATE.db.close)
            log.info(
                "photos-rag-mcp initialized on port=%d principals=%d gemini_configured=%s",
                port,
                len(STATE.token_verifiers),
                STATE.embedder.configured,
            )
            await stack.enter_async_context(mcp_http_app.router.lifespan_context(mcp_http_app))
            yield
            log.info("photos-rag-mcp shutdown starting")
        log.info("photos-rag-mcp shutdown complete")

    app = FastAPI(title="photos-rag-mcp", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def _audit_middleware(request: Request, call_next: Any) -> Response:
        if not request.url.path.startswith("/v1/"):
            return await call_next(request)
        t0 = time.monotonic()
        request.state.principal = "anonymous"
        resp = await call_next(request)
        log.info(
            "audit principal=%s route=%s status=%d ms=%.1f",
            request.state.principal,
            request.url.path.rsplit("/", 1)[0] if request.url.path.count("/") >= 4 else request.url.path,
            resp.status_code,
            (time.monotonic() - t0) * 1000.0,
        )
        return resp

    @app.get("/health")
    async def health() -> dict[str, Any]:
        import asyncio

        db_ok = False
        thumbs_ok = False
        asset_count: int | None = None
        vector_count: int | None = None
        thumbs_count: int | None = None
        indexes: dict[str, bool] = {"text_index": False, "txt_ivf": False, "img_ivf": False}
        if STATE.db is not None:
            try:
                snap = await asyncio.to_thread(STATE.db.health_snapshot)
                db_ok = bool(snap["db_ok"])
                asset_count = snap["asset_count"]
                vector_count = snap["vector_count"]
                indexes = snap["indexes"]
            except Exception as exc:
                log.warning("health db check failed: %s", type(exc).__name__)
        if STATE.thumbs is not None:
            try:
                thumbs_count = await asyncio.to_thread(STATE.thumbs.count)
                thumbs_ok = True
            except Exception as exc:
                log.warning("health thumbs check failed: %s", type(exc).__name__)
        gem_cfg = bool(STATE.embedder and STATE.embedder.configured)
        qcache = STATE.embedder.cache_stats() if STATE.embedder else {"size": 0, "hits": 0, "misses": 0}
        return {
            "status": "ok" if (db_ok and thumbs_ok) else "degraded",
            "service": "photos-rag-mcp",
            "db_ok": db_ok,
            "thumbs_ok": thumbs_ok,
            "asset_count": asset_count,
            "vector_count": vector_count,
            "thumbs_count": thumbs_count,
            "gemini_configured": gem_cfg,
            "indexes": indexes,
            "query_cache": qcache,
        }

    @app.get("/v1/photos/search", dependencies=[Depends(require_auth)])
    async def api_search(
        q: str = Query(default="", max_length=1000),
        limit: int = Query(default=20, ge=1, le=100),
        media_type: str | None = Query(default=None, max_length=32),
        year: int | None = Query(default=None, ge=1900, le=2100),
        year_min: int | None = Query(default=None, ge=1900, le=2100),
        year_max: int | None = Query(default=None, ge=1900, le=2100),
        month: int | None = Query(default=None, ge=1, le=12),
        is_favorite: bool | None = Query(default=None),
        album: str | None = Query(default=None, max_length=200),
        person: str | None = Query(default=None, max_length=200),
        cat: str | None = Query(default=None, max_length=200),
        admin_region: str | None = Query(default=None, max_length=200),
        scene: str | None = Query(default=None, max_length=200),
        mood: str | None = Query(default=None, max_length=200),
        season: str | None = Query(default=None, max_length=100),
        min_quality: float | None = Query(default=None, ge=0.0),
        has_gps: bool | None = Query(default=None),
        mode: str = Query(default="hybrid", max_length=32),
    ) -> dict[str, Any]:
        try:
            return await _exec_search(
                query=q,
                limit=limit,
                media_type=media_type,
                year=year,
                year_min=year_min,
                year_max=year_max,
                month=month,
                is_favorite=is_favorite,
                album=album,
                person=person,
                cat=cat,
                admin_region=admin_region,
                scene=scene,
                mood=mood,
                season=season,
                min_quality=min_quality,
                has_gps=has_gps,
                mode=mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"code": "BAD_REQUEST", "message": str(exc)})
        except Exception as exc:
            log.warning("api_search error: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={"code": "BACKEND_UNAVAILABLE", "message": type(exc).__name__})

    @app.get("/v1/photos/asset/{uuid}", dependencies=[Depends(require_auth)])
    async def api_asset(uuid: str) -> dict[str, Any]:
        import asyncio

        u = _normalize_uuid(uuid)
        if not u:
            raise _not_found()
        db, _, _ = _require_state()
        try:
            meta = await asyncio.to_thread(db.get_asset, u)
        except Exception as exc:
            log.warning("api_asset error: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={"code": "BACKEND_UNAVAILABLE", "message": type(exc).__name__})
        if meta is None:
            raise _not_found()
        return meta

    @app.get("/v1/photos/thumb/{uuid}", dependencies=[Depends(require_auth)])
    async def api_thumb(
        uuid: str,
        format: str = Query(default="webp", max_length=16),
        max_side: int | None = Query(default=None, ge=64, le=1024),
    ) -> Response:
        import asyncio

        u = _normalize_uuid(uuid)
        if not u:
            raise _not_found()
        db, thumbs, _ = _require_state()
        # Zero-PHI fail-closed: verify canonical SAFE presence in PHOTO_ASSET first.
        try:
            exists = await asyncio.to_thread(db.asset_exists, u)
        except Exception as exc:
            log.warning("api_thumb asset check error: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={"code": "BACKEND_UNAVAILABLE", "message": type(exc).__name__})
        if not exists:
            raise _not_found()
        try:
            rendered = await asyncio.to_thread(thumbs.render_thumb, u, format, max_side)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"code": "BAD_REQUEST", "message": str(exc)})
        except Exception as exc:
            log.warning("api_thumb render error: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={"code": "THUMB_ERROR", "message": type(exc).__name__})
        if rendered is None:
            raise _not_found()
        img_bytes, mime, etag = rendered
        return Response(
            content=img_bytes,
            media_type=mime,
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "ETag": f'"{etag}"',
            },
        )

    @app.get("/v1/photos/contact-sheet", dependencies=[Depends(require_auth)])
    async def api_contact_sheet(
        uuids: str = Query(..., max_length=2000),
        cols: int = Query(default=4, ge=1, le=8),
        tile_size: int = Query(default=384, ge=128, le=640),
        labels: bool = Query(default=True),
    ) -> Response:
        raw_list = [part.strip() for part in uuids.split(",") if part.strip()]
        if not raw_list:
            raise HTTPException(status_code=400, detail={"code": "BAD_REQUEST", "message": "uuids required"})
        try:
            out = await _exec_contact_sheet(raw_list, cols=cols, tile_size=tile_size, labels=labels)
        except Exception as exc:
            log.warning("api_contact_sheet error: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={"code": "BACKEND_UNAVAILABLE", "message": type(exc).__name__})
        if out is None:
            raise _not_found()
        jpeg_bytes, _, _ = out
        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/v1/photos/similar/{uuid}", dependencies=[Depends(require_auth)])
    async def api_similar(
        uuid: str,
        limit: int = Query(default=20, ge=1, le=100),
        modality: str = Query(default="image", max_length=16),
        same_year_only: bool = Query(default=False),
        exclude_self: bool = Query(default=True),
    ) -> dict[str, Any]:
        import asyncio

        u = _normalize_uuid(uuid)
        if not u:
            raise _not_found()
        db, _, _ = _require_state()
        try:
            res = await asyncio.to_thread(
                db.similar_sync,
                u,
                limit=limit,
                modality=modality,
                same_year_only=same_year_only,
                exclude_self=exclude_self,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"code": "BAD_REQUEST", "message": str(exc)})
        except Exception as exc:
            log.warning("api_similar error: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={"code": "BACKEND_UNAVAILABLE", "message": type(exc).__name__})
        if res is None:
            raise _not_found()
        return res

    @app.get("/v1/photos/stats", dependencies=[Depends(require_auth)])
    async def api_stats() -> dict[str, Any]:
        import asyncio

        db, thumbs, _ = _require_state()
        try:
            t_cnt = await asyncio.to_thread(thumbs.count)
            return await asyncio.to_thread(db.stats_sync, thumbs_count=t_cnt)
        except Exception as exc:
            log.warning("api_stats error: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail={"code": "BACKEND_UNAVAILABLE", "message": type(exc).__name__})

    dispatcher = RootDispatcherASGI(app, McpBearerAuthASGI(mcp_http_app))
    return dispatcher, port


def _bind_loopback(port: int) -> list[socket.socket]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(128)
    sock.setblocking(False)
    return [sock]


def main() -> None:
    try:
        faulthandler.enable(all_threads=True)
        if hasattr(signal, "SIGUSR2"):
            faulthandler.register(signal.SIGUSR2, all_threads=True)
    except (AttributeError, ValueError, RuntimeError):
        pass
    asgi_app, port = create_app()
    socks = _bind_loopback(port)
    try:
        config = uvicorn.Config(
            asgi_app,
            log_level="warning",
            proxy_headers=False,
            timeout_graceful_shutdown=15,
        )
        server = uvicorn.Server(config)
        server.run(sockets=socks)
    finally:
        for s in socks:
            s.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.error("Fatal startup error: %s", type(exc).__name__)
        sys.exit(1)
