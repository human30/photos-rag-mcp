# photos-rag-mcp

[한국어 문서 (Korean README)](README.ko.md)

Zero-PHI, fail-closed **Multimodal Photo Archive Hybrid RAG & MCP Server** backed by **Oracle AI Database (23ai/26ai)**, **Gemini Embedding 2 (`1536d`)**, and a pre-packed read-only **SQLite WebP thumbnail store**.

Designed for autonomous AI agents (Antigravity, Claude Code, Codex, Hermes Agent, etc.) to search a personal photo archive by natural language, **visually inspect candidate contact sheets**, expand similar shots, and retrieve metadata + image bytes + optional Google Drive original download links.

## Architecture

```text
AI Agent (MCP Streamable HTTP /mcp  or  REST /v1/photos/*)
        │  Bearer Auth + Reverse Proxy Peer Allowlist
        ▼
photos-rag-mcp (FastAPI + MCPServer, 127.0.0.1:28300)
   ├── Oracle AI Database (23ai/26ai, mTLS)
   │     ├── PHOTO_ASSET   (metadata, captions, OCR, transcripts, albums, Drive IDs)
   │     │     └── IDX_PHOTO_ASSET_SEARCH_DOC (Oracle Text KOREAN_MORPH_LEXER)
   │     └── PHOTO_VECTOR  (txt_emb + img_emb VECTOR(1536, FLOAT32), Exact / disk IVF)
   ├── Gemini Embedding 2  (live query vector, 2.5s timeout, 512 LRU, sparse fallback)
   └── thumbs_safe.sqlite  (read-only 1024px EXIF-stripped WebP pack)
```

### 3-Way Hybrid RRF Search
Queries combine up to three ranked lists via Reciprocal Rank Fusion (`k = 60`, top 60 per branch):
1. **Sparse lexical**: Oracle Text `CONTAINS(search_doc, ...)` with `KOREAN_MORPH_LEXER`
2. **Dense text**: `VECTOR_DISTANCE(txt_emb, :qvec, COSINE)`
3. **Dense image**: `VECTOR_DISTANCE(img_emb, :qvec, COSINE)`

`mode` accepts `hybrid` (default), `text`/`sparse`, `dense`/`vector` (both vector branches), `vector_txt`, or `vector_img`. Any other value is rejected (`400`) before the embedding API is called.

If `GEMINI_API_KEY` is unset, or the embedding call times out (`2.5s`) or fails, **every** mode that needs a query vector, including the vector-only modes, falls back to Oracle Text sparse search. Such responses carry `"degraded": true` and the reason in `warnings` (vector-only modes also add `vector_unavailable_sparse_fallback`). Zero-norm vectors are never evaluated: a zero-norm query embedding triggers the same fallback, and the loader rejects any bundle containing a zero-norm text or image row.

## MCP Tools (5)

| Tool | Purpose |
|------|---------|
| `photo_search` | Hybrid/sparse/semantic search with optional filters (`media_type`, `year`, `year_min`/`year_max`, `month`, `is_favorite`, `album`, `person`, `cat`, `admin_region`, `scene`, `mood`, `season`, `min_quality`, `has_gps`). |
| `photo_contact_sheet` | Builds a labeled JPEG grid (`ImageContent`, up to 24 UUIDs) so agents can visually verify candidate matches in one call. |
| `photo_similar` | Finds visually/semantically similar assets using an anchor UUID's stored `img_emb` / `txt_emb` vector. |
| `photo_get` | Returns full metadata (caption, keywords, OCR, transcript, audio events, GPS, quality, Google Drive links). Set `include_image=True` to attach JPEG image bytes. |
| `photo_stats` | Archive totals, breakdown by media type/year, favorites, GPS coverage, Google Drive sync count, and `PHOTO_SYNC_META`. |

## REST Endpoints

All endpoints except `GET /health` require `Authorization: Bearer <PHOTOS_RAG_API_TOKEN>`.

- `GET /health`
- `GET /v1/photos/search?q=...&limit=20&mode=hybrid`
- `GET /v1/photos/asset/{uuid}`
- `GET /v1/photos/thumb/{uuid}?format=webp|jpeg|png&max_side=1024`
- `GET /v1/photos/contact-sheet?uuids=u1,u2,...&cols=4&tile_size=384`
- `GET /v1/photos/similar/{uuid}?limit=20&modality=image`
- `GET /v1/photos/stats`

## Security Model (Zero-PHI, Fail-Closed)

- **No raw ingestion**: Only pre-vetted, EXIF-stripped SAFE records and thumbnails should be loaded into `PHOTO_ASSET`, `PHOTO_VECTOR`, and `thumbs_safe.sqlite`.
- **Fail-closed UUID checks**: Every lookup validates strict UUID format, verifies membership in `PHOTO_ASSET` (even for thumbnail fetches), and returns `404` for invalid or absent UUIDs without leaking status.
- **Constant-time multi-principal Bearer auth**: Supports per-principal SHA-256 verifiers via `PHOTOS_RAG_TOKENS_FILE` or `PHOTOS_RAG_TOKENS_JSON` (with single-token `PHOTOS_RAG_API_TOKEN` fallback), rejects duplicate `Authorization` headers, verifies via `hmac.compare_digest`, and logs non-PII principal audit lines (never logging tokens, queries, OCR, or Drive URLs).
- **Hardened runtime & caching**: Bounded Oracle pool acquire (`POOL_GETMODE_TIMEDWAIT`), contact-sheet concurrency semaphore, single-flight query embedding cache with response-size cap, `AsyncExitStack` lifespan cleanup, `timeout_graceful_shutdown=15`, and `Cache-Control: private, no-store` on image responses.
- **Loopback bind + DNS rebinding protection**: Binds strictly to `127.0.0.1` (`PHOTOS_RAG_PORT`) and checks `Host` headers against loopback + `PHOTOS_RAG_ALLOWED_HOSTS` + host parsed from `PHOTOS_RAG_PUBLIC_BASE`.
- **No secrets in code**: All database credentials, wallet paths, API tokens, and public URLs come from environment variables.

## Deployment

### 1. Install dependencies
Requires **Python 3.11+** (check with `python3 --version`).
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Configure environment
Copy `.env.example` to `.env` (or pass `--env-file /path/to/photos_rag.env`, `chmod 600`):
```bash
cp .env.example .env
chmod 600 .env
```

### 3. Initialize Oracle schema & load bundle
```bash
.venv/bin/python init_schema.py --env-file /path/to/photos_rag.env
.venv/bin/python load_from_bundle.py --bundle-dir /path/to/bundle --env-file /path/to/photos_rag.env
```

Expected bundle directory contents:
- `assets.jsonl` — one JSON object per asset (`uuid`, `media_type`, metadata, `search_doc`, optional `is_favorite`, `gdrive_orig_id`, `gdrive_thumb_pack_id`, `thumb_sha256`)
- `txt_emb.f16.npy` — `(N, 1536)` float16 L2-normalized text embeddings (no zero-norm rows)
- `img_emb.f16.npy` — `(N, 1536)` float16 L2-normalized image embeddings (no zero-norm rows)
- `uuids.json` — length-`N` JSON array of UUID strings matching matrix row order
- `meta.json` — JSON metadata persisted into `PHOTO_SYNC_META` (optionally including `quarantined_uuids` for an explicit loader safety check)

UUIDs in all three places (assets, matrix manifest, quarantine list) are normalized to canonical uppercase; malformed or duplicate values are rejected. `is_favorite` accepts `true/false`, `1/0`, `yes/no`, `y/n`, `t/f`, `on/off` (as JSON values or strings); missing or blank means not a favorite, and anything else is rejected. Use `--dry-run` to validate a bundle without connecting to Oracle.

**Reload behavior.** Assets, vectors, and metadata are replaced in a single Oracle transaction. Searches keep seeing the previous archive until row counts are verified and the transaction commits; any earlier failure rolls back to it with the foreign key and healthy indexes still in place. Allow enough undo and tablespace for both datasets to coexist briefly. Index refresh, optimizer statistics, and benchmarks run after the commit, so if the loader reports a *post-load maintenance* failure the new archive is already live: fix the cause and rerun. IVF indexes are dropped and rebuilt in this phase, and exact vector search is used meanwhile.

`PHOTO_SYNC_META` is owned by the loader. Each load replaces **all** of its rows with the keys of the current `meta.json` plus `loaded_row_count` and `loaded_at_utc`, so do not store unrelated keys there.

`thumbs_safe.sqlite` schema:
```sql
CREATE TABLE thumbs (
    uuid TEXT PRIMARY KEY,  -- canonical uppercase UUID
    webp BLOB NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    source_tier TEXT NOT NULL
);
```

### 4. Run server (systemd + Caddy)
See templates in [`deploy/photos-rag-mcp.service.example`](deploy/photos-rag-mcp.service.example) and [`deploy/Caddyfile.example`](deploy/Caddyfile.example). The Caddy template serves the app under `/photos-rag` and strips that prefix, so `PHOTOS_RAG_PUBLIC_BASE` must include it for generated `thumb_url` links to work.

## MCP Client Configuration Examples

### Antigravity (`~/.gemini/config/mcp_config.json`)
```json
{
  "mcpServers": {
    "photos-rag": {
      "serverUrl": "https://photos-rag.example.com/photos-rag/mcp",
      "disabled": false,
      "headers": {
        "Authorization": "Bearer <PHOTOS_RAG_API_TOKEN>"
      }
    }
  }
}
```

### Claude Code (`~/.claude.json`)
```json
{
  "mcpServers": {
    "photos-rag": {
      "type": "http",
      "url": "https://photos-rag.example.com/photos-rag/mcp",
      "headers": {
        "Authorization": "Bearer <PHOTOS_RAG_API_TOKEN>"
      }
    }
  }
}
```

### Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.photos-rag]
url = "https://photos-rag.example.com/photos-rag/mcp"
bearer_token_env_var = "PHOTOS_RAG_API_TOKEN"
```

### Hermes Agent (`~/.hermes/config.yaml`)
```yaml
mcp_servers:
  photos-rag:
    url: https://photos-rag.example.com/photos-rag/mcp
    headers:
      Authorization: Bearer <PHOTOS_RAG_API_TOKEN>
    timeout: 60
    tools:
      prompts: false
      resources: false
    sampling:
      enabled: false
    enabled: true
```

## Testing

The unit tests are offline: no Oracle database, network, or API key is needed. Using the virtual environment from step 1 (Python 3.11+):

```bash
.venv/bin/pip install "pytest>=8.0"
.venv/bin/python -m py_compile photos_rag_common.py server.py init_schema.py load_from_bundle.py
.venv/bin/python -m pytest tests/
```

## License

MIT License — see [LICENSE](LICENSE).
