# photos-rag-mcp

[English README](README.md)

**Oracle AI Database (23ai/26ai)**, **Gemini Embedding 2 (`1536d`)**, 읽기 전용 **SQLite WebP 썸네일 팩** 기반의 Zero-PHI·Fail-Closed **멀티모달 사진 보관함 하이브리드 RAG & MCP 서버**입니다.

자율 AI 에이전트(Antigravity, Claude Code, Codex, Hermes Agent 등)가 자연어로 사진을 찾고, **컨택트 시트 이미지로 직접 눈으로 검수**한 뒤, 유사 컷을 확장하고 메타데이터·이미지·선택적 Google Drive 원본 다운로드 링크까지 받아 쓸 수 있도록 설계했습니다.

## 아키텍처

```text
AI 에이전트 (MCP Streamable HTTP /mcp 또는 REST /v1/photos/*)
        │  Bearer 인증 + 리버스 프록시 피어 허용목록
        ▼
photos-rag-mcp (FastAPI + MCPServer, 127.0.0.1:28300)
   ├── Oracle AI Database (23ai/26ai, mTLS)
   │     ├── PHOTO_ASSET   (메타데이터·캡션·OCR·음성전사·앨범·Drive ID)
   │     │     └── IDX_PHOTO_ASSET_SEARCH_DOC (Oracle Text KOREAN_MORPH_LEXER)
   │     └── PHOTO_VECTOR  (txt_emb + img_emb VECTOR(1536, FLOAT32), Exact / disk IVF)
   ├── Gemini Embedding 2  (실시간 질의 임베딩, 2.5초 타임아웃, 512 LRU, sparse 폴백)
   └── thumbs_safe.sqlite  (읽기 전용 1024px EXIF 제거 WebP 팩)
```

### 3-way 하이브리드 RRF 검색
최대 3개 분기 결과를 Reciprocal Rank Fusion (`k = 60`, 분기당 상위 60건)으로 결합합니다.
1. **키워드(형태소)**: Oracle Text `CONTAINS(search_doc, ...)` (`KOREAN_MORPH_LEXER`)
2. **텍스트 임베딩**: `VECTOR_DISTANCE(txt_emb, :qvec, COSINE)`
3. **이미지 임베딩**: `VECTOR_DISTANCE(img_emb, :qvec, COSINE)`

`GEMINI_API_KEY`가 없거나 타임아웃(`2.5s`)·오류가 발생하면 자동으로 Oracle Text 키워드 검색으로 폴백합니다. 영벡터(zero-norm)는 코사인 계산 전 명시적으로 차단합니다.

## MCP 도구 (5종)

| 도구 | 설명 |
|------|------|
| `photo_search` | 하이브리드/키워드/시맨틱 검색 및 필터(`media_type`, `year`, `year_min`/`year_max`, `month`, `is_favorite`, `album`, `person`, `cat`, `admin_region`, `scene`, `mood`, `season`, `min_quality`, `has_gps`). |
| `photo_contact_sheet` | 후보 UUID 최대 24장을 라벨 달린 JPEG 격자(`ImageContent`)로 묶어 반환해 에이전트가 한 번에 시각 검수. |
| `photo_similar` | 기준 사진 UUID의 `img_emb` / `txt_emb` 벡터로 유사 구도·콘셉트·장소 확장. |
| `photo_get` | 전체 메타데이터(캡션·키워드·OCR·음성전사·소리태그·GPS·품질·Drive 링크). `include_image=True` 시 JPEG 이미지 동시 반환. |
| `photo_stats` | 전체 건수, 유형·연도별 분포, 즐겨찾기, GPS 비율, Drive 원본 백업 건수, `PHOTO_SYNC_META`. |

## REST 엔드포인트

`GET /health`를 제외한 모든 경로는 `Authorization: Bearer <PHOTOS_RAG_API_TOKEN>`이 필요합니다.

- `GET /health`
- `GET /v1/photos/search?q=...&limit=20&mode=hybrid`
- `GET /v1/photos/asset/{uuid}`
- `GET /v1/photos/thumb/{uuid}?format=webp|jpeg|png&max_side=1024`
- `GET /v1/photos/contact-sheet?uuids=u1,u2,...&cols=4&tile_size=384`
- `GET /v1/photos/similar/{uuid}?limit=20&modality=image`
- `GET /v1/photos/stats`

## 보안 원칙 (Zero-PHI, Fail-Closed)

- **사전 정제 데이터만 적재**: EXIF가 제거되고 비공개·개인정보가 차단된 SAFE 데이터·썸네일만 `PHOTO_ASSET`, `PHOTO_VECTOR`, `thumbs_safe.sqlite`에 적재하는 것을 전제로 합니다.
- **Fail-Closed UUID 검증**: 썸네일 조회까지 포함해 모든 UUID가 `PHOTO_ASSET`에 존재하는지 확인하며, 형식 오류·미존재 시 `404`만 반환합니다.
- **상수시간 멀티 프린시펄 Bearer 인증**: `PHOTOS_RAG_TOKENS_FILE` / `PHOTOS_RAG_TOKENS_JSON`으로 클라이언트별 SHA-256 verifier를 지원하며(단일 `PHOTOS_RAG_API_TOKEN` 폴백), 중복 `Authorization` 헤더 거부, `hmac.compare_digest` 검증, 비식별(토큰·질의·OCR·URL 제외) 감사 로그를 남깁니다.
- **런타임 안정화**: Oracle 풀 획득 타임아웃(`POOL_GETMODE_TIMEDWAIT`), 컨택트시트 동시성 세마포어, 임베딩 single-flight·응답 크기 제한, `AsyncExitStack` 종료 정리, `timeout_graceful_shutdown=15`, 이미지 응답 `Cache-Control: private, no-store`를 적용했습니다.
- **루프백 바인드 및 DNS 리바인딩 방어**: `127.0.0.1`에만 바인딩하고, `Host` 헤더를 루프백 + `PHOTOS_RAG_ALLOWED_HOSTS` + `PHOTOS_RAG_PUBLIC_BASE` 호스트로 제한합니다.
- **코드 내 시크릿 제로**: DB 계정, 지갑 경로, 토큰, 공개 도메인은 전부 환경변수로 주입합니다.

## 배포 방법

1. 가상환경 생성 및 설치: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
2. 환경파일 작성: `cp .env.example .env && chmod 600 .env` (또는 `--env-file /path/to/photos_rag.env`)
3. 스키마 초기화: `.venv/bin/python init_schema.py --env-file /path/to/photos_rag.env`
4. 번들 적재: `.venv/bin/python load_from_bundle.py --bundle-dir /path/to/bundle --env-file /path/to/photos_rag.env`
   - 필수 파일: `assets.jsonl`, `txt_emb.f16.npy`, `img_emb.f16.npy`, `uuids.json`, `meta.json`
5. 실행 및 프록시 설정: [`deploy/photos-rag-mcp.service.example`](deploy/photos-rag-mcp.service.example), [`deploy/Caddyfile.example`](deploy/Caddyfile.example) 참고.

## 에이전트 연동 예시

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

## 테스트

```bash
python3 -m py_compile server.py init_schema.py load_from_bundle.py
pytest tests/
```

## 라이선스

MIT License — [LICENSE](LICENSE) 참고.
