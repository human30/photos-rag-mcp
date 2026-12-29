#!/usr/bin/env python3
"""Bulk-load validated multimodal photo RAG bundle into Oracle ADB PHOTOS_RAG schema."""
from __future__ import annotations

import argparse
import array
import datetime
import json
import os
import pathlib
import statistics
import sys
import time
from typing import Any

import numpy as np
import oracledb

EXPECTED_DIM = 1536
BATCH_SIZE = 500
LEXER_NAME = "PHOTOS_KR_LEXER"
TEXT_INDEX_NAME = "IDX_PHOTO_ASSET_SEARCH_DOC"
FK_NAME = "FK_PHOTO_VECTOR_ASSET"
EXACT_P50_IVF_THRESHOLD_MS = 450.0

ASSET_COLS = [
    "uuid",
    "media_type",
    "orig_filename",
    "orig_date",
    "orig_year",
    "orig_month",
    "width",
    "height",
    "duration_sec",
    "is_favorite",
    "lat",
    "lon",
    "place_name",
    "admin_region",
    "albums_json",
    "people_text",
    "cats_text",
    "caption_ko",
    "keywords_text",
    "scene",
    "mood",
    "season",
    "ocr_text",
    "transcript_text",
    "audio_events_text",
    "quality_score",
    "top500_rank",
    "year_best_rank",
    "search_doc",
    "gdrive_orig_id",
    "gdrive_thumb_pack_id",
    "thumb_sha256",
]

CLOB_COLS = {"albums_json", "ocr_text", "transcript_text", "search_doc"}
INT_COLS = {"orig_year", "orig_month", "width", "height", "top500_rank", "year_best_rank"}
FLOAT_COLS = {"duration_sec", "lat", "lon", "quality_score"}

# (max_chars, is_ascii_byte_col)
VARCHAR_LIMITS: dict[str, tuple[int, bool]] = {
    "uuid": (36, True),
    "media_type": (20, True),
    "orig_filename": (512, False),
    "orig_date": (32, True),
    "place_name": (256, False),
    "admin_region": (128, False),
    "people_text": (2000, False),
    "cats_text": (500, False),
    "caption_ko": (4000, False),
    "keywords_text": (4000, False),
    "scene": (128, False),
    "mood": (128, False),
    "season": (64, False),
    "audio_events_text": (1000, False),
    "gdrive_orig_id": (128, True),
    "gdrive_thumb_pack_id": (128, True),
    "thumb_sha256": (64, True),
}


def _parse_env_file(path: pathlib.Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        parsed[k] = v
    return parsed


def load_env(path: pathlib.Path | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    candidate = path
    if candidate is None:
        env_override = os.environ.get("PHOTOS_RAG_ENV_FILE", "").strip()
        if env_override:
            candidate = pathlib.Path(env_override).expanduser()
        else:
            local_dotenv = pathlib.Path(".env")
            if local_dotenv.is_file():
                candidate = local_dotenv
    if candidate is not None:
        if not candidate.exists():
            raise RuntimeError(f"Missing env file: {candidate}")
        env.update(_parse_env_file(candidate))
    env.update(os.environ)
    for req in (
        "PHOTOS_RAG_DB_USER",
        "PHOTOS_RAG_DB_PASSWORD",
        "PHOTOS_RAG_DSN",
        "PHOTOS_RAG_WALLET_DIR",
        "PHOTOS_RAG_WALLET_PASSWORD",
    ):
        if not env.get(req):
            raise RuntimeError(f"Missing required env key: {req}")
    return env


def index_exists(cur: oracledb.Cursor, name: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM user_indexes WHERE index_name = :i",
        i=name.upper(),
    )
    return int(cur.fetchone()[0]) > 0


def constraint_exists(cur: oracledb.Cursor, name: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM user_constraints WHERE constraint_name = :c",
        c=name.upper(),
    )
    return int(cur.fetchone()[0]) > 0


def truncate_utf8_bytes(s: str, max_bytes: int) -> str:
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return s
    return b[:max_bytes].decode("utf-8", errors="ignore")


def coerce_int(val: Any, col: str, uuid_val: str) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid int for {col} uuid={uuid_val}: {val!r}") from exc


def coerce_float(val: Any, col: str, uuid_val: str) -> float | None:
    if val is None or val == "":
        return None
    f = float(val)
    if not np.isfinite(f):
        raise RuntimeError(f"Non-finite float for {col} uuid={uuid_val}: {val!r}")
    return f


def coerce_row(
    rec: dict[str, Any], trunc_counts: dict[str, int]
) -> tuple[Any, ...]:
    uuid_val = rec.get("uuid")
    if not isinstance(uuid_val, str) or not uuid_val.strip():
        raise RuntimeError(f"Missing or invalid uuid in asset row: {uuid_val!r}")
    uuid_val = uuid_val.strip()
    if len(uuid_val) > 36:
        raise RuntimeError(f"uuid exceeds 36 chars: {uuid_val!r}")

    out: list[Any] = []
    for col in ASSET_COLS:
        if col == "uuid":
            out.append(uuid_val)
            continue
        if col == "media_type":
            mt = rec.get("media_type")
            if not isinstance(mt, str) or not mt.strip():
                raise RuntimeError(f"Missing media_type for uuid={uuid_val}")
            s = mt.strip()
            if len(s.encode("utf-8")) > 20:
                s = truncate_utf8_bytes(s, 20)
                trunc_counts[col] = trunc_counts.get(col, 0) + 1
            out.append(s)
            continue
        if col == "is_favorite":
            out.append(1 if rec.get("is_favorite") else 0)
            continue
        if col == "albums_json":
            raw = rec.get("albums_json")
            if raw is None and "albums" in rec:
                raw = rec.get("albums")
            if raw is None:
                out.append(None)
            elif isinstance(raw, str):
                out.append(raw)
            else:
                out.append(json.dumps(raw, ensure_ascii=False))
            continue
        if col in CLOB_COLS:
            raw = rec.get(col)
            if raw is None:
                out.append(None)
            elif isinstance(raw, str):
                out.append(raw)
            else:
                out.append(json.dumps(raw, ensure_ascii=False))
            continue
        if col in INT_COLS:
            out.append(coerce_int(rec.get(col), col, uuid_val))
            continue
        if col in FLOAT_COLS:
            out.append(coerce_float(rec.get(col), col, uuid_val))
            continue

        # VARCHAR2 column
        raw = rec.get(col)
        if raw is None:
            out.append(None)
            continue
        s = raw if isinstance(raw, str) else str(raw)
        max_len, byte_mode = VARCHAR_LIMITS[col]
        if byte_mode:
            if len(s.encode("utf-8")) > max_len:
                s = truncate_utf8_bytes(s, max_len)
                trunc_counts[col] = trunc_counts.get(col, 0) + 1
        else:
            if len(s) > max_len:
                s = s[:max_len]
                trunc_counts[col] = trunc_counts.get(col, 0) + 1
            # Oracle EXTENDED VARCHAR2 hard cap is 32767 bytes
            if len(s.encode("utf-8")) > 32767:
                s = truncate_utf8_bytes(s, 32767)
                trunc_counts[col] = trunc_counts.get(col, 0) + 1
        out.append(s)
    return tuple(out)


def to_f32_array(row_f16: np.ndarray) -> array.array:
    row_f32 = np.ascontiguousarray(row_f16, dtype=np.float32)
    arr = array.array("f")
    arr.frombytes(row_f32.tobytes())
    return arr


def validate_vectors(name: str, mat: np.ndarray, expected_n: int) -> int:
    if mat.ndim != 2:
        raise RuntimeError(f"{name} must be 2D, got shape={mat.shape}")
    if mat.shape[0] != expected_n:
        raise RuntimeError(
            f"{name} row count mismatch: shape={mat.shape} expected_n={expected_n}"
        )
    if mat.shape[1] != EXPECTED_DIM:
        raise RuntimeError(
            f"{name} dim mismatch: dim={mat.shape[1]} expected={EXPECTED_DIM}"
        )
    if mat.dtype not in (np.float16, np.float32):
        raise RuntimeError(f"{name} unexpected dtype: {mat.dtype}")

    zero_norm_count = 0
    chunk = 4096
    for start in range(0, expected_n, chunk):
        sl = mat[start : start + chunk]
        if not bool(np.isfinite(sl).all()):
            raise RuntimeError(f"{name} contains NaN/Inf in rows [{start}, {start + len(sl)})")
        norms = np.linalg.norm(sl.astype(np.float32), axis=1)
        zero_norm_count += int(np.sum(norms == 0.0))
    return zero_norm_count


def load_and_validate_bundle(
    bundle_dir: pathlib.Path,
) -> tuple[
    list[str],
    list[tuple[Any, ...]],
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    dict[str, Any],
]:
    required_files = [
        "assets.jsonl",
        "txt_emb.f16.npy",
        "img_emb.f16.npy",
        "uuids.json",
        "meta.json",
    ]
    missing = [f for f in required_files if not (bundle_dir / f).is_file()]
    if missing:
        raise RuntimeError(f"Bundle missing required files in {bundle_dir}: {missing}")

    meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise RuntimeError("meta.json must be a JSON object")

    quarantined_set: set[str] = set()
    for qkey in ("quarantined_uuids", "quarantine_uuids", "quarantined"):
        qval = meta.get(qkey)
        if isinstance(qval, list):
            quarantined_set.update(str(x).strip() for x in qval if x)

    raw_uuids = json.loads((bundle_dir / "uuids.json").read_text(encoding="utf-8"))
    if not isinstance(raw_uuids, list) or not all(
        isinstance(u, str) and u.strip() for u in raw_uuids
    ):
        raise RuntimeError("uuids.json must be a JSON list of non-empty strings")
    uuids = [u.strip() for u in raw_uuids]
    n = len(uuids)
    if n == 0:
        raise RuntimeError("Bundle contains 0 UUIDs")
    if len(set(uuids)) != n:
        dup_cnt = n - len(set(uuids))
        raise RuntimeError(f"uuids.json contains {dup_cnt} duplicate UUID(s)")

    q_overlap = quarantined_set.intersection(uuids)
    if q_overlap:
        raise RuntimeError(
            f"Quarantined UUID(s) present in uuids.json: count={len(q_overlap)}"
        )

    uuid_to_idx = {u: i for i, u in enumerate(uuids)}
    asset_rows_by_idx: list[tuple[Any, ...] | None] = [None] * n
    trunc_counts: dict[str, int] = {}
    seen_asset_uuids: set[str] = set()
    asset_count = 0

    with (bundle_dir / "assets.jsonl").open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s:
                continue
            rec = json.loads(s)
            if not isinstance(rec, dict):
                raise RuntimeError(f"assets.jsonl line {line_no} is not a JSON object")
            u = rec.get("uuid")
            if not isinstance(u, str) or not u.strip():
                raise RuntimeError(f"assets.jsonl line {line_no} missing uuid")
            u = u.strip()
            if u in seen_asset_uuids:
                raise RuntimeError(f"Duplicate uuid in assets.jsonl: {u}")
            if (
                rec.get("quarantined") is True
                or rec.get("is_quarantined") is True
                or str(rec.get("status", "")).lower() == "quarantined"
                or u in quarantined_set
            ):
                raise RuntimeError(f"Quarantined uuid found in assets.jsonl: {u}")
            if u not in uuid_to_idx:
                raise RuntimeError(f"assets.jsonl uuid not present in uuids.json: {u}")
            seen_asset_uuids.add(u)
            asset_rows_by_idx[uuid_to_idx[u]] = coerce_row(rec, trunc_counts)
            asset_count += 1

    if asset_count != n or len(seen_asset_uuids) != n:
        raise RuntimeError(
            f"assets.jsonl count mismatch: assets={asset_count} uuids={n}"
        )

    asset_rows: list[tuple[Any, ...]] = []
    for i, row in enumerate(asset_rows_by_idx):
        if row is None:
            raise RuntimeError(f"Missing asset row for uuid={uuids[i]}")
        asset_rows.append(row)

    txt_emb = np.load(bundle_dir / "txt_emb.f16.npy")
    img_emb = np.load(bundle_dir / "img_emb.f16.npy")
    txt_zero = validate_vectors("txt_emb.f16.npy", txt_emb, n)
    img_zero = validate_vectors("img_emb.f16.npy", img_emb, n)

    stats = {
        "row_count": n,
        "txt_shape": list(txt_emb.shape),
        "img_shape": list(img_emb.shape),
        "txt_dtype": str(txt_emb.dtype),
        "img_dtype": str(img_emb.dtype),
        "txt_zero_norm_count": txt_zero,
        "img_zero_norm_count": img_zero,
        "quarantined_list_len": len(quarantined_set),
        "truncated_field_counts": trunc_counts,
    }
    return uuids, asset_rows, txt_emb, img_emb, meta, stats


def build_query_vectors(mat: np.ndarray, trials: int = 5) -> list[array.array]:
    n = mat.shape[0]
    rng = np.random.default_rng(20261229)
    queries: list[array.array] = []
    for _ in range(trials):
        idx = int(rng.integers(0, n))
        v = mat[idx].astype(np.float32).copy()
        norm = float(np.linalg.norm(v))
        if norm == 0.0:
            v = rng.standard_normal(EXPECTED_DIM, dtype=np.float32)
            v /= float(np.linalg.norm(v))
        else:
            v /= norm
        arr = array.array("f")
        arr.frombytes(np.ascontiguousarray(v, dtype=np.float32).tobytes())
        queries.append(arr)
    return queries


def bench_vector_col(
    cur: oracledb.Cursor,
    col: str,
    queries: list[array.array],
    approx: bool,
) -> dict[str, float]:
    if col not in ("txt_emb", "img_emb"):
        raise RuntimeError(f"Unsupported vector column: {col}")
    if approx:
        sql = (
            f"SELECT uuid, VECTOR_DISTANCE({col}, :q, COSINE) AS dist "
            "FROM PHOTO_VECTOR ORDER BY dist FETCH APPROX FIRST 20 ROWS ONLY"
        )
    else:
        sql = (
            f"SELECT /*+ NO_INDEX(v) */ uuid, VECTOR_DISTANCE({col}, :q, COSINE) AS dist "
            "FROM PHOTO_VECTOR v ORDER BY dist FETCH FIRST 20 ROWS ONLY"
        )
    cur.setinputsizes(q=oracledb.DB_TYPE_VECTOR)
    # Warmup
    cur.execute(sql, q=queries[0])
    cur.fetchall()

    timings_ms: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        cur.execute(sql, q=q)
        cur.fetchall()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": round(float(statistics.median(timings_ms)), 2),
        "p95_ms": round(float(np.percentile(timings_ms, 95)), 2),
        "min_ms": round(float(min(timings_ms)), 2),
        "max_ms": round(float(max(timings_ms)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load validated multimodal photo RAG bundle into Oracle ADB PHOTOS_RAG."
    )
    parser.add_argument(
        "--bundle-dir",
        required=True,
        type=pathlib.Path,
        help="Directory containing assets.jsonl, txt_emb.f16.npy, img_emb.f16.npy, uuids.json, meta.json",
    )
    parser.add_argument(
        "--env-file",
        type=pathlib.Path,
        default=None,
        help="Optional env file path (defaults to PHOTOS_RAG_ENV_FILE, ./.env, or process env).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate bundle locally without writing to Oracle ADB",
    )
    args = parser.parse_args()

    bundle_dir = args.bundle_dir.expanduser().resolve()
    t_start = time.perf_counter()
    uuids, asset_rows, txt_emb, img_emb, meta, val_stats = load_and_validate_bundle(
        bundle_dir
    )
    n = len(uuids)
    print(f"VALIDATE_OK {json.dumps(val_stats, ensure_ascii=False)}")

    if args.dry_run:
        print("DRY_RUN_COMPLETE (no DB writes)")
        return

    env = load_env(args.env_file.expanduser() if args.env_file else None)

    asset_placeholders = ", ".join(f":{i + 1}" for i in range(len(ASSET_COLS)))
    asset_insert_sql = (
        f"INSERT INTO PHOTO_ASSET ({', '.join(ASSET_COLS)}) VALUES ({asset_placeholders})"
    )
    asset_input_sizes = [
        oracledb.DB_TYPE_CLOB if col in CLOB_COLS else None for col in ASSET_COLS
    ]
    vec_insert_sql = (
        "INSERT INTO PHOTO_VECTOR (uuid, txt_emb, img_emb) VALUES (:1, :2, :3)"
    )

    with oracledb.connect(
        user=env["PHOTOS_RAG_DB_USER"],
        password=env["PHOTOS_RAG_DB_PASSWORD"],
        dsn=env["PHOTOS_RAG_DSN"],
        config_dir=env["PHOTOS_RAG_WALLET_DIR"],
        wallet_location=env["PHOTOS_RAG_WALLET_DIR"],
        wallet_password=env["PHOTOS_RAG_WALLET_PASSWORD"],
    ) as conn:
        with conn.cursor() as cur:
            # Drop text/vector indexes before bulk reload for speed
            for drop_idx in (
                TEXT_INDEX_NAME,
                "IDX_PHOTO_VECTOR_TXT_IVF",
                "IDX_PHOTO_VECTOR_IMG_IVF",
            ):
                if index_exists(cur, drop_idx):
                    cur.execute(f"DROP INDEX {drop_idx} FORCE" if drop_idx == TEXT_INDEX_NAME else f"DROP INDEX {drop_idx}")
                    print(f"DROPPED_INDEX: {drop_idx}")

            fk_present = constraint_exists(cur, FK_NAME)
            if fk_present:
                cur.execute(f"ALTER TABLE PHOTO_VECTOR DISABLE CONSTRAINT {FK_NAME}")

            cur.execute("TRUNCATE TABLE PHOTO_VECTOR")
            cur.execute("TRUNCATE TABLE PHOTO_ASSET")
            print("TRUNCATED: PHOTO_VECTOR, PHOTO_ASSET")

            # Bulk load PHOTO_ASSET
            t_asset = time.perf_counter()
            cur.setinputsizes(*asset_input_sizes)
            for start in range(0, n, BATCH_SIZE):
                batch = asset_rows[start : start + BATCH_SIZE]
                cur.executemany(asset_insert_sql, batch)
                conn.commit()
            print(
                f"LOADED_PHOTO_ASSET rows={n} elapsed_s={time.perf_counter() - t_asset:.2f}"
            )

            # Bulk load PHOTO_VECTOR (float16 -> float32 array.array('f'))
            t_vec = time.perf_counter()
            cur.setinputsizes(
                oracledb.DB_TYPE_VARCHAR,
                oracledb.DB_TYPE_VECTOR,
                oracledb.DB_TYPE_VECTOR,
            )
            for start in range(0, n, BATCH_SIZE):
                end = min(start + BATCH_SIZE, n)
                batch_vec = [
                    (
                        uuids[i],
                        to_f32_array(txt_emb[i]),
                        to_f32_array(img_emb[i]),
                    )
                    for i in range(start, end)
                ]
                cur.executemany(vec_insert_sql, batch_vec)
                conn.commit()
            print(
                f"LOADED_PHOTO_VECTOR rows={n} elapsed_s={time.perf_counter() - t_vec:.2f}"
            )

            if fk_present:
                cur.execute(f"ALTER TABLE PHOTO_VECTOR ENABLE CONSTRAINT {FK_NAME}")
                print(f"ENABLED_CONSTRAINT: {FK_NAME}")

            # Verify exact row counts
            cur.execute("SELECT COUNT(*) FROM PHOTO_ASSET")
            c_asset = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM PHOTO_VECTOR")
            c_vec = int(cur.fetchone()[0])
            if c_asset != n or c_vec != n:
                raise RuntimeError(
                    f"Post-load count mismatch: expected={n} asset={c_asset} vec={c_vec}"
                )
            print(f"COUNT_VERIFIED asset={c_asset} vector={c_vec}")

            # Build Oracle Text index after bulk load
            t_txt = time.perf_counter()
            cur.execute(
                f"""
                CREATE INDEX {TEXT_INDEX_NAME} ON PHOTO_ASSET(search_doc)
                INDEXTYPE IS CTXSYS.CONTEXT
                PARAMETERS ('LEXER {LEXER_NAME} SYNC (ON COMMIT)')
                """
            )
            print(
                f"CREATED_TEXT_INDEX: {TEXT_INDEX_NAME} elapsed_s={time.perf_counter() - t_txt:.2f}"
            )

            # Upsert meta.json into PHOTO_SYNC_META
            meta_items: list[tuple[str, str]] = []
            for k, v in meta.items():
                mk = str(k)[:128]
                mv = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                meta_items.append((mk, mv))
            meta_items.append(("loaded_row_count", str(n)))
            meta_items.append(
                ("loaded_at_utc", datetime.datetime.now(datetime.timezone.utc).isoformat())
            )
            cur.setinputsizes(oracledb.DB_TYPE_VARCHAR, oracledb.DB_TYPE_CLOB)
            for mk, mv in meta_items:
                cur.execute(
                    """
                    MERGE INTO PHOTO_SYNC_META t
                    USING (SELECT :1 AS meta_key, :2 AS meta_val FROM DUAL) s
                    ON (t.meta_key = s.meta_key)
                    WHEN MATCHED THEN
                        UPDATE SET t.meta_val = s.meta_val, t.updated_at = SYSTIMESTAMP
                    WHEN NOT MATCHED THEN
                        INSERT (meta_key, meta_val, updated_at)
                        VALUES (s.meta_key, s.meta_val, SYSTIMESTAMP)
                    """,
                    [mk, mv],
                )
            conn.commit()
            print(f"SYNC_META_OK keys={len(meta_items)}")

            # Gather optimizer stats
            t_stats = time.perf_counter()
            cur.execute("BEGIN DBMS_STATS.GATHER_SCHEMA_STATS('PHOTOS_RAG'); END;")
            print(f"GATHER_STATS_OK elapsed_s={time.perf_counter() - t_stats:.2f}")

            # Benchmark Exact Cosine Search (5 trials each)
            txt_q = build_query_vectors(txt_emb, trials=5)
            img_q = build_query_vectors(img_emb, trials=5)
            exact_txt = bench_vector_col(cur, "txt_emb", txt_q, approx=False)
            exact_img = bench_vector_col(cur, "img_emb", img_q, approx=False)
            print(f"BENCH_EXACT txt={exact_txt} img={exact_img}")

            # Build disk-backed IVF ONLY if Exact p50 > 450 ms (NEVER HNSW on 1 ECPU!)
            ivf_results: dict[str, Any] = {}
            for col, exact_res, idx_name, queries in [
                ("txt_emb", exact_txt, "IDX_PHOTO_VECTOR_TXT_IVF", txt_q),
                ("img_emb", exact_img, "IDX_PHOTO_VECTOR_IMG_IVF", img_q),
            ]:
                if exact_res["p50_ms"] > EXACT_P50_IVF_THRESHOLD_MS:
                    t_ivf = time.perf_counter()
                    cur.execute(
                        f"""
                        CREATE VECTOR INDEX {idx_name} ON PHOTO_VECTOR({col})
                        ORGANIZATION NEIGHBOR PARTITIONS
                        DISTANCE COSINE
                        WITH TARGET ACCURACY 95
                        """
                    )
                    build_s = round(time.perf_counter() - t_ivf, 2)
                    ivf_bench = bench_vector_col(cur, col, queries, approx=True)
                    ivf_results[col] = {
                        "index": idx_name,
                        "build_s": build_s,
                        "approx_bench": ivf_bench,
                    }
                    print(f"BUILT_IVF col={col} index={idx_name} build_s={build_s} bench={ivf_bench}")
            if not ivf_results:
                print(
                    f"IVF_SKIPPED (exact p50 <= {EXACT_P50_IVF_THRESHOLD_MS:.0f} ms for both txt_emb and img_emb)"
                )

            # Check tablespace MB used via user_segments
            cur.execute(
                """
                SELECT segment_name, segment_type,
                       ROUND(SUM(bytes) / 1024 / 1024, 2) AS mb
                  FROM user_segments
                 GROUP BY segment_name, segment_type
                 ORDER BY mb DESC
                """
            )
            segs = [[r[0], r[1], float(r[2])] for r in cur.fetchall()]
            total_mb = round(sum(s[2] for s in segs), 2)
            print(f"USER_SEGMENTS_TOTAL_MB={total_mb}")
            for s in segs[:20]:
                print(f"  SEG {s[0]} ({s[1]}): {s[2]} MB")

            print(f"LOAD_COMPLETE total_elapsed_s={time.perf_counter() - t_start:.2f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
