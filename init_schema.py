#!/usr/bin/env python3
"""Initialize PHOTOS_RAG schema, B-tree indexes, and Korean Oracle Text lexer on Oracle AI Database (23ai/26ai)."""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import oracledb

LEXER_NAME = "PHOTOS_KR_LEXER"
LEXER_TYPE = "KOREAN_MORPH_LEXER"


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
    required = [
        "PHOTOS_RAG_DB_USER",
        "PHOTOS_RAG_DB_PASSWORD",
        "PHOTOS_RAG_DSN",
        "PHOTOS_RAG_WALLET_DIR",
        "PHOTOS_RAG_WALLET_PASSWORD",
    ]
    missing = [k for k in required if not env.get(k)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {missing}")
    return env


def table_exists(cur: oracledb.Cursor, name: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM user_tables WHERE table_name = :t",
        t=name.upper(),
    )
    return int(cur.fetchone()[0]) > 0


def index_exists(cur: oracledb.Cursor, name: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM user_indexes WHERE index_name = :i",
        i=name.upper(),
    )
    return int(cur.fetchone()[0]) > 0


def pref_exists(cur: oracledb.Cursor, name: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM ctx_user_preferences WHERE pre_name = :p",
        p=name.upper(),
    )
    return int(cur.fetchone()[0]) > 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize PHOTOS_RAG schema on Oracle AI Database (23ai/26ai)."
    )
    parser.add_argument(
        "--env-file",
        type=pathlib.Path,
        default=None,
        help="Optional env file path (defaults to PHOTOS_RAG_ENV_FILE, ./.env, or process env).",
    )
    args = parser.parse_args()
    env = load_env(args.env_file.expanduser() if args.env_file else None)

    t0 = time.perf_counter()
    with oracledb.connect(
        user=env["PHOTOS_RAG_DB_USER"],
        password=env["PHOTOS_RAG_DB_PASSWORD"],
        dsn=env["PHOTOS_RAG_DSN"],
        config_dir=env["PHOTOS_RAG_WALLET_DIR"],
        wallet_location=env["PHOTOS_RAG_WALLET_DIR"],
        wallet_password=env["PHOTOS_RAG_WALLET_PASSWORD"],
    ) as conn:
        connect_ms = (time.perf_counter() - t0) * 1000.0
        with conn.cursor() as cur:
            cur.execute("SELECT USER, SYS_CONTEXT('USERENV', 'DB_NAME') FROM DUAL")
            user_name, db_name = cur.fetchone()
            print(f"CONNECTED user={user_name} db={db_name} dsn={env['PHOTOS_RAG_DSN']} connect_ms={connect_ms:.1f}")

            # 1. Core tables
            if not table_exists(cur, "PHOTO_ASSET"):
                cur.execute(
                    """
                    CREATE TABLE PHOTO_ASSET (
                        uuid                 VARCHAR2(36) PRIMARY KEY,
                        media_type           VARCHAR2(20) NOT NULL,
                        orig_filename        VARCHAR2(512 CHAR),
                        orig_date            VARCHAR2(32),
                        orig_year            NUMBER(4),
                        orig_month           NUMBER(2),
                        width                NUMBER(8),
                        height               NUMBER(8),
                        duration_sec         NUMBER(10,2),
                        is_favorite          NUMBER(1) DEFAULT 0 NOT NULL CHECK (is_favorite IN (0, 1)),
                        lat                  NUMBER(11,7),
                        lon                  NUMBER(11,7),
                        place_name           VARCHAR2(256 CHAR),
                        admin_region         VARCHAR2(128 CHAR),
                        albums_json          CLOB,
                        people_text          VARCHAR2(2000 CHAR),
                        cats_text            VARCHAR2(500 CHAR),
                        caption_ko           VARCHAR2(4000 CHAR),
                        keywords_text        VARCHAR2(4000 CHAR),
                        scene                VARCHAR2(128 CHAR),
                        mood                 VARCHAR2(128 CHAR),
                        season               VARCHAR2(64 CHAR),
                        ocr_text             CLOB,
                        transcript_text      CLOB,
                        audio_events_text    VARCHAR2(1000 CHAR),
                        quality_score        NUMBER(8,5),
                        top500_rank          NUMBER(6),
                        year_best_rank       NUMBER(6),
                        search_doc           CLOB,
                        gdrive_orig_id       VARCHAR2(128),
                        gdrive_thumb_pack_id VARCHAR2(128),
                        thumb_sha256         VARCHAR2(64),
                        updated_at           TIMESTAMP WITH TIME ZONE DEFAULT SYSTIMESTAMP NOT NULL
                    )
                    """
                )
                print("CREATED_TABLE: PHOTO_ASSET")
            else:
                print("EXISTS_TABLE: PHOTO_ASSET")

            if not table_exists(cur, "PHOTO_VECTOR"):
                cur.execute(
                    """
                    CREATE TABLE PHOTO_VECTOR (
                        uuid    VARCHAR2(36) PRIMARY KEY,
                        txt_emb VECTOR(1536, FLOAT32),
                        img_emb VECTOR(1536, FLOAT32),
                        CONSTRAINT fk_photo_vector_asset
                            FOREIGN KEY (uuid) REFERENCES PHOTO_ASSET(uuid)
                            ON DELETE CASCADE
                    )
                    """
                )
                print("CREATED_TABLE: PHOTO_VECTOR")
            else:
                print("EXISTS_TABLE: PHOTO_VECTOR")

            if not table_exists(cur, "PHOTO_SYNC_META"):
                cur.execute(
                    """
                    CREATE TABLE PHOTO_SYNC_META (
                        meta_key   VARCHAR2(128) PRIMARY KEY,
                        meta_val   CLOB,
                        updated_at TIMESTAMP WITH TIME ZONE DEFAULT SYSTIMESTAMP NOT NULL
                    )
                    """
                )
                print("CREATED_TABLE: PHOTO_SYNC_META")
            else:
                print("EXISTS_TABLE: PHOTO_SYNC_META")

            # 2. B-tree indexes
            btree_defs = [
                ("IDX_PHOTO_ASSET_YM", "CREATE INDEX IDX_PHOTO_ASSET_YM ON PHOTO_ASSET(orig_year, orig_month)"),
                ("IDX_PHOTO_ASSET_TYPE", "CREATE INDEX IDX_PHOTO_ASSET_TYPE ON PHOTO_ASSET(media_type)"),
                ("IDX_PHOTO_ASSET_FAV", "CREATE INDEX IDX_PHOTO_ASSET_FAV ON PHOTO_ASSET(is_favorite)"),
                ("IDX_PHOTO_ASSET_REGION", "CREATE INDEX IDX_PHOTO_ASSET_REGION ON PHOTO_ASSET(admin_region)"),
            ]
            for idx_name, ddl in btree_defs:
                if not index_exists(cur, idx_name):
                    cur.execute(ddl)
                    print(f"CREATED_INDEX: {idx_name}")
                else:
                    print(f"EXISTS_INDEX: {idx_name}")

            # 3. Oracle Text lexer preference (exact MEM_V2 pattern)
            if not pref_exists(cur, LEXER_NAME):
                cur.execute(
                    f"BEGIN CTX_DDL.CREATE_PREFERENCE('{LEXER_NAME}', '{LEXER_TYPE}'); END;"
                )
                print(f"CREATED_PREFERENCE: {LEXER_NAME} ({LEXER_TYPE})")
            else:
                print(f"EXISTS_PREFERENCE: {LEXER_NAME}")

            # Note: IDX_PHOTO_ASSET_SEARCH_DOC is intentionally created by load_from_bundle.py
            # AFTER bulk loading for faster indexing.
            conn.commit()

            # Verify final inventory
            cur.execute("SELECT table_name FROM user_tables ORDER BY table_name")
            tables = [r[0] for r in cur.fetchall()]
            cur.execute(
                "SELECT index_name, index_type, status FROM user_indexes "
                "WHERE index_name NOT LIKE 'DR$%' AND index_name NOT LIKE 'SYS_%' "
                "ORDER BY index_name"
            )
            indexes = [list(r) for r in cur.fetchall()]
            cur.execute(
                "SELECT pre_name, pre_object FROM ctx_user_preferences ORDER BY pre_name"
            )
            prefs = [list(r) for r in cur.fetchall()]
            cur.execute(
                "SELECT constraint_name, table_name, status FROM user_constraints "
                "WHERE constraint_type = 'R' ORDER BY constraint_name"
            )
            fks = [list(r) for r in cur.fetchall()]
            print("TABLES:", tables)
            print("INDEXES:", indexes)
            print("PREFERENCES:", prefs)
            print("FOREIGN_KEYS:", fks)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
