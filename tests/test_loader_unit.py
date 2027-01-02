"""Offline unit tests for load_from_bundle.py using an in-memory transactional Oracle fake."""
from __future__ import annotations

import copy
import json
import pathlib
import re
import sys

import numpy as np
import oracledb
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import load_from_bundle as loader  # noqa: E402

U1 = "AAAAAAAA-1111-4111-8111-AAAAAAAAAAAA"
U2 = "BBBBBBBB-2222-4222-8222-BBBBBBBBBBBB"
U3 = "CCCCCCCC-3333-4333-8333-CCCCCCCCCCCC"
OLD = "DDDDDDDD-4444-4444-8444-DDDDDDDDDDDD"
TXT_IVF = loader.IVF_INDEX_NAMES["txt_emb"]
IMG_IVF = loader.IVF_INDEX_NAMES["img_emb"]


class FakeOracle:
    """Models what reload safety depends on: COMMIT/ROLLBACK and Oracle's implicit commit on DDL."""

    def __init__(self) -> None:
        self.live = {
            "PHOTO_ASSET": {OLD: ("old-asset",)},
            "PHOTO_VECTOR": {OLD: ("old-vector",)},
            "PHOTO_SYNC_META": {"old_key": "old"},
        }
        self.work = copy.deepcopy(self.live)
        self.indexes = {loader.TEXT_INDEX_NAME: ("VALID", "VALID", "VALID")}
        self.fk_status: str | None = "ENABLED"
        self.ctx_pending = 0
        self.fail_on: str | None = None
        self.fail_skip = 0
        self.fail_commit = False
        self.fail_rollback = False
        self.log: list[str] = []

    def cursor(self) -> "FakeCursor":
        return FakeCursor(self)

    def commit(self) -> None:
        if self.fail_commit:
            raise oracledb.OperationalError("connection lost")
        self.log.append("COMMIT")
        self.live = copy.deepcopy(self.work)

    def rollback(self) -> None:
        if self.fail_rollback:
            raise oracledb.InterfaceError("not connected")
        self.log.append("ROLLBACK")
        self.work = copy.deepcopy(self.live)

    def __enter__(self) -> "FakeOracle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.work = copy.deepcopy(self.live)


class FakeCursor:
    def __init__(self, db: FakeOracle) -> None:
        self.db = db
        self.rows: list[tuple] = []

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def setinputsizes(self, *args: object, **kwargs: object) -> None:
        return None

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows

    def _begin(self, sql: str) -> str:
        sql = " ".join(sql.split())
        self.db.log.append(sql)
        if self.db.fail_on and self.db.fail_on in sql:
            if self.db.fail_skip == 0:
                raise oracledb.DatabaseError(f"injected failure: {self.db.fail_on}")
            self.db.fail_skip -= 1
        return sql

    def executemany(self, sql: str, batch: list[tuple]) -> None:
        sql = self._begin(sql)
        table = self.db.work[re.match(r"INSERT INTO (\w+)", sql).group(1)]
        for row in batch:
            if row[0] in table:
                raise oracledb.IntegrityError("ORA-00001")
            table[row[0]] = row[1] if "PHOTO_SYNC_META" in sql else row[1:]

    def execute(self, sql: str, *args: object, **binds: object) -> None:
        sql = self._begin(sql)
        db = self.db
        self.rows = []
        if re.match(r"(CREATE|DROP|ALTER|TRUNCATE)\b", sql):
            db.live = copy.deepcopy(db.work)  # DDL commits implicitly
            if m := re.match(r"DROP INDEX (\w+)", sql):
                del db.indexes[m.group(1)]
            elif m := re.match(r"CREATE (VECTOR )?INDEX (\w+)", sql):
                assert m.group(2) not in db.indexes
                dom = None if m.group(1) else "VALID"
                db.indexes[m.group(2)] = ("VALID", dom, dom)
            elif "ENABLE CONSTRAINT" in sql:
                db.fk_status = "ENABLED"
            else:
                raise AssertionError(f"Unexpected DDL: {sql}")
        elif m := re.match(r"DELETE FROM (\w+)$", sql):
            db.work[m.group(1)].clear()
        elif "FROM user_indexes" in sql:
            idx = db.indexes.get(binds["i"])
            self.rows = [idx] if idx else []
        elif "FROM user_constraints" in sql:
            self.rows = [(db.fk_status,)] if db.fk_status else []
        elif "FROM ctx_user_pending" in sql:
            self.rows = [(db.ctx_pending,)]
        elif "PHOTO_VECTOR v JOIN PHOTO_ASSET a" in sql:
            self.rows = [(len(db.work["PHOTO_VECTOR"].keys() & db.work["PHOTO_ASSET"].keys()),)]
        elif m := re.match(r"SELECT COUNT\(\*\) FROM (\w+)$", sql):
            self.rows = [(len(db.work[m.group(1)]),)]
        elif "FROM user_segments" in sql:
            self.rows = [("PHOTO_ASSET", "TABLE", 1.0)]
        elif sql.startswith("BEGIN ") or "VECTOR_DISTANCE" in sql:
            pass
        else:
            raise AssertionError(f"Unexpected SQL: {sql}")


def _vectors(n: int) -> np.ndarray:
    mat = np.zeros((n, loader.EXPECTED_DIM), dtype=np.float16)
    mat[np.arange(n), np.arange(n)] = 1.0
    return mat


def _write_bundle(path: pathlib.Path, **overrides) -> pathlib.Path:
    path.mkdir(exist_ok=True)
    uuids = overrides.get("uuids", [U1, U2, U3])
    assets = overrides.get("assets", [{"uuid": u, "media_type": "photo"} for u in uuids])
    (path / "assets.jsonl").write_text("\n".join(map(json.dumps, assets)), encoding="utf-8")
    (path / "uuids.json").write_text(json.dumps(uuids), encoding="utf-8")
    (path / "meta.json").write_text(json.dumps(overrides.get("meta", {})), encoding="utf-8")
    np.save(path / "txt_emb.f16.npy", overrides.get("txt", _vectors(len(uuids))))
    np.save(path / "img_emb.f16.npy", overrides.get("img", _vectors(len(uuids))))
    return path


def _load(db: FakeOracle, bundle: pathlib.Path, monkeypatch, user: str = "PHOTOS_RAG") -> None:
    """Run the real CLI entry point against the fake database."""
    for key in ("DB_PASSWORD", "DSN", "WALLET_DIR", "WALLET_PASSWORD"):
        monkeypatch.setenv(f"PHOTOS_RAG_{key}", "unused")
    monkeypatch.setenv("PHOTOS_RAG_DB_USER", user)
    monkeypatch.setattr(loader.oracledb, "connect", lambda **kw: db)
    monkeypatch.setattr(sys, "argv", ["load_from_bundle.py", "--bundle-dir", str(bundle)])
    loader.main()


# --- bundle validation -----------------------------------------------------------------------


def test_bundle_normalizes_mixed_case_uuids(tmp_path) -> None:
    bundle = _write_bundle(
        tmp_path / "b",
        uuids=[U1.lower(), f" {U2} "],
        assets=[{"uuid": U2.lower(), "media_type": "video"}, {"uuid": U1, "media_type": "photo"}],
    )
    uuids, rows, *_ = loader.load_and_validate_bundle(bundle)
    assert uuids == [U1, U2]
    assert [r[:2] for r in rows] == [(U1, "photo"), (U2, "video")]


@pytest.mark.parametrize("bad", ["not-a-uuid", "", U1.replace("-", ""), U1 + "0", "G" + U1[1:], 7, None])
def test_malformed_uuids_are_rejected_everywhere(tmp_path, bad) -> None:
    good_asset = {"uuid": U1, "media_type": "photo"}
    with pytest.raises(RuntimeError, match="uuids.json contains a malformed UUID"):
        loader.load_and_validate_bundle(
            _write_bundle(tmp_path / "b", uuids=[bad], assets=[good_asset])
        )
    with pytest.raises(RuntimeError, match="line 1 has a missing or malformed uuid"):
        loader.load_and_validate_bundle(
            _write_bundle(tmp_path / "b", uuids=[U1], assets=[{**good_asset, "uuid": bad}])
        )
    with pytest.raises(RuntimeError, match="quarantined_uuids contains a malformed UUID"):
        loader.load_and_validate_bundle(
            _write_bundle(tmp_path / "b", meta={"quarantined_uuids": [bad]})
        )
    with pytest.raises(RuntimeError, match="malformed uuid in asset row"):
        loader.coerce_row({**good_asset, "uuid": bad}, {})


def test_case_variant_duplicates_are_rejected(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="1 duplicate"):
        loader.load_and_validate_bundle(_write_bundle(tmp_path / "b", uuids=[U1, U1.lower()]))
    assets = [{"uuid": u, "media_type": "photo"} for u in (U1, U1.lower())]
    with pytest.raises(RuntimeError, match="Duplicate uuid in assets.jsonl"):
        loader.load_and_validate_bundle(
            _write_bundle(tmp_path / "b", uuids=[U1, U2], assets=assets)
        )


def test_quarantine_checks_ignore_case_and_fail_closed(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="Quarantined UUID"):
        loader.load_and_validate_bundle(
            _write_bundle(tmp_path / "b", meta={"quarantined_uuids": [U2.lower()]})
        )
    with pytest.raises(RuntimeError, match="must be a JSON list"):
        loader.load_and_validate_bundle(
            _write_bundle(tmp_path / "b", meta={"quarantined_uuids": U2})
        )
    with pytest.raises(RuntimeError, match="Quarantined uuid found"):
        loader.load_and_validate_bundle(
            _write_bundle(
                tmp_path / "b",
                uuids=[U1],
                assets=[{"uuid": U1, "media_type": "photo", "quarantined": "true"}],
            )
        )
    # A plain summary count is not a UUID list.
    loader.load_and_validate_bundle(_write_bundle(tmp_path / "b", meta={"quarantined": 3}))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(True, 1), (1, 1), (1.0, 1), ("1", 1), (" TRUE ", 1), ("yes", 1), ("on", 1)]
    + [(False, 0), (0, 0), ("0", 0), ("false", 0), ("No", 0), ("off", 0), (None, 0), ("", 0)],
)
def test_favorite_parsing(raw, expected) -> None:
    row = loader.coerce_row({"uuid": U1, "media_type": "photo", "is_favorite": raw}, {})
    assert row[loader.ASSET_COLS.index("is_favorite")] == expected


@pytest.mark.parametrize("raw", ["maybe", "2", 2, -1, 0.5, float("nan"), [], [1], {}])
def test_ambiguous_favorite_is_rejected(raw) -> None:
    with pytest.raises(RuntimeError, match="Invalid boolean for is_favorite"):
        loader.coerce_row({"uuid": U1, "media_type": "photo", "is_favorite": raw}, {})


@pytest.mark.parametrize("modality", ["txt", "img"])
def test_zero_norm_rows_are_rejected_for_both_modalities(tmp_path, modality) -> None:
    mat = _vectors(3)
    mat[1] = 0.0
    with pytest.raises(RuntimeError, match=rf"{modality}_emb.*1 zero-norm row.*\[1\]"):
        loader.load_and_validate_bundle(_write_bundle(tmp_path / "b", **{modality: mat}))


def test_meta_keys_are_validated() -> None:
    items = dict(loader.build_meta_items({"a": {"x": 1}, "loaded_row_count": "bogus"}, 3))
    assert items["a"] == '{"x": 1}'
    assert items["loaded_row_count"] == "3"
    for bad in ("", "k" * 129, "가" * 43):
        with pytest.raises(RuntimeError, match="meta.json key"):
            loader.build_meta_items({bad: 1}, 3)


# --- reload ----------------------------------------------------------------------------------


def test_reload_swaps_dataset_in_one_transaction(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    db.ctx_pending = 2
    monkeypatch.setattr(loader, "BATCH_SIZE", 2)
    _load(db, _write_bundle(tmp_path / "b", meta={"k": "v"}), monkeypatch)

    assert set(db.live["PHOTO_ASSET"]) == set(db.live["PHOTO_VECTOR"]) == {U1, U2, U3}
    first_delete = db.log.index("DELETE FROM PHOTO_VECTOR")
    commit = db.log.index("COMMIT")
    assert db.log.count("COMMIT") == 1
    assert not [s for s in db.log[first_delete:commit] if re.match(r"CREATE|DROP|ALTER|TRUNC", s)]
    assert not any(s.startswith("TRUNCATE") for s in db.log)
    assert loader.TEXT_INDEX_NAME in db.indexes and db.fk_status == "ENABLED"
    assert any("CTX_DDL.SYNC_INDEX" in s for s in db.log[commit:])


@pytest.mark.parametrize(
    ("fail_on", "skip"),
    [
        ("DELETE FROM PHOTO_ASSET", 0),
        ("INSERT INTO PHOTO_ASSET", 0),
        ("INSERT INTO PHOTO_ASSET", 1),  # a later batch, after earlier ones succeeded
        ("INSERT INTO PHOTO_VECTOR", 1),
        ("INSERT INTO PHOTO_SYNC_META", 0),
        ("PHOTO_VECTOR v JOIN PHOTO_ASSET a", 0),
    ],
)
@pytest.mark.parametrize("rollback_fails", [False, True])
def test_failed_reload_keeps_previous_dataset(
    tmp_path, monkeypatch, fail_on, skip, rollback_fails
) -> None:
    db = FakeOracle()
    db.indexes[TXT_IVF] = ("VALID", None, None)
    before = copy.deepcopy((db.live, db.indexes, db.fk_status))
    db.fail_on, db.fail_skip, db.fail_rollback = fail_on, skip, rollback_fails
    monkeypatch.setattr(loader, "BATCH_SIZE", 2)
    bundle = _write_bundle(tmp_path / "b")

    with pytest.raises(oracledb.DatabaseError, match="injected failure"):
        _load(db, bundle, monkeypatch)
    assert (db.live, db.indexes, db.fk_status) == before
    assert "COMMIT" not in db.log

    # The same load succeeds once the cause is gone.
    db.fail_on, db.fail_rollback = None, False
    _load(db, bundle, monkeypatch)
    assert set(db.live["PHOTO_ASSET"]) == {U1, U2, U3}


def test_count_mismatch_rolls_back(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    before = copy.deepcopy(db.live)
    bundle = _write_bundle(tmp_path / "b")
    uuids, rows, txt, img, _, _ = loader.load_and_validate_bundle(bundle)
    with pytest.raises(RuntimeError, match="Pre-commit count mismatch"):
        loader.reload_dataset(db, uuids, rows[:2], txt, img, [("k", "v")])
    assert db.live == db.work == before


def test_interrupt_rolls_back(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    before = copy.deepcopy(db.live)

    def interrupt(_row):
        raise KeyboardInterrupt

    monkeypatch.setattr(loader, "to_f32_array", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _load(db, _write_bundle(tmp_path / "b"), monkeypatch)
    assert db.live == before and db.log[-1] == "ROLLBACK"


def test_unconfirmed_commit_is_reported(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    db.fail_commit = True
    with pytest.raises(RuntimeError, match="COMMIT did not confirm"):
        _load(db, _write_bundle(tmp_path / "b"), monkeypatch)


def test_invalid_bundle_never_connects(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    bundle = _write_bundle(tmp_path / "b", txt=np.zeros((3, loader.EXPECTED_DIM), np.float16))
    with pytest.raises(RuntimeError, match="zero-norm"):
        _load(db, bundle, monkeypatch)
    assert db.log == []


def test_post_load_failure_reports_new_dataset_is_live(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    db.fail_on = "DBMS_STATS"
    with pytest.raises(RuntimeError, match="committed and live, but post-load maintenance failed"):
        _load(db, _write_bundle(tmp_path / "b"), monkeypatch)
    assert set(db.live["PHOTO_ASSET"]) == {U1, U2, U3}
    assert loader.TEXT_INDEX_NAME in db.indexes and db.fk_status == "ENABLED"


def test_reload_repairs_state_left_by_an_interrupted_load(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    db.fk_status = "DISABLED"
    db.indexes[loader.TEXT_INDEX_NAME] = ("VALID", "VALID", "FAILED")
    _load(db, _write_bundle(tmp_path / "b"), monkeypatch)
    assert db.fk_status == "ENABLED"
    assert db.indexes[loader.TEXT_INDEX_NAME] == ("VALID", "VALID", "VALID")
    drop = db.log.index(f"DROP INDEX {loader.TEXT_INDEX_NAME} FORCE")
    assert drop < db.log.index("DELETE FROM PHOTO_VECTOR")


def test_ivf_indexes_are_rebuilt_only_when_exact_search_is_slow(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    db.indexes[TXT_IVF] = db.indexes[IMG_IVF] = ("VALID", None, None)
    bundle = _write_bundle(tmp_path / "b")
    monkeypatch.setattr(loader, "EXACT_P50_IVF_THRESHOLD_MS", -1.0)
    _load(db, bundle, monkeypatch)
    assert {TXT_IVF, IMG_IVF} <= set(db.indexes)
    monkeypatch.setattr(loader, "EXACT_P50_IVF_THRESHOLD_MS", 1e9)
    _load(db, bundle, monkeypatch)
    assert not {TXT_IVF, IMG_IVF} & set(db.indexes)


def test_metadata_is_replaced_as_a_snapshot(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    auto = {"loaded_row_count", "loaded_at_utc"}
    _load(db, _write_bundle(tmp_path / "b", meta={"a": "1", "b": "2"}), monkeypatch)
    assert set(db.live["PHOTO_SYNC_META"]) == {"a", "b"} | auto
    _load(db, _write_bundle(tmp_path / "b", meta={"b": "3", "c": "4"}), monkeypatch)
    meta = db.live["PHOTO_SYNC_META"]
    assert set(meta) == {"b", "c"} | auto
    assert (meta["b"], meta["c"], meta["loaded_row_count"]) == ("3", "4", "3")


def test_stats_use_connected_schema(tmp_path, monkeypatch) -> None:
    db = FakeOracle()
    _load(db, _write_bundle(tmp_path / "b"), monkeypatch, user="CUSTOM_OWNER")
    (stats_sql,) = [s for s in db.log if "GATHER_SCHEMA_STATS" in s]
    assert "SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in stats_sql
    assert not any("PHOTOS_RAG" in s for s in db.log)
