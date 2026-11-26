"""Tests for the read-only VRAM tier planner (app/planner.py + HTTP API)."""

from __future__ import annotations

import asyncio
import time
from itertools import pairwise

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.node import SimulatedClassificationNode
from app.planner import (
    MAX_TRIAL_DOCUMENTS,
    plan_interval,
    simulate_limit,
)
from app.runner import RunManager

RESIDENT = 128


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        db_path=str(tmp_path / "plan.db"),
        default_vram_limit_mb=512,
        default_batch_size=4,
        default_delay_ms=0,
        model_resident_mb=RESIDENT,
        doc_base_mb=48,
        mb_per_100_chars=4,
    )
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def _db(client: TestClient):
    return client.app.state.db


def _make_job(client, job_id, estimates, batch_size=4, limit=512):
    docs = [
        {"doc_id": f"D{i:02d}", "content": "x", "vram_estimate_mb": e}
        for i, e in enumerate(estimates)
    ]
    return _db(client).create_job(job_id, docs, batch_size, limit)


# ------------------------------------------------------------- pure simulation


def test_simulate_all_fit_one_dispatch():
    r = simulate_limit([50, 50, 50], 4, RESIDENT + 150, RESIDENT)
    assert r.dispatch_count == 1
    assert r.document_dispatch_count == 3
    assert r.new_oversized_count == 0
    assert r.final_batch_size == 4


def test_simulate_counts_oom_batches_and_shrinks():
    # resident 128; batch of 2 [300, 300, 300] at limit 500:
    # D1: 128+300=428 fits, +300=728 OOM -> 1 partial, shrink 2->1;
    # D2: second doc fits alone; D3: third doc fits alone -> 3 dispatches.
    r = simulate_limit([300, 300, 300], 2, 500, RESIDENT)
    assert r.dispatch_count == 3
    assert r.new_oversized_count == 0
    assert r.final_batch_size == 1
    # claimed slots: 2 (oom batch) +1 +1 = 4
    assert r.document_dispatch_count == 4

    # Zero-partial OOM at size 2 wastes a batch, then size 1 still fails the
    # head doc and the following doc succeeds: D1(size2) + D2(size1 fail)
    # + D3(size1 ok) = 3 dispatches.
    r2 = simulate_limit([400, 50], 2, 500, RESIDENT)
    assert r2.dispatch_count == 3
    assert r2.new_oversized_count == 1
    assert r2.document_dispatch_count == 2 + 1 + 1


def test_simulate_single_doc_oversized_is_failure():
    # 128 + 900 > 512 even alone.
    r = simulate_limit([900, 50], 1, 512, RESIDENT)
    assert r.new_oversized_count == 1
    assert r.dispatch_count == 2  # oversize doc + the 50 doc
    assert r.would_succeed_count == 1


def test_plan_interval_covers_and_merges():
    # One estimate 500 -> threshold T = 128+500 = 628.
    tiers = plan_interval(
        [500], current_batch_size=1, lower_mb=500, upper_mb=700,
        model_resident_mb=RESIDENT,
    )
    assert [(t["lower_mb"], t["upper_mb"]) for t in tiers] == [
        (500, 627),
        (628, 700),
    ]
    assert tiers[0]["new_oversized_count"] == 1
    assert tiers[0]["dispatch_count"] == 1
    assert tiers[1]["new_oversized_count"] == 0
    assert tiers[1]["dispatch_count"] == 1


def test_threshold_sweep_matches_bruteforce():
    import random

    rnd = random.Random(4242)

    def brute(ests, size, lo, hi):
        out = []
        start = lo
        first = simulate_limit(ests, size, lo, RESIDENT)
        prev = (first.dispatch_count, first.new_oversized_count)
        for limit in range(lo + 1, hi + 1):
            sim = simulate_limit(ests, size, limit, RESIDENT)
            cur = (sim.dispatch_count, sim.new_oversized_count)
            if cur != prev:
                out.append((start, limit - 1, prev[0], prev[1]))
                start = limit
                prev = cur
        out.append((start, hi, prev[0], prev[1]))
        return out

    for _ in range(300):
        n = rnd.randint(1, 10)
        ests = [rnd.randint(49, 700) for _ in range(n)]
        size = rnd.choice([1, 2, 4, 8])
        lo = rnd.randint(128, 500)
        hi = lo + rnd.randint(0, 1200)
        fast_dicts = plan_interval(
            ests,
            current_batch_size=size,
            lower_mb=lo,
            upper_mb=hi,
            model_resident_mb=RESIDENT,
        )
        fast = [
            (t["lower_mb"], t["upper_mb"], t["dispatch_count"],
             t["new_oversized_count"])
            for t in fast_dicts
        ]
        assert fast == brute(ests, size, lo, hi)


# ----------------------------------------------------------------- HTTP basics


def test_plan_unknown_job_404(client):
    r = client.get("/jobs/NOPE/vram-plan?min_mb=128&max_mb=2048")
    assert r.status_code == 404


def test_plan_bad_bounds_422(client):
    _make_job(client, "J", [50, 60])
    assert client.get("/jobs/J/vram-plan?min_mb=900&max_mb=100").status_code == 422
    assert client.get("/jobs/J/vram-plan?min_mb=abc&max_mb=100").status_code == 422
    assert client.get("/jobs/J/vram-plan?min_mb=-2&max_mb=100").status_code == 422


def test_plan_alias_paths_and_params(client):
    _make_job(client, "J-A", [50, 60, 70])
    r1 = client.get("/jobs/J-A/vram-plan?min_mb=128&max_mb=4096")
    r2 = client.get("/jobs/J-A/plan?vram_min_mb=128&vram_max_mb=4096")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["tiers"] == r2.json()["tiers"]

    # camelCase / underscore-path / top-level aliases all resolve.
    r3 = client.get("/jobs/J-A/vram_plan?minMb=128&maxMb=4096")
    assert r3.status_code == 200
    r4 = client.get("/vram-plan", params={
        "job_id": "J-A", "min_mb": 4096, "max_mb": 4096,
    })
    assert r4.status_code == 200
    assert [t["dispatch_count"] for t in r4.json()["tiers"]] == [1]


def test_plan_runtime_naming_aliases_present(client):
    _make_job(client, "J-N", [500], batch_size=1)
    tier = client.get(
        "/jobs/J-N/vram-plan?min_mb=500&max_mb=700"
    ).json()["tiers"][0]
    for key in (
        "batches", "batch_count", "num_batches", "dispatches",
        "oversized_count", "oversized_document_count", "feasible",
        "completable", "vram_limit_mb", "min_mb", "max_mb",
    ):
        assert key in tier


def test_plan_post_alias_with_body(client):
    _make_job(client, "J-P", [50, 60])
    r = client.post(
        "/jobs/J-P/vram-plan",
        json={"min_mb": 128, "max_mb": 4096},
    )
    assert r.status_code == 200, r.text
    assert r.json()["job_id"] == "J-P"


# ------------------------------------------------------------- 200 doc cap


def test_plan_rejects_more_than_200_trial_docs(client):
    estimates = [50] * (MAX_TRIAL_DOCUMENTS + 1)
    _make_job(client, "J-BIG", estimates, batch_size=8)
    r = client.get("/jobs/J-BIG/vram-plan?min_mb=128&max_mb=4096")
    assert r.status_code == 422
    assert r.json()["detail"]["error"] == "too_many_documents_to_preview"
    assert r.json()["detail"]["trial_document_count"] == 201

    # exactly 200 is allowed
    _make_job(client, "J-OK", [50] * MAX_TRIAL_DOCUMENTS, batch_size=8)
    r2 = client.get("/jobs/J-OK/vram-plan?min_mb=4096&max_mb=4096")
    assert r2.status_code == 200
    assert r2.json()["trial_document_count"] == 200


# ------------------------------------------------- existing progress snapshot


def test_plan_uses_current_batch_size_and_skips_terminal(client):
    db = _db(client)
    estimates = [50, 300, 50, 900, 50, 50]
    _make_job(client, "J-PROG", estimates, batch_size=4, limit=512)

    # Committed progress: seq0 succeeded, seq3 failed previously, and the
    # job already shrank 4 -> 2.  seq4 is an orphaned in-flight claim.
    db.mark_succeeded("J-PROG", 0, "finance", 0.9)
    db.mark_failed("J-PROG", 3, "document_exceeds_vram_limit", "old")
    db.update_current_batch_size("J-PROG", 2)
    db.claim_next_batch("J-PROG", 1, "dead-owner", 512)  # claims seq1

    r = client.get("/jobs/J-PROG/vram-plan?min_mb=128&max_mb=900")
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["current_batch_size"] == 2
    assert body["initial_batch_size"] == 4
    # candidates: seq1 (processing), seq2, seq4, seq5 -> estimates
    # [300, 50, 50, 50]; seq0 success and seq3 failed are skipped.
    assert body["trial_document_count"] == 4
    assert body["processing_count"] == 1
    assert body["pending_count"] == 3
    assert body["skipped_succeeded_count"] == 1
    assert body["skipped_failed_count"] == 1

    expected = plan_interval(
        [300, 50, 50, 50],
        current_batch_size=2,
        lower_mb=128,
        upper_mb=900,
        model_resident_mb=RESIDENT,
    )
    got = [
        (t["lower_mb"], t["upper_mb"], t["dispatch_count"],
         t["new_oversized_count"])
        for t in body["tiers"]
    ]
    want = [
        (t["lower_mb"], t["upper_mb"], t["dispatch_count"],
         t["new_oversized_count"])
        for t in expected
    ]
    assert got == want


def test_plan_finished_job_has_zero_trial_docs(client):
    db = _db(client)
    _make_job(client, "J-DONE", [50, 60], batch_size=2)
    db.mark_succeeded("J-DONE", 0, "x", 0.9)
    db.mark_succeeded("J-DONE", 1, "x", 0.9)
    r = client.get("/jobs/J-DONE/vram-plan?min_mb=128&max_mb=512")
    body = r.json()
    assert body["trial_document_count"] == 0
    assert body["tiers"][0]["dispatch_count"] == 0
    assert body["tiers"][0]["can_complete"] is True


# ---------------------------------------------------------------- read-only


def test_plan_is_read_only(client):
    db = _db(client)
    _make_job(client, "J-RO", [50, 300, 900, 60], batch_size=2)
    db.claim_next_batch("J-RO", 1, "owner-1", 512)  # seq0 -> processing

    before_docs = [dict(d) for d in db.list_documents("J-RO")]
    before_job = dict(db.get_job("J-RO"))
    before_dispatches = db.list_dispatches("J-RO")

    for params in (
        "min_mb=128&max_mb=4096",
        "min_mb=300&max_mb=700",
        "min_mb=1&max_mb=1000000",
    ):
        r = client.get(f"/jobs/J-RO/vram-plan?{params}")
        assert r.status_code == 200
        body = r.json()
        assert body["read_only"] is True
        assert body["node_called"] is False
        assert body["dispatch_logs_written"] == 0

    after_docs = [dict(d) for d in db.list_documents("J-RO")]
    after_job = dict(db.get_job("J-RO"))
    after_dispatches = db.list_dispatches("J-RO")

    assert before_docs == after_docs
    assert before_job == after_job
    assert before_dispatches == after_dispatches
    # The in-flight row was neither reset nor claimed by the planner.
    assert after_docs[0]["status"] == "processing"


# ----------------- non-monotonic: MORE vram can mean MORE dispatches ----------


NONMONO_ESTIMATES = [346, 121, 189, 292, 75, 297, 79]


def test_more_vram_can_dispatch_more_batches(client):
    _make_job(client, "J-NM", NONMONO_ESTIMATES, batch_size=4)

    low = client.get(
        "/jobs/J-NM/vram-plan?min_mb=594&max_mb=594"
    ).json()["tiers"][0]
    high = client.get(
        "/jobs/J-NM/vram-plan?min_mb=595&max_mb=595"
    ).json()["tiers"][0]

    assert low["dispatch_count"] == 4
    assert high["dispatch_count"] == 6  # bigger card -> more batches!
    assert low["new_oversized_count"] == 0
    assert high["new_oversized_count"] == 0

    # The merged interval exposes the increase as two adjacent tiers.
    body = client.get(
        "/jobs/J-NM/vram-plan?min_mb=590&max_mb=600"
    ).json()
    assert [
        (t["lower_mb"], t["upper_mb"], t["dispatch_count"])
        for t in body["tiers"]
    ] == [(590, 594, 4), (595, 600, 6)]


def test_nonmonotonic_plan_matches_real_runner(client):
    """The 595MB plan number must equal the real runner's batch count."""
    db = _db(client)
    _make_job(client, "J-NM-RUN", NONMONO_ESTIMATES, batch_size=4, limit=595)

    # Read-only plan BEFORE running: all 7 docs are still trial candidates.
    planned = client.get(
        "/jobs/J-NM-RUN/vram-plan?min_mb=595&max_mb=595"
    ).json()
    assert planned["trial_document_count"] == 7
    assert planned["tiers"][0]["dispatch_count"] == 6

    node = SimulatedClassificationNode(db, model_resident_mb=RESIDENT)
    manager = RunManager(db, node)
    asyncio.run(manager.run_job("J-NM-RUN"))

    rows = db.list_dispatches("J-NM-RUN")
    real_batches = len({r["batch_id"] for r in rows})
    assert real_batches == 6
    assert db.status_counts("J-NM-RUN")["failed"] == 0

    sim = simulate_limit(NONMONO_ESTIMATES, 4, 595, RESIDENT)
    assert sim.dispatch_count == real_batches == 6


# ------------------------------------------------- interval/merge invariants


def test_tiers_tile_interval_and_merge_is_minimal(client):
    _make_job(
        client, "J-TILE",
        [49, 120, 300, 88, 410, 60, 260],
        batch_size=4,
    )
    lo, hi = 128, 3000
    body = client.get(
        f"/jobs/J-TILE/vram-plan?min_mb={lo}&max_mb={hi}"
    ).json()
    tiers = body["tiers"]

    assert tiers[0]["lower_mb"] == lo
    assert tiers[-1]["upper_mb"] == hi
    for prev, cur in pairwise(tiers):
        assert prev["upper_mb"] + 1 == cur["lower_mb"]  # no gaps/overlaps
        same_keys = (
            prev["dispatch_count"] == cur["dispatch_count"]
            and prev["new_oversized_count"] == cur["new_oversized_count"]
        )
        assert not same_keys  # adjacent equal-key tiers were merged

    # Every MB keeps the two merge keys promised by its covering tier.
    for tier in tiers:
        for limit in (tier["lower_mb"], tier["upper_mb"]):
            one = client.get(
                "/jobs/J-TILE/vram-plan",
                params={"min_mb": limit, "max_mb": limit},
            ).json()["tiers"][0]
            assert one["dispatch_count"] == tier["dispatch_count"]
            assert one["new_oversized_count"] == tier["new_oversized_count"]


def test_demo_job_existing_progress_plan_end_to_end(client):
    """Self-test target: the shipped demo with real committed progress."""
    r = client.post("/demo/run")
    assert r.status_code == 201
    job_id = r.json()["job_id"]

    # Let the demo finish (7 succeeded / 1 failed, batch size shrunk to 1).
    deadline = time.time() + 10
    while time.time() < deadline:
        body = client.get(f"/jobs/{job_id}").json()
        if body["status"].startswith("completed"):
            break
        time.sleep(0.02)

    # Fully terminal -> nothing to trial, endpoint still covers interval.
    plan = client.get(
        f"/jobs/{job_id}/vram-plan?min_mb=128&max_mb=4096"
    )
    assert plan.status_code == 200
    p = plan.json()
    assert p["trial_document_count"] == 0
    assert p["skipped_succeeded_count"] == 7
    assert p["skipped_failed_count"] == 1
    assert p["current_batch_size"] == 1
