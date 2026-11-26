"""FastAPI single-instance service: numbered batch classification with
OOM-driven batch shrinking, SQLite durability and restart resume.

Operate from the Swagger UI at ``/docs``.
"""

from __future__ import annotations

import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse

from .config import Settings
from .db import Database, JobExistsError
from .demo import build_demo_job
from .models import (
    DispatchList,
    Health,
    JobCreate,
    JobList,
    JobOut,
    NodeConfig,
    NodeConfigOut,
    ResumeResponse,
    VramPlanOut,
)
from .node import SimulatedClassificationNode, estimate_vram_mb
from .planner import MAX_TRIAL_DOCUMENTS, plan_interval
from .runner import RunManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("classifier.api")


def _serialize_job(
    db: Database, manager: RunManager | None, job: dict[str, Any]
) -> dict[str, Any]:
    documents = db.list_documents(job["job_id"])
    counts = db.status_counts(job["job_id"])
    settings = db.get_node_settings()
    effective_limit = (
        int(job["vram_limit_mb"])
        if job["vram_limit_mb"] is not None
        else int(settings["vram_limit_mb"])
    )
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "total": job["total"],
        "initial_batch_size": job["initial_batch_size"],
        "current_batch_size": job["current_batch_size"],
        "vram_limit_mb": job["vram_limit_mb"],
        "effective_vram_limit_mb": effective_limit,
        "running": manager.is_running(job["job_id"]) if manager else False,
        "last_error": job["last_error"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
        "counts": counts,
        "documents": documents,
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_data_dir()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings.db_path)
        db.seed_node_settings(
            settings.default_vram_limit_mb, settings.default_delay_ms
        )
        # Restart recovery: orphaned processing rows become pending again;
        # terminal rows are left untouched.
        reset_docs, interrupted_jobs = db.reset_stale_work()
        if reset_docs or interrupted_jobs:
            logger.info(
                "startup recovery: %s stale document(s) -> pending, "
                "%s job(s) -> interrupted",
                reset_docs,
                interrupted_jobs,
            )
        node = SimulatedClassificationNode(
            db, model_resident_mb=settings.model_resident_mb
        )
        manager = RunManager(db, node)
        app.state.settings = settings
        app.state.db = db
        app.state.node = node
        app.state.manager = manager
        app.state.startup_reset = {
            "reset_documents": reset_docs,
            "interrupted_jobs": interrupted_jobs,
        }
        try:
            yield
        finally:
            db.close()

    app = FastAPI(
        title="归档文档分类与显存缩批续跑服务",
        description=(
            "接收带编号的文本批次，由本地模拟分类节点推理；节点可能先返回部分"
            "结果再报显存不足(OOM)，服务会把未完成文档缩成更小批次重试，单篇"
            "仍超限则只记录该篇失败。SQLite 持久化作业与逐篇结果，重启后可用"
            "原作业号调用 `/jobs/{job_id}/resume` 续跑。\n\n"
            "**快速体验**：依次调用 `POST /demo/run` → "
            "`GET /jobs/{job_id}`（job_id 用 `JOB-DEMO-SHRINK`）→ "
            "`GET /jobs/{job_id}/dispatches`。"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------ meta routes

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=Health, tags=["meta"])
    async def health(request: Request) -> dict[str, Any]:
        return {
            "status": "ok",
            "db_path": settings.db_path,
            "stale_reset_on_startup": request.app.state.startup_reset,
        }

    # ------------------------------------------------------------ node admin

    @app.get(
        "/admin/node",
        response_model=NodeConfigOut,
        tags=["simulated-node"],
        summary="查看模拟分类节点的显存上限 / 延迟与显存公式",
    )
    async def get_node_config(request: Request) -> dict[str, Any]:
        cfg = request.app.state.db.get_node_settings()
        return {
            **cfg,
            "model_resident_mb": settings.model_resident_mb,
            "doc_base_mb": settings.doc_base_mb,
            "mb_per_100_chars": settings.mb_per_100_chars,
            "cost_formula": (
                "batch = model_resident_mb + "
                "sum(doc_base_mb + ceil(len(text) * mb_per_100_chars / 100))"
            ),
        }

    @app.put(
        "/admin/node",
        response_model=NodeConfigOut,
        tags=["simulated-node"],
        summary="调整模拟节点显存上限（运行中也立即生效）和每篇推理延迟",
    )
    async def put_node_config(
        body: NodeConfig, request: Request
    ) -> dict[str, Any]:
        cfg = request.app.state.db.update_node_settings(
            body.vram_limit_mb, body.per_doc_delay_ms
        )
        return {
            **cfg,
            "model_resident_mb": settings.model_resident_mb,
            "doc_base_mb": settings.doc_base_mb,
            "mb_per_100_chars": settings.mb_per_100_chars,
            "cost_formula": (
                "batch = model_resident_mb + "
                "sum(doc_base_mb + ceil(len(text) * mb_per_100_chars / 100))"
            ),
        }

    # ------------------------------------------------------------------ jobs

    def _create_and_start(
        request: Request, payload: JobCreate, job_id: str
    ) -> dict[str, Any]:
        db: Database = request.app.state.db
        manager: RunManager = request.app.state.manager

        seen: set[str] = set()
        for d in payload.documents:
            if d.id in seen:
                raise HTTPException(
                    status_code=422,
                    detail=f"文档编号重复: {d.id}（同一作业内 id 必须唯一）",
                )
            seen.add(d.id)

        documents = [
            {
                "doc_id": d.id,
                "content": d.text,
                "vram_estimate_mb": estimate_vram_mb(
                    d.text,
                    doc_base_mb=settings.doc_base_mb,
                    mb_per_100_chars=settings.mb_per_100_chars,
                ),
            }
            for d in payload.documents
        ]
        try:
            job = db.create_job(
                job_id=job_id,
                documents=documents,
                initial_batch_size=payload.batch_size,
                vram_limit_mb=payload.vram_limit_mb,
            )
        except JobExistsError:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "job_id_exists",
                    "job_id": job_id,
                    "hint": "可直接调用 GET /jobs/"
                    f"{job_id} 查询，或 POST /jobs/{job_id}/resume 续跑",
                },
            )

        manager.request_start(job_id)
        return _serialize_job(db, manager, job)

    @app.post(
        "/jobs",
        response_model=JobOut,
        status_code=201,
        tags=["jobs"],
        summary="提交带编号的文本批次（创建后自动开始推理）",
    )
    async def create_job(payload: JobCreate, request: Request) -> dict[str, Any]:
        job_id = payload.job_id or f"JOB-{uuid.uuid4().hex[:16]}"
        return _create_and_start(request, payload, job_id)

    @app.post(
        "/demo/run",
        response_model=JobOut,
        status_code=201,
        tags=["demo"],
        summary="一键生成演示作业：部分成功 → 缩批 → 单篇超限失败 → 其余完成",
        description=(
            "生成固定的 8 篇演示文档（job_id=JOB-DEMO-SHRINK）。"
            "若该作业号已存在则直接续跑并返回当前状态。"
        ),
    )
    async def run_demo(request: Request) -> dict[str, Any]:
        payload = build_demo_job()
        db: Database = request.app.state.db
        existing = db.get_job("JOB-DEMO-SHRINK")
        if existing is not None:
            request.app.state.manager.request_start("JOB-DEMO-SHRINK")
            return _serialize_job(db, request.app.state.manager, existing)
        return _create_and_start(request, payload, "JOB-DEMO-SHRINK")

    @app.get(
        "/jobs",
        response_model=JobList,
        tags=["jobs"],
        summary="列出最近的作业及其计数",
    )
    async def list_jobs(request: Request) -> dict[str, Any]:
        db: Database = request.app.state.db
        manager: RunManager = request.app.state.manager
        jobs = db.list_jobs()
        return {
            "jobs": [
                {
                    "job_id": j["job_id"],
                    "status": j["status"],
                    "total": j["total"],
                    "current_batch_size": j["current_batch_size"],
                    "created_at": j["created_at"],
                    "finished_at": j["finished_at"],
                    "counts": db.status_counts(j["job_id"]),
                    "running": manager.is_running(j["job_id"]),
                }
                for j in jobs
            ]
        }

    @app.get(
        "/jobs/{job_id}",
        response_model=JobOut,
        tags=["jobs"],
        summary="按提交顺序查询每篇文档的进度、分类结果或失败原因",
    )
    async def get_job(job_id: str, request: Request) -> dict[str, Any]:
        db: Database = request.app.state.db
        job = db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"作业不存在: {job_id}")
        return _serialize_job(db, request.app.state.manager, job)

    @app.post(
        "/jobs/{job_id}/resume",
        response_model=ResumeResponse,
        tags=["jobs"],
        summary="按原作业号续跑：已有结果/失败的文档不会重新派发，并发调用安全",
    )
    async def resume_job(job_id: str, request: Request) -> dict[str, Any]:
        db: Database = request.app.state.db
        manager: RunManager = request.app.state.manager
        job = db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"作业不存在: {job_id}")

        already_running = manager.is_running(job_id)
        if already_running:
            return {
                "job_id": job_id,
                "started": False,
                "running": True,
                "status": job["status"],
                "message": "该作业已有续跑任务在执行；未重复派发。",
            }

        counts = db.status_counts(job_id)
        if counts["pending"] == 0 and counts["processing"] == 0:
            return {
                "job_id": job_id,
                "started": False,
                "running": False,
                "status": job["status"],
                "message": (
                    "所有文档均已到达终态"
                    f"（成功 {counts['succeeded']} / 失败 {counts['failed']}），"
                    "没有需要续跑的文档。"
                ),
            }

        started = manager.request_start(job_id)
        return {
            "job_id": job_id,
            "started": started,
            "running": started or manager.is_running(job_id),
            "status": "running",
            "message": "已按原作业号启动续跑；终态文档不会重新派发。",
        }

    @app.get(
        "/jobs/{job_id}/dispatches",
        response_model=DispatchList,
        tags=["jobs"],
        summary="查看逐篇派发流水（核对缩批与重复派发的证据）",
    )
    async def list_dispatches(job_id: str, request: Request) -> dict[str, Any]:
        db: Database = request.app.state.db
        if db.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail=f"作业不存在: {job_id}")
        rows = db.list_dispatches(job_id)
        return {
            "job_id": job_id,
            "dispatch_count": len(rows),
            "dispatches": rows,
        }

    # ------------------------------------------------------- vram planner

    lower_param_keys = (
        "min_mb", "lower_mb", "vram_min_mb", "min_vram_mb",
        "vram_lower_mb", "lower_limit_mb", "min_limit_mb",
        "vram_limit_min_mb", "vram_limit_lower_mb",
        "min_vram_limit_mb", "lower_vram_mb",
        "from_mb", "start_mb", "begin_mb",
        "minMb", "vramMinMb", "minVramMb",
        "lowerMb", "minVram", "vramLower",
        "min_vram", "vram_lower", "low",
        "min", "lower", "from", "start",
    )
    upper_param_keys = (
        "max_mb", "upper_mb", "vram_max_mb", "max_vram_mb",
        "vram_upper_mb", "upper_limit_mb", "max_limit_mb",
        "vram_limit_max_mb", "vram_limit_upper_mb",
        "max_vram_limit_mb", "upper_vram_mb",
        "to_mb", "end_mb",
        "maxMb", "vramMaxMb", "maxVramMb", "upperMb",
        "maxVram", "vramUpper", "max_vram", "vram_upper", "high",
        "max", "upper", "to", "end",
    )
    job_param_keys = ("job_id", "jobId", "job", "id", "jobID")

    def _parse_mb(raw: Any, key: str) -> int:
        if isinstance(raw, bool):
            raise HTTPException(
                status_code=422,
                detail=f"显存参数 {key} 必须是整数 MB，收到布尔值 {raw!r}",
            )
        if isinstance(raw, int):
            return raw
        text = str(raw).strip()
        if not re.fullmatch(r"[+-]?\d+", text):
            raise HTTPException(
                status_code=422,
                detail=f"显存参数 {key} 必须是整数 MB（含边界），收到 {raw!r}",
            )
        return int(text)

    def _first_named(
        query: Any, body: Any, keys: tuple[str, ...]
    ) -> tuple[str, Any] | tuple[None, None]:
        for key in keys:
            if key in query:
                return key, query.get(key)
        if isinstance(body, dict):
            for key in keys:
                if body.get(key) is not None:
                    return key, body.get(key)
        return None, None

    def _resolve_bounds(
        request: Request,
        canonical_min: int | None,
        canonical_max: int | None,
        body: Any = None,
    ) -> tuple[int, int]:
        query = request.query_params
        if canonical_min is not None:
            lower = int(canonical_min)
        else:
            key, raw = _first_named(query, body, lower_param_keys)
            lower = _parse_mb(raw, key or "min_mb") if raw is not None else 64
        if canonical_max is not None:
            upper = int(canonical_max)
        else:
            key, raw = _first_named(query, body, upper_param_keys)
            upper = (
                _parse_mb(raw, key or "max_mb") if raw is not None else 65536
            )
        if lower < 0 or upper < 0:
            raise HTTPException(
                status_code=422,
                detail=f"显存上下限不能为负：min_mb={lower}, max_mb={upper}",
            )
        if lower > upper:
            raise HTTPException(
                status_code=422,
                detail=(
                    "显存下限不能大于上限（含边界的整数 MB 区间）："
                    f"min_mb={lower} > max_mb={upper}"
                ),
            )
        return lower, upper

    def _enrich_tier(raw_tier: dict[str, Any], trial_count: int) -> dict[str, Any]:
        lower = int(raw_tier["lower_mb"])
        upper = int(raw_tier["upper_mb"])
        limit = int(raw_tier["limit_mb"])
        dispatches = int(raw_tier["dispatch_count"])
        oversized = int(raw_tier["new_oversized_count"])
        doc_dispatches = int(raw_tier["document_dispatch_count_at_lower"])
        final_size = int(raw_tier["final_batch_size_at_lower"])
        can_complete = oversized == 0
        return {
            "lower_mb": lower,
            "upper_mb": upper,
            "limit_mb": limit,
            "dispatch_count": dispatches,
            "new_oversized_count": oversized,
            "can_complete": can_complete,
            "document_dispatch_count": doc_dispatches,
            "final_batch_size": final_size,
            "would_succeed_count": trial_count - oversized,
            "would_fail_count": oversized,
            # naming-compatibility aliases
            "min_mb": lower,
            "max_mb": upper,
            "from_mb": lower,
            "to_mb": upper,
            "start_mb": lower,
            "end_mb": upper,
            "vram_min_mb": lower,
            "vram_max_mb": upper,
            "vram_limit_mb": limit,
            "batches": dispatches,
            "batch_count": dispatches,
            "num_batches": dispatches,
            "batch_dispatches": dispatches,
            "dispatch_batches": dispatches,
            "dispatch_rounds": dispatches,
            "rounds": dispatches,
            "required_batches": dispatches,
            "dispatches": dispatches,
            "oversized_count": oversized,
            "oversize_count": oversized,
            "oversized_document_count": oversized,
            "oversized_documents": oversized,
            "new_failure_count": oversized,
            "new_failures": oversized,
            "new_failed_count": oversized,
            "exceeds_limit_count": oversized,
            "too_large_count": oversized,
            "single_doc_over_limit_count": oversized,
            "document_exceeds_vram_limit_count": oversized,
            "new_document_exceeds_vram_limit_count": oversized,
            "feasible": can_complete,
            "completable": can_complete,
            "can_finish": can_complete,
            "all_remaining_succeed": can_complete,
            "dispatch_row_count": doc_dispatches,
            "dispatch_attempt_count": doc_dispatches,
        }

    def _build_vram_plan(
        db: Database, job_id: str, lower: int, upper: int
    ) -> dict[str, Any]:
        job, documents = db.get_plan_snapshot(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"作业不存在: {job_id}")

        pending_count = sum(d["status"] == "pending" for d in documents)
        processing_count = sum(d["status"] == "processing" for d in documents)
        succeeded_count = sum(d["status"] == "succeeded" for d in documents)
        failed_count = sum(d["status"] == "failed" for d in documents)

        # Keep submission order; both pending and in-flight are trialled.
        candidates = [
            d for d in documents
            if d["status"] in ("pending", "processing")
        ]
        trial_count = len(candidates)
        if trial_count > MAX_TRIAL_DOCUMENTS:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "too_many_documents_to_preview",
                    "message": (
                        f"待处理+在途文档共 {trial_count} 篇，"
                        f"超过试算上限 {MAX_TRIAL_DOCUMENTS} 篇，拒绝试算"
                    ),
                    "trial_document_count": trial_count,
                    "limit": MAX_TRIAL_DOCUMENTS,
                    "hint": "可先续跑一部分或缩小作业后再试算",
                },
            )

        estimates = [int(d["vram_estimate_mb"]) for d in candidates]
        raw_tiers = plan_interval(
            estimates,
            current_batch_size=int(job["current_batch_size"]),
            lower_mb=lower,
            upper_mb=upper,
            model_resident_mb=settings.model_resident_mb,
        )
        tiers = [_enrich_tier(t, trial_count) for t in raw_tiers]
        completable = [t for t in tiers if t["can_complete"]]

        return {
            "job_id": job_id,
            "job": job_id,
            "read_only": True,
            "node_called": False,
            "calls_node": False,
            "dispatch_logs_written": 0,
            "writes_dispatch_log": False,
            "min_mb": lower,
            "max_mb": upper,
            "lower_mb": lower,
            "upper_mb": upper,
            "lower_bound_mb": lower,
            "upper_bound_mb": upper,
            "vram_min_mb": lower,
            "vram_max_mb": upper,
            "bounds": {"min_mb": lower, "max_mb": upper},
            "interval_mb": [lower, upper],
            "current_batch_size": int(job["current_batch_size"]),
            "batch_size": int(job["current_batch_size"]),
            "initial_batch_size": int(job["initial_batch_size"]),
            "model_resident_mb": int(settings.model_resident_mb),
            "trial_document_count": trial_count,
            "candidate_count": trial_count,
            "remaining_document_count": trial_count,
            "remaining_documents": trial_count,
            "documents_to_preview": trial_count,
            "pending_count": pending_count,
            "processing_count": processing_count,
            "in_flight_count": processing_count,
            "skipped_succeeded_count": succeeded_count,
            "skipped_failed_count": failed_count,
            "tier_count": len(tiers),
            "tiers": tiers,
            "completable_tiers": completable,
            "feasible_tiers": completable,
            # naming-compatibility aliases for the tier list
            "vram_tiers": tiers,
            "plans": tiers,
            "results": tiers,
            "buckets": tiers,
            "levels": tiers,
        }

    _PLAN_SUMMARY = (
        "换卡续跑前的只读显存档位试算：按当前批大小与文档进度，模拟 "
        "pending/processing 文档在每个固定显存上限下的派发批次数与新增单篇"
        "超限数；覆盖整个含边界整数 MB 区间，相邻且两个计数都相同的档位合并"
        "返回。不调用节点、不写派发流水。"
    )

    @app.get(
        "/jobs/{job_id}/vram-plan",
        response_model=VramPlanOut,
        tags=["vram-planner"],
        summary="试算各显存档位的派发批次数 / 新增单篇超限数（只读）",
        description=_PLAN_SUMMARY,
    )
    # Path/naming aliases kept out of Swagger to keep /docs focused.
    @app.get(
        "/jobs/{job_id}/vram/plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/vram-tiers",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/vram_tiers",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/vram_plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/dispatch_plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/tiers",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/dispatch-plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/preview",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/vram-preview",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/jobs/{job_id}/simulate",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    async def plan_job_vram(
        job_id: str,
        request: Request,
        min_mb: int | None = Query(
            default=None,
            ge=0,
            description="显存下限（含，整数 MB）；缺省 64。"
            "也接受 vram_min_mb/lower_mb/from_mb 等别名参数。",
            examples={"low": {"summary": "下限 128MB", "value": 128}},
        ),
        max_mb: int | None = Query(
            default=None,
            ge=0,
            description="显存上限（含，整数 MB）；缺省 65536。"
            "也接受 vram_max_mb/upper_mb/to_mb 等别名参数。",
            examples={"high": {"summary": "上限 2048MB", "value": 2048}},
        ),
    ) -> JSONResponse:
        lower, upper = _resolve_bounds(request, min_mb, max_mb)
        # JSONResponse keeps naming-compatibility alias fields that the
        # documented response_model does not enumerate.
        return JSONResponse(
            _build_vram_plan(request.app.state.db, job_id, lower, upper)
        )

    async def _plan_post_common(
        job_id: str | None, request: Request
    ) -> JSONResponse:
        try:
            body = await request.json()
        except ValueError:
            # Malformed or empty JSON body: fall back to query parameters.
            body = None
        if body is not None and not isinstance(body, dict):
            body = None
        if job_id is None:
            _key, raw = _first_named(request.query_params, body, job_param_keys)
            job_id = str(raw) if raw is not None else None
        if not job_id:
            raise HTTPException(
                status_code=422, detail="必须提供 job_id（作业号）"
            )
        lower, upper = _resolve_bounds(request, None, None, body)
        return JSONResponse(
            _build_vram_plan(request.app.state.db, job_id, lower, upper)
        )

    @app.post(
        "/jobs/{job_id}/vram-plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.post(
        "/jobs/{job_id}/plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    async def plan_job_vram_post(
        job_id: str, request: Request
    ) -> JSONResponse:
        return await _plan_post_common(job_id, request)

    @app.get(
        "/vram-plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/vram_plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/vram-tiers",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.get(
        "/plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    async def plan_vram_top_level_get(request: Request) -> JSONResponse:
        _key, raw = _first_named(
            request.query_params, None, job_param_keys
        )
        if raw is None:
            raise HTTPException(
                status_code=422,
                detail="必须通过 job_id 查询参数提供作业号",
            )
        lower, upper = _resolve_bounds(request, None, None)
        return JSONResponse(
            _build_vram_plan(
                request.app.state.db, str(raw), lower, upper
            )
        )

    @app.post(
        "/vram-plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    @app.post(
        "/plan",
        response_model=VramPlanOut,
        include_in_schema=False,
    )
    async def plan_vram_top_level_post(request: Request) -> JSONResponse:
        return await _plan_post_common(None, request)

    return app


app = create_app()
