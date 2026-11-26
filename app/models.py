"""Pydantic request/response schemas (also drive the /docs UI)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

JobStatus = Literal[
    "pending",
    "running",
    "interrupted",
    "completed",
    "completed_with_failures",
    "error",
]
DocStatus = Literal["pending", "processing", "succeeded", "failed"]


class DocumentIn(BaseModel):
    id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="文档编号（同一作业内唯一）",
        examples=["DOC-001"],
    )
    text: str = Field(
        ...,
        min_length=1,
        description="文档正文；长度决定模拟显存占用，越长越容易触发 OOM",
        examples=["央行公布最新货币政策，银行板块财报预期向好，金融市场反应积极。"],
    )


class JobCreate(BaseModel):
    job_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.\-]+$",
        description="可选的原作业号；不传则由服务端生成。重启后用它续跑。",
        examples=["JOB-2026-ARCHIVE-0001"],
    )
    documents: list[DocumentIn] = Field(
        ...,
        min_length=1,
        description="带编号的文本批次；数组顺序即提交顺序，查询结果按此顺序返回",
    )
    batch_size: int = Field(
        default=4,
        ge=1,
        le=64,
        description="初始派发批大小；发生 OOM 后会自动减半重试",
    )
    vram_limit_mb: int | None = Field(
        default=None,
        ge=64,
        le=65536,
        description="可选：本作业专用的显存上限(MB)；不传则使用节点当前的全局可调上限",
    )

    model_config = {
        "json_schema_extra": {
            # singular "example" is what Swagger UI prefills in Request body
            "example": {
                "job_id": "JOB-DEMO-1",
                "batch_size": 4,
                "vram_limit_mb": 4096,
                "documents": [
                    {"id": "DOC-01", "text": "银行发布财报，金融板块上涨，投资预期向好。"},
                    {"id": "DOC-02", "text": "足球联赛决赛今晚开赛，球队进球大战引发体育迷热议。"},
                    {"id": "DOC-03", "text": "芯片算法与人工智能模型快速迭代，软件和数据中心需求增长。"},
                    {"id": "DOC-04", "text": "医院新药物通过疫苗临床试验，医学专家关注疾病防控进展。"},
                ],
            }
        }
    }


class DocumentOut(BaseModel):
    seq: int = Field(..., description="提交顺序下标，从 0 开始")
    doc_id: str = Field(..., description="文档编号")
    status: DocStatus
    category: str | None = Field(None, description="分类结果（成功时）")
    confidence: float | None = None
    vram_estimate_mb: int
    attempts: int = Field(..., description="累计派发次数（缩批重试会增加）")
    error_code: str | None = Field(
        None, description="失败码，例如 document_exceeds_vram_limit"
    )
    error_message: str | None = Field(None, description="失败原因")
    claimed_by: str | None = None
    claimed_at: str | None = None
    finished_at: str | None = None
    updated_at: str | None = None


class Counts(BaseModel):
    total: int
    pending: int
    processing: int
    succeeded: int
    failed: int


class JobOut(BaseModel):
    job_id: str
    status: JobStatus
    total: int
    initial_batch_size: int
    current_batch_size: int = Field(..., description="缩批后的当前批大小")
    vram_limit_mb: int | None = Field(
        None, description="作业级覆盖值；为空时使用节点全局设置"
    )
    effective_vram_limit_mb: int = Field(
        ..., description="本次查询实际生效的显存上限"
    )
    running: bool = Field(..., description="当前 API 进程内是否有续跑任务")
    last_error: str | None = None
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    counts: Counts
    documents: list[DocumentOut]


class JobSummary(BaseModel):
    job_id: str
    status: str
    total: int
    current_batch_size: int
    created_at: str
    finished_at: str | None = None
    counts: Counts
    running: bool = False


class JobList(BaseModel):
    jobs: list[JobSummary]


class ResumeResponse(BaseModel):
    job_id: str
    started: bool = Field(
        ..., description="True=本次调用启动了新的续跑；False=已有运行中的任务"
    )
    running: bool
    status: str
    message: str


class NodeConfig(BaseModel):
    vram_limit_mb: int = Field(..., ge=64, le=65536)
    per_doc_delay_ms: int = Field(..., ge=0, le=60000)

    model_config = {
        "json_schema_extra": {
            "example": {"vram_limit_mb": 512, "per_doc_delay_ms": 80}
        }
    }


class NodeConfigOut(NodeConfig):
    model_resident_mb: int
    doc_base_mb: int
    mb_per_100_chars: int
    cost_formula: str


class DispatchOut(BaseModel):
    id: int
    seq: int
    batch_id: str
    vram_limit_mb: int
    estimate_mb: int
    dispatched_at: str


class DispatchList(BaseModel):
    job_id: str
    dispatch_count: int
    dispatches: list[DispatchOut]


class Health(BaseModel):
    status: str
    db_path: str
    stale_reset_on_startup: dict[str, int] | None = None


# ------------------------------------------------------- VRAM tier planning


class VramTier(BaseModel):
    """One merged adjacent MB range sharing the same trial outcome."""

    lower_mb: int = Field(..., description="档位区间下限（含，整数 MB）")
    upper_mb: int = Field(..., description="档位区间上限（含，整数 MB）")
    limit_mb: int = Field(
        ...,
        description="本档试算使用的固定上限（取区间下限作为代表值；"
        "dispatch_count/new_oversized_count 在整个 [lower_mb, upper_mb] 内相同）",
    )
    dispatch_count: int = Field(
        ...,
        description="派发批次数（节点调用次数）；显存不足的 OOM 批次也计 1 次",
    )
    new_oversized_count: int = Field(
        ...,
        description="新增单篇超限数：当前 pending/processing 文档中，"
        "缩批到 1 仍放不下而会被记为 document_exceeds_vram_limit 的篇数",
    )
    can_complete: bool = Field(
        ..., description="new_oversized_count == 0：剩余文档能否全部成功跑完"
    )
    document_dispatch_count: int = Field(
        ...,
        description="代表上限(limit_mb)下的逐篇派发篇次（等价真实 "
        "dispatch_log 新增行数，缩批重试会重复计数）",
    )
    final_batch_size: int = Field(
        ..., description="代表上限试算结束后缩批得到的批大小（续跑会沿用）"
    )
    would_succeed_count: int = Field(..., description="试算中会成功的篇数")
    would_fail_count: int = Field(..., description="同 new_oversized_count")


class VramPlanOut(BaseModel):
    job_id: str
    read_only: bool = True
    node_called: bool = Field(False, description="试算全程不调用节点")
    dispatch_logs_written: int = Field(
        0, description="试算全程不写派发流水（固定为 0）"
    )

    min_mb: int = Field(..., description="请求区间下限（含）")
    max_mb: int = Field(..., description="请求区间上限（含）")

    current_batch_size: int = Field(
        ..., description="作业已提交进度中的当前批大小（缩批后的值），试算起点"
    )
    initial_batch_size: int
    model_resident_mb: int

    trial_document_count: int = Field(
        ..., description="参与试算的 pending+processing 文档数（>200 拒绝）"
    )
    pending_count: int
    processing_count: int
    skipped_succeeded_count: int = Field(
        ..., description="已有结果、跳过的文档数"
    )
    skipped_failed_count: int = Field(
        ..., description="已有失败记录、跳过的文档数"
    )

    tier_count: int
    tiers: list[VramTier] = Field(
        ..., description="覆盖整个区间、按两个计数合并相邻同值档位后的结果"
    )
    completable_tiers: list[VramTier] = Field(
        ..., description="其中 can_complete=true（无新增单篇超限）的档位"
    )


class VramPlanRequestBody(BaseModel):
    """Optional JSON body for the POST alias of the read-only planner."""

    job_id: str | None = None
    min_mb: int | None = Field(default=None, ge=0)
    max_mb: int | None = Field(default=None, ge=0)
    lower_mb: int | None = Field(default=None, ge=0)
    upper_mb: int | None = Field(default=None, ge=0)
    vram_min_mb: int | None = Field(default=None, ge=0)
    vram_max_mb: int | None = Field(default=None, ge=0)
