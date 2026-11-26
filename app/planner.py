"""Read-only VRAM tier planning for "switch card before resume".

The endpoint built on this module answers: for every fixed VRAM cap in an
inclusive integer-MB interval, how many batch dispatches would the *remaining*
(not-yet-terminal) documents need, and how many of them would become **new**
single-document over-limit failures?

It deliberately mirrors :mod:`app.runner` exactly:

* start from the job's persisted ``current_batch_size`` (already shrunk);
* walk pending/processing documents in submission order;
* each claim/dispatch counts once, including batches that instantly OOM;
* the node processes a prefix and reports OOM at the first document that does
  not fit (:mod:`app.node`);
* on OOM with batch size > 1 the successful prefix is kept and the size is
  halved; at size 1 the head document is a terminal over-limit failure.

Nothing here touches the database or the node: inputs are plain values and
every function is pure, which makes the logic cheap to fuzz against the real
runner and safe to call as a read-only HTTP API.

Avoiding per-MB re-runs
-----------------------
Every fit/OOM decision compares the cap ``L`` against

    model_resident_mb + sum(estimates[a:b])

for some contiguous slice ``a..b`` of the remaining submission order (the
pending set is always a suffix and a batch is a prefix of that suffix).  A
simulation at ``L`` reports the smallest such ``required_total_mb`` among the
OOM points on its own path; by the strict ``>`` rule that OOM first fits at
exactly that value, so the whole path (and hence both counters) is constant
for every integer cap up to ``next_jump - 1``.  We emit that segment and
re-simulate at ``next_jump`` -- an output-sensitive sweep that never iterates
over every MB of the requested interval.
"""

from __future__ import annotations

from dataclasses import dataclass

#: A trial calculation is refused when more than this many documents are
#: pending/processing (the "待试算" set).
MAX_TRIAL_DOCUMENTS = 200


class TooManyDocumentsError(Exception):
    """Raised when the trial set exceeds :data:`MAX_TRIAL_DOCUMENTS`."""

    def __init__(self, trial_count: int, limit: int = MAX_TRIAL_DOCUMENTS):
        self.trial_count = trial_count
        self.limit = limit
        super().__init__(
            f"待试算文档 {trial_count} 篇，超过上限 {limit} 篇，拒绝试算"
        )


@dataclass(frozen=True)
class LimitSimulation:
    """Outcome of one fixed-cap trial."""

    dispatch_count: int
    """Number of batch dispatches (node calls); OOM batches are included."""

    document_dispatch_count: int
    """Summed claimed slots; equals the number of dispatch_log rows a real
    run would append (retried documents counted repeatedly)."""

    new_oversized_count: int
    """Documents that would newly fail with document_exceeds_vram_limit."""

    final_batch_size: int
    """Batch size left after the trial's shrinking (persistable on resume)."""

    @property
    def would_succeed_count(self) -> int:
        # Every trial document ends either succeeded or newly failed.
        return self.total_count - self.new_oversized_count

    total_count: int = 0

    @property
    def can_complete_without_new_failure(self) -> bool:
        return self.new_oversized_count == 0


def _simulate_tuple(
    estimates: list[int], size: int, limit: int, resident: int
) -> tuple[int, int, int, int, int | None]:
    """Hot-loop twin of the runner.

    Returns ``(dispatches, rows, oversized, final_size, next_jump)`` where
    ``next_jump`` is the smallest ``required_total_mb`` of any OOM decision
    encountered on this path (``None`` when no OOM occurs).  Because the node
    uses a strict ``>`` comparison, that OOM turns into a fit exactly at
    ``limit == next_jump``, so the whole path -- and therefore the result --
    is constant for every integer cap in ``[limit, next_jump - 1]``.
    """
    n = len(estimates)
    pos = 0
    dispatch_count = 0
    document_dispatch_count = 0
    new_oversized_count = 0
    next_jump: int | None = None
    est = estimates

    while pos < n:
        remaining = n - pos
        k = size if size < remaining else remaining
        end = pos + k

        # Every claim is one batch dispatch and logs all k claimed slots,
        # whether or not the node then reports OOM.
        dispatch_count += 1
        document_dispatch_count += k

        used = resident
        done = 0
        i = pos
        while i < end:
            required_total = used + est[i]
            # Mirrors SimulatedClassificationNode: strict > triggers OOM;
            # equality still fits.
            if required_total > limit:
                if next_jump is None or required_total < next_jump:
                    next_jump = required_total
                break
            used = required_total
            done += 1
            i += 1

        if done == k:
            # Whole batch classified.
            pos = end
            continue

        if size <= 1:
            # Single document still does not fit -> terminal failure.
            new_oversized_count += 1
            pos += 1
            continue

        # Keep the successful prefix; the OOM remainder stays at the front of
        # the suffix and the batch size halves (same max(1, size // 2) rule).
        pos += done
        size = size >> 1  # max(1, size // 2); size > 1 here stays >= 1

    return (
        dispatch_count,
        document_dispatch_count,
        new_oversized_count,
        size,
        next_jump,
    )


def simulate_limit(
    estimates: list[int],
    current_batch_size: int,
    limit_mb: int,
    model_resident_mb: int,
) -> LimitSimulation:
    """Pure twin of :meth:`app.runner.RunManager.run_job`.

    ``estimates`` are the per-document VRAM estimates in submission order for
    exactly the documents that would still be dispatched (pending or
    processing).  ``current_batch_size`` is the job's committed value.
    """
    n = len(estimates)
    dispatch_count, rows, oversized, final_size, _jump = _simulate_tuple(
        estimates,
        max(1, int(current_batch_size)),
        int(limit_mb),
        int(model_resident_mb),
    )
    return LimitSimulation(
        dispatch_count=dispatch_count,
        document_dispatch_count=rows,
        new_oversized_count=oversized,
        final_batch_size=final_size,
        total_count=n,
    )


def plan_interval(
    estimates: list[int],
    *,
    current_batch_size: int,
    lower_mb: int,
    upper_mb: int,
    model_resident_mb: int,
) -> list[dict[str, object]]:
    """Build the merged tier list covering the whole inclusive interval.

    Each returned dict has inclusive ``lower_mb`` / ``upper_mb`` bounds and the
    shared ``dispatch_count`` / ``new_oversized_count`` for that adjacent
    range.  Tiers are maximal: neighbouring tiers never share both merge keys
    and their ranges tile ``[lower_mb, upper_mb]`` without gaps.

    The sweep is event-driven rather than per-MB: one simulation reports the
    next cap at which one of its own OOM decisions flips to a fit, so we jump
    straight there.  Runtime therefore depends on the number of outcome
    changes, not on the interval width.
    """
    if len(estimates) > MAX_TRIAL_DOCUMENTS:
        raise TooManyDocumentsError(len(estimates))
    if lower_mb > upper_mb:
        raise ValueError("lower_mb must be <= upper_mb")

    initial_size = max(1, int(current_batch_size))
    resident = int(model_resident_mb)
    lower = int(lower_mb)
    upper = int(upper_mb)

    tiers: list[dict[str, object]] = []
    current = lower
    while current <= upper:
        (
            dispatch_count,
            doc_dispatches,
            oversized,
            final_size,
            next_jump,
        ) = _simulate_tuple(estimates, initial_size, current, resident)

        # Outcome/path is identical through next_jump - 1; re-simulate at
        # next_jump where that OOM first fits (equality is allowed).
        segment_upper = (
            upper
            if next_jump is None or next_jump > upper
            else next_jump - 1
        )

        if tiers:
            previous = tiers[-1]
            adjacent = int(previous["upper_mb"]) + 1 == current
            same_keys = (
                previous["dispatch_count"] == dispatch_count
                and previous["new_oversized_count"] == oversized
            )
            if adjacent and same_keys:
                # Spec merge: extend the previous tier.  Auxiliary metrics stay
                # anchored to that tier's representative (its lower bound).
                previous["upper_mb"] = segment_upper
            else:
                tiers.append(
                    {
                        "lower_mb": current,
                        "upper_mb": segment_upper,
                        "limit_mb": current,
                        "dispatch_count": dispatch_count,
                        "new_oversized_count": oversized,
                        "document_dispatch_count_at_lower": doc_dispatches,
                        "final_batch_size_at_lower": final_size,
                    }
                )
        else:
            tiers.append(
                {
                    "lower_mb": current,
                    "upper_mb": segment_upper,
                    "limit_mb": current,
                    "dispatch_count": dispatch_count,
                    "new_oversized_count": oversized,
                    "document_dispatch_count_at_lower": doc_dispatches,
                    "final_batch_size_at_lower": final_size,
                }
            )

        if next_jump is None or next_jump > upper:
            break
        # Strict progress: an OOM threshold is always > current (integer MB),
        # so next_jump >= current + 1 and this loop cannot spin.
        current = next_jump

    return tiers
