"""StudyFlow scheduler: hybrid EDF + weighted-greedy placement.

Pure functions only (no I/O, no clock reads): everything is passed in, so the
module is trivially unit-testable and the same code can be benchmarked
against baselines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Callable, Dict, Iterable, List, Optional, Sequence

MIN_SESSION = 25   # minutes
MAX_SESSION = 90   # minutes
BREAK = timedelta(minutes=10)  # gap between two sessions in the same block


@dataclass(frozen=True)
class Task:
    id: int
    title: str
    deadline: datetime
    estimated_minutes: int
    difficulty: int = 3   # 1..5
    priority: int = 3     # 1..5


@dataclass(frozen=True)
class Slot:
    """Recurring weekly availability. weekday: Monday=0 .. Sunday=6."""
    weekday: int
    start: time
    end: time


@dataclass(frozen=True)
class Block:
    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        return int((self.end - self.start).total_seconds() // 60)


@dataclass
class Session:
    task_id: int
    start: datetime
    end: datetime
    status: str = "planned"  # planned | done | missed

    @property
    def minutes(self) -> int:
        return int((self.end - self.start).total_seconds() // 60)


@dataclass
class Plan:
    sessions: List[Session] = field(default_factory=list)
    at_risk: Dict[int, int] = field(default_factory=dict)  # task_id -> minutes unplaced


SlotScorer = Callable[[Task, Block], float]  # higher = better slot (ML hook)


# --------------------------------------------------------------------------- #
# Step 1: expand weekly slots into concrete blocks
# --------------------------------------------------------------------------- #
def expand_slots(slots: Iterable[Slot], now: datetime, horizon: datetime) -> List[Block]:
    blocks: List[Block] = []
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    while day <= horizon:
        for s in slots:
            if s.weekday != day.weekday():
                continue
            start = max(datetime.combine(day.date(), s.start), now)
            end = min(datetime.combine(day.date(), s.end), horizon)
            if end > start:
                blocks.append(Block(start, end))
        day += timedelta(days=1)
    return sorted(blocks, key=lambda b: b.start)


def subtract_busy(free: Sequence[Block], busy: Iterable[Block]) -> List[Block]:
    """Remove already-occupied intervals (e.g. completed sessions) from free blocks."""
    result = list(free)
    for bz in busy:
        nxt: List[Block] = []
        for f in result:
            if bz.end <= f.start or bz.start >= f.end:
                nxt.append(f)
                continue
            if f.start < bz.start:
                nxt.append(Block(f.start, bz.start))
            if bz.end < f.end:
                nxt.append(Block(bz.end, f.end))
        result = nxt
    return sorted(result, key=lambda b: b.start)


# --------------------------------------------------------------------------- #
# Step 2-3: urgency score and ordering
# --------------------------------------------------------------------------- #
def score(task: Task, now: datetime) -> float:
    days_left = max((task.deadline - now).total_seconds() / 86400, 0.5)
    return task.priority * task.difficulty / days_left


def order_tasks(tasks: Iterable[Task], now: datetime) -> List[Task]:
    """Earliest deadline (by calendar day) first; ties broken by higher score."""
    return sorted(tasks, key=lambda t: (t.deadline.date(), -score(t, now), t.id))


# --------------------------------------------------------------------------- #
# Step 4: placement
# --------------------------------------------------------------------------- #
def _pick_block(free: List[Block], task: Task, remaining: int,
                scorer: Optional[SlotScorer]) -> Optional[int]:
    need = min(MIN_SESSION, remaining)
    best_i, best_key = None, None
    for i, b in enumerate(free):
        usable_end = min(b.end, task.deadline)
        avail = int((usable_end - b.start).total_seconds() // 60)
        if avail < need:
            continue
        key = (-scorer(task, b), b.start) if scorer else (0, b.start)
        if best_key is None or key < best_key:
            best_i, best_key = i, key
    return best_i


def _chunk_length(remaining: int, avail: int) -> int:
    length = min(MAX_SESSION, remaining, avail)
    leftover = remaining - length
    # avoid a uselessly short trailing session
    if 0 < leftover < MIN_SESSION and length - (MIN_SESSION - leftover) >= MIN_SESSION:
        length -= MIN_SESSION - leftover
    return length


def plan(tasks: Iterable[Task], slots: Iterable[Slot], now: datetime,
         busy: Iterable[Block] = (), done_minutes: Optional[Dict[int, int]] = None,
         slot_scorer: Optional[SlotScorer] = None) -> Plan:
    tasks = [t for t in tasks]
    done_minutes = done_minutes or {}
    result = Plan()
    if not tasks:
        return result

    horizon = max(t.deadline for t in tasks)
    free = subtract_busy(expand_slots(slots, now, horizon), busy)

    for task in order_tasks(tasks, now):
        remaining = task.estimated_minutes - done_minutes.get(task.id, 0)
        while remaining > 0:
            i = _pick_block(free, task, remaining, slot_scorer)
            if i is None:
                break
            b = free[i]
            avail = int((min(b.end, task.deadline) - b.start).total_seconds() // 60)
            length = _chunk_length(remaining, avail)
            end = b.start + timedelta(minutes=length)
            result.sessions.append(Session(task.id, b.start, end))
            nxt_start = end + BREAK
            if nxt_start < b.end:
                free[i] = Block(nxt_start, b.end)
            else:
                free.pop(i)
            remaining -= length
        if remaining > 0:
            result.at_risk[task.id] = remaining

    result.sessions.sort(key=lambda s: s.start)
    return result


# --------------------------------------------------------------------------- #
# Re-planning
# --------------------------------------------------------------------------- #
def replan(tasks: Iterable[Task], slots: Iterable[Slot], now: datetime,
           history: Iterable[Session], slot_scorer: Optional[SlotScorer] = None) -> Plan:
    """Call after a task is added/changed, finished late, or a session is missed.

    Completed sessions are kept (they reduce remaining effort and block their time);
    future 'planned' and 'missed' sessions are discarded and placed again.
    """
    history = list(history)
    done = [s for s in history if s.status == "done"]
    done_minutes: Dict[int, int] = {}
    for s in done:
        done_minutes[s.task_id] = done_minutes.get(s.task_id, 0) + s.minutes
    busy = [Block(s.start, s.end) for s in done]
    return plan(tasks, slots, now, busy=busy, done_minutes=done_minutes,
                slot_scorer=slot_scorer)


# --------------------------------------------------------------------------- #
# Baseline for the evaluation chapter
# --------------------------------------------------------------------------- #
def plan_edf_baseline(tasks: Iterable[Task], slots: Iterable[Slot], now: datetime) -> Plan:
    """Pure EDF: deadline order only, no score, no dedicated tie-breaking."""
    tasks = sorted(tasks, key=lambda t: (t.deadline, t.id))
    result = Plan()
    if not tasks:
        return result
    free = expand_slots(slots, now, max(t.deadline for t in tasks))
    for t in tasks:
        remaining = t.estimated_minutes
        while remaining > 0:
            i = _pick_block(free, t, remaining, None)
            if i is None:
                break
            b = free[i]
            avail = int((min(b.end, t.deadline) - b.start).total_seconds() // 60)
            length = min(MAX_SESSION, remaining, avail)
            end = b.start + timedelta(minutes=length)
            result.sessions.append(Session(t.id, b.start, end))
            nxt = end + BREAK
            if nxt < b.end:
                free[i] = Block(nxt, b.end)
            else:
                free.pop(i)
            remaining -= length
        if remaining > 0:
            result.at_risk[t.id] = remaining
    result.sessions.sort(key=lambda s: s.start)
    return result