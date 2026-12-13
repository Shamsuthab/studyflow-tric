"""Spaced repetition, streaks, daily goal and badges (all pure functions)."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Iterable, List

REVIEW_INTERVALS = (1, 3, 7, 14)  # days


def review_dates(completed_on: date, intervals: Iterable[int] = REVIEW_INTERVALS) -> List[date]:
    return [completed_on + timedelta(days=d) for d in intervals]


def reschedule_after_review(reviewed_on: date, step_index: int, rating: str,
                            intervals: Iterable[int] = REVIEW_INTERVALS) -> List[date]:
    """Remaining reminder dates after reviewing step `step_index`.

    rating 'hard' -> restart the ladder from +1 day; 'ok'/'easy' -> continue.
    """
    intervals = list(intervals)
    if rating == "hard":
        return review_dates(reviewed_on, intervals)
    rest = intervals[step_index + 1:]
    base = intervals[step_index]
    # intervals are measured from the original study date, so convert to gaps
    return [reviewed_on + timedelta(days=d - base) for d in rest]


def current_streak(study_days: Iterable[date], today: date) -> int:
    """Consecutive days with >=1 completed session, ending today or yesterday."""
    days = set(study_days)
    cursor = today if today in days else today - timedelta(days=1)
    streak = 0
    while cursor in days:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def daily_goal_progress(minutes_studied: int, goal_minutes: int) -> float:
    if goal_minutes <= 0:
        return 1.0
    return min(minutes_studied / goal_minutes, 1.0)


BADGE_RULES = {
    "first_week_streak": lambda s: s["streak"] >= 7,
    "ten_tasks_done": lambda s: s["tasks_completed"] >= 10,
    "five_on_time": lambda s: s["on_time_tasks"] >= 5,
    "early_bird": lambda s: s["sessions_before_9am"] >= 5,
}


def earned_badges(stats: Dict[str, int]) -> List[str]:
    return [name for name, rule in BADGE_RULES.items() if rule(stats)]