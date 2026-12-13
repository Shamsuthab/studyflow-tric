import unittest
from datetime import date, datetime, time, timedelta

from scheduler import (MAX_SESSION, MIN_SESSION, Block, Session, Slot, Task,
                       plan, plan_edf_baseline, replan)
from motivation import (current_streak, earned_badges, review_dates,
                        reschedule_after_review, daily_goal_progress)

NOW = datetime(2026, 12, 14, 8, 0)  # a Monday
EVENINGS = [Slot(d, time(18, 0), time(21, 0)) for d in range(7)]  # 3h every day


def T(id, days, minutes, diff=3, prio=3):
    return Task(id, f"t{id}", NOW + timedelta(days=days), minutes, diff, prio)


def no_overlap(sessions):
    s = sorted(sessions, key=lambda x: x.start)
    return all(a.end <= b.start for a, b in zip(s, s[1:]))


class SchedulerTests(unittest.TestCase):
    def test_basic_invariants(self):
        tasks = [T(1, 3, 240), T(2, 5, 180), T(3, 6, 120)]
        p = plan(tasks, EVENINGS, NOW)
        self.assertFalse(p.at_risk)
        self.assertTrue(no_overlap(p.sessions))
        by_id = {t.id: t for t in tasks}
        for s in p.sessions:
            self.assertGreaterEqual(s.start, NOW)
            self.assertLessEqual(s.end, by_id[s.task_id].deadline)
            self.assertLessEqual(s.minutes, MAX_SESSION)
        for t in tasks:
            self.assertEqual(sum(s.minutes for s in p.sessions if s.task_id == t.id),
                             t.estimated_minutes)

    def test_min_session_length(self):
        p = plan([T(1, 4, 100)], EVENINGS, NOW)
        self.assertTrue(all(s.minutes >= MIN_SESSION for s in p.sessions))

    def test_at_risk_when_capacity_too_small(self):
        p = plan([T(1, 1, 600)], EVENINGS, NOW)  # only ~3h available before deadline
        self.assertIn(1, p.at_risk)
        self.assertTrue(no_overlap(p.sessions))

    def test_earlier_deadline_gets_earlier_slot(self):
        p = plan([T(1, 6, 60), T(2, 2, 60)], EVENINGS, NOW)
        first = min(p.sessions, key=lambda s: s.start)
        self.assertEqual(first.task_id, 2)

    def test_empty_inputs(self):
        self.assertEqual(plan([], EVENINGS, NOW).sessions, [])
        self.assertIn(1, plan([T(1, 3, 60)], [], NOW).at_risk)

    def test_replan_after_done_and_missed(self):
        tasks = [T(1, 4, 180)]
        first = plan(tasks, EVENINGS, NOW)
        done = Session(1, first.sessions[0].start, first.sessions[0].end, "done")
        missed = Session(1, first.sessions[1].start, first.sessions[1].end, "missed")
        later = NOW + timedelta(days=1)
        p = replan(tasks, EVENINGS, later, [done, missed])
        placed = sum(s.minutes for s in p.sessions)
        self.assertEqual(placed + done.minutes, 180)       # effort conserved
        self.assertTrue(no_overlap(p.sessions + [done]))

    def test_new_task_added_triggers_consistent_plan(self):
        p = replan([T(1, 4, 120), T(2, 3, 120)], EVENINGS, NOW, [])
        self.assertFalse(p.at_risk)
        self.assertTrue(no_overlap(p.sessions))

    def test_scorer_changes_slot_choice(self):
        late = lambda task, b: b.start.hour  # prefer the latest start hour
        slots = [Slot(0, time(9, 0), time(10, 0)), Slot(0, time(19, 0), time(20, 0))]
        t = Task(1, "x", NOW + timedelta(days=1), 45)
        self.assertEqual(plan([t], slots, NOW).sessions[0].start.hour, 9)
        self.assertEqual(plan([t], slots, NOW, slot_scorer=late).sessions[0].start.hour, 19)

    def test_baseline_runs(self):
        p = plan_edf_baseline([T(1, 3, 120)], EVENINGS, NOW)
        self.assertFalse(p.at_risk)


class MotivationTests(unittest.TestCase):
    def test_review_intervals(self):
        d = date(2026, 12, 14)
        self.assertEqual(review_dates(d), [date(2026, 12, 15), date(2026, 12, 17),
                                           date(2026, 12, 21), date(2026, 12, 28)])

    def test_hard_review_resets_ladder(self):
        d = date(2026, 12, 20)
        self.assertEqual(reschedule_after_review(d, 1, "hard")[0], date(2026, 12, 21))

    def test_ok_review_continues(self):
        d = date(2026, 12, 17)  # reviewed the +3 step on time
        nxt = reschedule_after_review(d, 1, "ok")
        self.assertEqual(nxt, [date(2026, 12, 21), date(2026, 12, 28)])

    def test_streak(self):
        today = date(2026, 12, 14)
        days = [today - timedelta(days=i) for i in range(1, 4)]
        self.assertEqual(current_streak(days, today), 3)          # yesterday counts
        self.assertEqual(current_streak(days + [today], today), 4)
        self.assertEqual(current_streak([today - timedelta(days=3)], today), 0)

    def test_goal_and_badges(self):
        self.assertEqual(daily_goal_progress(30, 60), 0.5)
        self.assertEqual(daily_goal_progress(90, 60), 1.0)
        b = earned_badges({"streak": 7, "tasks_completed": 3, "on_time_tasks": 5,
                           "sessions_before_9am": 0})
        self.assertEqual(sorted(b), ["first_week_streak", "five_on_time"])


class MLTests(unittest.TestCase):
    def test_pipeline(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")
        from ml_slots import evaluate, make_slot_scorer, synthetic_logs, train
        X, y = synthetic_logs()
        self.assertGreater(evaluate(X, y)["accuracy"], 0.55)
        scorer = make_slot_scorer(train(X, y))
        t = Task(1, "x", NOW + timedelta(days=2), 60, 4)
        evening = scorer(t, Block(datetime(2026, 12, 14, 19), datetime(2026, 12, 14, 20)))
        early = scorer(t, Block(datetime(2026, 12, 14, 7), datetime(2026, 12, 14, 8)))
        self.assertGreater(evening, early)


if __name__ == "__main__":
    unittest.main()