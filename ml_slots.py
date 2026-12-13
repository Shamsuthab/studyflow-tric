"""Optional ML extension: learn which time slots a student actually completes.

Label  : 1 if the planned session was completed, else 0.
Features: hour of day, weekday, planned length, task difficulty, previous outcome.
Model  : logistic regression (interpretable, works with small datasets).

Use `make_slot_scorer(model)` as the `slot_scorer` argument of scheduler.plan().
Cold start: use the default rules until ~2-3 weeks of logs exist (MIN_LOGS).
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

from scheduler import Block, Task

MIN_LOGS = 40


def features(hour: int, weekday: int, length: int, difficulty: int, prev_done: int) -> List[float]:
    return [hour, weekday, length, difficulty, prev_done,
            1.0 if weekday >= 5 else 0.0]  # weekend flag


def synthetic_logs(n: int = 400, seed: int = 0) -> Tuple[List[List[float]], List[int]]:
    """Fake student who is sharp in the evening, weak early morning and on long hard sessions.
    State clearly in the report that evaluation data is synthetic."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        hour, wd = rng.randint(7, 22), rng.randint(0, 6)
        length, diff, prev = rng.choice([30, 45, 60, 90]), rng.randint(1, 5), rng.randint(0, 1)
        p = 0.35 + 0.35 * (17 <= hour <= 21) - 0.25 * (hour < 9) - 0.002 * length * (diff / 3) + 0.1 * prev
        X.append(features(hour, wd, length, diff, prev))
        y.append(1 if rng.random() < max(0.05, min(0.95, p)) else 0)
    return X, y


def train(X: Sequence[Sequence[float]], y: Sequence[int]):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if len(y) < MIN_LOGS or len(set(y)) < 2:
        return None  # cold start: caller falls back to default scheduling
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(X, y)


def evaluate(X, y, seed: int = 0) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = train(Xtr, ytr)
    pred = model.predict(Xte)
    return {"accuracy": accuracy_score(yte, pred), "f1": f1_score(yte, pred)}


def make_slot_scorer(model, prev_done: int = 1):
    if model is None:
        return None
    def scorer(task: Task, block: Block) -> float:
        length = min(90, block.minutes)
        x = features(block.start.hour, block.start.weekday(), length, task.difficulty, prev_done)
        return float(model.predict_proba([x])[0][1])
    return scorer