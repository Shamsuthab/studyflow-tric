-- StudyFlow database schema (PostgreSQL; works in SQLite with minor type changes)
-- Firestore mapping: users/{uid}/courses, /tasks, /slots, /sessions, /reviews,
-- /studyDays (one doc per date) and /badges. Keep derived data (streak) computed.

CREATE TABLE app_user (
    id                  SERIAL PRIMARY KEY,
    email               TEXT UNIQUE NOT NULL,
    display_name        TEXT NOT NULL,
    password_hash       TEXT NOT NULL,
    daily_goal_minutes  INT  NOT NULL DEFAULT 90 CHECK (daily_goal_minutes > 0),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE course (
    id        SERIAL PRIMARY KEY,
    user_id   INT NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    name      TEXT NOT NULL,
    color     CHAR(7) NOT NULL DEFAULT '#4F46E5',
    UNIQUE (user_id, name)
);

CREATE TABLE task (
    id                 SERIAL PRIMARY KEY,
    course_id          INT NOT NULL REFERENCES course(id) ON DELETE CASCADE,
    title              TEXT NOT NULL,
    type               TEXT NOT NULL CHECK (type IN ('assignment','exam','project','reading')),
    deadline           TIMESTAMPTZ NOT NULL,
    estimated_minutes  INT  NOT NULL CHECK (estimated_minutes > 0),
    difficulty         INT  NOT NULL DEFAULT 3 CHECK (difficulty BETWEEN 1 AND 5),
    priority           INT  NOT NULL DEFAULT 3 CHECK (priority   BETWEEN 1 AND 5),
    status             TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','done','at_risk')),
    completed_at       TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_task_deadline ON task (deadline) WHERE status <> 'done';

CREATE TABLE availability_slot (
    id         SERIAL PRIMARY KEY,
    user_id    INT NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    weekday    INT NOT NULL CHECK (weekday BETWEEN 0 AND 6),   -- Monday = 0
    start_time TIME NOT NULL,
    end_time   TIME NOT NULL,
    CHECK (end_time > start_time)
);

CREATE TABLE study_session (
    id              SERIAL PRIMARY KEY,
    task_id         INT NOT NULL REFERENCES task(id) ON DELETE CASCADE,
    start_at        TIMESTAMPTZ NOT NULL,
    end_at          TIMESTAMPTZ NOT NULL,
    status          TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned','done','missed')),
    actual_minutes  INT,
    productivity    INT CHECK (productivity BETWEEN 1 AND 5),   -- optional self-rating (ML label)
    CHECK (end_at > start_at)
);
CREATE INDEX idx_session_start ON study_session (start_at);

CREATE TABLE review_reminder (
    id             SERIAL PRIMARY KEY,
    task_id        INT NOT NULL REFERENCES task(id) ON DELETE CASCADE,
    due_date       DATE NOT NULL,
    interval_days  INT  NOT NULL,            -- 1, 3, 7, 14
    done           BOOLEAN NOT NULL DEFAULT FALSE,
    rating         TEXT CHECK (rating IN ('easy','ok','hard'))
);
CREATE INDEX idx_review_due ON review_reminder (due_date) WHERE NOT done;

-- Motivation -----------------------------------------------------------------
CREATE TABLE study_day (                      -- one row per day with studying; streak is derived
    user_id    INT  NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    day        DATE NOT NULL,
    minutes    INT  NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);

CREATE TABLE badge (
    id           SERIAL PRIMARY KEY,
    code         TEXT UNIQUE NOT NULL,       -- e.g. first_week_streak
    title        TEXT NOT NULL,
    description  TEXT NOT NULL
);

CREATE TABLE user_badge (
    user_id    INT NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    badge_id   INT NOT NULL REFERENCES badge(id),
    earned_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, badge_id)
);

INSERT INTO badge (code, title, description) VALUES
 ('first_week_streak', '7-Day Streak',  'Studied seven days in a row'),
 ('ten_tasks_done',    'Finisher',      'Completed 10 tasks'),
 ('five_on_time',      'On Time',       'Met 5 deadlines'),
 ('early_bird',        'Early Bird',    '5 sessions finished before 9:00');

-- Handy view for the dashboard: weekly hours per course
CREATE VIEW weekly_hours AS
SELECT c.user_id, c.id AS course_id, c.name,
       date_trunc('week', s.start_at)::date AS week,
       ROUND(SUM(COALESCE(s.actual_minutes, 0)) / 60.0, 1) AS hours
FROM study_session s
JOIN task t   ON t.id = s.task_id
JOIN course c ON c.id = t.course_id
WHERE s.status = 'done'
GROUP BY c.user_id, c.id, c.name, date_trunc('week', s.start_at);
