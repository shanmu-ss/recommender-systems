-- SteamRec schema. Loaded automatically by the postgres image on first boot.
CREATE TABLE IF NOT EXISTS items (
    iidx         INTEGER PRIMARY KEY,
    item_id      BIGINT NOT NULL,
    name         TEXT NOT NULL,
    genres       JSONB NOT NULL DEFAULT '[]',
    price        REAL,
    is_free      BOOLEAN DEFAULT FALSE,
    release_year REAL,
    developer    TEXT
);

-- dataset interactions (train/val/test periods) + live app events
CREATE TABLE IF NOT EXISTS interactions (
    id      BIGSERIAL PRIMARY KEY,
    uidx    INTEGER,              -- dataset user index (NULL for app-only accounts)
    app_user_id INTEGER,          -- users_app.id (NULL for dataset rows)
    iidx    INTEGER NOT NULL REFERENCES items(iidx),
    ts      TIMESTAMP NOT NULL DEFAULT now(),
    period  TEXT NOT NULL DEFAULT 'app',   -- train | val | test | onboarding | app
    kind    TEXT NOT NULL DEFAULT 'review' -- review | like | play | skip
);
CREATE INDEX IF NOT EXISTS ix_inter_uidx ON interactions (uidx, ts);
CREATE INDEX IF NOT EXISTS ix_inter_app  ON interactions (app_user_id, ts);

-- app accounts: personas map to a dataset uidx (kind=trained); signups are onboarded
CREATE TABLE IF NOT EXISTS users_app (
    id          SERIAL PRIMARY KEY,
    username    TEXT UNIQUE NOT NULL,
    pw_hash     TEXT,
    kind        TEXT NOT NULL DEFAULT 'onboarded',  -- trained | onboarded
    uidx        INTEGER,                            -- set for personas
    fav_genres  JSONB NOT NULL DEFAULT '[]',
    vec         REAL[],                             -- pick-mean embedding (onboarded)
    onboarded   BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMP NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS meta_kv (
    k TEXT PRIMARY KEY,
    v TEXT
);
