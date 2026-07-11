"""SteamRec FastAPI service — auth, recommendations, interactions, latency metrics.

Swagger UI at /docs. Every recommendation response carries `model` per item and
a `latency` breakdown (db / tower / faiss / rank / total ms) — the numbers the
README and ANALYSIS.md report.
"""

import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import psycopg
from psycopg.rows import dict_row
from fastapi import FastAPI, Depends, HTTPException, Header
from itsdangerous import BadSignature, URLSafeSerializer
from passlib.hash import bcrypt
from pydantic import BaseModel

from core import RecEngine

DB_DSN = os.environ.get("DATABASE_URL", "postgresql://steamrec:steamrec@db:5432/steamrec")
SECRET = os.environ.get("API_SECRET", "dev-secret-change-me")
signer = URLSafeSerializer(SECRET, salt="steamrec-auth")

ENGINE: RecEngine | None = None
LAT_LOG: deque = deque(maxlen=500)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ENGINE
    ENGINE = RecEngine()
    print(f"[startup] engine ready in {ENGINE.startup_s:.1f}s | torch tower: {ENGINE.tower is not None}")
    yield


app = FastAPI(title="SteamRec API", version="1.0", lifespan=lifespan)


def db():
    return psycopg.connect(DB_DSN, row_factory=dict_row)


# ---------------- auth ----------------
class Credentials(BaseModel):
    username: str
    password: str


class OnboardBody(BaseModel):
    genres: list[str]
    picks: list[int]


def make_token(user: dict) -> str:
    return signer.dumps({"id": user["id"], "kind": user["kind"], "uidx": user["uidx"]})


def current_user(authorization: str = Header(default="")) -> dict | None:
    if not authorization.startswith("Bearer "):
        return None
    try:
        return signer.loads(authorization.removeprefix("Bearer "))
    except BadSignature:
        raise HTTPException(401, "invalid token")


def user_state(u: dict | None, conn) -> dict:
    """Resolve auth payload -> profile kind, seen items, in-app events."""
    if u is None:
        return {"profile": "anonymous", "seen": set(), "events": [], "uidx": None, "row": None}
    row = conn.execute("SELECT * FROM users_app WHERE id = %s", (u["id"],)).fetchone()
    if row is None:
        raise HTTPException(401, "unknown user")
    events = [r["iidx"] for r in conn.execute(
        "SELECT iidx FROM interactions WHERE app_user_id = %s AND kind IN ('like','play') ORDER BY ts",
        (row["id"],)).fetchall()]
    seen = set(events)
    if row["uidx"] is not None:
        seen |= {r["iidx"] for r in conn.execute(
            "SELECT DISTINCT iidx FROM interactions WHERE uidx = %s", (row["uidx"],)).fetchall()}
    onboard = [r["iidx"] for r in conn.execute(
        "SELECT iidx FROM interactions WHERE app_user_id = %s AND period = 'onboarding'", (row["id"],)).fetchall()]
    return {"profile": row["kind"], "seen": seen, "events": events, "uidx": row["uidx"],
            "row": row, "onboard": onboard}


@app.post("/auth/signup")
def signup(c: Credentials):
    with db() as conn:
        if conn.execute("SELECT 1 FROM users_app WHERE username = %s", (c.username,)).fetchone():
            raise HTTPException(409, "That name's already taken. Try another.")
        row = conn.execute(
            "INSERT INTO users_app (username, pw_hash, kind) VALUES (%s, %s, 'onboarded') RETURNING *",
            (c.username, bcrypt.hash(c.password))).fetchone()
        conn.commit()
    return {"token": make_token(row), "username": row["username"], "onboarded": False, "profile": "onboarded"}


@app.post("/auth/login")
def login(c: Credentials):
    with db() as conn:
        row = conn.execute("SELECT * FROM users_app WHERE username = %s", (c.username,)).fetchone()
    if not row or not row["pw_hash"] or not bcrypt.verify(c.password, row["pw_hash"]):
        raise HTTPException(401, "Wrong username or password")
    return {"token": make_token(row), "username": row["username"],
            "onboarded": row["onboarded"], "profile": row["kind"]}


@app.post("/auth/persona/{key}")
def persona_login(key: str):
    p = ENGINE.personas.get(key)
    if not p:
        raise HTTPException(404, "unknown persona")
    with db() as conn:
        row = conn.execute("SELECT * FROM users_app WHERE username = %s", (f"persona:{key}",)).fetchone()
        if row is None:
            row = conn.execute(
                "INSERT INTO users_app (username, kind, uidx, onboarded) VALUES (%s,'trained',%s,TRUE) RETURNING *",
                (f"persona:{key}", p["uidx"])).fetchone()
            conn.commit()
    return {"token": make_token(row), "username": p["label"], "onboarded": True,
            "profile": "trained", "persona": p}


@app.get("/auth/personas")
def personas():
    return ENGINE.personas


# ---------------- recommendations ----------------
def _finish(payload: dict, lat: dict, endpoint: str, profile: str, t_start: float):
    lat = {k: round(v, 1) for k, v in lat.items()}
    lat["total"] = round((time.perf_counter() - t_start) * 1000, 1)
    lat["endpoint"] = endpoint
    lat["profile"] = profile
    LAT_LOG.append(lat)
    payload["latency"] = lat
    return payload


@app.get("/recs/home")
def home(u=Depends(current_user), fresh: int = 0):
    t0 = time.perf_counter()
    lat = {}
    t = time.perf_counter()
    with db() as conn:
        st = user_state(u, conn)
    lat["db"] = (time.perf_counter() - t) * 1000
    rng = np.random.default_rng(None if fresh else 42)
    sections = []

    if st["profile"] == "anonymous":
        pops = ENGINE.popular(set(), 12)
        sections.append({"key": "popular", "title": "Popular right now", "model": "popularity",
                         "items": [ENGINE.item_payload(i, "popularity") for i in pops]})
        trend = ENGINE.popular(set(), 12, source="trend")
        sections.append({"key": "trending", "title": "New & trending", "model": "popularity-30d",
                         "items": [ENGINE.item_payload(i, "popularity-30d") for i in trend]})
        for gname in ["Action", "Indie", "Strategy"]:
            gi = ENGINE.genre_top(gname, 12)
            sections.append({"key": f"genre-{gname}", "title": f"Top {gname}", "model": "popularity·genre",
                             "items": [ENGINE.item_payload(i, "popularity·genre") for i in gi]})
        return _finish({"sections": sections, "hero": sections[0]["items"][0]}, lat, "GET /recs/home", "anonymous", t0)

    # personalized vector
    t = time.perf_counter()
    if st["profile"] == "trained":
        vec = ENGINE.vec_trained(st["uidx"], st["events"])
        uf = ENGINE.uf_for(st["uidx"], len(st["events"]))
        prof = ENGINE.prof_for(uidx=st["uidx"])
    else:
        base = (st.get("onboard") or []) + st["events"]
        vec = ENGINE.vec_from_items(base)
        uf = ENGINE.default_uf(len(base))
        prof = ENGINE.prof_for(iidxs=base)
        if vec is None:
            return home(None, fresh)  # not onboarded yet -> popularity
    lat["tower"] = (time.perf_counter() - t) * 1000

    recs, l2 = ENGINE.recommend(vec, st["seen"], uf, prof, n=12, tau=0.8, rng=rng)
    lat.update(l2)
    tag = "two-tower + LightGBM"
    rec_items = [ENGINE.item_payload(i, tag, {"score": round(p, 3)}) for i, p, _ in recs]
    sections.append({"key": "foryou", "title": "Recommended for you", "model": tag, "items": rec_items})

    if st["profile"] == "trained":
        hist_pool = st["events"] or [h for h in ENGINE.last_hist[st["uidx"]].tolist() if h != ENGINE.n_items]
    else:
        hist_pool = (st.get("onboard") or []) + st["events"]
    if hist_pool:
        anchor = int(rng.choice(hist_pool))
        sims = [i for i in ENGINE.similar(anchor, 14) if i not in st["seen"]][:12]
        sections.append({"key": "because", "title": f"Because you liked {ENGINE.items.loc[anchor]['name']}",
                         "model": "item-item cosine", "anchor": ENGINE.item_payload(anchor, "history"),
                         "items": [ENGINE.item_payload(i, "item-item cosine") for i in sims]})
    sections.append({"key": "popular", "title": "Popular right now", "model": "popularity",
                     "items": [ENGINE.item_payload(i, "popularity") for i in ENGINE.popular(st["seen"], 12)]})
    sections.append({"key": "trending", "title": "New & trending", "model": "popularity-30d",
                     "items": [ENGINE.item_payload(i, "popularity-30d") for i in ENGINE.popular(st["seen"], 12, "trend")]})
    hero = rec_items[0] if rec_items else None
    return _finish({"sections": sections, "hero": hero}, lat, "GET /recs/home", st["profile"], t0)


@app.get("/items/{iidx}")
def item_detail(iidx: int):
    if iidx < 0 or iidx >= ENGINE.n_items:
        raise HTTPException(404, "unknown item")
    payload = ENGINE.item_payload(iidx, "catalog")
    payload["similar"] = [ENGINE.item_payload(i, "item-item cosine") for i in ENGINE.similar(iidx, 12)]
    return payload


@app.get("/recs/discover")
def discover(u=Depends(current_user), n: int = 12):
    t0 = time.perf_counter(); lat = {}
    if u is None:
        raise HTTPException(401, "sign in to use the discovery queue")
    t = time.perf_counter()
    with db() as conn:
        st = user_state(u, conn)
    lat["db"] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    if st["profile"] == "trained":
        vec = ENGINE.vec_trained(st["uidx"], st["events"])
        uf, prof = ENGINE.uf_for(st["uidx"], len(st["events"])), ENGINE.prof_for(uidx=st["uidx"])
    else:
        base = (st.get("onboard") or []) + st["events"]
        vec, uf, prof = ENGINE.vec_from_items(base), ENGINE.default_uf(len(base)), ENGINE.prof_for(iidxs=base)
    lat["tower"] = (time.perf_counter() - t) * 1000
    recs, l2 = ENGINE.recommend(vec, st["seen"], uf, prof, n=n, pool=60, tau=1.2,
                                rng=np.random.default_rng())
    lat.update(l2)
    items = [ENGINE.item_payload(i, "two-tower + LightGBM · τ=1.2", {"score": round(p, 3)}) for i, p, _ in recs]
    return _finish({"queue": items}, lat, "GET /recs/discover", st["profile"], t0)


@app.get("/library")
def library(u=Depends(current_user)):
    if u is None:
        raise HTTPException(401, "sign in first")
    with db() as conn:
        st = user_state(u, conn)
        rows = conn.execute(
            """SELECT iidx, ts, period, kind FROM interactions
               WHERE (uidx = %s AND uidx IS NOT NULL) OR app_user_id = %s
               ORDER BY ts DESC LIMIT 200""",
            (st["uidx"], st["row"]["id"])).fetchall()
    items = [dict(ENGINE.item_payload(r["iidx"], r["period"]), ts=str(r["ts"]), kind=r["kind"]) for r in rows]
    prof = ENGINE.prof_for(uidx=st["uidx"]) if st["profile"] == "trained" else \
        ENGINE.prof_for(iidxs=(st.get("onboard") or []) + st["events"])
    top_g = sorted(zip(ENGINE.genre_vocab, prof.tolist()), key=lambda x: -x[1])[:6]
    return {"items": items, "profile": st["profile"], "genre_mix": [{"genre": g, "share": round(s, 3)} for g, s in top_g if s > 0]}


class InteractionBody(BaseModel):
    iidx: int
    kind: str = "like"   # like | play | skip


@app.post("/interactions")
def add_interaction(body: InteractionBody, u=Depends(current_user)):
    if u is None:
        raise HTTPException(401, "sign in first")
    with db() as conn:
        conn.execute("INSERT INTO interactions (app_user_id, iidx, period, kind) VALUES (%s,%s,'app',%s)",
                     (u["id"], body.iidx, body.kind))
        conn.commit()
    return {"ok": True}


@app.post("/users/onboard")
def onboard(body: OnboardBody, u=Depends(current_user)):
    if u is None:
        raise HTTPException(401, "sign in first")
    if len(body.picks) < 3:
        raise HTTPException(422, "Pick at least 3 games")
    vec = ENGINE.vec_from_items(body.picks)
    with db() as conn:
        conn.execute("UPDATE users_app SET onboarded = TRUE, fav_genres = %s, vec = %s WHERE id = %s",
                     (json.dumps(body.genres), [float(x) for x in vec], u["id"]))
        for i in body.picks:
            conn.execute("INSERT INTO interactions (app_user_id, iidx, period, kind) VALUES (%s,%s,'onboarding','like')",
                         (u["id"], int(i)))
        conn.commit()
    return {"ok": True, "picks": len(body.picks)}


@app.get("/onboarding/options")
def onboarding_options(genres: str, per_genre: int = 8, fresh: int = 1):
    rng = np.random.default_rng(None if fresh else 7)
    out = {}
    for g in [s.strip() for s in genres.split(",") if s.strip()]:
        top = ENGINE.genre_top(g, 30, by="played")
        pick = rng.choice(len(top), size=min(per_genre, len(top)), replace=False) if top else []
        out[g] = [ENGINE.item_payload(top[i], "top-played · genre") for i in sorted(pick)]
    return {"genres": ENGINE.genre_vocab[:-1], "options": out}


@app.get("/search")
def search(q: str, u=Depends(current_user), n: int = 20):
    ql = q.lower().strip()
    if len(ql) < 2:
        return {"results": []}
    m = ENGINE.items[ENGINE.items["name"].str.lower().str.contains(ql, regex=False, na=False)]
    m = m.head(200)
    idx = m["iidx"].values
    order = np.argsort(-ENGINE.f["item_pop"][idx])
    return {"results": [ENGINE.item_payload(int(i), "title match · popularity") for i in idx[order][:n]]}


@app.get("/metrics/latency")
def latency_metrics():
    if not LAT_LOG:
        return {"n": 0}
    keys = ["db", "tower", "faiss", "rank", "total"]
    avg = {k: round(float(np.mean([r.get(k, 0) for r in LAT_LOG])), 1) for k in keys}
    return {"n": len(LAT_LOG), "avg_ms": avg, "last": list(LAT_LOG)[-5:]}


@app.get("/health")
def health():
    return {"ok": True, "items": int(ENGINE.n_items), "users": int(ENGINE.n_users),
            "tower": ENGINE.tower is not None}
