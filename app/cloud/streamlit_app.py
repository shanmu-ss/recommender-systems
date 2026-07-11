"""SteamRec — standalone build for Streamlit Community Cloud.

One process, no Docker/Postgres/FastAPI: the serving engine (core.RecEngine)
runs in-process on the numpy path (precomputed user embeddings for personas,
pick-mean embeddings for onboarded visitors), and per-browser state lives in
st.session_state. Sign-ups and likes are therefore session-scoped — documented
demo behavior for the public URL; the full architecture ships in app/ via
docker compose.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import requests  # noqa: F401 (parity with local build; unused here)
import streamlit as st
import streamlit.components.v1 as components

_HERE = Path(__file__).resolve()
REPO = next(b for b in _HERE.parents if (b / "artifacts").is_dir())
os.environ.setdefault("ARTIFACTS_DIR", str(REPO / "artifacts"))
sys.path.insert(0, str(_HERE.parent.parent / "api"))
from core import RecEngine  # noqa: E402

st.set_page_config(page_title="SteamRec", page_icon="🎮", layout="wide")

C = {"bg": "#171a21", "panel": "#1b2838", "card": "#1e2c40", "line": "#2a3f5a", "line2": "#2f4763",
     "text": "#c7d5e0", "bright": "#e7eef5", "muted": "#8f98a0", "dim": "#5f7183",
     "accent": "#66c0f4", "green": "#a4d007", "amber": "#f5b942", "teal": "#4fd6be"}

PH = ("data:image/svg+xml;utf8,<svg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 460 215%27>"
      "<rect width=%27460%27 height=%27215%27 fill=%27%2316202e%27/>"
      "<text x=%27230%27 y=%27118%27 font-size=%2724%27 fill=%27%233d5a7e%27 text-anchor=%27middle%27 "
      "font-family=%27sans-serif%27>SteamRec</text></svg>")

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Rubik:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
.stApp {{ background: {C['bg']}; font-family: 'Rubik', sans-serif; }}
h1,h2,h3,h4,p,span,div,label {{ color: {C['text']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; max-width: 1280px; }}
.stButton > button {{ background: {C['card']}; color: {C['text']}; border: 1px solid {C['line2']};
  border-radius: 8px; font-weight: 600; white-space: nowrap; }}
.stButton > button:hover {{ border-color: {C['accent']}; color: #fff; }}
.stButton > button[kind="primary"] {{ background: {C['accent']}; color: #081420; border: none; }}
.stTextInput input {{ background: #171f2c; color: {C['bright']}; border: 1px solid {C['line']}; border-radius: 8px; }}
div[data-baseweb="select"] > div {{ background: #171f2c; border-color: {C['line']}; color: {C['bright']}; }}
.shelf {{ display: flex; gap: 13px; overflow-x: auto; padding: 12px 2px 16px; scroll-snap-type: x proximity; }}
.shelf::-webkit-scrollbar {{ height: 8px; }}
.shelf::-webkit-scrollbar-thumb {{ background: {C['line']}; border-radius: 99px; }}
.gcard {{ flex: 0 0 224px; scroll-snap-align: start; border-radius: 10px; background: {C['card']};
  border: 1px solid rgba(102,192,244,.09); overflow: hidden; transition: transform .16s, border-color .16s;
  text-decoration: none; display: block; }}
.gcard:hover {{ transform: translateY(-4px); border-color: rgba(102,192,244,.55); }}
.gcard img {{ width: 100%; aspect-ratio: 460/215; object-fit: cover; display: block; background: #16202e; }}
.gname {{ font-size: 13.5px; font-weight: 600; color: {C['bright']}; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; padding: 10px 12px 2px; }}
.gsub {{ display: flex; justify-content: space-between; gap: 8px; padding: 0 12px 11px; font-size: 11.5px;
  color: {C['muted']}; }}
.gsub span {{ white-space: nowrap; }}
.gsub span:first-child {{ overflow: hidden; text-overflow: ellipsis; }}
.badge {{ font-family: 'IBM Plex Mono', monospace; font-size: 9.5px; letter-spacing: .05em; white-space: nowrap;
  padding: 3px 8px; border-radius: 5px; border: 1px solid {C['accent']}; color: {C['accent']}; }}
.shelf-title {{ font-size: 19px; font-weight: 700; color: #fff; }}
.latency {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: {C['dim']}; white-space: nowrap;
  overflow-x: auto; border-top: 1px solid {C['line']}; padding: 10px 4px; margin-top: 28px; }}
.hero {{ position: relative; border-radius: 14px; overflow: hidden; border: 1px solid {C['line']};
  background: {C['panel']}; display: flex; }}
.hero img {{ width: 46%; object-fit: cover; }}
.mono {{ font-family: 'IBM Plex Mono', monospace; }}
</style>""", unsafe_allow_html=True)

components.html(f"""<script>
try {{
  const pdoc = window.parent.document;
  if (!window.parent.__srImgGuard) {{
    window.parent.__srImgGuard = true;
    pdoc.addEventListener('error', (e) => {{
      const t = e.target;
      if (t && t.tagName === 'IMG' && (t.src || '').includes('steamstatic')) {{
        t.onerror = null; t.src = "{PH}";
      }}
    }}, true);
  }}
}} catch (err) {{}}
</script>""", height=0)


@st.cache_resource(show_spinner="Loading models (one-time) ...")
def engine() -> RecEngine:
    return RecEngine()


E = engine()
ss = st.session_state
ss.setdefault("who", None)          # None | {'kind': 'trained'|'onboarded', 'uidx': int|None, 'name': str}
ss.setdefault("view", os.environ.get("LANDING", "home"))
ss.setdefault("likes", [])          # in-session interactions (iidx)
ss.setdefault("picks", [])          # onboarding picks
ss.setdefault("ob_genres", [])
ss.setdefault("queue", [])
ss.setdefault("queue_pos", 0)
ss.setdefault("lat", None)


def state():
    who = ss.who
    if who is None:
        return {"profile": "anonymous", "seen": set(), "vec": None, "uf": None, "prof": None}
    if who["kind"] == "trained":
        u = who["uidx"]
        seen = set(h for h in E.last_hist[u].tolist() if h != E.n_items) | set(ss.likes)
        vec = E.vec_trained(u, ss.likes)
        return {"profile": "trained", "seen": seen, "vec": vec,
                "uf": E.uf_for(u, len(ss.likes)), "prof": E.prof_for(uidx=u)}
    base = ss.picks + ss.likes
    return {"profile": "onboarded", "seen": set(base), "vec": E.vec_from_items(base),
            "uf": E.default_uf(len(base)), "prof": E.prof_for(iidxs=base)}


def price_str(it):
    if it.get("is_free"):
        return f"<span style='color:{C['green']};font-weight:600'>Free to play</span>"
    if it.get("price") is not None:
        return f"<span style='color:{C['bright']};font-weight:600'>${it['price']:.2f}</span>"
    return ""


def card_html(it):
    genres = " · ".join(it.get("genres", [])[:2])
    return (f"<a class='gcard' href='?item={it['iidx']}' target='_self'>"
            f"<img src='{it['image']}' loading='lazy' onerror=\"this.onerror=null;this.src='{PH}'\">"
            f"<div class='gname'>{it['name']}</div>"
            f"<div class='gsub'><span>{genres}</span>{price_str(it)}</div></a>")


def shelf(title, model, items):
    st.markdown(f"<div style='display:flex;align-items:center;gap:12px;margin-top:24px'>"
                f"<span class='shelf-title'>{title}</span><span class='badge'>{model}</span></div>",
                unsafe_allow_html=True)
    st.markdown("<div class='shelf'>" + "".join(card_html(i) for i in items) + "</div>",
                unsafe_allow_html=True)


def latency_footer(profile):
    lat = ss.lat or {}
    parts = " · ".join(f"{k} {v}" for k, v in lat.items())
    st.markdown(f"<div class='latency'>⚡ {parts or 'warm'} &nbsp;|&nbsp; in-process serving "
                f"(cloud build) &nbsp;|&nbsp; profile: <span style='color:{C['green']}'>{profile}</span>"
                f" · reload for fresh picks</div>", unsafe_allow_html=True)


def nav():
    cols = st.columns([2.2, 1, 1, 1, 1, 2.4])
    cols[0].markdown(f"<div style='font-weight:800;font-size:19px;color:#fff;padding-top:4px'>"
                     f"Steam<span style='color:{C['accent']}'>Rec</span></div>", unsafe_allow_html=True)
    for col, (label, view) in zip(cols[1:5], [("STORE", "home"), ("DISCOVER", "discover"),
                                              ("LIBRARY", "library"), ("SEARCH", "search")]):
        if col.button(label, key=f"nav-{view}", use_container_width=True,
                      type="primary" if ss.view == view else "secondary"):
            ss.view = view
            st.query_params.clear()
            st.rerun()
    who = ss.who["name"] if ss.who else "anonymous"
    tag = ss.who["kind"] if ss.who else "anonymous"
    c1, c2 = cols[5].columns([2, 1])
    c1.markdown(f"<div style='text-align:right;padding-top:6px;font-size:13px'>"
                f"<span style='color:{C['bright']};font-weight:600'>{who}</span> "
                f"<span class='mono' style='font-size:9.5px;color:{C['green']};border:1px solid {C['green']};"
                f"border-radius:4px;padding:1px 5px'>{tag}</span></div>", unsafe_allow_html=True)
    if c2.button("Sign out" if ss.who else "Sign in", key="nav-auth", use_container_width=True):
        signed_in = ss.who is not None
        ss.who, ss.likes, ss.picks = None, [], []
        ss.view = "home" if signed_in else "login"
        st.rerun()


@st.dialog("Game details", width="large")
def game_dialog(iidx: int):
    it = E.item_payload(iidx, "catalog")
    st.markdown(f"<img src='{it['image']}' style='width:100%;border-radius:10px' "
                f"onerror=\"this.onerror=null;this.src='{PH}'\">", unsafe_allow_html=True)
    st.markdown(f"### {it['name']}")
    meta = " · ".join(filter(None, [" / ".join(it.get("genres", [])), str(it.get("year") or ""),
                                    it.get("developer") or ""]))
    st.markdown(f"<span style='color:{C['muted']};font-size:13px'>{meta}</span>", unsafe_allow_html=True)
    st.markdown(price_str(it) or "&nbsp;", unsafe_allow_html=True)
    if ss.who:
        c1, c2, _ = st.columns([1, 1, 2])
        if c1.button("♥ Interested", key=f"like-{iidx}", type="primary"):
            ss.likes.append(iidx)
            st.toast("Added — recommendations shift on next load")
        if c2.button("✔ Played it", key=f"play-{iidx}"):
            ss.likes.append(iidx)
            st.toast("Logged — profile updated")
    sims = [E.item_payload(i, "item-item cosine") for i in E.similar(iidx, 12)]
    st.markdown("<div style='display:flex;align-items:center;gap:10px;margin-top:12px'>"
                "<span class='shelf-title' style='font-size:16px'>More like this</span>"
                "<span class='badge'>item-item cosine</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='shelf'>" + "".join(card_html(x) for x in sims) + "</div>",
                unsafe_allow_html=True)


def view_login():
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown(f"<div style='font-weight:800;font-size:26px;color:#fff;margin-top:30px'>"
                    f"Steam<span style='color:{C['accent']}'>Rec</span></div>", unsafe_allow_html=True)
        st.markdown("<h1 style='color:#fff;font-weight:800;font-size:34px;line-height:1.15'>"
                    "A store where every shelf shows the model behind it.</h1>", unsafe_allow_html=True)
        for color, txt in [(C["accent"], "two-tower retrieval → FAISS top-100 → LightGBM re-rank"),
                           (C["teal"], "τ-sampling top-10 of 30 — reload visibly reshuffles"),
                           (C["green"], "cold start: onboarding picks → pick-mean embedding"),
                           (C["amber"], "public-cloud build: in-process serving, session-scoped accounts")]:
            st.markdown(f"<div class='mono' style='font-size:12px;color:{C['muted']};margin:6px 0'>"
                        f"<span style='display:inline-block;width:7px;height:7px;border-radius:2px;"
                        f"background:{color};margin-right:10px'></span>{txt}</div>", unsafe_allow_html=True)
    with right:
        name = st.text_input("Display name", key="new-name", placeholder="your name")
        if st.button("Create session account → onboarding", type="primary", use_container_width=True):
            ss.who = {"kind": "onboarded", "uidx": None, "name": name or "guest"}
            ss.view = "onboarding"
            st.rerun()
        st.markdown(f"<div class='mono' style='font-size:10.5px;color:{C['muted']};text-align:center;"
                    f"margin:14px 0 6px'>DEMO PERSONAS · REAL DATASET USERS (TEST PERIOD)</div>",
                    unsafe_allow_html=True)
        for key, p in E.personas.items():
            if st.button(f"{p['label']} — {p['desc']} ({p['n_train']} games)", key=f"pers-{key}",
                         use_container_width=True):
                ss.who = {"kind": "trained", "uidx": p["uidx"], "name": p["label"]}
                ss.view = "home"
                st.rerun()
        if st.button("Continue without an account → popularity fallback", use_container_width=True):
            ss.view = "home"
            st.rerun()


def view_onboarding():
    st.markdown("<h1 style='color:#fff;font-weight:800'>What do you play?</h1>", unsafe_allow_html=True)
    genres = st.multiselect("Pick at least 2 genres", E.genre_vocab[:-1], default=ss.ob_genres)
    ss.ob_genres = genres
    if len(genres) >= 2:
        st.markdown("<h3 style='color:#fff'>Pick games you've played or loved (min 3)</h3>",
                    unsafe_allow_html=True)
        st.caption("Sampled from each genre's top-30 most-played — refresh resamples.")
        rng = np.random.default_rng()
        for g in genres:
            top = E.genre_top(g, 30, by="played")
            take = rng.choice(len(top), size=min(8, len(top)), replace=False) if top else []
            items = [E.item_payload(top[i], "top-played") for i in sorted(take)]
            st.markdown(f"<div class='shelf-title' style='font-size:15px;margin-top:10px'>{g}</div>",
                        unsafe_allow_html=True)
            cols = st.columns(4)
            for k, it in enumerate(items):
                with cols[k % 4]:
                    st.markdown(f"<img src='{it['image']}' style='width:100%;border-radius:8px' "
                                f"onerror=\"this.onerror=null;this.src='{PH}'\">", unsafe_allow_html=True)
                    picked = it["iidx"] in ss.picks
                    if st.button(("✓ " if picked else "") + it["name"][:26],
                                 key=f"pick-{g}-{it['iidx']}",
                                 type="primary" if picked else "secondary", use_container_width=True):
                        ss.picks.remove(it["iidx"]) if picked else ss.picks.append(it["iidx"])
                        st.rerun()
        st.markdown(f"<div class='mono' style='color:{C['green']};font-size:12px;margin-top:8px'>"
                    f"{len(ss.picks)} picked — user_vec = L2_norm(mean(item_emb[picks]))</div>",
                    unsafe_allow_html=True)
        if len(ss.picks) >= 3 and st.button("Build my starter profile →", type="primary"):
            ss.view = "home"
            st.toast("Profile built — recommendations are live")
            st.rerun()


def view_home():
    stt = state()
    if stt["profile"] == "anonymous":
        st.markdown(f"<div style='background:{C['card']};border:1px solid {C['line2']};border-radius:10px;"
                    f"padding:10px 16px;margin-bottom:6px;font-size:13px'>"
                    f"<span class='mono' style='font-size:9.5px;color:{C['amber']};border:1px solid {C['amber']};"
                    f"border-radius:4px;padding:1px 6px;margin-right:10px'>ANONYMOUS</span>"
                    f"You're seeing <b style='color:{C['bright']}'>popularity picks</b> — the fallback for "
                    f"unknown users. Sign in for two-tower + LightGBM personal recommendations.</div>",
                    unsafe_allow_html=True)
        shelf("Popular right now", "popularity",
              [E.item_payload(i, "popularity") for i in E.popular(set(), 12)])
        shelf("New & trending", "popularity-30d",
              [E.item_payload(i, "popularity-30d") for i in E.popular(set(), 12, "trend")])
        for g in ["Action", "Indie", "Strategy"]:
            shelf(f"Top {g}", "popularity·genre",
                  [E.item_payload(i, "popularity·genre") for i in E.genre_top(g, 12)])
        latency_footer("anonymous")
        return

    rng = np.random.default_rng()
    t0 = time.perf_counter()
    recs, lat = E.recommend(stt["vec"], stt["seen"], stt["uf"], stt["prof"], n=12, tau=0.8, rng=rng)
    ss.lat = {"tower+faiss+rank": f"{(time.perf_counter()-t0)*1000:.0f} ms",
              "faiss": f"{lat.get('faiss', 0):.1f} ms", "rank": f"{lat.get('rank', 0):.1f} ms"}
    tag = "two-tower + LightGBM"
    items = [E.item_payload(i, tag, {"score": round(p, 3)}) for i, p, _ in recs]
    if items:
        h = items[0]
        st.markdown(
            f"<div class='hero'><img src='{h['image']}' onerror=\"this.onerror=null;this.src='{PH}'\">"
            f"<div style='padding:22px 26px;flex:1'><span class='badge'>{h['model']}</span>"
            f"<div style='font-size:26px;font-weight:800;color:#fff;margin:10px 0 4px'>{h['name']}</div>"
            f"<div style='color:{C['muted']};font-size:13px'>{' · '.join(h.get('genres', []))} — #1 pick for you</div>"
            f"<div style='margin-top:10px'>{price_str(h)}</div>"
            f"<a href='?item={h['iidx']}' target='_self' style='display:inline-block;margin-top:14px;"
            f"padding:9px 22px;border-radius:8px;background:{C['accent']};color:#081420;font-weight:700;"
            f"font-size:13.5px'>View</a></div></div>", unsafe_allow_html=True)
    shelf("Recommended for you", tag, items)
    hist_pool = (ss.likes or list(stt["seen"])) if stt["profile"] == "trained" else (ss.picks + ss.likes)
    if hist_pool:
        anchor = int(rng.choice(hist_pool))
        sims = [i for i in E.similar(anchor, 14) if i not in stt["seen"]][:12]
        shelf(f"Because you liked {E.items.loc[anchor]['name']}", "item-item cosine",
              [E.item_payload(i, "item-item cosine") for i in sims])
    shelf("Popular right now", "popularity",
          [E.item_payload(i, "popularity") for i in E.popular(stt["seen"], 12)])
    shelf("New & trending", "popularity-30d",
          [E.item_payload(i, "popularity-30d") for i in E.popular(stt["seen"], 12, "trend")])
    if st.button("↻ Resample recommendations · τ=0.8"):
        st.rerun()
    latency_footer(stt["profile"])


def view_discover():
    if not ss.who:
        st.info("Sign in to use the discovery queue — it feeds on your profile.")
        return
    stt = state()
    if not ss.queue or ss.queue_pos >= len(ss.queue):
        recs, _ = E.recommend(stt["vec"], stt["seen"], stt["uf"], stt["prof"], n=12, pool=60,
                              tau=1.2, rng=np.random.default_rng())
        ss.queue = [E.item_payload(i, "two-tower + LightGBM · τ=1.2") for i, _, _ in recs]
        ss.queue_pos = 0
    if not ss.queue:
        st.caption("Queue is empty — like a few more games first.")
        return
    it = ss.queue[ss.queue_pos]
    st.markdown(f"<div class='mono' style='color:{C['dim']};font-size:12px'>card {ss.queue_pos + 1} of "
                f"{len(ss.queue)} · τ=1.2 exploration</div>", unsafe_allow_html=True)
    left, right = st.columns([1.4, 1])
    left.markdown(f"<img src='{it['image']}' style='width:100%;border-radius:12px' "
                  f"onerror=\"this.onerror=null;this.src='{PH}'\">", unsafe_allow_html=True)
    with right:
        st.markdown(f"<span class='badge'>{it['model']}</span>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:24px;font-weight:800;color:#fff;margin-top:8px'>{it['name']}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div style='color:{C['muted']}'>{' · '.join(it.get('genres', []))}</div>",
                    unsafe_allow_html=True)
        st.markdown(price_str(it) or "&nbsp;", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if c1.button("♥ Interested", key=f"q-like-{it['iidx']}", type="primary", use_container_width=True):
            ss.likes.append(it["iidx"])
            ss.queue_pos += 1
            st.rerun()
        if c2.button("Skip →", key=f"q-skip-{it['iidx']}", use_container_width=True):
            ss.queue_pos += 1
            st.rerun()
    latency_footer(stt["profile"])


def view_library():
    if not ss.who:
        st.info("Sign in to see your library.")
        return
    stt = state()
    hist = (ss.picks + ss.likes) if stt["profile"] == "onboarded" else \
        (ss.likes + [h for h in E.last_hist[ss.who["uidx"]].tolist() if h != E.n_items])
    top_g = sorted(zip(E.genre_vocab, stt["prof"].tolist()), key=lambda x: -x[1])[:6]
    chips = " ".join(f"<span class='badge' style='border-color:{C['teal']};color:{C['teal']}'>"
                     f"{g} {s:.0%}</span>" for g, s in top_g if s > 0)
    st.markdown("<div class='shelf-title'>Your taste profile</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 18px'>{chips}</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div class='shelf-title'>History ({len(hist)} items)</div>", unsafe_allow_html=True)
    st.markdown("<div class='shelf' style='flex-wrap:wrap'>" +
                "".join(card_html(E.item_payload(i, "history")) for i in hist[:48]) + "</div>",
                unsafe_allow_html=True)


def view_search():
    q = st.text_input("Search the catalog", placeholder="portal, dark souls, farming ...")
    if q and len(q) >= 2:
        m = E.items[E.items["name"].str.lower().str.contains(q.lower(), regex=False, na=False)].head(60)
        idx = m["iidx"].values
        order = np.argsort(-E.f["item_pop"][idx])
        results = [E.item_payload(int(i), "title match · popularity") for i in idx[order][:20]]
        if not results:
            st.caption("No titles match — try another word.")
        st.markdown("<div class='shelf' style='flex-wrap:wrap'>" +
                    "".join(card_html(i) for i in results) + "</div>", unsafe_allow_html=True)


qp = st.query_params
if ss.view == "login" and ss.who is None:
    view_login()
else:
    nav()
    if "item" in qp:
        try:
            game_dialog(int(qp["item"]))
        finally:
            st.query_params.clear()
    if ss.view in ("login", "home"):
        view_home()
    elif ss.view == "onboarding":
        view_onboarding()
    elif ss.view == "discover":
        view_discover()
    elif ss.view == "library":
        view_library()
    elif ss.view == "search":
        view_search()
