"""SteamRec — Streamlit frontend, faithful to the Claude Design handoff.

Views: login (tabs + personas + anonymous) -> onboarding wizard (3 steps)
-> store (home shelves / discover queue / library / search) + game dialog.
All data comes from the FastAPI service; the latency footer shows the real
per-component breakdown of the last request.
"""

import os

import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.environ.get("API_URL", "http://localhost:8000")
st.set_page_config(page_title="SteamRec", page_icon="🎮", layout="wide")

# graceful tile for 404'd Steam CDN art (delisted games) — quote-free data URI
PH = ("data:image/svg+xml;utf8,<svg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 460 215%27>"
      "<rect width=%27460%27 height=%27215%27 fill=%27%2316202e%27/>"
      "<text x=%27230%27 y=%27118%27 font-size=%2724%27 fill=%27%233d5a7e%27 text-anchor=%27middle%27 "
      "font-family=%27sans-serif%27>SteamRec</text></svg>")

C = {"bg": "#171a21", "panel": "#1b2838", "card": "#1e2c40", "line": "#2a3f5a", "line2": "#2f4763",
     "text": "#c7d5e0", "bright": "#e7eef5", "muted": "#8f98a0", "dim": "#5f7183",
     "accent": "#66c0f4", "green": "#a4d007", "amber": "#f5b942", "teal": "#4fd6be", "red": "#ff8a7a"}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Rubik:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
.stApp {{ background: {C['bg']}; font-family: 'Rubik', sans-serif; }}
h1,h2,h3,h4,p,span,div,label {{ color: {C['text']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; max-width: 1280px; }}
.stButton > button {{ background: {C['card']}; color: {C['text']}; border: 1px solid {C['line2']};
  border-radius: 8px; font-weight: 600; }}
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
.gsub {{ display: flex; justify-content: space-between; gap: 8px; padding: 0 12px 11px; font-size: 11.5px; color: {C['muted']}; }}
.badge {{ font-family: 'IBM Plex Mono', monospace; font-size: 9.5px; letter-spacing: .05em;
  padding: 3px 8px; border-radius: 5px; border: 1px solid {C['accent']}; color: {C['accent']}; }}
.shelf-title {{ font-size: 19px; font-weight: 700; color: #fff; }}
.shelf-sub {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: {C['dim']}; margin-top: 2px; }}
.latency {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: {C['dim']};
  border-top: 1px solid {C['line']}; padding: 10px 4px; margin-top: 28px; }}
.hero {{ position: relative; border-radius: 14px; overflow: hidden; border: 1px solid {C['line']};
  background: {C['panel']}; display: flex; }}
.hero img {{ width: 46%; object-fit: cover; }}
.mono {{ font-family: 'IBM Plex Mono', monospace; }}
.badge, .stButton > button, .latency, .gsub span {{ white-space: nowrap; }}
.gsub span:first-child {{ overflow: hidden; text-overflow: ellipsis; }}
.latency {{ overflow-x: auto; }}
</style>""", unsafe_allow_html=True)

components.html(f"""<script>
try {{
  const pdoc = window.parent.document;
  if (!window.parent.__srImgGuard) {{
    window.parent.__srImgGuard = true;
    pdoc.addEventListener('error', (e) => {{
      const t = e.target;
      if (t && t.tagName === 'IMG' && (t.src || '').includes('steamstatic')) {{
        t.onerror = null;
        t.src = "{PH}";
      }}
    }}, true);
  }}
}} catch (err) {{}}
</script>""", height=0)

ss = st.session_state
ss.setdefault("token", None)
ss.setdefault("username", None)
ss.setdefault("profile", "anonymous")
ss.setdefault("onboarded", False)
ss.setdefault("view", os.environ.get("LANDING", "home"))  # home = popularity store (spec); LANDING=login for a gate-first demo
ss.setdefault("last_latency", None)
ss.setdefault("ob_genres", [])
ss.setdefault("ob_picks", set())
ss.setdefault("queue", [])
ss.setdefault("queue_pos", 0)


def api(method, path, **kw):
    headers = kw.pop("headers", {})
    if ss.token:
        headers["Authorization"] = f"Bearer {ss.token}"
    try:
        r = requests.request(method, f"{API}{path}", headers=headers, timeout=30, **kw)
    except requests.ConnectionError:
        st.error("API unreachable — is `docker compose up` running?")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise RuntimeError(detail)
    data = r.json()
    if isinstance(data, dict) and "latency" in data:
        ss.last_latency = data["latency"]
    return data


def price_str(it):
    if it.get("is_free"):
        return f"<span style='color:{C['green']};font-weight:600'>Free to play</span>"
    if it.get("price") is not None:
        return f"<span style='color:{C['bright']};font-weight:600'>${it['price']:.2f}</span>"
    return ""


def card_html(it):
    genres = " · ".join(it.get("genres", [])[:2])
    return (f"<a class='gcard' href='?item={it['iidx']}' target='_self'>"
            f"<img src='{it['image']}' loading='lazy' "
            f"onerror=\"this.onerror=null;this.src='{PH}'\">"
            f"<div class='gname'>{it['name']}</div>"
            f"<div class='gsub'><span>{genres}</span>{price_str(it)}</div></a>")


def shelf(section):
    badge = section.get("model", "")
    st.markdown(f"<div style='display:flex;align-items:center;gap:12px;margin-top:24px'>"
                f"<span class='shelf-title'>{section['title']}</span>"
                f"<span class='badge'>{badge}</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='shelf'>" + "".join(card_html(i) for i in section["items"]) + "</div>",
                unsafe_allow_html=True)


def latency_footer():
    lat = ss.last_latency
    if not lat:
        return
    parts = " · ".join(f"{k} {lat[k]}" for k in ["db", "tower", "faiss", "rank"] if k in lat)
    st.markdown(f"<div class='latency'>⚡ {lat.get('total','—')} ms — {parts} &nbsp;|&nbsp; "
                f"{lat.get('endpoint','')} &nbsp;|&nbsp; profile: "
                f"<span style='color:{C['green']}'>{lat.get('profile','')}</span> · reload for fresh picks</div>",
                unsafe_allow_html=True)


def nav():
    cols = st.columns([2.2, 1, 1, 1, 1, 2.4])
    with cols[0]:
        st.markdown(f"<div style='font-weight:800;font-size:19px;color:#fff;padding-top:4px'>"
                    f"Steam<span style='color:{C['accent']}'>Rec</span></div>", unsafe_allow_html=True)
    labels = [("STORE", "home"), ("DISCOVER", "discover"), ("LIBRARY", "library"), ("SEARCH", "search")]
    for col, (label, view) in zip(cols[1:5], labels):
        with col:
            if st.button(label, key=f"nav-{view}", use_container_width=True,
                         type="primary" if ss.view == view else "secondary"):
                ss.view = view
                st.query_params.clear()
                st.rerun()
    with cols[5]:
        who = ss.username or "anonymous"
        tag = ss.profile
        c1, c2 = st.columns([2, 1])
        c1.markdown(f"<div style='text-align:right;padding-top:6px;font-size:13px'>"
                    f"<span style='color:{C['bright']};font-weight:600'>{who}</span> "
                    f"<span class='mono' style='font-size:9.5px;color:{C['green']};border:1px solid {C['green']};"
                    f"border-radius:4px;padding:1px 5px'>{tag}</span></div>", unsafe_allow_html=True)
        if c2.button("Sign out" if ss.token else "Sign in", key="nav-auth", use_container_width=True):
            was_signed_in = bool(ss.token)
            ss.token, ss.username, ss.profile, ss.onboarded = None, None, "anonymous", False
            ss.view = "home" if was_signed_in else "login"
            st.rerun()


@st.dialog("Game details", width="large")
def game_dialog(iidx: int):
    it = api("GET", f"/items/{iidx}")
    st.markdown(f"<img src='{it['image']}' style='width:100%;border-radius:10px' "
                f"onerror=\"this.onerror=null;this.src='{PH}'\">", unsafe_allow_html=True)
    st.markdown(f"### {it['name']}")
    meta = " · ".join(filter(None, [" / ".join(it.get("genres", [])),
                                    str(it.get("year") or ""), it.get("developer") or ""]))
    st.markdown(f"<span style='color:{C['muted']};font-size:13px'>{meta}</span>", unsafe_allow_html=True)
    st.markdown(price_str(it) or "&nbsp;", unsafe_allow_html=True)
    if ss.token:
        c1, c2, _ = st.columns([1, 1, 2])
        if c1.button("♥ Interested", key=f"like-{iidx}", type="primary"):
            api("POST", "/interactions", json={"iidx": iidx, "kind": "like"})
            st.toast(f"Added to your profile — recommendations will shift on next load")
        if c2.button("✔ Played it", key=f"play-{iidx}"):
            api("POST", "/interactions", json={"iidx": iidx, "kind": "play"})
            st.toast("Logged — profile updated")
    st.markdown("<div style='display:flex;align-items:center;gap:10px;margin-top:12px'>"
                "<span class='shelf-title' style='font-size:16px'>More like this</span>"
                "<span class='badge'>item-item cosine</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='shelf'>" + "".join(card_html(x) for x in it["similar"]) + "</div>",
                unsafe_allow_html=True)


# ---------------- views ----------------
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
                           (C["amber"], "per-component latency in the footer, every request")]:
            st.markdown(f"<div class='mono' style='font-size:12px;color:{C['muted']};margin:6px 0'>"
                        f"<span style='display:inline-block;width:7px;height:7px;border-radius:2px;"
                        f"background:{color};margin-right:10px'></span>{txt}</div>", unsafe_allow_html=True)
    with right:
        tab_in, tab_up = st.tabs(["Sign in", "Create account"])
        for tab, label, path in [(tab_in, "Sign in", "/auth/login"), (tab_up, "Create account", "/auth/signup")]:
            with tab:
                u = st.text_input("Username", key=f"u-{path}")
                p = st.text_input("Password", type="password", key=f"p-{path}")
                if st.button(label, key=f"b-{path}", type="primary", use_container_width=True):
                    try:
                        r = api("POST", path, json={"username": u, "password": p})
                        ss.token, ss.username = r["token"], r["username"]
                        ss.profile, ss.onboarded = r["profile"], r["onboarded"]
                        ss.view = "home" if r["onboarded"] else "onboarding"
                        st.rerun()
                    except RuntimeError as e:
                        st.error(str(e))
        st.markdown(f"<div class='mono' style='font-size:10.5px;color:{C['muted']};text-align:center;"
                    f"margin:14px 0 6px'>DEMO PERSONAS · REAL DATASET USERS (TEST PERIOD)</div>",
                    unsafe_allow_html=True)
        personas = api("GET", "/auth/personas")
        for key, p in personas.items():
            if st.button(f"{p['label']} — {p['desc']} ({p['n_train']} games)", key=f"pers-{key}",
                         use_container_width=True):
                r = api("POST", f"/auth/persona/{key}")
                ss.token, ss.username = r["token"], r["username"]
                ss.profile, ss.onboarded = "trained", True
                ss.view = "home"
                st.rerun()
        if st.button("Continue without an account → popularity fallback", key="anon",
                     use_container_width=True):
            ss.view = "home"
            st.rerun()


def view_onboarding():
    st.markdown("<h1 style='color:#fff;font-weight:800'>What do you play?</h1>", unsafe_allow_html=True)
    opts = api("GET", "/onboarding/options", params={"genres": ""})
    genres = st.multiselect("Pick at least 2 genres", opts["genres"], default=ss.ob_genres,
                            key="ob-genres-widget")
    ss.ob_genres = genres
    if len(genres) >= 2:
        st.markdown("<h3 style='color:#fff'>Pick games you've played or loved (min 3)</h3>",
                    unsafe_allow_html=True)
        st.caption("Sampled from each genre's top-30 most-played — refresh resamples.")
        data = api("GET", "/onboarding/options", params={"genres": ",".join(genres), "per_genre": 8})
        for g, items in data["options"].items():
            st.markdown(f"<div class='shelf-title' style='font-size:15px;margin-top:10px'>{g}</div>",
                        unsafe_allow_html=True)
            cols = st.columns(4)
            for k, it in enumerate(items):
                with cols[k % 4]:
                    st.markdown(f"<img src='{it['image']}' style='width:100%;border-radius:8px' "
                                f"onerror=\"this.onerror=null;this.src='{PH}'\">", unsafe_allow_html=True)
                    picked = it["iidx"] in ss.ob_picks
                    if st.button(("✓ " if picked else "") + it["name"][:26], key=f"pick-{g}-{it['iidx']}",
                                 type="primary" if picked else "secondary", use_container_width=True):
                        (ss.ob_picks.discard if picked else ss.ob_picks.add)(it["iidx"])
                        st.rerun()
        st.markdown(f"<div class='mono' style='color:{C['green']};font-size:12px;margin-top:8px'>"
                    f"{len(ss.ob_picks)} picked — user_vec = L2_norm(mean(item_emb[picks]))</div>",
                    unsafe_allow_html=True)
        if len(ss.ob_picks) >= 3 and st.button("Build my starter profile →", type="primary"):
            api("POST", "/users/onboard", json={"genres": genres, "picks": list(ss.ob_picks)})
            ss.onboarded = True
            ss.view = "home"
            st.toast("Profile built — recommendations are live")
            st.rerun()


def view_home():
    if not ss.token:
        st.markdown(f"<div style='background:{C['card']};border:1px solid {C['line2']};border-radius:10px;"
                    f"padding:10px 16px;margin-bottom:6px;font-size:13px'>"
                    f"<span class='mono' style='font-size:9.5px;color:{C['amber']};border:1px solid {C['amber']};"
                    f"border-radius:4px;padding:1px 6px;margin-right:10px'>ANONYMOUS</span>"
                    f"You're seeing <b style='color:{C['bright']}'>popularity picks</b> — the fallback for unknown "
                    f"users. Sign in for two-tower + LightGBM personal recommendations.</div>",
                    unsafe_allow_html=True)
    data = api("GET", "/recs/home", params={"fresh": 1})
    hero = data.get("hero")
    if hero:
        st.markdown(
            f"<div class='hero'><img src='{hero['image']}' onerror=\"this.onerror=null;this.src='{PH}'\">"
            f"<div style='padding:22px 26px;flex:1'>"
            f"<span class='badge'>{hero['model']}</span>"
            f"<div style='font-size:26px;font-weight:800;color:#fff;margin:10px 0 4px'>{hero['name']}</div>"
            f"<div style='color:{C['muted']};font-size:13px'>{' · '.join(hero.get('genres', []))}"
            f" — #1 pick for you</div>"
            f"<div style='margin-top:10px'>{price_str(hero)}</div>"
            f"<a href='?item={hero['iidx']}' target='_self' style='display:inline-block;margin-top:14px;"
            f"padding:9px 22px;border-radius:8px;background:{C['accent']};color:#081420;font-weight:700;"
            f"font-size:13.5px'>View</a>"
            f"</div></div>", unsafe_allow_html=True)
    for section in data["sections"]:
        shelf(section)
    if st.button("↻ Resample recommendations · τ=0.8", key="resample"):
        st.rerun()
    latency_footer()


def view_discover():
    if not ss.token:
        st.info("Sign in to use the discovery queue — it feeds on your profile.")
        return
    if not ss.queue or ss.queue_pos >= len(ss.queue):
        data = api("GET", "/recs/discover", params={"n": 12})
        ss.queue, ss.queue_pos = data["queue"], 0
    it = ss.queue[ss.queue_pos]
    st.markdown(f"<div class='mono' style='color:{C['dim']};font-size:12px'>"
                f"card {ss.queue_pos + 1} of {len(ss.queue)} · τ=1.2 exploration</div>",
                unsafe_allow_html=True)
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown(f"<img src='{it['image']}' style='width:100%;border-radius:12px' "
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
            api("POST", "/interactions", json={"iidx": it["iidx"], "kind": "like"})
            ss.queue_pos += 1
            st.rerun()
        if c2.button("Skip →", key=f"q-skip-{it['iidx']}", use_container_width=True):
            api("POST", "/interactions", json={"iidx": it["iidx"], "kind": "skip"})
            ss.queue_pos += 1
            st.rerun()
    latency_footer()


def view_library():
    if not ss.token:
        st.info("Sign in to see your library.")
        return
    data = api("GET", "/library")
    if data["genre_mix"]:
        st.markdown("<div class='shelf-title'>Your taste profile</div>", unsafe_allow_html=True)
        chips = " ".join(f"<span class='badge' style='border-color:{C['teal']};color:{C['teal']}'>"
                         f"{g['genre']} {g['share']:.0%}</span>" for g in data["genre_mix"])
        st.markdown(f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 18px'>{chips}</div>",
                    unsafe_allow_html=True)
    st.markdown(f"<div class='shelf-title'>History ({len(data['items'])} most recent)</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='shelf' style='flex-wrap:wrap'>" +
                "".join(card_html(i) for i in data["items"][:48]) + "</div>", unsafe_allow_html=True)


def view_search():
    q = st.text_input("Search the catalog", key="search-q", placeholder="portal, dark souls, farming ...")
    if q and len(q) >= 2:
        data = api("GET", "/search", params={"q": q})
        if not data["results"]:
            st.caption("No titles match — try another word.")
        st.markdown("<div class='shelf' style='flex-wrap:wrap'>" +
                    "".join(card_html(i) for i in data["results"]) + "</div>", unsafe_allow_html=True)


# ---------------- routing ----------------
qp = st.query_params
if ss.view == "login" and not ss.token:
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
