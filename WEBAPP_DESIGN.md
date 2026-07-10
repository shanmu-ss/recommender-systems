# Webapp Design Plan — "SteamRec" (Streamlit + FastAPI + PostgreSQL)

**Status: design for approval — nothing implemented yet.**
Covers every required webapp element from project.md §5 and adds the cold-start onboarding flow (genre picks → seed-game picks), an authentication layer, and Steam-inspired UX patterns adapted to what our models can actually serve.

---

## 1. Design philosophy

We are not cloning Steam — we are borrowing the patterns that *showcase a recommender*: shelves with different models behind them, a discovery queue that makes variety tangible, and an onboarding wizard that turns the cold-start problem into a feature. Every recommendation card carries a **model badge** ("Two-Tower + LightGBM", "Popular right now", "Similar to Portal 2") and the page footer shows the **live per-component latency** — the app demos the architecture, not just the games.

Real-world patterns adapted:

| Steam / industry pattern | Our adaptation | Model behind it |
|---|---|---|
| Featured & Recommended hero carousel | Top-3 personalized picks, big header art | Two-Tower → LightGBM |
| Horizontal store shelves | "Recommended for you", "Popular right now", "New & Trending", per-genre rows | LGBM pipeline / popularity / pop-30d / genre-filtered pipeline |
| "More like this" on a game page | Similar-items row | Precomputed item-item cosine (top-50) |
| "Because you played X" | One sampled history item → its neighbors | Same embeddings, item-item |
| **Discovery Queue** (Steam's signature) | One-card-at-a-time Interested / Skip flow over the user's top-100 candidates, temperature-sampled | Two-Tower candidates + temperature |
| Netflix "pick 3 titles" signup (S1 deck: onboarding solves user cold start) | **Onboarding wizard**: pick genres → pick games you've played | Builds the initial user embedding |
| Library / profile | Interaction history + taste profile (genre radar) | Postgres history |

## 2. Authentication layer

Simple, honest, demo-grade — but structured like the real thing:

- **Signup / login** in Streamlit against the API: `POST /auth/signup`, `POST /auth/login` → bcrypt-hashed passwords in Postgres `users`, API returns a signed session token (itsdangerous/JWT), kept in `st.session_state` and sent as `Authorization: Bearer` on every call.
- **Demo personas** on the login page (one click, no password): 3–4 real dataset users chosen from test-period segments — *Power user (50+ games)*, *Indie fan*, *F2P player*, *Light user (5–9)*. These demonstrate the "history the model wasn't trained on" requirement and make the defense demo instant.
- **Anonymous mode** (no login): homepage falls back to popularity — the required fallback, made visible with a banner: "Log in to get personal picks."
- New signups are flagged `onboarded = false` → forced through the wizard once.

Out of scope (documented as such): OAuth, email verification, rate limiting.

## 3. Cold-start onboarding wizard (the user's-interest flow)

Three steps, one screen each, progress dots on top. This is the S1 "onboarding" cold-start solution turned into UX:

**Step 1 — "What do you play?"** Grid of genre chips from our 20-genre vocabulary (Indie, Action, Adventure, Casual, Strategy, RPG, Simulation, …), multi-select, minimum 2. Big tap targets, selected chips glow Steam-blue.

**Step 2 — "Pick games you've played or loved" (min 5).** For each selected genre we show a **shuffled sample from that genre's top-30 most-played games** (ranked by `item_mean_hours × log(popularity)` — "top played", not just top reviewed; shuffling means two users picking the same genres still see different lists, and reloading refreshes the sample). Cards show header art + title; clicking toggles selection. A counter pins to the bottom: "5 of 5 picked — continue".

**Step 3 — "Your starter profile."** Shows the picked games, the inferred genre mix, and a *first* recommendation row generated live — instant gratification before they even reach home.

**How the models serve a user that didn't exist at training time:** the picked games are written to `interactions` (source = `onboarding`), and the user's query vector is computed as the **L2-normalized mean of the picked items' two-tower embeddings** — a session-style query in the same space FAISS indexes, no retraining needed. Features for LightGBM come from the same picks (user_cnt = #picks, genre affinity from picks, hours features fall back to medians). As the user likes/plays items in the app, the history grows and the profile sharpens — visible live-inference, which is the whole point of the demo. Dataset users keep their trained user-tower embedding path. Both paths are labeled in the response (`profile: "trained" | "onboarded"`).

## 4. Page map & wireframes

```
┌──────────────────────────────────────────────────────────────┐
│ ⛵ SteamRec     [Store] [Discover] [Library] [Search]  👤 RaG │  ← sticky top nav (option_menu)
├──────────────────────────────────────────────────────────────┤
│  HERO: #1 personalized pick — full-width header art,          │
│  title, genres, [▶ View] [♥ Interested]   badge: TT+LGBM      │
├──────────────────────────────────────────────────────────────┤
│  Recommended for you                        badge: TT+LGBM    │
│  ◄ [card][card][card][card][card][card] ►   (h-scroll shelf)  │
│  Because you played «Portal 2»              badge: item-item  │
│  ◄ [card][card][card][card][card][card] ►                     │
│  Popular right now                          badge: popularity │
│  ◄ [card][card][card][card][card][card] ►                     │
│  New & Trending (last 30 days)              badge: pop-30d    │
│  ◄ [card][card][card][card][card][card] ►                     │
│  More Strategy for you  ▸ per-fav-genre rows (lazy: Load more)│
├──────────────────────────────────────────────────────────────┤
│ ⚡ 87 ms — db 31 · tower 9 · faiss 1 · rank 2 · net 44        │  ← latency footer (required metric)
└──────────────────────────────────────────────────────────────┘
```

- **Home (anonymous):** hero = top trending; shelves: Popular right now, New & Trending, three biggest genre rows. Banner invites login.
- **Home (logged in):** as wireframed above. **Reload variety** (required): the API temperature-samples 10 from the reranked top-30 (τ_serve ≈ 0.8), so refresh visibly reshuffles.
- **Game page** (`st.dialog` modal from any card, or full page): header art, title, genres/tags chips, price/F2P, release year, developer; actions [♥ Interested] [✔ Played]; row: *More like this* (item-item top-12). Every action `POST /interactions` and busts the user's rec cache → next home load shifts.
- **Discover queue:** one large card at a time from the user's candidates (temperature-sampled, never-seen only), buttons **Skip / Interested**, progress "7 of 12". Interactions feed straight back into the profile. This page is the "real-time inference" story in its purest form.
- **Library:** liked/played history (from dataset for personas + in-app events), genre-mix bar, "your profile freshness" (days since last interaction — ties to the `user_recency` ranking feature).
- **Search (bonus, phase 2):** title substring/TF-IDF match, results re-ranked by the user's LightGBM features — the "personalized search" bonus.

**Scroll & interactivity in Streamlit — honest plan:** true infinite scroll isn't native to Streamlit; we get the *feel* via (a) **horizontal CSS scroll shelves** (styled container with `overflow-x: auto`, snap points, edge-fade) — smooth and native-feeling, (b) **Load more** per section (session_state paging) instead of fake infinite vertical scroll, (c) `st.dialog` for zero-navigation game details, (d) `@st.cache_data` on API calls keyed by (user, section, page) so scrolling back is instant. Custom CSS theme: Steam dark navy `#171a21 / #1b2838`, accent `#66c0f4`, card hover lift. Images from Steam CDN by app id (`cdn.akamai.steamstatic.com/steam/apps/{id}/header.jpg`) with an `onerror` placeholder.

## 5. Architecture (unchanged contract with artifacts/)

```
Streamlit (frontend, :8501)
   │  Bearer token, JSON
   ▼
FastAPI (api, :8000, Swagger at /docs)
   │  at startup: item_emb.npy, faiss.index, item_item_top50.npy,
   │              two_tower.pt (user tower), lgbm.txt, feature_spec.json
   │  per request: ↓
   ├─► PostgreSQL: user auth, history fetch, item metadata
   ├─► user vector: trained tower (dataset users) | pick-mean (onboarded)
   ├─► FAISS top-100  →  mask seen  →  LightGBM re-rank
   ├─► temperature-sample top-10 of 30  →  attach metadata + model badge
   └─► log per-component latency (db / tower / faiss / rank) → /metrics
```

**Endpoints:** `POST /auth/signup`, `POST /auth/login` · `GET /recs/home` (all sections, one round-trip) · `GET /recs/popular` · `GET /recs/{user}/because-you-liked` · `GET /items/{id}` + `GET /items/{id}/similar` · `POST /interactions` · `POST /users/onboard` (genres + picks → embedding) · `GET /health` · `GET /metrics/latency` (rolling averages for README).

**Postgres schema:** `users(id, username, pw_hash, onboarded, fav_genres jsonb, created_at)` · `items(iidx PK, item_id, name, genres jsonb, tags jsonb, price, is_free, release_year, developer, image_url)` · `interactions(user_id, iidx, ts, source ∈ {dataset, onboarding, app}, PK(user_id, iidx, ts))` · `user_vectors(user_id, vec float4[64], kind ∈ {trained, onboarded})`. Load scripts populate items + dataset-persona history from `artifacts/`.

**Docker Compose:** `postgres:16` (+init SQL, healthcheck) → `api` (python-slim, uvicorn, artifacts volume, depends_on healthy) → `frontend` (streamlit). One `docker compose up`, `.env` for secrets, restart policies. CPU-only torch in containers (user tower is a tiny MLP).

## 6. Requirement traceability (project.md §5)

| Requirement | Where |
|---|---|
| Homepage not-logged-in = popularity | Anonymous home + explicit fallback banner |
| Homepage logged-in = two-tower → ranked | "Recommended for you" shelf + hero |
| Item page similar-items = cosine on embeddings | Game page "More like this" (precomputed top-50) |
| "Because you liked X" row | Home shelf, X sampled from history each load |
| Model shown per recommendation | Badge on every card |
| Variety on reload (temperature) | τ_serve sampling top-10 of 30 |
| Unknown users → popularity | Anonymous mode |
| Postgres / FastAPI / Streamlit / Compose | §5 architecture |
| Response-time logging | Latency footer + `/metrics/latency` → README |
| Live demo via `docker compose up` | Compose plan + demo personas |

## 7. Build phases & estimates

| Phase | Scope | Est. |
|---|---|---|
| W1 — Serving core | DB schema + load scripts; FastAPI startup loading; popular/home/similar endpoints; latency middleware | 4–5 h |
| W2 — Frontend core | Theme + nav + shelves + cards + game dialog; anonymous & persona flows | 4–5 h |
| W3 — Auth + onboarding | signup/login, wizard (3 steps), pick-mean embeddings, interactions write-back | 3–4 h |
| W4 — Discover queue + polish | queue page, library, reload variety, empty/error states, image fallbacks | 2–3 h |
| W5 — Ship | Compose hardening, cold-machine test, README GIF, latency numbers into ANALYSIS/README | 2 h |

Gates as usual: each phase ends runnable (`docker compose up`) so the demo never regresses.

## 8. Risks & mitigations

Streamlit horizontal-scroll styling is CSS-injection territory → prototype the shelf component first (W2 day 1) and fall back to `st.columns` grid + Load-more if it fights back. Steam CDN images can 404 for delisted games → onerror placeholder tile with the title. Onboarded-user quality depends on ≥5 picks → enforce the minimum and blend in a popularity prior for the first session (weight decays as interactions arrive). Postgres cold-load of 1.7M dataset interactions is slow in compose startup → load only persona users' history + all item metadata (documented; full load optional flag).
