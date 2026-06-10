"""
Wine Recommender v2 — Clean, modern design
Clickable food chips, three tabs
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Sommelier AI",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,300;0,400;0,700;1,300&family=Inter:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --bg:       #0F0A0B;
    --surface:  #1A1015;
    --card:     #221519;
    --border:   #2E1E21;
    --wine:     #8B1A2F;
    --wine-lt:  #B5223D;
    --gold:     #D4A843;
    --gold-lt:  #EFC96B;
    --cream:    #F5EDD8;
    --muted:    #8A7070;
    --text:     #EDE0D0;
    --text-dim: #6B5555;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: var(--bg) !important;
    color: var(--text);
}
.stApp { background: var(--bg) !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ── NAV BAR ── */
.navbar {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 1rem 3rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.nav-logo {
    font-family: 'Fraunces', serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--cream);
    letter-spacing: -0.02em;
}
.nav-logo span { color: var(--gold); }
.nav-sub {
    font-size: 0.75rem;
    color: var(--text-dim);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── HERO ── */
.hero {
    background: linear-gradient(160deg, #1A0810 0%, #2D0F1A 40%, #1A0810 100%);
    padding: 4rem 3rem 3rem;
    border-bottom: 1px solid var(--border);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    width: 500px; height: 500px;
    background: radial-gradient(circle, rgba(139,26,47,0.15) 0%, transparent 70%);
    top: -100px; right: -100px;
    pointer-events: none;
}
.hero-eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 1rem;
}
.hero-h1 {
    font-family: 'Fraunces', serif;
    font-size: 3.5rem;
    font-weight: 300;
    color: var(--cream);
    line-height: 1.05;
    margin-bottom: 1.2rem;
    letter-spacing: -0.03em;
}
.hero-h1 em { font-style: italic; color: var(--gold-lt); }
.hero-p {
    font-size: 1rem;
    color: var(--muted);
    max-width: 520px;
    line-height: 1.7;
    font-weight: 300;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important; padding: 0 3rem !important;
    margin-bottom: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    margin-bottom: -1px !important;
    padding: 1rem 1.5rem !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: var(--text-dim) !important;
    letter-spacing: 0.02em !important;
    border-radius: 0 !important;
}
.stTabs [aria-selected="true"] {
    color: var(--gold) !important;
    border-bottom: 2px solid var(--gold) !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: var(--bg) !important;
    padding: 2.5rem 3rem !important;
}

/* ── INPUTS ── */
.stTextInput > div > div > input {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.75rem 1rem !important;
    caret-color: var(--gold);
}
.stTextInput > div > div > input:focus {
    border-color: var(--wine-lt) !important;
    box-shadow: 0 0 0 3px rgba(139,26,47,0.2) !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder { color: var(--text-dim) !important; }

.stSelectbox > div > div {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}

/* ── BUTTONS ── */
.stButton > button {
    background: var(--wine) !important;
    color: var(--cream) !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    width: 100% !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: var(--wine-lt) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(139,26,47,0.4) !important;
}

/* ── SLIDER ── */
.stSlider [data-baseweb="slider"] > div > div > div {
    background: var(--wine) !important;
}

/* ── WINE CARDS ── */
.wcard {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 0.6rem;
    display: flex;
    gap: 1.1rem;
    align-items: flex-start;
    transition: border-color 0.2s, transform 0.2s;
    position: relative;
    overflow: hidden;
}
.wcard::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: var(--wine);
    opacity: 0;
    transition: opacity 0.2s;
}
.wcard:hover { border-color: var(--wine); transform: translateX(3px); }
.wcard:hover::before { opacity: 1; }
.wcard-rank {
    font-family: 'Fraunces', serif;
    font-size: 1.8rem;
    font-weight: 300;
    color: var(--border);
    min-width: 2rem;
    line-height: 1;
    padding-top: 0.15rem;
}
.wcard-info { flex: 1; min-width: 0; }
.wcard-name {
    font-family: 'Fraunces', serif;
    font-size: 1.05rem;
    font-weight: 400;
    color: var(--cream);
    margin-bottom: 0.2rem;
    line-height: 1.3;
}
.wcard-sub {
    font-size: 0.78rem;
    color: var(--text-dim);
    margin-bottom: 0.55rem;
    line-height: 1.4;
}
.wcard-tags { display: flex; flex-wrap: wrap; gap: 0.3rem; }
.tag {
    font-size: 0.67rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 20px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.t-red    { background: rgba(139,26,47,0.25);  color: #F4788A; border: 1px solid rgba(139,26,47,0.4); }
.t-white  { background: rgba(212,168,67,0.2);  color: #EFC96B; border: 1px solid rgba(212,168,67,0.3); }
.t-rosé   { background: rgba(220,120,160,0.2); color: #F0A0C8; border: 1px solid rgba(220,120,160,0.3); }
.t-spark  { background: rgba(100,160,220,0.2); color: #90C8F0; border: 1px solid rgba(100,160,220,0.3); }
.t-dessert{ background: rgba(180,100,220,0.2); color: #D090F0; border: 1px solid rgba(180,100,220,0.3); }
.t-match  { background: rgba(40,180,120,0.2);  color: #60D0A0; border: 1px solid rgba(40,180,120,0.3); }
.t-neutral{ background: rgba(255,255,255,0.07);color: var(--muted); border: 1px solid var(--border); }

/* ── SELECTED BANNER ── */
.sel-banner {
    background: linear-gradient(135deg, rgba(139,26,47,0.3), rgba(45,15,26,0.8));
    border: 1px solid rgba(139,26,47,0.4);
    border-radius: 14px;
    padding: 1.5rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.sel-banner::after {
    content: '🍷';
    position: absolute;
    right: 1.5rem; top: 50%;
    transform: translateY(-50%);
    font-size: 3rem;
    opacity: 0.15;
}
.sel-eyebrow {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 0.4rem;
}
.sel-name {
    font-family: 'Fraunces', serif;
    font-size: 1.4rem;
    font-weight: 400;
    color: var(--cream);
    margin-bottom: 0.35rem;
}
.sel-meta { font-size: 0.82rem; color: var(--muted); line-height: 1.6; }

/* ── INSIGHT ── */
.insight {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--gold);
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.25rem;
    margin-top: 1.5rem;
    font-size: 0.85rem;
    color: var(--muted);
    line-height: 1.65;
}
.insight strong { color: var(--text); }

/* ── SECTION LABEL ── */
.slabel {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--text-dim);
    margin-bottom: 1rem;
    display: block;
}

/* ── FOOD CHIPS ── */
.food-section { margin-bottom: 1.5rem; }
.food-section-label {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-dim);
    margin-bottom: 0.75rem;
    display: block;
}

/* ── STATS BAR ── */
.stats-bar {
    background: var(--surface);
    border-top: 1px solid var(--border);
    padding: 1.5rem 3rem;
    display: flex;
    gap: 3rem;
    flex-wrap: wrap;
    align-items: center;
}
.stat-v {
    font-family: 'Fraunces', serif;
    font-size: 1.5rem;
    font-weight: 300;
    color: var(--gold);
    display: block;
    line-height: 1;
    margin-bottom: 0.2rem;
}
.stat-l {
    font-size: 0.65rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
}

/* ── WARN / EMPTY ── */
.warn-box {
    background: rgba(212,168,67,0.1);
    border: 1px solid rgba(212,168,67,0.3);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    font-size: 0.9rem;
    color: var(--gold-lt);
}
.empty-state { text-align: center; padding: 4rem 2rem; color: var(--text-dim); }
.empty-icon { font-size: 3.5rem; margin-bottom: 1rem; opacity: 0.4; }
.empty-title {
    font-family: 'Fraunces', serif;
    font-size: 1.3rem;
    color: var(--text);
    margin-bottom: 0.5rem;
    font-weight: 300;
}
</style>
""", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    try:
        with open('tfidf_wine_model.pkl', 'rb') as f:   tfidf = pickle.load(f)
        with open('kmeans_wine_model.pkl', 'rb') as f:  kmeans = pickle.load(f)
        with open('cluster_wine_labels.pkl', 'rb') as f: labels = pickle.load(f)
        matrix = sp.load_npz('tfidf_wine_matrix.npz')
        return tfidf, kmeans, labels, matrix
    except FileNotFoundError as e:
        st.error(f"Missing file: {e}")
        st.stop()

@st.cache_data
def load_df():
    try: return pd.read_csv('clustered_wines.csv')
    except FileNotFoundError:
        st.error("clustered_wines.csv not found.")
        st.stop()

tfidf, kmeans, cluster_labels, tfidf_matrix = load_all()
df = load_df()

# ── Helpers ───────────────────────────────────────────────────────────────────
TYPE_CLS = {
    'Red':'t-red','White':'t-white','Rosé':'t-rosé',
    'Sparkling':'t-spark','Dessert':'t-dessert','Dessert/Port':'t-dessert'
}
TYPE_ICON = {
    'Red':'🍷','White':'🥂','Rosé':'🌸',
    'Sparkling':'✨','Dessert':'🍯','Dessert/Port':'🍮'
}

def type_tag(t):
    cls = TYPE_CLS.get(t,'t-neutral')
    ico = TYPE_ICON.get(t,'🍾')
    return f'<span class="tag {cls}">{ico} {t}</span>'

def match_tag(p):
    return f'<span class="tag t-match">{p:.0f}% match</span>'

def rating_tag(r):
    return f'<span class="tag t-white">⭐ {r:.2f}</span>' if pd.notna(r) else ''

def get_recs(wine_idx, n):
    c        = df.loc[wine_idx,'cluster']
    pool     = df[df['cluster']==c].index.tolist()
    sims     = cosine_similarity(tfidf_matrix[wine_idx], tfidf_matrix[pool]).flatten()
    sim_s    = pd.Series(sims, index=pool).drop(wine_idx, errors='ignore')
    top      = sim_s.nlargest(n).index
    res      = df.loc[top].copy()
    res['match_pct'] = sim_s[top].values * 100
    return res

def wine_card(row, rank=None, show_match=True):
    rk  = f'<div class="wcard-rank">{"0"+str(rank) if rank and rank<10 else rank}</div>' if rank else ''
    sub = f"{row.get('grapes','')[:40]} · {row.get('country','')} {row.get('flag','') or ''}"
    m   = match_tag(row['match_pct']) if show_match and 'match_pct' in row.index else ''
    st.markdown(f"""
    <div class="wcard">{rk}
      <div class="wcard-info">
        <p class="wcard-name">{row['wine_name']}</p>
        <p class="wcard-sub">{sub}</p>
        <div class="wcard-tags">{type_tag(row['type'])}{rating_tag(row.get('avg_rating'))}{m}</div>
      </div>
    </div>""", unsafe_allow_html=True)

# ── Navbar ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="navbar">
  <div>
    <div class="nav-logo">Sommelier<span>AI</span></div>
  </div>
  <div class="nav-sub">Wine Recommender · Powered by Machine Learning</div>
</div>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <p class="hero-eyebrow">Discover · Explore · Pair</p>
  <h1 class="hero-h1">Find your perfect<br><em>next bottle</em></h1>
  <p class="hero-p">
    {len(df):,} wines from {df['country'].nunique()} countries,
    clustered by grape variety, body, acidity and food pairings
    using TF-IDF and K-Means machine learning.
  </p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "  🍷  Search by Wine  ",
    "  🗺️  Browse Collection  ",
    "  🍽️  Food Pairing  "
])

# ════════════════════════════
# TAB 1 — SEARCH
# ════════════════════════════
with tab1:
    c1, c2 = st.columns([5, 1])
    with c1:
        q = st.text_input("", placeholder="Search by wine name or grape variety — Merlot, Chardonnay, Reserva...",
                          label_visibility="collapsed", key="q1")
    with c2:
        go = st.button("Search", key="go1")

    n = st.slider("Recommendations", 3, 10, 5, key="n1")

    if go and q:
        hits = df[df['wine_name'].str.contains(q, case=False, na=False)]
        if hits.empty:
            st.markdown(f'<div class="warn-box">No wine found for <strong>"{q}"</strong> — try <strong>Merlot</strong>, <strong>Chardonnay</strong> or <strong>Reserva</strong>.</div>',
                        unsafe_allow_html=True)
        else:
            if len(hits) > 1:
                ch  = st.selectbox("Multiple matches:", hits['wine_name'].tolist())
                w   = df[df['wine_name']==ch].iloc[0]
                idx = df[df['wine_name']==ch].index[0]
            else:
                w   = hits.iloc[0]
                idx = hits.index[0]

            flag = str(w.get('flag','')) if pd.notna(w.get('flag','')) else ''
            r    = f"⭐ {w['avg_rating']:.2f} · {int(w['ratings_count']):,} ratings" if pd.notna(w.get('avg_rating')) else ""
            csz  = (df['cluster']==w['cluster']).sum()

            st.markdown(f"""
            <div class="sel-banner">
              <p class="sel-eyebrow">Your selection</p>
              <p class="sel-name">{w['wine_name']}</p>
              <p class="sel-meta">
                {w['type']} &nbsp;·&nbsp; {w['grapes']} &nbsp;·&nbsp;
                {w['country']} {flag} &nbsp;·&nbsp; {w['region']}<br>
                {w['body']} &nbsp;·&nbsp; {w['acidity']} acidity &nbsp;·&nbsp; {w['abv']}% ABV &nbsp;·&nbsp; {r}
              </p>
            </div>""", unsafe_allow_html=True)

            st.markdown(f'<span class="slabel">Top {n} similar wines</span>', unsafe_allow_html=True)
            recs = get_recs(idx, n)
            for i, (_, row) in enumerate(recs.iterrows(), 1):
                wine_card(row, rank=i, show_match=True)

            st.markdown(f"""
            <div class="insight">
              <strong>Why these wines?</strong> <em>{w['wine_name']}</em> belongs to
              Cluster {int(w['cluster'])} — {csz:,} wines with similar grape variety,
              body, acidity and food pairings. Ranked by cosine similarity in
              {tfidf_matrix.shape[1]:,}-dimensional TF-IDF space.
              Top match: <strong>{recs.iloc[0]['wine_name']}</strong> at {recs.iloc[0]['match_pct']:.0f}%.
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="empty-state">
          <div class="empty-icon">🍷</div>
          <p class="empty-title">Search for a wine</p>
          <p>Type a wine name or grape variety above</p>
        </div>""", unsafe_allow_html=True)

# ════════════════════════════
# TAB 2 — BROWSE
# ════════════════════════════
with tab2:
    b1, b2, b3 = st.columns([2, 2, 1])
    with b1:
        types    = ['All types'] + sorted(df['type'].unique().tolist())
        sel_type = st.selectbox("Wine type", types)
    with b2:
        countries   = ['All countries'] + sorted(df['country'].dropna().unique().tolist())
        sel_country = st.selectbox("Country", countries)
    with b3:
        sort_by = st.selectbox("Sort", ["Top rated","Most rated","A–Z"])

    nb = st.slider("Show", 5, 20, 10, key="nb")

    gdf = df.copy()
    if sel_type    != 'All types':     gdf = gdf[gdf['type']    == sel_type]
    if sel_country != 'All countries': gdf = gdf[gdf['country'] == sel_country]

    if sort_by == "Top rated":    gdf = gdf[gdf['avg_rating'].notna()].nlargest(nb, 'avg_rating')
    elif sort_by == "Most rated": gdf = gdf[gdf['ratings_count'].notna()].nlargest(nb, 'ratings_count')
    else:                         gdf = gdf.sort_values('wine_name').head(nb)

    label = f"{sel_type if sel_type!='All types' else 'All wines'} · {sel_country if sel_country!='All countries' else 'all countries'}"
    st.markdown(f'<span class="slabel">{len(gdf)} wines — {label}</span>', unsafe_allow_html=True)

    if gdf.empty:
        st.markdown('<div class="warn-box">No wines found. Try a different filter.</div>', unsafe_allow_html=True)
    else:
        for i, (_, row) in enumerate(gdf.iterrows(), 1):
            wine_card(row, rank=i, show_match=False)
        st.markdown("""<div class="insight">
          <strong>Tip:</strong> Find a wine you like? Copy its name and search in the
          <strong>Search by Wine</strong> tab to get personalised recommendations.
        </div>""", unsafe_allow_html=True)

# ════════════════════════════
# TAB 3 — FOOD PAIRING
# ════════════════════════════
with tab3:
    # Session state for selected food chip
    if 'food_chip' not in st.session_state:
        st.session_state.food_chip = None

    st.markdown('<span class="slabel">Quick select — what are you eating?</span>',
                unsafe_allow_html=True)

    FOODS = [
        ('🥩','Beef'),('🐑','Lamb'),('🦞','Seafood'),('🍝','Pasta'),
        ('🍗','Poultry'),('🥗','Vegetarian'),('🔥','Grilled'),('🍕','Pizza'),
        ('🍰','Dessert'),('🧀','Cheese'),('🐟','Fish'),('🥓','Charcuterie')
    ]

    # Render clickable chips as buttons in columns
    cols = st.columns(6)
    for i, (icon, food) in enumerate(FOODS):
        with cols[i % 6]:
            if st.button(f"{icon} {food}", key=f"chip_{food}"):
                st.session_state.food_chip = food

    st.markdown("---")

    # Text input — prefilled from chip if clicked
    default_food = st.session_state.food_chip or ""
    food_q = st.text_input(
        "",
        value=default_food,
        placeholder="Or type a food — Beef, Pasta, Seafood...",
        label_visibility="collapsed",
        key="food_q"
    )

    f1, f2 = st.columns([2, 1])
    with f1:
        type_f = st.selectbox("", ['Any type'] + sorted(df['type'].unique().tolist()),
                              label_visibility="collapsed", key="food_type")
    with f2:
        nf = st.slider("", 4, 15, 8, key="nf")

    search_food = st.button("Find wines to pair", key="btn_food")

    active_q = food_q or st.session_state.food_chip

    if search_food or st.session_state.food_chip:
        q_use = food_q if food_q else (st.session_state.food_chip or "")
        if q_use:
            wtype = None if type_f == 'Any type' else type_f
            mask  = df['harmonize'].str.contains(q_use, case=False, na=False)
            if wtype: mask = mask & (df['type'] == wtype)
            res = df[mask].copy()

            if res.empty:
                mask2 = df['food_categories'].str.contains(q_use, case=False, na=False)
                if wtype: mask2 = mask2 & (df['type'] == wtype)
                res = df[mask2].copy()

            if res.empty:
                st.markdown(f'<div class="warn-box">No wines found for <strong>"{q_use}"</strong>. Try <strong>Beef</strong>, <strong>Seafood</strong> or <strong>Pasta</strong>.</div>',
                            unsafe_allow_html=True)
            else:
                res = res.sort_values('avg_rating', ascending=False).head(nf)
                total = df['harmonize'].str.contains(q_use, case=False, na=False).sum()
                st.markdown(f'<span class="slabel">Top {len(res)} wines for {q_use} · {total} total matches</span>',
                            unsafe_allow_html=True)
                for i, (_, row) in enumerate(res.iterrows(), 1):
                    wine_card(row, rank=i, show_match=False)
                st.markdown(f"""<div class="insight">
                  <strong>{total} wines</strong> in the dataset pair well with
                  <strong>{q_use}</strong>. Sorted by highest user rating.
                  Search any wine name in the <strong>Search by Wine</strong> tab
                  to find similar bottles.
                </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="empty-state">
          <div class="empty-icon">🍽️</div>
          <p class="empty-title">What's on the menu?</p>
          <p>Click a food above or type what you're eating</p>
        </div>""", unsafe_allow_html=True)

# ── Stats bar ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="stats-bar">
  <div><span class="stat-v">{len(df):,}</span><span class="stat-l">Wines</span></div>
  <div><span class="stat-v">{df['country'].nunique()}</span><span class="stat-l">Countries</span></div>
  <div><span class="stat-v">{df['type'].nunique()}</span><span class="stat-l">Types</span></div>
  <div><span class="stat-v">{df['cluster'].nunique()}</span><span class="stat-l">Clusters</span></div>
  <div><span class="stat-v">{df['avg_rating'].mean():.2f}</span><span class="stat-l">Avg Rating</span></div>
  <div style="margin-left:auto;font-size:0.72rem;color:#3D2020;align-self:center">
    SommelierAI · TF-IDF + K-Means · Ironhack 2026
  </div>
</div>
""", unsafe_allow_html=True)
