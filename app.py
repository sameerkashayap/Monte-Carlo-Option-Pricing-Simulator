import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time
from monte_carlo import MonteCarloOptionPricer
from black_scholes import black_scholes, compute_greeks

st.set_page_config(
    page_title="MCOPS — Monte Carlo Option Pricing",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# SESSION STATE
# ============================================================
if "run_state" not in st.session_state:
    st.session_state.run_state = False

def trigger_run():
    st.session_state.run_state = True

def reset_run():
    st.session_state.run_state = False

# ============================================================
# DESIGN SYSTEM — Claude Editorial
# ============================================================
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400;9..144,500&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@300;400;500&display=swap" rel="stylesheet">

<style>
:root {
    --primary: #4a6741;
    --primary-active: #344a2e;
    --primary-disabled: #d6dccd;
    --ink: #141413;
    --body: #3d3d3a;
    --body-strong: #252523;
    --muted: #6c6a64;
    --muted-soft: #8e8b82;
    --hairline: #e6dfd8;
    --hairline-soft: #ebe6df;
    --canvas: #faf9f5;
    --surface-soft: #f5f0e8;
    --surface-card: #efe9de;
    --surface-cream-strong: #e8e0d2;
    --surface-dark: #181715;
    --surface-dark-elevated: #252320;
    --surface-dark-soft: #1f1e1b;
    --on-primary: #ffffff;
    --on-dark: #faf9f5;
    --on-dark-soft: #a09d96;
    --accent-teal: #5db8a6;
    --accent-amber: #e8a55a;
}

/* ---------- Top navigation links ---------- */
.nav-links-wrap {
    display: flex;
    gap: 32px;
    padding-top: 18px;
    justify-content: center;
    align-items: center;
}
.nav-link {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    font-weight: 500;
    color: var(--body);
    text-decoration: none;
    padding: 6px 2px;
    border-bottom: 1px solid transparent;
    transition: color 150ms ease, border-color 150ms ease;
    cursor: pointer;
}
.nav-link:hover {
    color: var(--primary);
    border-bottom-color: var(--primary);
}
.nav-link:visited { color: var(--body); }
.nav-link:visited:hover { color: var(--primary); }

.nav-link-ext::after {
    content: " ↗";
    font-size: 11px;
    opacity: 0.55;
    margin-left: 1px;
}
.nav-link-ext:hover::after { opacity: 1; }

/* Smooth scroll for anchor jumps */
html { scroll-behavior: smooth; }

/* ---------- Global canvas ---------- */
html, body, [data-testid="stAppViewContainer"], .main, .block-container {
    background: var(--canvas) !important;
    color: var(--ink) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container { padding: 1.5rem 3rem 4rem !important; max-width: 1280px !important; }

/* ---------- Hide Streamlit chrome ---------- */
#MainMenu, footer, header { visibility: hidden; height: 0; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }

/* ---------- Typography ---------- */
h1, h2, h3, h4 {
    font-family: 'Fraunces', 'Tiempos Headline', Garamond, serif !important;
    font-weight: 400 !important;
    color: var(--ink) !important;
    letter-spacing: -0.02em;
}
p, li, label, span, div { font-family: 'Inter', sans-serif; }

/* ---------- Top navigation band ---------- */
.top-nav {
    display: flex; align-items: center; justify-content: space-between;
    padding: 18px 0 18px;
    border-bottom: 1px solid var(--hairline);
    margin-bottom: 64px;
}
.brand {
    display: flex; align-items: center; gap: 10px;
    font-family: 'Inter', sans-serif;
    font-size: 16px; font-weight: 500;
    color: var(--ink);
}
.spike {
    width: 18px; height: 18px;
    display: inline-block;
    background: var(--ink);
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M12 1 L13.5 10.5 L23 12 L13.5 13.5 L12 23 L10.5 13.5 L1 12 L10.5 10.5 Z'/%3E%3C/svg%3E") center / contain no-repeat;
            mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M12 1 L13.5 10.5 L23 12 L13.5 13.5 L12 23 L10.5 13.5 L1 12 L10.5 10.5 Z'/%3E%3C/svg%3E") center / contain no-repeat;
}
.nav-links {
    display: flex; gap: 28px;
    font-size: 14px; font-weight: 500; color: var(--body);
}
.nav-links span { cursor: default; }
.nav-cta {
    background: var(--primary);
    color: var(--on-primary);
    padding: 10px 18px;
    border-radius: 8px;
    font-size: 14px; font-weight: 500;
    font-family: 'Inter', sans-serif;
}

/* ---------- Hero ---------- */
.hero {
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 64px;
    padding: 24px 0 96px;
    align-items: center;
}
.hero h1 {
    font-size: 64px !important;
    line-height: 1.05 !important;
    letter-spacing: -1.5px !important;
    margin: 0 0 24px !important;
}
.hero h1 em {
    font-style: italic;
    color: var(--primary);
}
.hero p.lede {
    font-size: 18px;
    line-height: 1.55;
    color: var(--body);
    max-width: 520px;
    margin: 0 0 32px;
}
.hero-illustration {
    background: var(--surface-card);
    border-radius: 16px;
    padding: 40px;
    aspect-ratio: 1.05 / 1;
    position: relative;
    overflow: hidden;
}

/* SVG hero art is inlined below */

/* ---------- Section labels ---------- */
.eyebrow {
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 16px;
}
.section-head {
    font-family: 'Fraunces', serif;
    font-size: 48px;
    font-weight: 400;
    letter-spacing: -1px;
    line-height: 1.1;
    color: var(--ink);
    margin: 0 0 48px;
    max-width: 720px;
}

/* ---------- Sidebar (control panel) ---------- */
[data-testid="stSidebar"] {
    background: var(--surface-card) !important;
    border-right: 1px solid var(--hairline);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 32px; }
[data-testid="stSidebar"] * { color: var(--ink) !important; font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Fraunces', serif !important;
    font-size: 20px !important;
    letter-spacing: -0.3px;
    margin-bottom: 4px !important;
}

[data-testid="stSidebar"] label {
    font-size: 13px !important;
    font-weight: 500 !important;
    color: var(--body) !important;
    letter-spacing: 0 !important;
    text-transform: none !important;
    font-family: 'Inter', sans-serif !important;
}

/* Sidebar inputs */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: var(--canvas) !important;
    border: 1px solid var(--hairline) !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 14px !important;
    color: var(--ink) !important;
}
[data-testid="stSidebar"] input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(74,103,65,0.15) !important;
}

/* Slider */
[data-baseweb="slider"] [role="slider"] {
    background: var(--primary) !important;
    border: 2px solid var(--canvas) !important;
    border-radius: 50% !important;
    height: 18px !important;
    width: 18px !important;
    box-shadow: 0 1px 3px rgba(20,20,19,0.15) !important;
}
[data-baseweb="slider"] > div > div { background: var(--hairline) !important; }
[data-baseweb="slider"] > div > div > div { background: var(--primary) !important; }

/* Checkbox */
[data-testid="stCheckbox"] > label > div:first-child {
    background: var(--canvas) !important;
    border: 1px solid var(--hairline) !important;
    border-radius: 4px !important;
}

/* ---------- Buttons ---------- */
.stButton > button {
    background: var(--primary) !important;
    color: var(--on-primary) !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    padding: 12px 20px !important;
    height: 44px !important;
    width: 100%;
    letter-spacing: 0 !important;
    transition: background 120ms ease;
}
.stButton > button:hover { background: var(--primary-active) !important; }
.stButton > button:focus { box-shadow: 0 0 0 3px rgba(74,103,65,0.25) !important; }

/* Cream variant — used for buttons placed near coral CTA bands */
.stButton > button[kind="secondary"],
div[data-testid="column"] .stButton > button {
    /* Default keeps green */
}

/* Special cream-on-coral variant for the CTA reset/idle buttons */
button[data-testid="baseButton-secondary"],
.cream-cta .stButton > button {
    background: var(--canvas) !important;
    color: var(--ink) !important;
}
button[data-testid="baseButton-secondary"]:hover,
.cream-cta .stButton > button:hover {
    background: var(--surface-card) !important;
    color: var(--ink) !important;
}

/* ---------- Cards ---------- */
.feature-card {
    background: var(--surface-card);
    border-radius: 12px;
    padding: 32px;
    height: 100%;
}
.feature-card h3 {
    font-family: 'Fraunces', serif;
    font-size: 22px;
    line-height: 1.3;
    margin: 0 0 12px;
    letter-spacing: -0.3px;
}
.feature-card p {
    font-size: 15px; line-height: 1.6; color: var(--body); margin: 0;
}
.feature-card .num {
    font-family: 'Fraunces', serif;
    font-size: 32px;
    color: var(--primary);
    display: block;
    margin-bottom: 12px;
    line-height: 1;
}

/* ---------- Metric (pricing-tier-style) cards ---------- */
.metric {
    background: var(--canvas);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 28px;
    height: 100%;
}
.metric.featured {
    background: var(--surface-dark);
    border: none;
}
.metric .label {
    font-size: 12px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: var(--muted);
    margin-bottom: 14px;
}
.metric.featured .label { color: var(--on-dark-soft); }
.metric .value {
    font-family: 'Fraunces', serif;
    font-size: 44px;
    font-weight: 400;
    letter-spacing: -1px;
    line-height: 1;
    color: var(--ink);
    font-feature-settings: "tnum";
}
.metric.featured .value { color: var(--on-dark); }
.metric .value.coral { color: var(--primary); }
.metric .sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--muted);
    margin-top: 12px;
}
.metric.featured .sub { color: var(--on-dark-soft); }

/* ---------- Dark product mockup card ---------- */
.mockup-card {
    background: var(--surface-dark);
    border-radius: 12px;
    padding: 0;
    overflow: hidden;
    margin: 0;
}
.mockup-header {
    background: var(--surface-dark-elevated);
    padding: 14px 20px;
    display: flex;
    align-items: center;
    gap: 12px;
    border-bottom: 1px solid #2a2825;
}
.mockup-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: #3a3835;
}
.mockup-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--on-dark-soft);
    margin-left: 12px;
    letter-spacing: 0;
}
.mockup-status {
    margin-left: auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--accent-teal);
    display: flex; align-items: center; gap: 6px;
}
.mockup-status .pulse {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--accent-teal);
    animation: pulseDot 1.4s infinite;
}
@keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.85); }
}

/* Run ticker inside dark mockup */
.run-ticker {
    background: var(--surface-dark-elevated);
    padding: 10px 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--on-dark-soft);
    display: flex; justify-content: space-between;
    border-top: 1px solid #2a2825;
}
.run-ticker .progress { color: var(--accent-amber); }
.run-ticker .done { color: var(--accent-teal); }

/* ---------- Coral CTA band ---------- */
.cta-coral {
    background: var(--primary);
    color: var(--on-primary);
    border-radius: 12px;
    padding: 56px 48px;
    margin: 96px 0 24px;
}
.cta-coral h2 {
    font-family: 'Fraunces', serif;
    font-size: 36px;
    line-height: 1.15;
    letter-spacing: -0.5px;
    color: var(--on-primary) !important;
    margin: 0 0 12px;
    max-width: 640px;
}
.cta-coral p {
    color: rgba(255,255,255,0.85);
    font-size: 16px;
    margin: 0;
    max-width: 640px;
}
.cta-coral .cream-btn {
    background: var(--canvas);
    color: var(--ink);
    padding: 14px 24px;
    border-radius: 8px;
    font-weight: 500;
    font-size: 15px;
    text-align: center;
    display: inline-block;
}

/* ---------- Footer ---------- */
.footer {
    background: var(--surface-dark);
    color: var(--on-dark-soft);
    border-radius: 12px;
    padding: 48px;
    margin-top: 64px;
    display: grid;
    grid-template-columns: 1.5fr 1fr 1fr 1fr;
    gap: 48px;
}
.footer h4 {
    font-family: 'Inter', sans-serif !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: var(--on-dark) !important;
    margin: 0 0 16px !important;
}
.footer ul { list-style: none; padding: 0; margin: 0; }
.footer li {
    font-size: 14px;
    color: var(--on-dark-soft);
    margin-bottom: 10px;
    line-height: 1.5;
}
.footer a {
    color: var(--on-dark-soft);
    text-decoration: none;
    transition: color 150ms ease, border-color 150ms ease;
    border-bottom: 1px solid transparent;
    padding-bottom: 1px;
}
.footer a:hover {
    color: var(--primary);
    border-bottom-color: var(--primary);
}
.footer a:visited { color: var(--on-dark-soft); }
.footer a:visited:hover { color: var(--primary); }

.footer .ext::after {
    content: " ↗";
    font-size: 11px;
    color: var(--muted-soft);
    margin-left: 2px;
    opacity: 0.6;
}
.footer a:hover .ext::after,
.footer a.ext:hover::after { color: var(--primary); opacity: 1; }

.footer .brand-block .spike {
    background: var(--on-dark);
    width: 22px; height: 22px;
}
.footer .brand-block .wordmark {
    font-family: 'Inter', sans-serif;
    font-size: 18px; font-weight: 500;
    color: var(--on-dark);
}
.footer .brand-block p {
    font-size: 14px;
    line-height: 1.55;
    color: var(--on-dark-soft);
    margin-top: 16px;
    max-width: 280px;
}

@media (max-width: 900px) {
    .footer { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 600px) {
    .footer { grid-template-columns: 1fr; }
}

/* ---------- Inline elements ---------- */
.badge {
    display: inline-block;
    background: var(--surface-card);
    color: var(--ink);
    font-size: 12px; font-weight: 500;
    padding: 4px 12px;
    border-radius: 9999px;
    letter-spacing: 0;
    margin-bottom: 16px;
}
.badge-coral {
    background: var(--primary);
    color: var(--on-primary);
    text-transform: uppercase;
    letter-spacing: 1.5px;
}

/* Divider rule */
.rule {
    border: none;
    border-top: 1px solid var(--hairline);
    margin: 64px 0;
}

/* Plotly container override */
.js-plotly-plot, .plot-container { background: transparent !important; }

/* Selectbox restyling */
[data-baseweb="select"] {
    background: var(--canvas) !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# TOP NAV (functional)
# ============================================================
nav_left, nav_mid, nav_right = st.columns([2, 3, 1.2])

with nav_left:
    st.markdown("""
    <div style="display:flex; align-items:center; gap:10px; padding-top:14px;">
        <span class="spike"></span>
        <span style="font-size:16px; font-weight:500; color:var(--ink);">MCOPS</span>
        <span style="color:var(--muted-soft); font-weight:400; font-size:15px;">/ Monte Carlo Pricing</span>
    </div>
    """, unsafe_allow_html=True)

with nav_mid:
    st.markdown("""
    <div class="nav-links-wrap">
        <a href="#method" class="nav-link">Method</a>
        <a href="#valuation" class="nav-link">Valuation</a>
        <a href="#distribution" class="nav-link">Distribution</a>
        <a href="https://github.com/sameerkashayap/Monte-Carlo-Option-Pricing-Simulator"
           target="_blank" rel="noopener" class="nav-link nav-link-ext">Source</a>
    </div>
    """, unsafe_allow_html=True)

with nav_right:
    st.markdown('<div style="padding-top:8px;"></div>', unsafe_allow_html=True)
    st.button(
        "Run simulation",
        key="nav_run_btn",
        on_click=trigger_run,
        use_container_width=True,
    )

st.markdown('<hr style="border:none; border-top:1px solid var(--hairline); margin:8px 0 64px;">', unsafe_allow_html=True)


# ============================================================
# HERO
# ============================================================
st.markdown("""
<div class="hero">
    <div>
        <div class="badge">A computational essay on derivative pricing</div>
        <h1>Pricing the <em>unpriceable</em>, ten thousand futures at a time.</h1>
        <p class="lede">
            MCOPS simulates Geometric Brownian motion across thousands of risk-neutral paths,
            then collapses every outcome into a single fair value. Watch the futures unfold —
            line by line, second by second — then compare against the Black–Scholes closed form.
        </p>
    </div>
    <div class="hero-illustration">
        <svg viewBox="0 0 400 380" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:100%;">
            <defs>
                <linearGradient id="pathFade" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stop-color="#4a6741" stop-opacity="0"/>
                    <stop offset="100%" stop-color="#4a6741" stop-opacity="1"/>
                </linearGradient>
            </defs>
            <!-- horizontal grid -->
            <line x1="20" y1="80" x2="380" y2="80" stroke="#d8cfbf" stroke-width="1" stroke-dasharray="2,4"/>
            <line x1="20" y1="180" x2="380" y2="180" stroke="#d8cfbf" stroke-width="1" stroke-dasharray="2,4"/>
            <line x1="20" y1="280" x2="380" y2="280" stroke="#d8cfbf" stroke-width="1" stroke-dasharray="2,4"/>
            <!-- strike line -->
            <line x1="20" y1="180" x2="380" y2="180" stroke="#4a6741" stroke-width="1.5" stroke-dasharray="6,4"/>
            <text x="385" y="184" font-family="JetBrains Mono" font-size="10" fill="#4a6741">K</text>
            <!-- monte carlo paths -->
            <path d="M20,180 Q60,160 100,170 T180,140 T260,90 T340,60 T380,40" fill="none" stroke="#181715" stroke-width="1.2" opacity="0.7"/>
            <path d="M20,180 Q70,200 110,195 T190,210 T270,180 T380,160" fill="none" stroke="#3d3d3a" stroke-width="1" opacity="0.5"/>
            <path d="M20,180 Q60,150 100,165 T180,200 T260,250 T340,290 T380,310" fill="none" stroke="#3d3d3a" stroke-width="1" opacity="0.5"/>
            <path d="M20,180 Q80,170 120,175 T200,150 T280,130 T380,110" fill="none" stroke="#3d3d3a" stroke-width="1" opacity="0.4"/>
            <path d="M20,180 Q70,210 110,200 T190,250 T270,290 T380,320" fill="none" stroke="#3d3d3a" stroke-width="1" opacity="0.4"/>
            <path d="M20,180 Q60,165 100,168 T180,160 T260,150 T340,135 T380,128" fill="none" stroke="#4a6741" stroke-width="2" opacity="1"/>
            <!-- axes -->
            <line x1="20" y1="20" x2="20" y2="350" stroke="#141413" stroke-width="1.5"/>
            <line x1="20" y1="350" x2="380" y2="350" stroke="#141413" stroke-width="1.5"/>
            <text x="14" y="30" font-family="Fraunces" font-style="italic" font-size="14" fill="#141413" text-anchor="end">S</text>
            <text x="385" y="365" font-family="Fraunces" font-style="italic" font-size="14" fill="#141413">t</text>
            <!-- spike ornament -->
            <g transform="translate(345,40)">
                <path d="M0 -10 L1.5 -1.5 L10 0 L1.5 1.5 L0 10 L-1.5 1.5 L-10 0 L-1.5 -1.5 Z" fill="#4a6741"/>
            </g>
        </svg>
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR — CONTROL PANEL
# ============================================================
with st.sidebar:
    st.markdown("### Parameters")
    st.markdown('<p style="color:var(--muted); font-size:13px; margin-top:-4px; margin-bottom:24px;">Configure your contract, then run.</p>', unsafe_allow_html=True)

    st.markdown('<div style="font-size:12px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:var(--muted); margin:8px 0;">Contract</div>', unsafe_allow_html=True)
    S0 = st.number_input("Spot price S₀", value=100.0, step=1.0, min_value=1.0)
    K = st.number_input("Strike K", value=100.0, step=1.0, min_value=1.0)
    T = st.number_input("Maturity (years)", value=1.0, step=0.1, min_value=0.05)

    st.markdown('<div style="font-size:12px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:var(--muted); margin:24px 0 8px;">Market</div>', unsafe_allow_html=True)
    r = st.number_input("Risk-free rate r", value=0.05, step=0.005, format="%.4f")
    sigma = st.number_input("Volatility σ", value=0.20, step=0.01, format="%.4f", min_value=0.01)

    st.markdown('<div style="font-size:12px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:var(--muted); margin:24px 0 8px;">Simulation</div>', unsafe_allow_html=True)
    n_sims = st.slider("Paths", 500, 20000, 5000, step=500)
    n_steps = st.slider("Time steps", 50, 500, 252)
    option_type = st.selectbox(
        "Instrument",
        ["European Call", "European Put", "Asian Call", "Barrier Call (Up-and-Out)"],
    )
    barrier_level = None
    if "Barrier" in option_type:
        barrier_level = st.number_input("Barrier", value=float(S0 * 1.5), step=1.0)

    st.markdown('<div style="font-size:12px; font-weight:500; text-transform:uppercase; letter-spacing:1.5px; color:var(--muted); margin:24px 0 8px;">Animation</div>', unsafe_allow_html=True)
    animate = st.checkbox("Render paths progressively", value=True)
    speed = st.select_slider("Reveal speed", ["Slow", "Medium", "Fast"], value="Medium")

    st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
    st.button(
        "Run simulation",
        key="sidebar_run_btn",
        on_click=trigger_run,
        use_container_width=True,
    )


# ============================================================
# IDLE STATE — Editorial intro
# ============================================================
if not st.session_state.run_state:
    st.markdown('<hr class="rule" style="margin-top:0;">', unsafe_allow_html=True)
    st.markdown('<div id="method" class="eyebrow" style="scroll-margin-top: 80px;">The method, in three movements</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-head">Closed-form pricing breaks where reality begins. Monte Carlo persists.</h2>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("""
        <div class="feature-card">
            <span class="num">01</span>
            <h3>Geometric Brownian motion</h3>
            <p>Each path obeys <em>dS = rSdt + σSdW</em>. We sample thousands of futures, each a discrete walk through risk-neutral space — drift plus diffusion, compounded.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="feature-card">
            <span class="num">02</span>
            <h3>Discounted expectation</h3>
            <p>The fair value collapses every simulated outcome into one figure: <em>e<sup>−rT</sup>·E[payoff]</em>. The law of large numbers does the rest, with error proportional to σ/√n.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="feature-card">
            <span class="num">03</span>
            <h3>Beyond Black–Scholes</h3>
            <p>Where closed-form formulas have no answer — Asian averages, knock-out barriers, path dependency — the simulator simply runs. Set parameters, press run.</p>
        </div>
        """, unsafe_allow_html=True)

    # Coral CTA — idle state
    st.markdown("""
    <div class="cta-coral">
        <div>
            <h2>Configure on the left. Watch ten thousand futures unfold on the right.</h2>
            <p>Every parameter is live. Every path is real. The animation renders genuine simulated trajectories — never pre-baked frames.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="cream-cta">', unsafe_allow_html=True)
    cta_a, cta_b, cta_c = st.columns([2, 1.2, 2])
    with cta_b:
        st.button(
            "Run a simulation now  →",
            key="idle_cta_btn",
            on_click=trigger_run,
            use_container_width=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div style="height:32px;"></div>', unsafe_allow_html=True)

    # ============================================================
    # FOOTER (idle state)
    # ============================================================
    import datetime
    current_year = datetime.datetime.now().year

    footer_idle_html = """
    <div class="footer">
        <div class="brand-block">
            <div style="display:flex; align-items:center; gap:10px;">
                <span class="spike"></span>
                <span class="wordmark">MCOPS</span>
            </div>
            <p>An open-source Monte Carlo derivative pricer. Built with NumPy, Plotly, and Streamlit. Set in Fraunces and Inter.</p>
        </div>
        <div>
            <h4>Method</h4>
            <ul>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Geometric_Brownian_motion" target="_blank" rel="noopener">Geometric Brownian motion</a></li>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Antithetic_variates" target="_blank" rel="noopener">Antithetic variates</a></li>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Monte_Carlo_method" target="_blank" rel="noopener">Convergence diagnostics</a></li>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model" target="_blank" rel="noopener">Black-Scholes validation</a></li>
            </ul>
        </div>
        <div>
            <h4>Instruments</h4>
            <ul>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Option_style" target="_blank" rel="noopener">European calls and puts</a></li>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Asian_option" target="_blank" rel="noopener">Asian options</a></li>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Barrier_option" target="_blank" rel="noopener">Barrier options</a></li>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Exotic_option" target="_blank" rel="noopener">Path-dependent payoffs</a></li>
            </ul>
        </div>
        <div>
            <h4>Resources</h4>
            <ul>
                <li><a class="ext" href="https://github.com/sameerkashayap/Monte-Carlo-Option-Pricing-Simulator" target="_blank" rel="noopener">Source code</a></li>
                <li><a class="ext" href="https://github.com/sameerkashayap/Monte-Carlo-Option-Pricing-Simulator#readme" target="_blank" rel="noopener">Documentation</a></li>
                <li><a class="ext" href="https://en.wikipedia.org/wiki/Monte_Carlo_methods_for_option_pricing" target="_blank" rel="noopener">Mathematical reference</a></li>
                <li><a class="ext" href="https://opensource.org/license/mit" target="_blank" rel="noopener">License - MIT</a></li>
            </ul>
        </div>
    </div>
    """

    st.markdown(footer_idle_html, unsafe_allow_html=True)

    st.markdown(
        f'<div style="text-align:center; padding:24px 0 8px; color:var(--muted-soft); font-size:12px;">'
        f'© {current_year} MCOPS · An open-source Monte Carlo derivative pricer'
        f'</div>',
        unsafe_allow_html=True
    )
    st.stop()


# ============================================================
# SIMULATION
# ============================================================
pricer = MonteCarloOptionPricer(S0, K, T, r, sigma, n_sims, n_steps)
paths = pricer.simulate_paths(seed=42)

st.markdown('<hr class="rule" style="margin-top:0;">', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">Live render</div>', unsafe_allow_html=True)
st.markdown(f'<h2 class="section-head">{n_sims:,} simulated paths under <em style="font-style:italic;">dS = rSdt + σSdW</em>.</h2>', unsafe_allow_html=True)

# Open mockup card
st.markdown("""
<div class="mockup-card">
    <div class="mockup-header">
        <span class="mockup-dot"></span><span class="mockup-dot"></span><span class="mockup-dot"></span>
        <span class="mockup-title">geometric_brownian_motion.py — running</span>
        <span class="mockup-status"><span class="pulse"></span>SIMULATING</span>
    </div>
""", unsafe_allow_html=True)

chart_slot = st.empty()
ticker_slot = st.empty()

# Plotly base layout — dark navy product surface
def base_layout():
    return dict(
        paper_bgcolor="#181715",
        plot_bgcolor="#181715",
        font=dict(family="JetBrains Mono, monospace", color="#a09d96", size=11),
        margin=dict(l=64, r=32, t=24, b=56),
        height=480,
        xaxis=dict(
            gridcolor="#252320", zerolinecolor="#252320",
            title=dict(text="TIME STEP", font=dict(size=10, color="#6c6a64")),
            tickfont=dict(size=10), showline=True, linecolor="#3a3835", linewidth=1,
        ),
        yaxis=dict(
            gridcolor="#252320", zerolinecolor="#252320",
            title=dict(text="UNDERLYING PRICE", font=dict(size=10, color="#6c6a64")),
            tickfont=dict(size=10), showline=True, linecolor="#3a3835", linewidth=1,
        ),
        showlegend=False,
    )

x_axis = np.arange(n_steps + 1)
display_n = min(150, n_sims)
y_min, y_max = paths.min() * 0.95, paths.max() * 1.05

speed_map = {"Slow": (30, 0.05), "Medium": (60, 0.025), "Fast": (120, 0.012)}
n_frames, delay = speed_map[speed]
step_per_frame = max(1, (n_steps + 1) // n_frames)

# Choose a "hero" median path for emphasis
median_idx = np.argsort(paths[:, -1])[len(paths) // 2]
median_path = paths[median_idx]

if animate:
    fig = go.Figure(layout=base_layout())
    # Strike line
    fig.add_hline(
        y=K, line=dict(color="#4a6741", width=1.2, dash="dot"),
        annotation_text=f"  K = {K:g}", annotation_position="top right",
        annotation_font=dict(color="#4a6741", family="JetBrains Mono", size=11),
    )
    # Empty traces, one per displayed path
    for i in range(display_n):
        fig.add_trace(go.Scatter(
            x=[], y=[], mode="lines",
            line=dict(color="rgba(250,249,245,0.18)", width=0.7),
            hoverinfo="skip",
        ))
    # Hero median path on top
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="lines",
        line=dict(color="#e8a55a", width=2),
        hoverinfo="skip",
    ))
    fig.update_xaxes(range=[0, n_steps])
    fig.update_yaxes(range=[y_min, y_max])

    frames = list(range(step_per_frame, n_steps + 2, step_per_frame))
    if frames[-1] < n_steps + 1:
        frames.append(n_steps + 1)

    for frame_end in frames:
        for i in range(display_n):
            fig.data[i].x = x_axis[:frame_end]
            fig.data[i].y = paths[i, :frame_end]
        fig.data[-1].x = x_axis[:frame_end]
        fig.data[-1].y = median_path[:frame_end]

        pct = int(100 * frame_end / (n_steps + 1))
        ticker_slot.markdown(f"""
        <div class="run-ticker">
            <span>step {frame_end:03d} / {n_steps + 1} &nbsp;·&nbsp; {display_n} of {n_sims:,} paths drawn</span>
            <span class="progress">[{pct:03d}%] σ/√n convergence active</span>
        </div>
        </div>
        """, unsafe_allow_html=True)

        chart_slot.plotly_chart(fig, use_container_width=True, key=f"sim_{frame_end}", config={"displayModeBar": False})
        time.sleep(delay)

    ticker_slot.markdown(f"""
    <div class="run-ticker">
        <span>render complete &nbsp;·&nbsp; {n_sims:,} paths simulated, {display_n} drawn</span>
        <span class="done">[100%] ready</span>
    </div>
    </div>
    """, unsafe_allow_html=True)
else:
    fig = go.Figure(layout=base_layout())
    for i in range(display_n):
        fig.add_trace(go.Scatter(
            x=x_axis, y=paths[i], mode="lines",
            line=dict(color="rgba(250,249,245,0.18)", width=0.7),
            hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter(
        x=x_axis, y=median_path, mode="lines",
        line=dict(color="#e8a55a", width=2), hoverinfo="skip",
    ))
    fig.add_hline(
        y=K, line=dict(color="#4a6741", width=1.2, dash="dot"),
        annotation_text=f"  K = {K:g}", annotation_position="top right",
        annotation_font=dict(color="#4a6741", family="JetBrains Mono", size=11),
    )
    fig.update_xaxes(range=[0, n_steps])
    fig.update_yaxes(range=[y_min, y_max])
    chart_slot.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    ticker_slot.markdown(f"""
    <div class="run-ticker">
        <span>static render &nbsp;·&nbsp; {n_sims:,} paths simulated, {display_n} drawn</span>
        <span class="done">[100%] ready</span>
    </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PRICING + GREEKS
# ============================================================
if option_type == "European Call":
    price, se = pricer.price_european_call()
    bs = black_scholes(S0, K, T, r, sigma, "call")
    greeks = compute_greeks(S0, K, T, r, sigma, "call")
elif option_type == "European Put":
    price, se = pricer.price_european_put()
    bs = black_scholes(S0, K, T, r, sigma, "put")
    greeks = compute_greeks(S0, K, T, r, sigma, "put")
elif option_type == "Asian Call":
    price = pricer.price_asian_call()
    se = None; bs = None; greeks = None
else:
    price = pricer.price_barrier_call(barrier_level if barrier_level else S0 * 1.5)
    se = None; bs = None; greeks = None

# Valuation section
st.markdown('<div style="height:64px;"></div>', unsafe_allow_html=True)
st.markdown('<div id="valuation" class="eyebrow" style="scroll-margin-top: 80px;">Valuation</div>', unsafe_allow_html=True)
st.markdown(f'<h2 class="section-head">A single number, distilled from {n_sims:,} simulated futures.</h2>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4, gap="small")
with m1:
    st.markdown(f"""
    <div class="metric featured">
        <div class="label">Monte Carlo price</div>
        <div class="value" style="color:var(--primary);">{price:,.4f}</div>
        <div class="sub">USD per contract</div>
    </div>
    """, unsafe_allow_html=True)
with m2:
    bs_str = f"{bs:,.4f}" if bs is not None else "—"
    bs_sub = "closed-form benchmark" if bs is not None else "no closed form"
    st.markdown(f"""
    <div class="metric">
        <div class="label">Black–Scholes</div>
        <div class="value">{bs_str}</div>
        <div class="sub">{bs_sub}</div>
    </div>
    """, unsafe_allow_html=True)
with m3:
    if bs is not None:
        diff_val = abs(price - bs)
        diff_str = f"{diff_val:,.4f}"
        diff_sub = f"{(diff_val/bs*100):.2f}% relative"
    else:
        diff_str = "—"; diff_sub = "n/a"
    st.markdown(f"""
    <div class="metric">
        <div class="label">Absolute error</div>
        <div class="value">{diff_str}</div>
        <div class="sub">{diff_sub}</div>
    </div>
    """, unsafe_allow_html=True)
with m4:
    se_str = f"{se:,.4f}" if se is not None else "—"
    st.markdown(f"""
    <div class="metric">
        <div class="label">Standard error</div>
        <div class="value">{se_str}</div>
        <div class="sub">σ / √n</div>
    </div>
    """, unsafe_allow_html=True)

# Greeks (only for European)
if greeks is not None:
    st.markdown('<div style="height:48px;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Sensitivities — the Greeks</div>', unsafe_allow_html=True)
    g1, g2, g3, g4, g5 = st.columns(5, gap="small")
    for col, (name, val, sub) in zip(
        [g1, g2, g3, g4, g5],
        [
            ("Delta (Δ)", greeks["delta"], "∂V/∂S"),
            ("Gamma (Γ)", greeks["gamma"], "∂²V/∂S²"),
            ("Vega (ν)", greeks["vega"], "∂V/∂σ"),
            ("Theta (Θ)", greeks["theta"], "∂V/∂t"),
            ("Rho (ρ)", greeks["rho"], "∂V/∂r"),
        ],
    ):
        with col:
            st.markdown(f"""
            <div class="metric">
                <div class="label">{name}</div>
                <div class="value" style="font-size:32px;">{val:,.4f}</div>
                <div class="sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)


# ============================================================
# DISTRIBUTION + CONVERGENCE
# ============================================================
st.markdown('<div style="height:64px;"></div>', unsafe_allow_html=True)
col_left, col_right = st.columns([1, 1], gap="medium")

with col_left:
    st.markdown('<div id="distribution" class="eyebrow" style="scroll-margin-top: 80px;">Distribution at maturity</div>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-family:Fraunces,serif; font-size:28px; letter-spacing:-0.3px; margin:0 0 24px;">Where the futures land — <em style="font-style:italic;">S(T)</em>.</h3>', unsafe_allow_html=True)

    terminal = paths[:, -1]
    hist = go.Figure(layout=base_layout())
    hist.update_layout(height=360, bargap=0.04)
    hist.add_trace(go.Histogram(
        x=terminal, nbinsx=70,
        marker=dict(color="#4a6741", line=dict(color="#181715", width=1)),
        opacity=0.95,
    ))
    hist.add_vline(
        x=K, line=dict(color="#faf9f5", width=1.2, dash="dash"),
        annotation_text=f"K={K:g}", annotation_position="top",
        annotation_font=dict(color="#faf9f5", family="JetBrains Mono", size=10),
    )
    hist.add_vline(
        x=float(np.mean(terminal)), line=dict(color="#5db8a6", width=1.2, dash="dot"),
        annotation_text=f"E[S]={np.mean(terminal):.2f}", annotation_position="bottom",
        annotation_font=dict(color="#5db8a6", family="JetBrains Mono", size=10),
    )
    st.plotly_chart(hist, use_container_width=True, config={"displayModeBar": False})

with col_right:
    st.markdown('<div class="eyebrow">Convergence diagnostic</div>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-family:Fraunces,serif; font-size:28px; letter-spacing:-0.3px; margin:0 0 24px;">The estimate settles as <em style="font-style:italic;">N→∞</em>.</h3>', unsafe_allow_html=True)

    # Running mean of payoff
    if option_type == "European Call":
        payoffs = np.maximum(paths[:, -1] - K, 0)
    elif option_type == "European Put":
        payoffs = np.maximum(K - paths[:, -1], 0)
    elif option_type == "Asian Call":
        payoffs = np.maximum(paths.mean(axis=1) - K, 0)
    else:
        bl = barrier_level if barrier_level else S0 * 1.5
        valid = np.max(paths, axis=1) < bl
        payoffs = np.where(valid, np.maximum(paths[:, -1] - K, 0), 0)
    discounted = payoffs * np.exp(-r * T)
    running_mean = np.cumsum(discounted) / np.arange(1, len(discounted) + 1)
    running_se = np.array([
        discounted[: i + 1].std() / np.sqrt(i + 1) for i in range(0, len(discounted), max(1, len(discounted) // 200))
    ])
    sample_idx = np.arange(0, len(discounted), max(1, len(discounted) // 200))

    conv = go.Figure(layout=base_layout())
    conv.update_layout(height=360)
    # Confidence band (running_mean ± 1.96 SE)
    upper = running_mean[sample_idx] + 1.96 * running_se
    lower = running_mean[sample_idx] - 1.96 * running_se
    conv.add_trace(go.Scatter(
        x=np.concatenate([sample_idx, sample_idx[::-1]]),
        y=np.concatenate([upper, lower[::-1]]),
        fill="toself", fillcolor="rgba(74,103,65,0.18)",
        line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
    ))
    conv.add_trace(go.Scatter(
        x=np.arange(len(running_mean)), y=running_mean,
        mode="lines", line=dict(color="#4a6741", width=1.8), hoverinfo="skip",
    ))
    if bs is not None:
        conv.add_hline(
            y=bs, line=dict(color="#5db8a6", width=1.2, dash="dot"),
            annotation_text=f"BS = {bs:.4f}", annotation_position="top right",
            annotation_font=dict(color="#5db8a6", family="JetBrains Mono", size=10),
        )
    conv.update_xaxes(title=dict(text="N (PATHS)", font=dict(size=10, color="#6c6a64")))
    conv.update_yaxes(title=dict(text="ESTIMATED PRICE", font=dict(size=10, color="#6c6a64")))
    st.plotly_chart(conv, use_container_width=True, config={"displayModeBar": False})

# ============================================================
# CORAL CTA + FOOTER
# ============================================================
st.markdown("""
<div class="cta-coral">
    <h2>Try a different instrument. Watch the futures redraw themselves.</h2>
    <p>Adjust volatility, maturity, or strike on the left panel. Every change re-renders ten thousand fresh paths in real time.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="cream-cta">', unsafe_allow_html=True)
reset_a, reset_b, reset_c = st.columns([2, 1.4, 2])
with reset_b:
    st.button(
        "Reconfigure parameters  →",
        key="reset_cta_btn",
        on_click=reset_run,
        use_container_width=True,
    )
st.markdown('</div>', unsafe_allow_html=True)
st.markdown('<div style="height:32px;"></div>', unsafe_allow_html=True)

st.markdown(f"""
<div class="footer">
    <div class="brand-block">
        <div style="display:flex; align-items:center; gap:10px;">
            <span class="spike"></span>
            <span class="wordmark">MCOPS</span>
        </div>
        <p>An open-source Monte Carlo derivative pricer. Built with NumPy, Plotly, and Streamlit. Set in Fraunces &amp; Inter.</p>
    </div>

    <div>
        <h4>Method</h4>
        <ul>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Geometric_Brownian_motion" target="_blank" rel="noopener">Geometric Brownian motion</a></li>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Antithetic_variates" target="_blank" rel="noopener">Antithetic variates</a></li>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Monte_Carlo_method#Errors_and_convergence" target="_blank" rel="noopener">Convergence diagnostics</a></li>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model" target="_blank" rel="noopener">Black–Scholes validation</a></li>
        </ul>
    </div>

    <div>
        <h4>Instruments</h4>
        <ul>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Option_style#American_and_European_options" target="_blank" rel="noopener">European calls &amp; puts</a></li>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Asian_option" target="_blank" rel="noopener">Asian options</a></li>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Barrier_option" target="_blank" rel="noopener">Barrier options</a></li>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Exotic_option" target="_blank" rel="noopener">Path-dependent payoffs</a></li>
        </ul>
    </div>

    <div>
        <h4>Resources</h4>
        <ul>
            <li><a class="ext" href="https://github.com/sameerkashayap/Monte-Carlo-Option-Pricing-Simulator" target="_blank" rel="noopener">Source code</a></li>
            <li><a class="ext" href="https://github.com/sameerkashayap/Monte-Carlo-Option-Pricing-Simulator#readme" target="_blank" rel="noopener">Documentation</a></li>
            <li><a class="ext" href="https://en.wikipedia.org/wiki/Monte_Carlo_methods_for_option_pricing" target="_blank" rel="noopener">Mathematical reference</a></li>
            <li><a class="ext" href="https://opensource.org/license/mit" target="_blank" rel="noopener">License — MIT</a></li>
        </ul>
    </div>
</div>
<div style="text-align:center; padding:24px 0 8px; color:var(--muted-soft); font-size:12px;">
    © {time.strftime('%Y')} MCOPS · Rendered live with {n_sims:,} Monte Carlo simulations
</div>
""", unsafe_allow_html=True)