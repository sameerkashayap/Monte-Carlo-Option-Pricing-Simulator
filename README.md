# MCOPS — Monte Carlo Option Pricing Simulator

A computational essay on derivative pricing. Simulates Geometric Brownian Motion across
thousands of risk-neutral paths and prices European, Asian, and Barrier options — with
live progressive path rendering and Black–Scholes validation.

## Live Demo
[mcops.streamlit.app](https://your-deployment-url.streamlit.app)

## Features

- **Progressive path rendering** — watch ten thousand simulated futures unfold step by step
- **European calls and puts** — validated against the closed-form Black–Scholes solution
- **Path-dependent options** — Asian (arithmetic average) and Barrier (up-and-out)
- **The Greeks** — Delta, Gamma, Vega, Theta, Rho computed in closed form
- **Convergence diagnostics** — running mean with 95% confidence bands as N grows
- **Terminal distribution** — empirical density of S(T) with strike and expected-value markers

## Mathematics

Stock prices evolve under risk-neutral Geometric Brownian Motion:

```
S(t+dt) = S(t) · exp((r − σ²/2) dt + σ √dt · Z),  Z ~ N(0,1)
```

The fair value of an option equals the discounted expected payoff:

```
V₀ = e^(−rT) · E[payoff(S_T)]
```

Monte Carlo estimates this expectation with error proportional to σ/√n.

## Local Setup

```bash
git clone https://github.com/YOUR_USERNAME/Monte-Carlo-Option-Pricing-Simulator.git
cd Monte-Carlo-Option-Pricing-Simulator
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Project Structure

```
.
├── app.py                  Streamlit interface, animation, layout
├── monte_carlo.py          GBM simulation engine, payoff functions
├── black_scholes.py        Closed-form pricing and Greeks
├── requirements.txt
├── .streamlit/
│   └── config.toml         Theme configuration
└── README.md
```

## Tech Stack

Python · NumPy · SciPy · Plotly · Streamlit

Set in Fraunces (display) and Inter (body) with JetBrains Mono for numerics.

## License

MIT