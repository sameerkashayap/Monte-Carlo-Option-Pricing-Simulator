import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np

def plot_price_paths(paths, T, n_steps, K, n_show=100):
    """Plot sample price paths using Plotly."""
    fig = go.Figure()
    t_steps = np.linspace(0, T, n_steps + 1)
    n_sims = paths.shape[0]
    n_show = min(n_show, n_sims)
    
    for i in range(n_show):
        fig.add_trace(go.Scatter(x=t_steps, y=paths[i], mode='lines', 
                               line=dict(width=1), opacity=0.3, showlegend=False))
    
    fig.add_hline(y=K, line_dash="dash", line_color="red", annotation_text=f"Strike K={K}")
    fig.update_layout(xaxis_title="Time (Years)", yaxis_title="Stock Price", height=400)
    return fig

def plot_terminal_distribution(S_T, K):
    """Plot the distribution of terminal prices using Matplotlib."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.hist(S_T, bins=80, color='steelblue', edgecolor='black', alpha=0.7)
    ax.axvline(K, color='red', linestyle='--', label=f'Strike K={K}')
    ax.set_xlabel("Price at Maturity (S_T)")
    ax.set_ylabel("Frequency")
    ax.legend()
    return fig

def plot_convergence(n_sims, discounted_means, bs_val=None):
    """Plot the convergence of the MC estimate."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(1, n_sims + 1), y=discounted_means, name="MC Estimate"))
    if bs_val:
        fig.add_hline(y=bs_val, line_dash="dash", line_color="green", name="Black-Scholes")
    fig.update_layout(xaxis_title="Number of Simulations", yaxis_title="Price Estimate", height=400)
    return fig
