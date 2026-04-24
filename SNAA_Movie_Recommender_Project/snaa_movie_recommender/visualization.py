"""
visualization.py — Network Visualizations & Analysis Plots
SNAA Project — LNMIIT Jaipur
Covers CO-1 (graph viz), CO-2 (metrics), CO-4 (community)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import networkx as nx
import pandas as pd
import numpy as np
from collections import Counter


# ──────────────────────────────────────────────
# Palette
# ──────────────────────────────────────────────
PALETTE = [
    '#E63946', '#457B9D', '#2A9D8F', '#E9C46A', '#F4A261',
    '#264653', '#A8DADC', '#606C38', '#DDA15E', '#BC6C25',
    '#7209B7', '#3A86FF', '#FB5607', '#8338EC', '#FF006E',
]
BG   = '#0D1117'
TEXT = '#E6EDF3'
GRID = '#21262D'


def _style():
    plt.rcParams.update({
        'figure.facecolor':  BG,
        'axes.facecolor':    BG,
        'axes.edgecolor':    GRID,
        'axes.labelcolor':   TEXT,
        'xtick.color':       TEXT,
        'ytick.color':       TEXT,
        'text.color':        TEXT,
        'grid.color':        GRID,
        'grid.alpha':        0.4,
        'font.family':       'monospace',
    })


# ──────────────────────────────────────────────
# 1. Movie Similarity Subgraph
# ──────────────────────────────────────────────
def plot_movie_network(G: nx.Graph, metrics: pd.DataFrame,
                       community_map: dict, movies_df: pd.DataFrame,
                       n_nodes: int = 60, save_path: str = None):
    """
    Draw the movie-movie similarity network colored by community.
    Node size ∝ PageRank. Edge width ∝ similarity weight.
    CO-1, CO-2, CO-4
    """
    _style()

    # Sample top-n by pagerank
    top_nodes = (
        metrics['pagerank']
        .nlargest(n_nodes)
        .index.tolist()
    )
    sub = G.subgraph([n for n in top_nodes if n in G]).copy()

    # Layout
    pos = nx.spring_layout(sub, seed=7, k=0.5, weight='weight')

    # Colors by community
    communities = [community_map.get(n, 0) for n in sub.nodes()]
    node_colors = [PALETTE[c % len(PALETTE)] for c in communities]

    # Size by pagerank
    node_sizes = [
        300 + 3000 * float(metrics.loc[n, 'pagerank'])
        if n in metrics.index else 200
        for n in sub.nodes()
    ]

    # Edge widths
    edge_weights = [sub[u][v].get('weight', 0.1) for u, v in sub.edges()]
    max_w = max(edge_weights) if edge_weights else 1
    edge_widths = [0.3 + 2.5 * (w / max_w) for w in edge_weights]

    fig, ax = plt.subplots(figsize=(14, 10), facecolor=BG)
    ax.set_facecolor(BG)

    nx.draw_networkx_edges(
        sub, pos, ax=ax,
        width=edge_widths,
        alpha=0.35,
        edge_color='#8B949E'
    )
    nx.draw_networkx_nodes(
        sub, pos, ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        alpha=0.92,
        linewidths=0.5,
        edgecolors='white'
    )

    # Labels for top-10 by pagerank
    top10 = metrics['pagerank'].nlargest(10).index.tolist()
    label_nodes = {n: n for n in sub.nodes() if n in top10}
    nx.draw_networkx_labels(
        sub, pos, labels=label_nodes, ax=ax,
        font_size=7, font_color='white', font_weight='bold'
    )

    # Community legend
    unique_c = sorted(set(communities))
    patches = [mpatches.Patch(color=PALETTE[c % len(PALETTE)], label=f'Community {c}')
               for c in unique_c[:8]]
    ax.legend(handles=patches, loc='lower left', fontsize=8,
              facecolor='#161B22', edgecolor=GRID, labelcolor=TEXT)

    ax.set_title(f'Movie Similarity Network — Top {n_nodes} by PageRank\n'
                 f'(Node size = PageRank | Color = Community | Edge = Similarity)',
                 fontsize=13, color=TEXT, pad=15)
    ax.axis('off')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=BG)
        print(f"[Viz] Saved: {save_path}")
    plt.close()


# ──────────────────────────────────────────────
# 2. Centrality Dashboard
# ──────────────────────────────────────────────
def plot_centrality_dashboard(metrics: pd.DataFrame, save_path: str = None):
    """
    4-panel centrality analysis dashboard.
    CO-2: Degree, PageRank, Betweenness, Influence Score distribution
    """
    _style()
    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    panels = [
        ('pagerank',     'PageRank Distribution',    PALETTE[0]),
        ('betweenness',  'Betweenness Centrality',   PALETTE[1]),
        ('closeness',    'Closeness Centrality',      PALETTE[2]),
        ('influence_score', 'Hybrid Influence Score', PALETTE[4]),
    ]

    for idx, (col, title, color) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        data = metrics[col].dropna()

        ax.hist(data, bins=40, color=color, alpha=0.8, edgecolor='none')
        ax.axvline(data.mean(),  color='white', lw=1.5, ls='--', label=f'Mean={data.mean():.4f}')
        ax.axvline(data.median(), color=PALETTE[8], lw=1.5, ls=':', label=f'Median={data.median():.4f}')

        ax.set_title(title, fontsize=11, color=TEXT, pad=8)
        ax.set_xlabel('Value', fontsize=9)
        ax.set_ylabel('Count', fontsize=9)
        ax.legend(fontsize=8, facecolor='#161B22', edgecolor=GRID, labelcolor=TEXT)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Network Centrality Metrics — SNAA Movie Network\n(CO-2: Classical Network Measures)',
                 fontsize=14, color=TEXT, y=1.01)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=BG)
        print(f"[Viz] Saved: {save_path}")
    plt.close()


# ──────────────────────────────────────────────
# 3. Community Size & Genre Distribution
# ──────────────────────────────────────────────
def plot_community_analysis(community_map: dict, movies_df: pd.DataFrame,
                             genre_dict: dict, save_path: str = None):
    """
    Shows community sizes and top genres per community.
    CO-4: Community structures
    """
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)

    # Community size bar
    comm_sizes = Counter(community_map.values())
    comms = sorted(comm_sizes.keys())[:15]
    sizes = [comm_sizes[c] for c in comms]
    colors = [PALETTE[c % len(PALETTE)] for c in comms]

    axes[0].bar([f'C{c}' for c in comms], sizes, color=colors, alpha=0.85, edgecolor='none')
    axes[0].set_title('Community Sizes\n(Greedy Modularity Detection)', fontsize=11, color=TEXT)
    axes[0].set_xlabel('Community ID', fontsize=9)
    axes[0].set_ylabel('Number of Movies', fontsize=9)
    axes[0].grid(True, axis='y', alpha=0.3)

    # Genre frequency across entire network
    all_genres = []
    for genres in genre_dict.values():
        all_genres.extend(genres)
    genre_counts = Counter(all_genres).most_common(12)
    g_names = [g[0] for g in genre_counts]
    g_vals  = [g[1] for g in genre_counts]

    axes[1].barh(g_names[::-1], g_vals[::-1],
                 color=PALETTE[1], alpha=0.85, edgecolor='none')
    axes[1].set_title('Top Genres in Network\n(Content Distribution)', fontsize=11, color=TEXT)
    axes[1].set_xlabel('Movie Count', fontsize=9)
    axes[1].grid(True, axis='x', alpha=0.3)

    for ax in axes:
        ax.set_facecolor(BG)
        ax.tick_params(colors=TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)

    fig.suptitle('Community Detection Analysis — CO-4', fontsize=13, color=TEXT)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=BG)
        print(f"[Viz] Saved: {save_path}")
    plt.close()


# ──────────────────────────────────────────────
# 4. Degree Distribution (Power-law check)
# ──────────────────────────────────────────────
def plot_degree_distribution(G: nx.Graph, save_path: str = None):
    """
    Log-log degree distribution — checks scale-free property.
    CO-1: Key Network Properties (Scale-free)
    CO-2: Degree Distributions
    """
    _style()
    degrees = [d for _, d in G.degree()]
    degree_count = Counter(degrees)
    deg_sorted = sorted(degree_count.keys())
    freq = [degree_count[d] for d in deg_sorted]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)

    # Linear
    axes[0].bar(deg_sorted, freq, color=PALETTE[0], alpha=0.8, edgecolor='none')
    axes[0].set_title('Degree Distribution (Linear)', fontsize=11, color=TEXT)
    axes[0].set_xlabel('Degree k', fontsize=9)
    axes[0].set_ylabel('P(k)', fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Log-log
    axes[1].scatter(deg_sorted, freq, color=PALETTE[2], alpha=0.7, s=20)
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].set_title('Degree Distribution (Log-Log)\nLinear trend → Scale-Free property', fontsize=11, color=TEXT)
    axes[1].set_xlabel('log(k)', fontsize=9)
    axes[1].set_ylabel('log P(k)', fontsize=9)
    axes[1].grid(True, alpha=0.3, which='both')

    for ax in axes:
        ax.set_facecolor(BG)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)

    fig.suptitle('Degree Distribution — CO-1 & CO-2\n(Scale-Free Network Property Check)',
                 fontsize=13, color=TEXT)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=BG)
        print(f"[Viz] Saved: {save_path}")
    plt.close()


# ──────────────────────────────────────────────
# 5. Recommendation Score Breakdown
# ──────────────────────────────────────────────
def plot_recommendation_breakdown(recommendations: pd.DataFrame,
                                   seed_title: str = "Seed Movie",
                                   save_path: str = None):
    """
    Stacked bar showing the hybrid score components for top recommendations.
    CO-2, CO-4
    """
    _style()
    if recommendations.empty:
        print("[Viz] No recommendations to plot.")
        return

    rec = recommendations.head(10).copy()
    labels = [t[:25] + '…' if len(t) > 25 else t for t in rec['title']]

    fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG)

    x = np.arange(len(rec))
    w = 0.6
    b1 = ax.bar(x, rec['similarity'],   w, label='Graph Similarity',  color=PALETTE[0], alpha=0.9)
    b2 = ax.bar(x, rec['influence'],    w, bottom=rec['similarity'],   label='Network Influence', color=PALETTE[1], alpha=0.9)
    b3 = ax.bar(x, rec['genre_overlap'], w,
                bottom=rec['similarity'] + rec['influence'],
                label='Genre Overlap', color=PALETTE[2], alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=8)
    ax.set_ylabel('Score Components', fontsize=10)
    ax.set_title(f'Recommendation Score Breakdown for: "{seed_title}"\n(Hybrid: Similarity + Influence + Genre)',
                 fontsize=12, color=TEXT)
    ax.legend(fontsize=9, facecolor='#161B22', edgecolor=GRID, labelcolor=TEXT)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_facecolor(BG)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=BG)
        print(f"[Viz] Saved: {save_path}")
    plt.close()
