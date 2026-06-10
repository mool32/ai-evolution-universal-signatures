"""
Analysis of Distribution of Fitness Effects (DFE) in AI architectures
vs biological mutations.

Pilot study: ~50 ablation experiments from ~20 landmark papers.
Comparison with Eyre-Walker & Keightley (2007) biological DFE.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load AI ablation data ──────────────────────────────────────────

def load_ablation_data(path):
    """Load and clean ablation data from CSV."""
    df = pd.read_csv(path, comment='#', skipinitialspace=True)
    df.columns = df.columns.str.strip()
    # Use delta_relative as the fitness effect (normalized)
    df['fitness_effect'] = df['delta_relative'].astype(float)
    return df

# ── 2. Biological DFE reference ──────────────────────────────────────
# From Eyre-Walker & Keightley (2007), Kimura (1983), and others:
#
# Key parameters from literature:
# - Deleterious mutations: displaced gamma distribution
#   shape (beta) ~ 0.2-0.4, mean s ~ -0.01 to -0.1
# - Beneficial mutations: exponential with mean ~ 0.01
# - Fraction neutral: ~25-35% (|s| < 1/2Ne, Ne ~ 10^4)
# - Fraction deleterious: ~60-70%
# - Fraction beneficial: ~1-5%

def generate_bio_dfe(n=10000, seed=42):
    """
    Generate synthetic biological DFE based on published parameters.

    Follows Eyre-Walker & Keightley (2007):
    - Deleterious: reflected gamma (shape=0.3, scale=0.05)
    - Neutral: uniform near zero
    - Beneficial: exponential (scale=0.01)
    - Proportions: ~65% deleterious, ~30% neutral, ~5% beneficial
    """
    rng = np.random.default_rng(seed)

    n_del = int(0.65 * n)
    n_neu = int(0.30 * n)
    n_ben = n - n_del - n_neu

    # Deleterious: -gamma(shape=0.3, scale=0.05)
    deleterious = -rng.gamma(shape=0.3, scale=0.05, size=n_del)

    # Neutral: very small effects
    neutral = rng.normal(0, 0.001, size=n_neu)

    # Beneficial: exponential(scale=0.01)
    beneficial = rng.exponential(scale=0.01, size=n_ben)

    return np.concatenate([deleterious, neutral, beneficial])


# ── 3. Distribution fitting ──────────────────────────────────────────

def fit_distributions(data, label=""):
    """Fit several distributions and compare via AIC/BIC."""
    results = {}

    # Normal
    mu, sigma = stats.norm.fit(data)
    ll = np.sum(stats.norm.logpdf(data, mu, sigma))
    k = 2
    n = len(data)
    results['Normal'] = {
        'params': (mu, sigma),
        'loglik': ll,
        'AIC': 2*k - 2*ll,
        'BIC': k*np.log(n) - 2*ll
    }

    # Laplace (heavy tails)
    loc, scale = stats.laplace.fit(data)
    ll = np.sum(stats.laplace.logpdf(data, loc, scale))
    k = 2
    results['Laplace'] = {
        'params': (loc, scale),
        'loglik': ll,
        'AIC': 2*k - 2*ll,
        'BIC': k*np.log(n) - 2*ll
    }

    # Student's t (captures heavy tails + peaked center)
    df_t, loc_t, scale_t = stats.t.fit(data)
    ll = np.sum(stats.t.logpdf(data, df_t, loc_t, scale_t))
    k = 3
    results["Student's t"] = {
        'params': (df_t, loc_t, scale_t),
        'loglik': ll,
        'AIC': 2*k - 2*ll,
        'BIC': k*np.log(n) - 2*ll
    }

    # Skew normal (captures asymmetry)
    try:
        a, loc_sn, scale_sn = stats.skewnorm.fit(data)
        ll = np.sum(stats.skewnorm.logpdf(data, a, loc_sn, scale_sn))
        k = 3
        results['Skew Normal'] = {
            'params': (a, loc_sn, scale_sn),
            'loglik': ll,
            'AIC': 2*k - 2*ll,
            'BIC': k*np.log(n) - 2*ll
        }
    except:
        pass

    print(f"\n{'='*60}")
    print(f"Distribution fits for: {label}")
    print(f"{'='*60}")
    print(f"{'Distribution':<15} {'AIC':>10} {'BIC':>10} {'LogLik':>10}")
    print(f"{'-'*45}")
    for name, r in sorted(results.items(), key=lambda x: x[1]['AIC']):
        print(f"{name:<15} {r['AIC']:>10.2f} {r['BIC']:>10.2f} {r['loglik']:>10.2f}")

    return results


# ── 4. Key statistics ────────────────────────────────────────────────

def compute_dfe_statistics(data, label="", neutral_threshold=0.01):
    """Compute key DFE statistics for comparison with biology."""
    total = len(data)

    neutral = np.sum(np.abs(data) < neutral_threshold)
    deleterious = np.sum(data < -neutral_threshold)
    beneficial = np.sum(data > neutral_threshold)

    stats_dict = {
        'N': total,
        'Mean': np.mean(data),
        'Median': np.median(data),
        'Std': np.std(data),
        'Skewness': stats.skew(data),
        'Kurtosis': stats.kurtosis(data),
        'Frac_deleterious': deleterious / total,
        'Frac_neutral': neutral / total,
        'Frac_beneficial': beneficial / total,
        'Mean_deleterious': np.mean(data[data < -neutral_threshold]) if deleterious > 0 else np.nan,
        'Mean_beneficial': np.mean(data[data > neutral_threshold]) if beneficial > 0 else np.nan,
    }

    print(f"\n{'='*60}")
    print(f"DFE Statistics: {label}")
    print(f"{'='*60}")
    for k, v in stats_dict.items():
        if isinstance(v, float):
            print(f"  {k:<25} {v:>10.4f}")
        else:
            print(f"  {k:<25} {v:>10}")

    return stats_dict


# ── 5. Statistical comparison ────────────────────────────────────────

def compare_distributions(ai_data, bio_data):
    """Statistical tests comparing AI and biological DFE."""
    print(f"\n{'='*60}")
    print("Statistical Comparison: AI DFE vs Biological DFE")
    print(f"{'='*60}")

    # KS test
    ks_stat, ks_p = stats.ks_2samp(ai_data, bio_data)
    print(f"\n  Kolmogorov-Smirnov test:")
    print(f"    D = {ks_stat:.4f}, p = {ks_p:.4e}")

    # Mann-Whitney U
    u_stat, u_p = stats.mannwhitneyu(ai_data, bio_data, alternative='two-sided')
    print(f"\n  Mann-Whitney U test:")
    print(f"    U = {u_stat:.1f}, p = {u_p:.4e}")

    # Compare shape: skewness and kurtosis
    ai_skew = stats.skew(ai_data)
    bio_skew = stats.skew(bio_data)
    ai_kurt = stats.kurtosis(ai_data)
    bio_kurt = stats.kurtosis(bio_data)

    print(f"\n  Shape comparison:")
    print(f"    {'Metric':<15} {'AI':>10} {'Bio':>10}")
    print(f"    {'Skewness':<15} {ai_skew:>10.3f} {bio_skew:>10.3f}")
    print(f"    {'Kurtosis':<15} {ai_kurt:>10.3f} {bio_kurt:>10.3f}")

    # QQ correlation (how well do quantiles match?)
    ai_sorted = np.sort(ai_data)
    bio_quantiles = np.quantile(bio_data, np.linspace(0, 1, len(ai_sorted)))
    qq_corr, qq_p = stats.pearsonr(ai_sorted, bio_quantiles)
    print(f"\n  QQ-plot correlation:")
    print(f"    r = {qq_corr:.4f}, p = {qq_p:.4e}")

    return {
        'KS': (ks_stat, ks_p),
        'MannWhitney': (u_stat, u_p),
        'QQ_correlation': (qq_corr, qq_p)
    }


# ── 6. Visualization ────────────────────────────────────────────────

def plot_dfe_comparison(ai_data, bio_data, save_path=None):
    """Create comprehensive DFE comparison figure."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Distribution of Fitness Effects: AI Architectures vs Biological Mutations',
                 fontsize=14, fontweight='bold', y=0.98)

    # ── Panel A: Histograms overlaid ──
    ax = axes[0, 0]
    bins = np.linspace(-0.6, 0.1, 40)
    ax.hist(ai_data, bins=bins, density=True, alpha=0.6, color='#2196F3',
            label=f'AI ablations (n={len(ai_data)})', edgecolor='white')
    ax.hist(bio_data, bins=bins, density=True, alpha=0.4, color='#FF5722',
            label=f'Bio mutations (synthetic, n={len(bio_data)})', edgecolor='white')
    ax.set_xlabel('Fitness effect (relative)')
    ax.set_ylabel('Density')
    ax.set_title('A. DFE Overlay')
    ax.legend(fontsize=8)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5)

    # ── Panel B: CDFs ──
    ax = axes[0, 1]
    ai_sorted = np.sort(ai_data)
    bio_sorted = np.sort(bio_data)
    ax.plot(ai_sorted, np.linspace(0, 1, len(ai_sorted)), color='#2196F3',
            linewidth=2, label='AI')
    ax.plot(bio_sorted, np.linspace(0, 1, len(bio_sorted)), color='#FF5722',
            linewidth=2, alpha=0.7, label='Bio')
    ax.set_xlabel('Fitness effect')
    ax.set_ylabel('Cumulative probability')
    ax.set_title('B. Empirical CDFs')
    ax.legend()
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5)

    # ── Panel C: QQ plot ──
    ax = axes[0, 2]
    bio_quantiles = np.quantile(bio_data, np.linspace(0, 1, len(ai_sorted)))
    ax.scatter(bio_quantiles, ai_sorted, s=15, alpha=0.6, color='#9C27B0')
    lims = [min(bio_quantiles.min(), ai_sorted.min()),
            max(bio_quantiles.max(), ai_sorted.max())]
    ax.plot(lims, lims, 'k--', alpha=0.5, label='y=x')
    ax.set_xlabel('Bio DFE quantiles')
    ax.set_ylabel('AI DFE quantiles')
    ax.set_title('C. QQ Plot')
    ax.legend()

    # ── Panel D: Proportions bar chart ──
    ax = axes[1, 0]
    threshold = 0.01
    categories = ['Deleterious', 'Neutral', 'Beneficial']

    ai_props = [
        np.mean(ai_data < -threshold),
        np.mean(np.abs(ai_data) <= threshold),
        np.mean(ai_data > threshold)
    ]
    bio_props = [
        np.mean(bio_data < -threshold),
        np.mean(np.abs(bio_data) <= threshold),
        np.mean(bio_data > threshold)
    ]

    x = np.arange(len(categories))
    width = 0.35
    ax.bar(x - width/2, ai_props, width, label='AI', color='#2196F3', alpha=0.8)
    ax.bar(x + width/2, bio_props, width, label='Bio', color='#FF5722', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel('Proportion')
    ax.set_title('D. DFE Categories')
    ax.legend()

    # ── Panel E: Log-scale tail analysis (deleterious) ──
    ax = axes[1, 1]
    ai_del = -ai_data[ai_data < -threshold]
    bio_del = -bio_data[bio_data < -threshold]

    if len(ai_del) > 0:
        ai_del_sorted = np.sort(ai_del)
        ax.plot(ai_del_sorted, 1 - np.linspace(0, 1, len(ai_del_sorted)),
                color='#2196F3', linewidth=2, label='AI')
    if len(bio_del) > 0:
        bio_del_sorted = np.sort(bio_del)
        ax.plot(bio_del_sorted, 1 - np.linspace(0, 1, len(bio_del_sorted)),
                color='#FF5722', linewidth=2, alpha=0.7, label='Bio')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('|Fitness effect| (deleterious)')
    ax.set_ylabel('Survival function P(X > x)')
    ax.set_title('E. Deleterious Tail (log-log)')
    ax.legend()

    # ── Panel F: AI ablations by paper ──
    ax = axes[1, 2]
    # This will be populated with per-paper data
    ax.scatter(range(len(ai_data)), np.sort(ai_data), s=20, c='#2196F3',
               alpha=0.7, edgecolors='navy', linewidth=0.5)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(-threshold, color='red', linestyle=':', alpha=0.3, label=f'neutral zone (±{threshold})')
    ax.axhline(threshold, color='red', linestyle=':', alpha=0.3)
    ax.set_xlabel('Rank')
    ax.set_ylabel('Fitness effect')
    ax.set_title('F. AI Ablation Effects (ranked)')
    ax.legend(fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")

    plt.savefig(save_path.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
    print(f"PDF saved to: {save_path.replace('.png', '.pdf')}")

    return fig


# ── MAIN ─────────────────────────────────────────────────────────────

if __name__ == '__main__':

    data_path = '/Users/teo/Desktop/research/ai_evolution/data/pilot_ablation_data.csv'
    fig_path = '/Users/teo/Desktop/research/ai_evolution/figures/dfe_comparison_pilot.png'

    # Load AI data
    print("Loading AI ablation data...")
    df = load_ablation_data(data_path)
    ai_effects = df['fitness_effect'].values
    print(f"  Loaded {len(ai_effects)} ablation experiments from {df['paper'].nunique()} papers")

    # Generate biological DFE
    print("\nGenerating biological DFE (Eyre-Walker & Keightley 2007 parameters)...")
    bio_effects = generate_bio_dfe(n=10000)

    # Compute statistics
    ai_stats = compute_dfe_statistics(ai_effects, "AI Architectures", neutral_threshold=0.01)
    bio_stats = compute_dfe_statistics(bio_effects, "Biological Mutations", neutral_threshold=0.01)

    # Fit distributions
    ai_fits = fit_distributions(ai_effects, "AI DFE")
    bio_fits = fit_distributions(bio_effects, "Bio DFE")

    # Compare
    comparison = compare_distributions(ai_effects, bio_effects)

    # Visualize
    print("\nGenerating comparison figure...")
    fig = plot_dfe_comparison(ai_effects, bio_effects, save_path=fig_path)

    # Summary
    print(f"\n{'='*60}")
    print("PILOT SUMMARY")
    print(f"{'='*60}")
    print(f"""
Key findings:
  AI ablations: {len(ai_effects)} experiments, {df['paper'].nunique()} papers

  Shared features with biological DFE:
    1. Strong negative skew (most changes are deleterious)
       AI skewness:  {ai_stats['Skewness']:.3f}
       Bio skewness: {bio_stats['Skewness']:.3f}

    2. Proportion deleterious >> beneficial
       AI:  {ai_stats['Frac_deleterious']:.1%} deleterious, {ai_stats['Frac_beneficial']:.1%} beneficial
       Bio: {bio_stats['Frac_deleterious']:.1%} deleterious, {bio_stats['Frac_beneficial']:.1%} beneficial

    3. Mean fitness effect
       AI:  {ai_stats['Mean']:.4f}
       Bio: {bio_stats['Mean']:.4f}

  KS test (same distribution?): D={comparison['KS'][0]:.3f}, p={comparison['KS'][1]:.2e}
  QQ correlation: r={comparison['QQ_correlation'][0]:.3f}

  Next steps:
    - Expand to 200+ papers (automate extraction)
    - Use real biological DFE data instead of synthetic
    - Break down by domain (CV vs NLP vs RL)
    - Analyze tail behavior more carefully
""")
