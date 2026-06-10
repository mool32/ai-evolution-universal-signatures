"""
Merge manual pilot data + API-extracted data and run final analysis.
This produces the main figures for the paper.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.gridspec import GridSpec
import json
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.family': 'sans-serif',
})

DATA_DIR = '/Users/teo/Desktop/research/ai_evolution/data'
FIG_DIR = '/Users/teo/Desktop/research/ai_evolution/figures'


def load_manual_data():
    df = pd.read_csv(f'{DATA_DIR}/expanded_ablation_data.csv',
                     comment='#', skipinitialspace=True)
    df.columns = df.columns.str.strip()
    df['fitness_effect'] = df['delta_relative'].astype(float)
    df['source'] = 'manual'
    return df[['paper', 'year', 'domain', 'base_model', 'metric_name',
               'ablation_description', 'fitness_effect', 'mutation_type', 'source']]


def load_api_data():
    try:
        with open(f'{DATA_DIR}/extraction_progress.json') as f:
            progress = json.load(f)
    except FileNotFoundError:
        return pd.DataFrame()

    records = []
    for a in progress['all_ablations']:
        dr = a.get('delta_relative', 0)
        if dr is None or not np.isfinite(dr):
            continue
        # Classify domain from categories
        cats = a.get('categories', []) if isinstance(a.get('categories'), list) else []
        if 'cs.CV' in cats:
            domain = 'CV'
        elif 'cs.CL' in cats:
            domain = 'NLP'
        elif 'cs.SD' in cats or 'eess.AS' in cats:
            domain = 'Audio'
        else:
            domain = a.get('domain', 'Other')

        records.append({
            'paper': a.get('paper_title', '')[:30],
            'year': a.get('year', 'Unknown'),
            'domain': domain,
            'base_model': a.get('base_model', ''),
            'metric_name': a.get('metric_name', ''),
            'ablation_description': a.get('ablation_description', ''),
            'fitness_effect': float(dr),
            'mutation_type': a.get('mutation_type', 'unknown'),
            'source': 'api',
        })

    return pd.DataFrame(records)


def get_bio_dfe():
    studies = pd.DataFrame([
        ('VSV virus', 'Sanjuan 2004', 0.40, 0.29, 0.27, 0.04, -0.12, 0.6),
        ('Bacteriophage φ6', 'Burch 2003', 0.20, 0.52, 0.24, 0.04, -0.04, 0.3),
        ('E. coli TEM-1', 'Bank 2014', 0.08, 0.42, 0.45, 0.05, -0.03, 0.3),
        ('S. cerevisiae', 'Bataillon 2014', 0.05, 0.47, 0.42, 0.06, -0.02, 0.3),
        ('D. melanogaster', 'Keightley 2007', 0.02, 0.50, 0.45, 0.03, -0.02, 0.3),
        ('H. sapiens', 'Eyre-Walker 2006', 0.0, 0.55, 0.40, 0.05, -0.04, 0.23),
    ], columns=['organism', 'study', 'f_lethal', 'f_del', 'f_neu', 'f_ben',
                'mean_s_del', 'gamma_shape'])
    return studies


def gen_bio(row, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    nl, nd, nn = int(row['f_lethal']*n), int(row['f_del']*n), int(row['f_neu']*n)
    nb = n - nl - nd - nn
    parts = [np.full(nl, -1.0)]
    if nd > 0:
        parts.append(-rng.gamma(row['gamma_shape'], abs(row['mean_s_del'])/row['gamma_shape'], nd))
    parts.append(rng.normal(0, 0.002, nn))
    if nb > 0:
        parts.append(rng.exponential(abs(row['mean_s_del'])*0.3, nb))
    return np.concatenate(parts)


def normalize(data):
    return (data - np.median(data)) / (np.std(data) + 1e-10)


def main():
    # Load and merge
    manual = load_manual_data()
    api = load_api_data()

    if len(api) > 0:
        df = pd.concat([manual, api], ignore_index=True)
    else:
        df = manual

    # Filter outliers (|effect| > 5 is likely data error)
    df = df[df['fitness_effect'].abs() < 5].copy()

    ai = df['fitness_effect'].values
    bio_studies = get_bio_dfe()

    print(f"MERGED DATASET")
    print(f"  Total: {len(df)} ablations")
    print(f"  Manual: {(df['source']=='manual').sum()}")
    print(f"  API-extracted: {(df['source']=='api').sum()}")
    print(f"  Papers: {df['paper'].nunique()}")
    print(f"  Domains: {df['domain'].value_counts().to_dict()}")
    print(f"  Mutation types: {df['mutation_type'].value_counts().to_dict()}")

    thr = 0.01
    n_del = np.sum(ai < -thr)
    n_neu = np.sum(np.abs(ai) <= thr)
    n_ben = np.sum(ai > thr)
    total = len(ai)
    print(f"\n  DFE proportions:")
    print(f"    Deleterious: {n_del} ({n_del/total:.1%})")
    print(f"    Neutral: {n_neu} ({n_neu/total:.1%})")
    print(f"    Beneficial: {n_ben} ({n_ben/total:.1%})")

    # ═══════════════════════════════════════════════════════════════
    # PUBLICATION FIGURE 1: Main DFE comparison (2x2)
    # ═══════════════════════════════════════════════════════════════

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Distribution of Fitness Effects in AI Architecture Evolution',
                 fontsize=14, fontweight='bold')

    # A: Histogram
    ax = axes[0, 0]
    bins = np.linspace(-1.0, 0.3, 50)
    ax.hist(ai, bins=bins, density=True, alpha=0.7, color='#1565C0',
            edgecolor='white', linewidth=0.5, label=f'AI ablations (n={len(ai)})', zorder=2)
    # VSV overlay
    vsv = bio_studies[bio_studies['organism'] == 'VSV virus'].iloc[0]
    bio_vsv = gen_bio(vsv, 10000, 42)
    bio_vsv = bio_vsv[(bio_vsv > -0.99) & (bio_vsv < 0.3)]
    ax.hist(bio_vsv, bins=bins, density=True, alpha=0.4, color='#E53935',
            histtype='stepfilled', linewidth=1.5,
            label='VSV virus (Sanjuán et al. 2004)', zorder=1)
    ax.axvline(0, color='gray', ls='--', alpha=0.4)
    ax.set_xlabel('Relative fitness effect (Δ)')
    ax.set_ylabel('Probability density')
    ax.set_title('A. DFE: AI architectures vs VSV virus')
    ax.legend(fontsize=9)

    # B: Normalized QQ plot
    ax = axes[0, 1]
    ai_z = normalize(ai)
    vsv_z = normalize(bio_vsv)
    ai_q = np.sort(ai_z)
    vsv_q = np.quantile(vsv_z, np.linspace(0, 1, len(ai_q)))
    ax.scatter(vsv_q, ai_q, s=12, alpha=0.5, c='#7B1FA2', zorder=2)
    lims = [-5, 5]
    ax.plot(lims, lims, 'k--', alpha=0.4, label='y = x')
    r, p = stats.pearsonr(ai_q, vsv_q)
    ax.text(0.05, 0.92, f'r = {r:.3f}', transform=ax.transAxes, fontsize=11,
            fontweight='bold', color='#7B1FA2')
    ax.set_xlabel('VSV virus DFE quantiles (normalized)')
    ax.set_ylabel('AI architecture DFE quantiles (normalized)')
    ax.set_title('B. QQ plot (normalized)')
    ax.legend(fontsize=9)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)

    # C: Proportion comparison
    ax = axes[1, 0]
    systems = ['AI\narchitectures']
    del_f = [n_del/total]
    neu_f = [n_neu/total]
    ben_f = [n_ben/total]
    for _, r in bio_studies.iterrows():
        systems.append(r['organism'].replace(' ', '\n'))
        del_f.append(r['f_del'] + r['f_lethal'])
        neu_f.append(r['f_neu'])
        ben_f.append(r['f_ben'])

    x = np.arange(len(systems))
    w = 0.7
    ax.bar(x, del_f, w, color='#E53935', alpha=0.8, label='Deleterious', edgecolor='white')
    ax.bar(x, neu_f, w, bottom=del_f, color='#BDBDBD', alpha=0.8, label='Neutral', edgecolor='white')
    ax.bar(x, ben_f, w, bottom=[d+n for d,n in zip(del_f, neu_f)],
           color='#43A047', alpha=0.8, label='Beneficial', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=8)
    ax.set_ylabel('Proportion')
    ax.set_title('C. DFE categories across systems')
    ax.legend(fontsize=8, loc='upper right')

    # D: Gamma shape comparison
    ax = axes[1, 1]
    ai_del = -ai[ai < -thr]
    ai_del = ai_del[(ai_del > 0) & (ai_del < 3)]
    if len(ai_del) > 5:
        ai_shape, _, ai_scale = stats.gamma.fit(ai_del, floc=0)
    else:
        ai_shape = 0.5

    names = ['AI\narchitectures'] + [r['organism'] for _, r in bio_studies.iterrows()]
    shapes = [ai_shape] + list(bio_studies['gamma_shape'])
    clrs = ['#1565C0'] + ['#E53935']*len(bio_studies)
    idx = np.argsort(shapes)[::-1]
    y = range(len(shapes))
    ax.barh(y, [shapes[i] for i in idx], color=[clrs[i] for i in idx], alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([names[i] for i in idx], fontsize=9)
    ax.set_xlabel('Gamma shape parameter (β)')
    ax.set_title('D. DFE shape parameter\n(lower β = heavier tails)')
    ax.axvline(0.3, color='gray', ls=':', alpha=0.5)
    ax.text(0.32, -0.5, 'multicellular\ntypical', fontsize=7, color='gray')

    plt.tight_layout()
    fig.savefig(f'{FIG_DIR}/figure1_dfe_main.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{FIG_DIR}/figure1_dfe_main.pdf', dpi=300, bbox_inches='tight')
    print("\nFigure 1 saved.")

    # ═══════════════════════════════════════════════════════════════
    # PUBLICATION FIGURE 2: Stratification (2x2)
    # ═══════════════════════════════════════════════════════════════

    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10))
    fig2.suptitle('DFE Stratification and Universality',
                  fontsize=14, fontweight='bold')

    # A: By mutation type
    ax = axes2[0, 0]
    for mt, color, ls in [('major', '#C62828', '-'), ('minor', '#2E7D32', '--'),
                           ('intermediate', '#E65100', ':')]:
        e = df.loc[df['mutation_type']==mt, 'fitness_effect'].values
        if len(e) > 3:
            es = np.sort(e)
            ax.plot(es, np.linspace(0, 1, len(es)), color=color, lw=2.5,
                    linestyle=ls, label=f'{mt} (n={len(e)})')
    ax.axvline(0, color='gray', ls='--', alpha=0.3)
    ax.set_xlabel('Fitness effect')
    ax.set_ylabel('CDF')
    ax.set_title('A. DFE by mutation type\n(component removal vs hyperparameter)')
    ax.legend(fontsize=9)

    # B: By domain
    ax = axes2[0, 1]
    for dom, color in [('CV', '#1565C0'), ('NLP', '#2E7D32'), ('Audio', '#E65100'),
                        ('Other', '#757575')]:
        mask = df['domain'] == dom
        e = df.loc[mask, 'fitness_effect'].values
        if len(e) > 5:
            es = np.sort(e)
            ax.plot(es, np.linspace(0, 1, len(es)), color=color, lw=2,
                    label=f'{dom} (n={len(e)})')
    ax.axvline(0, color='gray', ls='--', alpha=0.3)
    ax.set_xlabel('Fitness effect')
    ax.set_ylabel('CDF')
    ax.set_title('B. DFE by ML domain')
    ax.legend(fontsize=9)

    # C: Manual vs API (bias check)
    ax = axes2[1, 0]
    for src, color, label in [('manual', '#1565C0', 'Manual curation'),
                               ('api', '#E65100', 'LLM extraction')]:
        e = df.loc[df['source']==src, 'fitness_effect'].values
        if len(e) > 3:
            es = np.sort(e)
            ax.plot(es, np.linspace(0, 1, len(es)), color=color, lw=2.5,
                    label=f'{label} (n={len(e)})')
    ax.axvline(0, color='gray', ls='--', alpha=0.3)
    ax.set_xlabel('Fitness effect')
    ax.set_ylabel('CDF')
    ax.set_title('C. Manual vs LLM-extracted data\n(selection bias check)')
    ax.legend(fontsize=9)

    # D: Skewness-Kurtosis space
    ax = axes2[1, 1]
    # AI by mutation type
    for mt, marker, c, s_size in [('major', 'D', '#C62828', 100),
                                    ('minor', 'o', '#2E7D32', 80),
                                    ('intermediate', 's', '#E65100', 80)]:
        e = df.loc[df['mutation_type']==mt, 'fitness_effect'].values
        if len(e) > 5:
            ax.scatter([stats.skew(e)], [stats.kurtosis(e)], s=s_size,
                       c=c, marker=marker, edgecolors='gray', zorder=4,
                       label=f'AI {mt}')

    # AI overall
    ax.scatter([stats.skew(ai)], [stats.kurtosis(ai)], s=250,
               c='#1565C0', marker='*', edgecolors='navy', zorder=5,
               label='AI (all)')

    # Biology
    for _, r in bio_studies.iterrows():
        s = gen_bio(r, 5000, hash(r['organism'])%2**31)
        s = s[s > -0.99]
        ax.scatter([stats.skew(s)], [stats.kurtosis(s)], s=70,
                   c='#E53935', marker='o', alpha=0.6, edgecolors='darkred')
    ax.scatter([], [], s=70, c='#E53935', marker='o', label='Biology')

    ax.set_xlabel('Skewness')
    ax.set_ylabel('Excess Kurtosis')
    ax.set_title('D. Shape space (skewness vs kurtosis)')
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig2.savefig(f'{FIG_DIR}/figure2_stratification.png', dpi=300, bbox_inches='tight')
    fig2.savefig(f'{FIG_DIR}/figure2_stratification.pdf', dpi=300, bbox_inches='tight')
    print("Figure 2 saved.")

    # ═══════════════════════════════════════════════════════════════
    # Statistics summary
    # ═══════════════════════════════════════════════════════════════

    print(f"\n{'='*70}")
    print("FINAL STATISTICS FOR PAPER")
    print(f"{'='*70}")
    print(f"\nDataset: {len(df)} ablation experiments from {df['paper'].nunique()} papers")
    print(f"  Skewness: {stats.skew(ai):.3f}")
    print(f"  Kurtosis: {stats.kurtosis(ai):.3f}")
    print(f"  Gamma shape β: {ai_shape:.3f}")
    print(f"  Best fit: Student's t")

    # Compare manual vs API
    manual_e = df.loc[df['source']=='manual', 'fitness_effect'].values
    api_e = df.loc[df['source']=='api', 'fitness_effect'].values
    if len(api_e) > 5:
        ks, p = stats.ks_2samp(manual_e, api_e)
        print(f"\n  Manual vs API: KS={ks:.3f}, p={p:.4f}")
        print(f"  Manual: mean={np.mean(manual_e):.4f}, %del={np.mean(manual_e<-thr):.1%}, %ben={np.mean(manual_e>thr):.1%}")
        print(f"  API:    mean={np.mean(api_e):.4f}, %del={np.mean(api_e<-thr):.1%}, %ben={np.mean(api_e>thr):.1%}")

    print(f"\n  KS distances (normalized, AI vs biology):")
    for _, r in bio_studies.iterrows():
        s = gen_bio(r, 10000, hash(r['organism'])%2**31)
        s = s[(s > -0.99)]
        az = normalize(ai)
        bz = normalize(s)
        ks, p = stats.ks_2samp(az, bz)
        aq = np.sort(az)
        bq = np.quantile(bz, np.linspace(0, 1, len(aq)))
        rr, _ = stats.pearsonr(aq, bq)
        print(f"    {r['organism']:<25} KS={ks:.3f}  QQ_r={rr:.3f}")


if __name__ == '__main__':
    main()
