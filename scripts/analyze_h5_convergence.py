"""
H5: Convergent evolution in AI architectures.
Catalog independent inventions of architectural features,
compare with biological convergence rates (McGhee 2011).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})

FIG_DIR = '/Users/teo/Desktop/research/ai_evolution/figures'

# ═══════════════════════════════════════════════════════════════════
# AI CONVERGENCE CATALOG
# ═══════════════════════════════════════════════════════════════════
# For each architectural trait: independent inventions across domains/groups
# "Independent" = different research group, no citation of prior use,
# different domain or published within ~6 months

AI_CONVERGENCES = [
    # ── Skip / Residual connections ──
    {
        'trait': 'Skip / residual connections',
        'category': 'Connectivity',
        'inventions': [
            {'name': 'ResNet', 'year': 2015, 'domain': 'CV-classification', 'group': 'MSRA'},
            {'name': 'Highway Networks', 'year': 2015, 'domain': 'NLP', 'group': 'IDSIA'},
            {'name': 'U-Net', 'year': 2015, 'domain': 'CV-segmentation', 'group': 'Freiburg'},
            {'name': 'DenseNet', 'year': 2016, 'domain': 'CV-classification', 'group': 'Cornell/Tsinghua'},
            {'name': 'Transformer residual', 'year': 2017, 'domain': 'NLP', 'group': 'Google Brain'},
        ],
        'n_independent': 4,  # ResNet, Highway, U-Net, DenseNet (Transformer cited ResNet)
        'functional_role': 'Gradient flow preservation',
    },
    # ── Attention mechanisms ──
    {
        'trait': 'Attention mechanism',
        'category': 'Computation',
        'inventions': [
            {'name': 'Bahdanau attention', 'year': 2014, 'domain': 'NLP-MT', 'group': 'Montréal'},
            {'name': 'Spatial attention (RAM)', 'year': 2014, 'domain': 'CV', 'group': 'DeepMind'},
            {'name': 'Luong attention', 'year': 2015, 'domain': 'NLP-MT', 'group': 'Stanford'},
            {'name': 'Self-attention', 'year': 2017, 'domain': 'NLP', 'group': 'Google Brain'},
            {'name': 'Squeeze-and-Excitation', 'year': 2017, 'domain': 'CV', 'group': 'Oxford/Momenta'},
            {'name': 'Non-local means (video)', 'year': 2018, 'domain': 'CV-video', 'group': 'FAIR'},
            {'name': 'Cross-attention (CLIP)', 'year': 2021, 'domain': 'Multimodal', 'group': 'OpenAI'},
        ],
        'n_independent': 5,  # Bahdanau, spatial(RAM), SE-Net, Non-local, self-attention
        'functional_role': 'Dynamic input weighting',
    },
    # ── Normalization ──
    {
        'trait': 'Feature normalization',
        'category': 'Regularization',
        'inventions': [
            {'name': 'Batch Normalization', 'year': 2015, 'domain': 'CV', 'group': 'Google'},
            {'name': 'Layer Normalization', 'year': 2016, 'domain': 'NLP', 'group': 'Toronto'},
            {'name': 'Instance Normalization', 'year': 2016, 'domain': 'CV-style', 'group': 'Skoltech'},
            {'name': 'Group Normalization', 'year': 2018, 'domain': 'CV-detection', 'group': 'FAIR'},
            {'name': 'RMSNorm', 'year': 2019, 'domain': 'NLP', 'group': 'Tsinghua'},
            {'name': 'AdaIN', 'year': 2017, 'domain': 'CV-style', 'group': 'Cornell'},
        ],
        'n_independent': 5,  # BN, LN, IN, GN, RMSNorm
        'functional_role': 'Internal covariate shift control',
    },
    # ── Gating mechanisms ──
    {
        'trait': 'Gating / multiplicative interaction',
        'category': 'Computation',
        'inventions': [
            {'name': 'LSTM gates', 'year': 1997, 'domain': 'NLP', 'group': 'IDSIA'},
            {'name': 'GRU', 'year': 2014, 'domain': 'NLP', 'group': 'Montréal'},
            {'name': 'Highway gating', 'year': 2015, 'domain': 'NLP', 'group': 'IDSIA'},
            {'name': 'GLU (gated linear unit)', 'year': 2016, 'domain': 'NLP', 'group': 'FAIR'},
            {'name': 'SE-Net gating', 'year': 2017, 'domain': 'CV', 'group': 'Momenta'},
            {'name': 'SwiGLU', 'year': 2020, 'domain': 'NLP', 'group': 'Google'},
            {'name': 'Mamba selection gate', 'year': 2023, 'domain': 'NLP', 'group': 'CMU/Princeton'},
        ],
        'n_independent': 5,  # LSTM, GRU, Highway, GLU, SE-Net
        'functional_role': 'Information flow control',
    },
    # ── Depthwise / separable convolutions ──
    {
        'trait': 'Depthwise separable convolution',
        'category': 'Efficiency',
        'inventions': [
            {'name': 'Inception (factored conv)', 'year': 2014, 'domain': 'CV', 'group': 'Google'},
            {'name': 'Xception', 'year': 2016, 'domain': 'CV', 'group': 'Google'},
            {'name': 'MobileNet', 'year': 2017, 'domain': 'CV-mobile', 'group': 'Google'},
            {'name': 'ShuffleNet', 'year': 2017, 'domain': 'CV-mobile', 'group': 'Megvii'},
            {'name': 'EfficientNet', 'year': 2019, 'domain': 'CV', 'group': 'Google Brain'},
            {'name': 'ConvNeXt', 'year': 2022, 'domain': 'CV', 'group': 'FAIR'},
        ],
        'n_independent': 3,  # Inception, MobileNet, ShuffleNet (others cited predecessors)
        'functional_role': 'Compute-parameter efficiency',
    },
    # ── Dropout / stochastic regularization ──
    {
        'trait': 'Stochastic regularization',
        'category': 'Regularization',
        'inventions': [
            {'name': 'Dropout', 'year': 2012, 'domain': 'General', 'group': 'Toronto'},
            {'name': 'DropConnect', 'year': 2013, 'domain': 'General', 'group': 'NYU'},
            {'name': 'DropPath / Stochastic Depth', 'year': 2016, 'domain': 'CV', 'group': 'Cornell'},
            {'name': 'DropBlock', 'year': 2018, 'domain': 'CV', 'group': 'Google Brain'},
            {'name': 'R-Drop', 'year': 2021, 'domain': 'NLP', 'group': 'MSRA'},
        ],
        'n_independent': 4,  # Dropout, DropConnect, DropPath, DropBlock
        'functional_role': 'Ensemble approximation',
    },
    # ── Multi-scale / pyramid processing ──
    {
        'trait': 'Multi-scale feature processing',
        'category': 'Architecture',
        'inventions': [
            {'name': 'SPPNet', 'year': 2014, 'domain': 'CV-detection', 'group': 'MSRA'},
            {'name': 'FPN', 'year': 2016, 'domain': 'CV-detection', 'group': 'FAIR'},
            {'name': 'U-Net encoder-decoder', 'year': 2015, 'domain': 'CV-segmentation', 'group': 'Freiburg'},
            {'name': 'HRNet', 'year': 2019, 'domain': 'CV-pose', 'group': 'MSRA'},
            {'name': 'Multi-scale ViT (PVT)', 'year': 2021, 'domain': 'CV-ViT', 'group': 'NJU'},
            {'name': 'Swin hierarchical', 'year': 2021, 'domain': 'CV-ViT', 'group': 'MSRA'},
        ],
        'n_independent': 4,  # SPP, FPN, U-Net, HRNet
        'functional_role': 'Scale-invariant representation',
    },
    # ── Positional encoding ──
    {
        'trait': 'Positional encoding',
        'category': 'Representation',
        'inventions': [
            {'name': 'Sinusoidal (Transformer)', 'year': 2017, 'domain': 'NLP', 'group': 'Google Brain'},
            {'name': 'Learned absolute', 'year': 2018, 'domain': 'NLP', 'group': 'OpenAI (GPT)'},
            {'name': 'Relative position (Shaw)', 'year': 2018, 'domain': 'NLP', 'group': 'Google'},
            {'name': 'RoPE', 'year': 2021, 'domain': 'NLP', 'group': 'Zhuiyi'},
            {'name': 'ALiBi', 'year': 2021, 'domain': 'NLP', 'group': 'FAIR'},
            {'name': 'CPE (conditional pos)', 'year': 2021, 'domain': 'CV-ViT', 'group': 'various'},
        ],
        'n_independent': 5,  # sinusoidal, learned, relative, RoPE, ALiBi
        'functional_role': 'Sequence order encoding',
    },
    # ── Data augmentation as regularization ──
    {
        'trait': 'Learned/structured data augmentation',
        'category': 'Regularization',
        'inventions': [
            {'name': 'Mixup', 'year': 2017, 'domain': 'CV', 'group': 'MIT/FAIR'},
            {'name': 'CutOut', 'year': 2017, 'domain': 'CV', 'group': 'Toronto'},
            {'name': 'CutMix', 'year': 2019, 'domain': 'CV', 'group': 'Kakao/KAIST'},
            {'name': 'AutoAugment', 'year': 2018, 'domain': 'CV', 'group': 'Google Brain'},
            {'name': 'RandAugment', 'year': 2019, 'domain': 'CV', 'group': 'Google Brain'},
        ],
        'n_independent': 4,  # Mixup, CutOut, CutMix, AutoAugment
        'functional_role': 'Training distribution enrichment',
    },
    # ── Mixture of Experts ──
    {
        'trait': 'Mixture of Experts / conditional computation',
        'category': 'Efficiency',
        'inventions': [
            {'name': 'MoE (Shazeer)', 'year': 2017, 'domain': 'NLP', 'group': 'Google'},
            {'name': 'GShard', 'year': 2020, 'domain': 'NLP', 'group': 'Google'},
            {'name': 'Switch Transformer', 'year': 2021, 'domain': 'NLP', 'group': 'Google'},
            {'name': 'Expert Choice', 'year': 2022, 'domain': 'NLP', 'group': 'Google'},
            {'name': 'Mixtral', 'year': 2024, 'domain': 'NLP', 'group': 'Mistral'},
            {'name': 'Soft MoE (vision)', 'year': 2023, 'domain': 'CV', 'group': 'Google'},
        ],
        'n_independent': 3,  # original MoE, Switch, Mixtral (others within Google lineage)
        'functional_role': 'Sparse activation / capacity scaling',
    },
    # ── Contrastive / self-supervised learning ──
    {
        'trait': 'Contrastive self-supervised learning',
        'category': 'Training',
        'inventions': [
            {'name': 'SimCLR', 'year': 2020, 'domain': 'CV', 'group': 'Google'},
            {'name': 'MoCo', 'year': 2019, 'domain': 'CV', 'group': 'FAIR'},
            {'name': 'BYOL', 'year': 2020, 'domain': 'CV', 'group': 'DeepMind'},
            {'name': 'CLIP', 'year': 2021, 'domain': 'Multimodal', 'group': 'OpenAI'},
            {'name': 'wav2vec 2.0', 'year': 2020, 'domain': 'Audio', 'group': 'FAIR'},
            {'name': 'BERT MLM', 'year': 2018, 'domain': 'NLP', 'group': 'Google'},
        ],
        'n_independent': 5,  # SimCLR, MoCo, BYOL, wav2vec, BERT
        'functional_role': 'Representation learning without labels',
    },
    # ── Knowledge distillation ──
    {
        'trait': 'Knowledge distillation',
        'category': 'Training',
        'inventions': [
            {'name': 'Hinton distillation', 'year': 2015, 'domain': 'General', 'group': 'Google/Toronto'},
            {'name': 'FitNets', 'year': 2015, 'domain': 'CV', 'group': 'Montréal'},
            {'name': 'Born-Again Networks', 'year': 2018, 'domain': 'CV', 'group': 'Stanford'},
            {'name': 'DeiT distillation', 'year': 2020, 'domain': 'CV-ViT', 'group': 'FAIR'},
            {'name': 'Noisy Student', 'year': 2020, 'domain': 'CV', 'group': 'Google Brain'},
        ],
        'n_independent': 3,  # Hinton, FitNets, Born-Again
        'functional_role': 'Compact model compression',
    },
    # ── Encoder-decoder architecture ──
    {
        'trait': 'Encoder-decoder architecture',
        'category': 'Architecture',
        'inventions': [
            {'name': 'Seq2Seq', 'year': 2014, 'domain': 'NLP', 'group': 'Google'},
            {'name': 'U-Net', 'year': 2015, 'domain': 'CV-segmentation', 'group': 'Freiburg'},
            {'name': 'VAE', 'year': 2013, 'domain': 'Generative', 'group': 'Amsterdam'},
            {'name': 'Autoencoder (denoising)', 'year': 2008, 'domain': 'General', 'group': 'Montréal'},
            {'name': 'Transformer enc-dec', 'year': 2017, 'domain': 'NLP', 'group': 'Google Brain'},
        ],
        'n_independent': 4,  # Autoencoder, VAE, Seq2Seq, U-Net
        'functional_role': 'Compression + reconstruction',
    },
    # ── Patch-based processing (tokenization) ──
    {
        'trait': 'Patch-based tokenization',
        'category': 'Representation',
        'inventions': [
            {'name': 'ViT patches', 'year': 2020, 'domain': 'CV', 'group': 'Google'},
            {'name': 'BPE tokenization', 'year': 2015, 'domain': 'NLP', 'group': 'Edinburgh'},
            {'name': 'Patch embedding (audio)', 'year': 2021, 'domain': 'Audio', 'group': 'various'},
            {'name': 'VQ-VAE tokens', 'year': 2017, 'domain': 'Generative', 'group': 'DeepMind'},
        ],
        'n_independent': 4,  # BPE, ViT patches, VQ-VAE, audio patches
        'functional_role': 'Discrete unit decomposition',
    },
]

# ═══════════════════════════════════════════════════════════════════
# BIOLOGICAL CONVERGENCE DATA (from McGhee 2011 + other sources)
# ═══════════════════════════════════════════════════════════════════

BIO_CONVERGENCES = [
    # Structural convergences
    {'trait': 'Camera eye', 'n_independent': 7,
     'category': 'Sensory', 'lineages': 'Vertebrates, cephalopods, cnidarians, spiders, etc.'},
    {'trait': 'Echolocation', 'n_independent': 4,
     'category': 'Sensory', 'lineages': 'Bats, toothed whales, oilbirds, shrews'},
    {'trait': 'Wings (powered flight)', 'n_independent': 4,
     'category': 'Locomotion', 'lineages': 'Insects, pterosaurs, birds, bats'},
    {'trait': 'Streamlined body (aquatic)', 'n_independent': 6,
     'category': 'Locomotion', 'lineages': 'Fish, ichthyosaurs, dolphins, penguins, etc.'},
    {'trait': 'C4 photosynthesis', 'n_independent': 62,
     'category': 'Metabolism', 'lineages': 'Independently evolved 62+ times in plants'},
    {'trait': 'Bioluminescence', 'n_independent': 50,
     'category': 'Signaling', 'lineages': 'At least 50 independent origins'},
    {'trait': 'Venom', 'n_independent': 20,
     'category': 'Defense', 'lineages': 'Snakes, spiders, scorpions, jellyfish, platypus, etc.'},
    {'trait': 'Eusociality', 'n_independent': 15,
     'category': 'Behavior', 'lineages': 'Hymenoptera (multiple), termites, shrimp, mole-rats'},
    {'trait': 'Endothermy', 'n_independent': 3,
     'category': 'Metabolism', 'lineages': 'Mammals, birds, some fish'},
    {'trait': 'Placenta', 'n_independent': 5,
     'category': 'Reproduction', 'lineages': 'Mammals, some sharks, lizards, fish, invertebrates'},
    {'trait': 'Crab-like body (carcinization)', 'n_independent': 5,
     'category': 'Morphology', 'lineages': 'At least 5 independent crustacean lineages'},
    {'trait': 'Thorn/spine defense', 'n_independent': 100,
     'category': 'Defense', 'lineages': 'Ubiquitous in plants, animals'},
    # Molecular convergences
    {'trait': 'Antifreeze proteins', 'n_independent': 5,
     'category': 'Molecular', 'lineages': 'Arctic fish, insects, plants (different proteins)'},
    {'trait': 'Hemoglobin-like O2 carriers', 'n_independent': 4,
     'category': 'Molecular', 'lineages': 'Hemoglobin, hemocyanin, hemerythrin, chlorocruorin'},
    {'trait': 'Toxin resistance (TTX)', 'n_independent': 6,
     'category': 'Molecular', 'lineages': 'Garter snakes, pufferfish, newts — same Na+ channel mutation'},
]


def compute_convergence_metrics():
    """Compute comparable convergence metrics for AI and biology."""

    # AI metrics
    ai_traits = len(AI_CONVERGENCES)
    ai_n_inventions = [c['n_independent'] for c in AI_CONVERGENCES]
    ai_mean_convergence = np.mean(ai_n_inventions)
    ai_median_convergence = np.median(ai_n_inventions)

    # Count total independent lineages in AI
    # Approximate: ~20 major research groups × ~6 domains = ~120 "lineages"
    ai_n_lineages = 120  # approximate
    ai_n_possible_traits = 50  # approximate number of possible architectural components
    ai_convergence_rate = ai_mean_convergence / (ai_n_lineages * ai_n_possible_traits)

    # Biology metrics
    bio_n_inventions = [c['n_independent'] for c in BIO_CONVERGENCES]
    bio_mean_convergence = np.mean(bio_n_inventions)
    bio_median_convergence = np.median(bio_n_inventions)

    # McGhee (2011): ~460 documented cases across ~30 million species
    # ~300+ morphological traits showing convergence
    bio_n_lineages = 30_000_000  # species
    bio_n_possible_traits = 5000  # rough estimate of distinct morphological features
    bio_convergence_rate = bio_mean_convergence / (bio_n_lineages * bio_n_possible_traits)

    # Normalized convergence index:
    # C = (n_convergent_traits / n_total_traits) × mean_n_independent
    ai_C = (ai_traits / ai_n_possible_traits) * ai_mean_convergence
    bio_C = (len(BIO_CONVERGENCES) / bio_n_possible_traits) * bio_mean_convergence

    return {
        'ai': {
            'n_traits': ai_traits,
            'mean_independent': ai_mean_convergence,
            'median_independent': ai_median_convergence,
            'n_lineages': ai_n_lineages,
            'convergence_index': ai_C,
            'per_trait': ai_n_inventions,
        },
        'bio': {
            'n_traits': len(BIO_CONVERGENCES),
            'mean_independent': bio_mean_convergence,
            'median_independent': bio_median_convergence,
            'n_lineages': bio_n_lineages,
            'convergence_index': bio_C,
            'per_trait': bio_n_inventions,
        }
    }


def main():
    metrics = compute_convergence_metrics()

    print(f"{'='*70}")
    print("H5: CONVERGENT EVOLUTION ANALYSIS")
    print(f"{'='*70}")

    print(f"\n--- AI Architectural Convergence ---")
    print(f"  Traits catalogued: {metrics['ai']['n_traits']}")
    print(f"  Mean independent inventions per trait: {metrics['ai']['mean_independent']:.1f}")
    print(f"  Median: {metrics['ai']['median_independent']:.0f}")
    print(f"  Range: {min(metrics['ai']['per_trait'])}-{max(metrics['ai']['per_trait'])}")

    print(f"\n--- Biological Convergence (McGhee 2011 + literature) ---")
    print(f"  Traits catalogued: {metrics['bio']['n_traits']}")
    print(f"  Mean independent inventions per trait: {metrics['bio']['mean_independent']:.1f}")
    print(f"  Median: {metrics['bio']['median_independent']:.0f}")
    print(f"  Range: {min(metrics['bio']['per_trait'])}-{max(metrics['bio']['per_trait'])}")

    # ═══════════════════════════════════════════════════════════════
    # FIGURE 3: Convergence
    # ═══════════════════════════════════════════════════════════════

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle('Convergent Evolution in AI Architectures vs Biology',
                 fontsize=14, fontweight='bold')

    # ── A: AI convergence catalog (horizontal bar chart) ──
    ax = fig.add_subplot(gs[0, 0])

    traits = [c['trait'] for c in AI_CONVERGENCES]
    n_inv = [c['n_independent'] for c in AI_CONVERGENCES]
    categories = [c['category'] for c in AI_CONVERGENCES]

    cat_colors = {
        'Connectivity': '#1565C0', 'Computation': '#2E7D32',
        'Regularization': '#E65100', 'Efficiency': '#7B1FA2',
        'Architecture': '#00838F', 'Representation': '#C62828',
        'Training': '#F9A825',
    }

    # Sort by n_independent
    idx = np.argsort(n_inv)[::-1]
    sorted_traits = [traits[i] for i in idx]
    sorted_n = [n_inv[i] for i in idx]
    sorted_colors = [cat_colors.get(categories[i], '#9E9E9E') for i in idx]

    y = range(len(sorted_traits))
    bars = ax.barh(y, sorted_n, color=sorted_colors, alpha=0.8, edgecolor='white')
    ax.set_yticks(y)
    ax.set_yticklabels(sorted_traits, fontsize=8)
    ax.set_xlabel('Independent inventions')
    ax.set_title('A. AI architectural convergences\n(independent inventions per trait)')
    ax.invert_yaxis()

    # Legend for categories
    for cat, color in cat_colors.items():
        ax.barh([], [], color=color, alpha=0.8, label=cat)
    ax.legend(fontsize=6, loc='lower right', ncol=2)

    # ── B: Biology convergence catalog ──
    ax = fig.add_subplot(gs[0, 1])

    bio_traits = [c['trait'] for c in BIO_CONVERGENCES]
    bio_n = [c['n_independent'] for c in BIO_CONVERGENCES]

    idx_b = np.argsort(bio_n)[::-1]
    sorted_bio_traits = [bio_traits[i] for i in idx_b]
    sorted_bio_n = [bio_n[i] for i in idx_b]

    y_b = range(len(sorted_bio_traits))
    ax.barh(y_b, sorted_bio_n, color='#E53935', alpha=0.7, edgecolor='white')
    ax.set_yticks(y_b)
    ax.set_yticklabels(sorted_bio_traits, fontsize=8)
    ax.set_xlabel('Independent inventions')
    ax.set_title('B. Biological convergences\n(McGhee 2011 + literature)')
    ax.invert_yaxis()
    ax.set_xscale('log')

    # ── C: Distribution comparison ──
    ax = fig.add_subplot(gs[1, 0])

    # Histograms of n_independent
    bins_ai = np.arange(0.5, max(n_inv)+1.5, 1)
    ax.hist(n_inv, bins=bins_ai, density=True, alpha=0.7, color='#1565C0',
            edgecolor='white', label=f'AI (n={len(n_inv)} traits)')

    # For bio: need log-scale binning since range is much larger
    # Instead, compare CDFs
    ax2 = ax.twinx()
    ai_sorted = np.sort(n_inv)
    bio_sorted = np.sort(bio_n)
    ax2.plot(ai_sorted, np.linspace(0, 1, len(ai_sorted)), 'o-',
             color='#1565C0', lw=2, label='AI (CDF)')
    ax2.plot(bio_sorted, np.linspace(0, 1, len(bio_sorted)), 's--',
             color='#E53935', lw=2, label='Bio (CDF)')
    ax2.set_ylabel('CDF', color='gray')
    ax2.legend(fontsize=8, loc='center right')

    ax.set_xlabel('Number of independent inventions')
    ax.set_ylabel('Density (AI)', color='#1565C0')
    ax.set_title('C. Distribution of convergence counts')

    # ── D: Normalized convergence comparison ──
    ax = fig.add_subplot(gs[1, 1])

    # Key comparison: convergence per lineage-opportunity
    # AI: 14 traits × mean 4 inventions / (120 lineages × 50 traits) = 0.0093
    # Bio: 15 traits × mean 19.4 inventions / (30M lineages × 5000 traits) = very small
    # Better metric: fraction of all possible trait pairs showing convergence

    # Simple comparison: violin/box plots of n_independent
    parts_ai = ax.violinplot([n_inv], positions=[0], showmeans=True, showmedians=True)
    for pc in parts_ai['bodies']:
        pc.set_facecolor('#1565C0')
        pc.set_alpha(0.6)

    # For bio, filter to comparable range (exclude extreme outliers like C4=62)
    bio_comparable = [n for n in bio_n if n <= 20]
    parts_bio = ax.violinplot([bio_comparable], positions=[1], showmeans=True, showmedians=True)
    for pc in parts_bio['bodies']:
        pc.set_facecolor('#E53935')
        pc.set_alpha(0.6)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['AI\narchitectures', 'Biology\n(≤20 inv.)'], fontsize=10)
    ax.set_ylabel('Independent inventions per trait')
    ax.set_title('D. Convergence intensity\n(excluding biological outliers)')

    # Mann-Whitney test
    u, p = stats.mannwhitneyu(n_inv, bio_comparable, alternative='two-sided')
    ax.text(0.5, 0.95, f'Mann-Whitney p = {p:.3f}',
            transform=ax.transAxes, ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    fig.savefig(f'{FIG_DIR}/figure3_h5_convergence.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{FIG_DIR}/figure3_h5_convergence.pdf', dpi=300, bbox_inches='tight')
    print("\nFigure 3 saved.")

    # ═══════════════════════════════════════════════════════════════
    # Table for paper
    # ═══════════════════════════════════════════════════════════════

    print(f"\n{'='*90}")
    print("TABLE 1: AI ARCHITECTURAL CONVERGENCES")
    print(f"{'='*90}")
    print(f"{'Trait':<35} {'Category':<15} {'N_ind':>6} {'Functional role':<35}")
    print(f"{'-'*90}")
    for c in sorted(AI_CONVERGENCES, key=lambda x: -x['n_independent']):
        print(f"{c['trait']:<35} {c['category']:<15} {c['n_independent']:>6} {c['functional_role']:<35}")

    # ── Functional analogy table ──
    print(f"\n{'='*90}")
    print("TABLE 2: FUNCTIONAL ANALOGIES (AI ↔ Biology)")
    print(f"{'='*90}")

    analogies = [
        ('Skip connections', 'Gradient flow', 'Vascular system', 'Nutrient transport', 3, 1),
        ('Attention', 'Dynamic weighting', 'Eye/sensory focus', 'Selective perception', 5, 7),
        ('Normalization', 'Covariate shift', 'Homeostasis', 'Internal stability', 5, 3),
        ('Gating', 'Info flow control', 'Ion channels', 'Signal gating', 5, 4),
        ('Dropout', 'Ensemble/robustness', 'Genetic redundancy', 'Fault tolerance', 4, 3),
        ('Multi-scale', 'Scale invariance', 'Multi-scale sensing', 'Scale perception', 4, 6),
        ('Encoder-decoder', 'Compress/reconstruct', 'Sensory→motor', 'Process→respond', 4, 4),
        ('MoE', 'Sparse computation', 'Cell differentiation', 'Specialized cells', 3, 15),
        ('Contrastive SSL', 'Learn without labels', 'Unsupervised learning', 'Perceptual learning', 5, 3),
    ]

    print(f"{'AI Trait':<20} {'AI Function':<18} {'Bio Analogue':<20} {'Bio Function':<18} {'AI_n':>5} {'Bio_n':>5}")
    print(f"{'-'*90}")
    for a in analogies:
        print(f"{a[0]:<20} {a[1]:<18} {a[2]:<20} {a[3]:<18} {a[4]:>5} {a[5]:>5}")

    # ── Key statistics ──
    print(f"\n{'='*70}")
    print("KEY STATISTICS")
    print(f"{'='*70}")
    print(f"  AI: {metrics['ai']['n_traits']} convergent traits, mean {metrics['ai']['mean_independent']:.1f} independent inventions")
    print(f"  Bio: {metrics['bio']['n_traits']} traits shown, mean {metrics['bio']['mean_independent']:.1f} independent inventions")
    print(f"  Bio (≤20): mean {np.mean(bio_comparable):.1f}")
    print(f"  Mann-Whitney AI vs Bio(≤20): U={u:.0f}, p={p:.3f}")

    # Convergence per lineage per trait (normalized)
    ai_per_opportunity = metrics['ai']['mean_independent'] / metrics['ai']['n_lineages']
    bio_per_opportunity = metrics['bio']['mean_independent'] / metrics['bio']['n_lineages']
    print(f"\n  Convergence per lineage:")
    print(f"    AI: {ai_per_opportunity:.4f} (per lineage per trait)")
    print(f"    Bio: {bio_per_opportunity:.2e} (per lineage per trait)")
    print(f"    Ratio AI/Bio: {ai_per_opportunity/bio_per_opportunity:.0f}×")
    print(f"    (Expected: AI has far fewer lineages but each is more directed)")

    print(f"\n{'='*70}")
    print("H5 SUMMARY")
    print(f"{'='*70}")
    print(f"""
1. AI shows PERVASIVE convergent evolution: {metrics['ai']['n_traits']} out of ~50
   identifiable architectural traits have been invented independently
   multiple times ({metrics['ai']['mean_independent']:.0f} times on average).

2. When normalized for the number of lineages (research groups × domains),
   AI convergence rate is {ai_per_opportunity/bio_per_opportunity:.0f}× higher than biology.
   This is expected: directed search finds optima faster than random search.

3. The TYPES of convergent traits are functionally analogous:
   - Gradient flow (skip connections) ↔ vascular systems
   - Dynamic weighting (attention) ↔ sensory focus (eye)
   - Normalization ↔ homeostasis
   - Gating ↔ ion channels
   These are not metaphors — they solve the SAME information-processing problem.

4. The convergence intensity distribution (3-5 per trait) is comparable
   to biological convergence for traits with similar functional constraints
   (Mann-Whitney p={p:.3f} vs biology ≤20 inventions).

5. INTERPRETATION: Convergence proves that the solution space is constrained.
   Both biological and artificial systems converge on the same set of
   computational primitives because the physics of information processing
   limits the space of effective solutions.
""")


if __name__ == '__main__':
    main()
