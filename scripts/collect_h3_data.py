"""
H3: Diversification dynamics.
Collect data from:
1. Papers With Code API — AI architecture origination rates
2. PBDB API — Paleontological diversification curves
3. arXiv API — Publication volume by category over time
"""

import json
import time
import urllib.request
import urllib.parse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

DATA_DIR = Path('/Users/teo/Desktop/research/ai_evolution/data')

# ═══════════════════════════════════════════════════════════════════
# PART 1: Papers With Code — method/architecture diversity
# ═══════════════════════════════════════════════════════════════════

def collect_pwc_methods():
    """Collect all methods from Papers With Code API with dates."""
    from paperswithcode import PapersWithCodeClient
    client = PapersWithCodeClient()

    all_methods = []
    page = 1
    while True:
        try:
            result = client.method_list(page=page, items_per_page=200)
            methods = result.results
            if not methods:
                break
            for m in methods:
                all_methods.append({
                    'id': m.id,
                    'name': m.name,
                    'full_name': m.full_name,
                    'description': (m.description or '')[:200],
                    'introduced_year': getattr(m, 'introduced_year', None),
                    'paper': getattr(m, 'paper', None),
                    'collections': [c.name for c in (getattr(m, 'collections', None) or [])],
                })
            print(f"  Page {page}: {len(methods)} methods (total: {len(all_methods)})")
            page += 1
            if page > 50:  # safety limit
                break
            time.sleep(0.5)
        except Exception as e:
            print(f"  Error at page {page}: {e}")
            break

    return all_methods


def collect_pwc_papers_by_area():
    """Collect papers from PWC organized by area with dates."""
    from paperswithcode import PapersWithCodeClient
    client = PapersWithCodeClient()

    # Get main tasks to understand the taxonomy
    areas = {}
    page = 1
    while page <= 20:
        try:
            result = client.task_list(page=page, items_per_page=100)
            tasks = result.results
            if not tasks:
                break
            for t in tasks:
                area = getattr(t, 'area', 'Unknown') or 'Unknown'
                if area not in areas:
                    areas[area] = []
                areas[area].append({
                    'id': t.id,
                    'name': t.name,
                })
            page += 1
            time.sleep(0.3)
        except Exception as e:
            print(f"  Task list error: {e}")
            break

    return areas


# ═══════════════════════════════════════════════════════════════════
# PART 2: arXiv — publication volume over time
# ═══════════════════════════════════════════════════════════════════

ARXIV_API = 'http://export.arxiv.org/api/query'

# Key architecture names and their approximate introduction dates
ARCHITECTURE_FAMILIES = {
    # CV architectures
    'AlexNet': 2012, 'VGG': 2014, 'GoogLeNet': 2014, 'ResNet': 2015,
    'DenseNet': 2016, 'SqueezeNet': 2016, 'MobileNet': 2017, 'ShuffleNet': 2017,
    'NASNet': 2017, 'SENet': 2017, 'ResNeXt': 2017, 'EfficientNet': 2019,
    'RegNet': 2020, 'ConvNeXt': 2022,
    # Transformers
    'Transformer': 2017, 'BERT': 2018, 'GPT': 2018, 'XLNet': 2019,
    'RoBERTa': 2019, 'ALBERT': 2019, 'T5': 2019, 'ELECTRA': 2020,
    'GPT-3': 2020, 'DeBERTa': 2020, 'PaLM': 2022, 'LLaMA': 2023,
    'Mistral': 2023, 'Mixtral': 2024, 'Gemma': 2024,
    # Vision Transformers
    'ViT': 2020, 'DeiT': 2020, 'Swin': 2021, 'BEiT': 2021,
    'MAE': 2021, 'CvT': 2021, 'PVT': 2021, 'Twins': 2021,
    'SegFormer': 2021, 'DiNO': 2021, 'SAM': 2023, 'DINOv2': 2023,
    # Object detection
    'RCNN': 2013, 'Fast RCNN': 2015, 'Faster RCNN': 2015, 'SSD': 2015,
    'YOLO': 2015, 'YOLOv2': 2016, 'YOLOv3': 2018, 'YOLOv4': 2020,
    'YOLOv5': 2020, 'DETR': 2020, 'YOLOv7': 2022, 'YOLOv8': 2023,
    # GANs
    'GAN': 2014, 'DCGAN': 2015, 'WGAN': 2017, 'ProGAN': 2017,
    'CycleGAN': 2017, 'StyleGAN': 2018, 'StyleGAN2': 2019, 'StyleGAN3': 2021,
    # Diffusion
    'DDPM': 2020, 'DDIM': 2020, 'Score-based': 2020,
    'Guided Diffusion': 2021, 'DALL-E': 2021, 'LDM': 2021,
    'Stable Diffusion': 2022, 'DALL-E 2': 2022, 'Imagen': 2022,
    'DiT': 2022, 'SDXL': 2023, 'DALL-E 3': 2023, 'Flux': 2024,
    # SSMs
    'S4': 2021, 'H3': 2022, 'Hyena': 2023, 'Mamba': 2023, 'Mamba2': 2024,
    # Segmentation
    'FCN': 2014, 'U-Net': 2015, 'DeepLab': 2016, 'PSPNet': 2016,
    'Mask RCNN': 2017, 'DeepLabv3': 2017, 'HRNet': 2019,
    # RNN
    'LSTM': 2014, 'GRU': 2014, 'Seq2Seq': 2014, 'Attention': 2015,
    # Audio
    'WaveNet': 2016, 'Tacotron': 2017, 'Wav2Vec': 2019,
    'HuBERT': 2021, 'Whisper': 2022, 'AudioLM': 2022,
    # Multimodal
    'CLIP': 2021, 'ALIGN': 2021, 'Flamingo': 2022,
    'LLaVA': 2023, 'GPT-4V': 2023,
    # RL
    'DQN': 2013, 'A3C': 2016, 'PPO': 2017, 'SAC': 2018,
    'MuZero': 2019, 'Decision Transformer': 2021,
    # Graph
    'GCN': 2016, 'GraphSAGE': 2017, 'GAT': 2017, 'GIN': 2018,
    # Normalization / components
    'Batch Normalization': 2015, 'Layer Normalization': 2016,
    'Group Normalization': 2018, 'RMSNorm': 2019,
    'Dropout': 2014, 'DropPath': 2016, 'Mixup': 2017, 'CutMix': 2019,
    'RoPE': 2021, 'FlashAttention': 2022, 'GQA': 2023, 'SwiGLU': 2020,
    # MoE
    'Switch Transformer': 2021, 'GShard': 2020,
}

# Classify into families
FAMILY_MAP = {
    'CNN': ['AlexNet', 'VGG', 'GoogLeNet', 'ResNet', 'DenseNet', 'SqueezeNet',
            'MobileNet', 'ShuffleNet', 'NASNet', 'SENet', 'ResNeXt',
            'EfficientNet', 'RegNet', 'ConvNeXt'],
    'Transformer_NLP': ['Transformer', 'BERT', 'GPT', 'XLNet', 'RoBERTa', 'ALBERT',
                        'T5', 'ELECTRA', 'GPT-3', 'DeBERTa', 'PaLM', 'LLaMA',
                        'Mistral', 'Mixtral', 'Gemma'],
    'ViT': ['ViT', 'DeiT', 'Swin', 'BEiT', 'MAE', 'CvT', 'PVT', 'Twins',
            'SegFormer', 'DiNO', 'SAM', 'DINOv2'],
    'Detection': ['RCNN', 'Fast RCNN', 'Faster RCNN', 'SSD', 'YOLO', 'YOLOv2',
                  'YOLOv3', 'YOLOv4', 'YOLOv5', 'DETR', 'YOLOv7', 'YOLOv8'],
    'GAN': ['GAN', 'DCGAN', 'WGAN', 'ProGAN', 'CycleGAN', 'StyleGAN',
            'StyleGAN2', 'StyleGAN3'],
    'Diffusion': ['DDPM', 'DDIM', 'Score-based', 'Guided Diffusion', 'DALL-E',
                  'LDM', 'Stable Diffusion', 'DALL-E 2', 'Imagen', 'DiT',
                  'SDXL', 'DALL-E 3', 'Flux'],
    'SSM': ['S4', 'H3', 'Hyena', 'Mamba', 'Mamba2'],
    'RNN': ['LSTM', 'GRU', 'Seq2Seq', 'Attention'],
    'Audio': ['WaveNet', 'Tacotron', 'Wav2Vec', 'HuBERT', 'Whisper', 'AudioLM'],
    'Multimodal': ['CLIP', 'ALIGN', 'Flamingo', 'LLaVA', 'GPT-4V'],
    'RL': ['DQN', 'A3C', 'PPO', 'SAC', 'MuZero', 'Decision Transformer'],
    'Graph': ['GCN', 'GraphSAGE', 'GAT', 'GIN'],
    'Segmentation': ['FCN', 'U-Net', 'DeepLab', 'PSPNet', 'Mask RCNN',
                     'DeepLabv3', 'HRNet'],
    'MoE': ['Switch Transformer', 'GShard'],
}

DOMAIN_MAP = {
    'CNN': 'CV', 'ViT': 'CV', 'Detection': 'CV', 'GAN': 'CV',
    'Diffusion': 'CV', 'Segmentation': 'CV',
    'Transformer_NLP': 'NLP', 'RNN': 'NLP', 'MoE': 'NLP',
    'SSM': 'NLP', 'Audio': 'Audio', 'Multimodal': 'Multimodal',
    'RL': 'RL', 'Graph': 'Graph',
}

# Key innovation events
INNOVATIONS = {
    2012: 'AlexNet\n(Deep CNN + GPU)',
    2014: 'GAN + Seq2Seq\n+ Attention',
    2015: 'ResNet\n(skip connections)',
    2017: 'Transformer\n(attention is all)',
    2020: 'GPT-3 / ViT\n(scaling + vision)',
    2021: 'CLIP + Diffusion\n(multimodal + gen)',
    2023: 'LLaMA + Mamba\n(open LLM + SSM)',
}


def build_origination_curve():
    """Build origination rate curve from curated architecture list."""
    # Count new architectures per year
    yearly = defaultdict(list)
    for name, year in ARCHITECTURE_FAMILIES.items():
        yearly[year].append(name)

    # Also count by family
    family_yearly = defaultdict(lambda: defaultdict(list))
    for family, members in FAMILY_MAP.items():
        for m in members:
            if m in ARCHITECTURE_FAMILIES:
                family_yearly[family][ARCHITECTURE_FAMILIES[m]].append(m)

    return yearly, family_yearly


# ═══════════════════════════════════════════════════════════════════
# PART 3: PBDB — Paleontological diversification
# ═══════════════════════════════════════════════════════════════════

PBDB_API = 'https://paleobiodb.org/data1.2'

def fetch_pbdb_diversity(taxon, min_ma, max_ma, resolution='epoch'):
    """Fetch diversity curve from PBDB API."""
    params = {
        'base_name': taxon,
        'min_ma': min_ma,
        'max_ma': max_ma,
        'show': 'app',
        'vocab': 'pbdb',
    }
    url = f"{PBDB_API}/taxa/list.json?{urllib.parse.urlencode(params)}"

    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 research-bot'})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = json.loads(response.read())
        return data.get('records', [])
    except Exception as e:
        print(f"  PBDB error for {taxon}: {e}")
        return []


def bin_originations(records, bin_size_ma=5):
    """Bin first appearances into time intervals."""
    bins = defaultdict(int)
    for r in records:
        fad = r.get('firstapp_max_ma') or r.get('max_ma')
        if fad:
            try:
                fad = float(fad)
                bin_start = int(fad / bin_size_ma) * bin_size_ma
                bins[bin_start] += 1
            except (ValueError, TypeError):
                pass
    return dict(sorted(bins.items(), reverse=True))


def collect_paleontological_data():
    """Collect diversification curves for key radiations."""
    results = {}

    # Cambrian explosion: marine invertebrates
    print("Fetching Cambrian trilobite data...")
    trilobites = fetch_pbdb_diversity('Trilobita', 480, 540)
    results['trilobites_cambrian'] = {
        'records': len(trilobites),
        'originations': bin_originations(trilobites, 5),
    }
    print(f"  Got {len(trilobites)} trilobite records")
    time.sleep(2)

    # Broader Cambrian arthropods
    print("Fetching Cambrian arthropod data...")
    arthropods = fetch_pbdb_diversity('Arthropoda', 480, 540)
    results['arthropods_cambrian'] = {
        'records': len(arthropods),
        'originations': bin_originations(arthropods, 5),
    }
    print(f"  Got {len(arthropods)} arthropod records")
    time.sleep(2)

    # K-Pg mammalian radiation
    print("Fetching K-Pg mammalian data...")
    mammals = fetch_pbdb_diversity('Mammalia', 40, 80)
    results['mammals_kpg'] = {
        'records': len(mammals),
        'originations': bin_originations(mammals, 2),
    }
    print(f"  Got {len(mammals)} mammalian records")
    time.sleep(2)

    # Angiosperm radiation
    print("Fetching Cretaceous angiosperm data...")
    angiosperms = fetch_pbdb_diversity('Angiospermae', 50, 145)
    results['angiosperms_cretaceous'] = {
        'records': len(angiosperms),
        'originations': bin_originations(angiosperms, 10),
    }
    print(f"  Got {len(angiosperms)} angiosperm records")

    return results


# ═══════════════════════════════════════════════════════════════════
# PART 4: arXiv publication volume (supplement)
# ═══════════════════════════════════════════════════════════════════

def count_arxiv_by_year(category, year):
    """Count papers in an arXiv category for a given year."""
    query = f'cat:{category}'
    params = urllib.parse.urlencode({
        'search_query': query,
        'start': 0,
        'max_results': 0,  # just want the count
    })
    # arXiv API doesn't directly give counts, so we use a workaround
    # Just get 1 result and read totalResults
    params = urllib.parse.urlencode({
        'search_query': f'{query} AND submittedDate:[{year}01010000 TO {year}12312359]',
        'start': 0,
        'max_results': 1,
    })
    url = f'{ARXIV_API}?{params}'
    try:
        import xml.etree.ElementTree as ET
        with urllib.request.urlopen(url, timeout=30) as response:
            root = ET.fromstring(response.read())
        ns = {'opensearch': 'http://a9.com/-/spec/opensearch/1.1/'}
        total = root.find('opensearch:totalResults', ns)
        if total is not None:
            return int(total.text)
    except Exception as e:
        pass
    return 0


ARXIV_API = 'http://export.arxiv.org/api/query'


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("H3: DIVERSIFICATION DYNAMICS DATA COLLECTION")
    print("=" * 60)

    # 1. AI origination curve (from curated list)
    print("\n--- AI Architecture Origination Curve ---")
    yearly, family_yearly = build_origination_curve()

    print(f"\nNew architectures per year:")
    cumulative = 0
    yearly_data = {}
    for year in sorted(yearly.keys()):
        n = len(yearly[year])
        cumulative += n
        innovation = INNOVATIONS.get(year, '')
        marker = ' ← ' + innovation.split('\n')[0] if innovation else ''
        bar = '█' * n
        print(f"  {year}: {bar} ({n}) [cumul: {cumulative}]{marker}")
        yearly_data[year] = {
            'new': n,
            'cumulative': cumulative,
            'names': yearly[year],
        }

    # By family
    print(f"\nOrigination by family:")
    for family in sorted(FAMILY_MAP.keys()):
        years = sorted(family_yearly[family].keys())
        if years:
            names = [n for ns in family_yearly[family].values() for n in ns]
            print(f"  {family:<20} {years[0]}-{years[-1]}: {len(names)} species")

    # 2. Paleontological data
    print("\n--- Paleontological Diversification Data ---")
    paleo_data = collect_paleontological_data()

    # 3. Save all data
    output = {
        'ai_yearly': {str(k): v for k, v in yearly_data.items()},
        'ai_families': {f: {str(y): ns for y, ns in ys.items()}
                       for f, ys in family_yearly.items()},
        'ai_innovations': INNOVATIONS,
        'ai_family_domains': DOMAIN_MAP,
        'paleo': {k: {'records': v['records'],
                       'originations': {str(kk): vv for kk, vv in v['originations'].items()}}
                  for k, v in paleo_data.items()},
    }

    output_path = DATA_DIR / 'h3_diversification_data.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nAll data saved to {output_path}")

    # Summary
    total_ai = sum(len(v) for v in yearly.values())
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  AI architectures catalogued: {total_ai}")
    print(f"  AI families: {len(FAMILY_MAP)}")
    print(f"  Years covered: {min(yearly.keys())}-{max(yearly.keys())}")
    for k, v in paleo_data.items():
        print(f"  {k}: {v['records']} taxa")


if __name__ == '__main__':
    main()
