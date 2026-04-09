"""
arXiv scraper v2: broader search for 300+ ablation papers.
Covers CV, NLP, Audio, RL, Graph, Medical, 3D, Multimodal.
"""

import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import json
import time
from pathlib import Path

DATA_DIR = Path('/Users/teo/Desktop/research/ai_evolution/data')
ARXIV_API = 'http://export.arxiv.org/api/query'

QUERIES = [
    # ── Core ablation searches ──
    'all:"ablation study" AND cat:cs.CV',
    'all:"ablation study" AND cat:cs.CL',
    'all:"ablation study" AND cat:cs.LG',
    'all:"ablation study" AND cat:cs.SD',  # sound
    'all:"ablation study" AND cat:cs.AI',
    'all:"ablation experiment" AND cat:cs.CV',
    'all:"ablation experiment" AND cat:cs.CL',
    'all:"ablation experiment" AND cat:cs.LG',

    # ── Architecture families (CV) ──
    'ti:ResNet AND all:"ablation" AND cat:cs.CV',
    'ti:DenseNet AND all:"ablation" AND cat:cs.CV',
    'ti:EfficientNet AND all:"ablation"',
    'ti:YOLO AND all:"ablation"',
    'ti:Swin AND all:"ablation" AND cat:cs.CV',
    'ti:"object detection" AND all:"ablation" AND cat:cs.CV',
    'ti:segmentation AND all:"ablation" AND cat:cs.CV',
    'ti:GAN AND all:"ablation" AND cat:cs.CV',
    'ti:diffusion AND all:"ablation" AND cat:cs.CV',
    'ti:ViT AND all:"ablation" AND cat:cs.CV',
    'ti:"vision transformer" AND all:"ablation"',
    'ti:Mamba AND all:"ablation"',
    'ti:ConvNeXt AND all:"ablation"',

    # ── Architecture families (NLP) ──
    'ti:transformer AND all:"ablation" AND cat:cs.CL',
    'ti:BERT AND all:"ablation" AND cat:cs.CL',
    'ti:GPT AND all:"ablation" AND cat:cs.CL',
    'ti:"language model" AND all:"ablation" AND cat:cs.CL',
    'ti:LLM AND all:"ablation"',
    'ti:"text generation" AND all:"ablation"',
    'ti:"machine translation" AND all:"ablation"',
    'ti:"question answering" AND all:"ablation"',
    'ti:"mixture of experts" AND all:"ablation"',

    # ── Audio/Speech ──
    'ti:Whisper AND all:"ablation"',
    'ti:"speech recognition" AND all:"ablation"',
    'ti:"text to speech" AND all:"ablation"',
    'ti:audio AND all:"ablation" AND cat:cs.SD',

    # ── Multimodal ──
    'ti:CLIP AND all:"ablation"',
    'ti:multimodal AND all:"ablation"',
    'ti:"vision-language" AND all:"ablation"',

    # ── RL ──
    'ti:"reinforcement learning" AND all:"ablation"',
    'ti:PPO AND all:"ablation"',

    # ── Graph ──
    'ti:"graph neural" AND all:"ablation"',
    'ti:GNN AND all:"ablation"',

    # ── Medical ──
    'ti:"medical image" AND all:"ablation"',
    'ti:"brain tumor" AND all:"ablation"',

    # ── 3D / Point cloud ──
    'ti:"point cloud" AND all:"ablation"',
    'ti:"3D object" AND all:"ablation"',

    # ── Recent architectures (2023-2025) ──
    'all:"ablation" AND all:"state space model" AND cat:cs.LG',
    'all:"ablation" AND ti:DiT',
    'all:"ablation" AND ti:LLaVA',
    'all:"ablation" AND ti:SAM AND cat:cs.CV',
]


def search_arxiv(query, max_results=200, start=0):
    params = urllib.parse.urlencode({
        'search_query': query,
        'start': start,
        'max_results': max_results,
        'sortBy': 'relevance',
        'sortOrder': 'descending'
    })
    url = f'{ARXIV_API}?{params}'
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
    except Exception as e:
        print(f"  Error: {e}")
        return []

    root = ET.fromstring(data)
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    entries = []
    for entry in root.findall('atom:entry', ns):
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        summary = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
        arxiv_id = entry.find('atom:id', ns).text.split('/abs/')[-1]
        published = entry.find('atom:published', ns).text[:10]
        categories = [c.get('term') for c in entry.findall('atom:category', ns)]
        pdf_link = None
        for link in entry.findall('atom:link', ns):
            if link.get('title') == 'pdf':
                pdf_link = link.get('href')
        authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns)]
        entries.append({
            'arxiv_id': arxiv_id,
            'title': title,
            'authors': authors[:5],
            'published': published,
            'categories': categories,
            'pdf_url': pdf_link,
            'abstract': summary[:500],
        })
    return entries


def score_paper(e):
    text = (e['title'] + ' ' + e['abstract']).lower()
    score = 0

    # Strong positive signals
    if 'ablation study' in text: score += 3
    if 'ablation experiment' in text: score += 3
    if 'ablation' in text: score += 2
    if 'we remove' in text or 'removing' in text: score += 2
    if 'without' in text and ('module' in text or 'component' in text): score += 2
    if 'effect of each' in text: score += 1

    # Architecture-specific (more likely to have clean ablation tables)
    for kw in ['imagenet', 'coco', 'glue', 'squad', 'wmt', 'cifar',
               'ade20k', 'voc', 'cityscapes', 'librispeech']:
        if kw in text: score += 1; break

    if 'novel' in text or 'propose' in text or 'we introduce' in text: score += 1
    if 'architecture' in text or 'backbone' in text: score += 1

    # Negative
    if 'survey' in e['title'].lower(): score -= 5
    if 'review' in e['title'].lower(): score -= 3

    return score


def main():
    print(f"Searching arXiv with {len(QUERIES)} queries...")
    all_entries = {}

    for i, query in enumerate(QUERIES):
        label = query[:70] + '...' if len(query) > 70 else query
        print(f"[{i+1}/{len(QUERIES)}] {label}")
        entries = search_arxiv(query, max_results=200)
        new = sum(1 for e in entries if e['arxiv_id'] not in all_entries)
        for e in entries:
            if e['arxiv_id'] not in all_entries:
                all_entries[e['arxiv_id']] = e
        print(f"  → {len(entries)} results, {new} new (total: {len(all_entries)})")
        time.sleep(3)

    print(f"\nTotal unique papers: {len(all_entries)}")

    # Score and filter
    for e in all_entries.values():
        e['ablation_score'] = score_paper(e)

    candidates = sorted(
        [e for e in all_entries.values() if e['ablation_score'] >= 4],
        key=lambda x: -x['ablation_score']
    )
    print(f"High-confidence ablation papers (score≥4): {len(candidates)}")

    # Domain classification
    domain_counts = {}
    for e in candidates:
        cats = e['categories']
        if 'cs.CV' in cats: domain = 'CV'
        elif 'cs.CL' in cats: domain = 'NLP'
        elif 'cs.SD' in cats or 'eess.AS' in cats: domain = 'Audio'
        elif 'cs.RO' in cats: domain = 'Robotics'
        else: domain = 'Other'
        e['domain'] = domain
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

    print(f"Domain breakdown: {domain_counts}")

    # Year distribution
    years = {}
    for e in candidates:
        y = e['published'][:4]
        years[y] = years.get(y, 0) + 1
    print(f"\nYear distribution:")
    for y in sorted(years):
        bar = '█' * (years[y] // 3)
        print(f"  {y}: {bar} ({years[y]})")

    # Save
    output = DATA_DIR / 'arxiv_ablation_candidates_v2.json'
    with open(output, 'w') as f:
        json.dump(candidates, f, indent=2, default=str)
    print(f"\nSaved {len(candidates)} candidates to {output}")


if __name__ == '__main__':
    main()
