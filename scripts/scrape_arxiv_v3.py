"""
arXiv scraper v3: additional queries to find 200+ more ablation papers.
Focuses on areas underrepresented in v2: RL, Graph, Medical, recent 2024-2025.
"""

import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import json
import time
from pathlib import Path

DATA_DIR = Path('/Users/teo/Desktop/research/ai_evolution/data')
ARXIV_API = 'http://export.arxiv.org/api/query'

# Load already-found IDs to avoid duplicates
existing_ids = set()
for fname in ['arxiv_ablation_candidates.json', 'arxiv_ablation_candidates_v2.json']:
    p = DATA_DIR / fname
    if p.exists():
        with open(p) as f:
            for entry in json.load(f):
                existing_ids.add(entry['arxiv_id'])
print(f"Already known: {len(existing_ids)} papers")

QUERIES = [
    # Broader ablation searches with higher max_results
    'all:"ablation study" AND all:"table" AND cat:cs.CV',
    'all:"ablation study" AND all:"table" AND cat:cs.CL',
    'all:"ablation study" AND all:"table" AND cat:cs.LG',
    'all:"ablation experiment" AND all:"accuracy" AND cat:cs.CV',
    'all:"ablation experiment" AND all:"accuracy" AND cat:cs.CL',

    # Architecture-specific (more specific to get different papers)
    'ti:"image classification" AND all:"ablation"',
    'ti:"semantic segmentation" AND all:"ablation"',
    'ti:"instance segmentation" AND all:"ablation"',
    'ti:"action recognition" AND all:"ablation"',
    'ti:"face recognition" AND all:"ablation"',
    'ti:"super resolution" AND all:"ablation"',
    'ti:"image generation" AND all:"ablation"',
    'ti:"text classification" AND all:"ablation"',
    'ti:"named entity" AND all:"ablation"',
    'ti:"sentiment analysis" AND all:"ablation"',
    'ti:"dialogue" AND all:"ablation"',
    'ti:"recommendation" AND all:"ablation"',

    # RL specific
    'ti:"deep reinforcement" AND all:"ablation"',
    'ti:"policy gradient" AND all:"ablation"',
    'ti:"model-based RL" AND all:"ablation"',

    # Graph specific
    'ti:"graph transformer" AND all:"ablation"',
    'ti:"graph attention" AND all:"ablation"',
    'ti:"node classification" AND all:"ablation"',

    # Recent (2024-2025)
    'all:"ablation study" AND cat:cs.CV AND submittedDate:[202401 TO 202612]',
    'all:"ablation study" AND cat:cs.CL AND submittedDate:[202401 TO 202612]',
    'all:"ablation" AND ti:Mamba AND submittedDate:[202401 TO 202612]',
    'all:"ablation" AND ti:diffusion AND submittedDate:[202401 TO 202612]',
    'all:"ablation" AND ti:LLM AND submittedDate:[202401 TO 202612]',

    # Medical/scientific
    'ti:"medical imaging" AND all:"ablation"',
    'ti:"drug discovery" AND all:"ablation"',
    'ti:"protein" AND all:"ablation" AND cat:cs.LG',

    # Multimodal / VLM
    'ti:"visual question" AND all:"ablation"',
    'ti:"image captioning" AND all:"ablation"',
    'ti:"video understanding" AND all:"ablation"',

    # Efficiency / architecture search
    'ti:"neural architecture search" AND all:"ablation"',
    'ti:"model compression" AND all:"ablation"',
    'ti:"pruning" AND all:"ablation" AND cat:cs.LG',
    'ti:"quantization" AND all:"ablation"',
]


def search_arxiv(query, max_results=200):
    params = urllib.parse.urlencode({
        'search_query': query, 'start': 0,
        'max_results': max_results, 'sortBy': 'relevance', 'sortOrder': 'descending'
    })
    try:
        with urllib.request.urlopen(f'{ARXIV_API}?{params}', timeout=30) as resp:
            root = ET.fromstring(resp.read())
    except Exception as e:
        print(f"  Error: {e}")
        return []
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    entries = []
    for entry in root.findall('atom:entry', ns):
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        summary = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
        arxiv_id = entry.find('atom:id', ns).text.split('/abs/')[-1]
        if arxiv_id in existing_ids:
            continue
        published = entry.find('atom:published', ns).text[:10]
        categories = [c.get('term') for c in entry.findall('atom:category', ns)]
        pdf_link = None
        for link in entry.findall('atom:link', ns):
            if link.get('title') == 'pdf':
                pdf_link = link.get('href')
        authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns)]
        entries.append({
            'arxiv_id': arxiv_id, 'title': title, 'authors': authors[:5],
            'published': published, 'categories': categories,
            'pdf_url': pdf_link, 'abstract': summary[:500],
        })
    return entries


def score_paper(e):
    text = (e['title'] + ' ' + e['abstract']).lower()
    score = 0
    if 'ablation study' in text: score += 3
    if 'ablation experiment' in text: score += 3
    if 'ablation' in text: score += 2
    if 'we remove' in text or 'removing' in text: score += 2
    if 'without' in text and ('module' in text or 'component' in text): score += 2
    for kw in ['imagenet', 'coco', 'glue', 'squad', 'wmt', 'cifar', 'ade20k', 'librispeech']:
        if kw in text: score += 1; break
    if 'propose' in text or 'we introduce' in text: score += 1
    if 'architecture' in text or 'backbone' in text: score += 1
    if 'survey' in e['title'].lower(): score -= 5
    if 'review' in e['title'].lower(): score -= 3
    return score


def main():
    print(f"Running {len(QUERIES)} queries...")
    all_new = {}
    for i, query in enumerate(QUERIES):
        print(f"[{i+1}/{len(QUERIES)}] {query[:65]}...")
        entries = search_arxiv(query, 200)
        new = 0
        for e in entries:
            if e['arxiv_id'] not in all_new and e['arxiv_id'] not in existing_ids:
                all_new[e['arxiv_id']] = e
                new += 1
        print(f"  → {len(entries)} results, {new} new")
        time.sleep(3)

    print(f"\nNew unique papers: {len(all_new)}")

    for e in all_new.values():
        e['ablation_score'] = score_paper(e)

    candidates = sorted([e for e in all_new.values() if e['ablation_score'] >= 4],
                        key=lambda x: -x['ablation_score'])
    print(f"High-confidence (score≥4): {len(candidates)}")

    output = DATA_DIR / 'arxiv_ablation_candidates_v3.json'
    with open(output, 'w') as f:
        json.dump(candidates, f, indent=2, default=str)
    print(f"Saved to {output}")


if __name__ == '__main__':
    main()
