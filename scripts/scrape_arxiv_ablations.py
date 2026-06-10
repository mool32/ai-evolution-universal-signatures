"""
arXiv scraper for papers with ablation studies.
Step 1: Find candidate papers via arXiv API
Step 2: Download PDFs and extract ablation tables (next script)
"""

import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import json
import time
import os
from pathlib import Path

DATA_DIR = Path('/Users/teo/Desktop/research/ai_evolution/data')
ARXIV_API = 'http://export.arxiv.org/api/query'

# ── Search queries targeting ablation studies ─────────────────────────

QUERIES = [
    # Direct ablation study mentions
    'all:"ablation study" AND (cat:cs.CV OR cat:cs.LG OR cat:cs.CL)',
    'all:"ablation experiment" AND (cat:cs.CV OR cat:cs.LG OR cat:cs.CL)',
    'all:"ablation analysis" AND (cat:cs.CV OR cat:cs.LG OR cat:cs.CL)',

    # Architecture papers likely to have ablations
    'ti:"neural architecture" AND all:"ablation" AND (cat:cs.CV OR cat:cs.LG)',
    'all:"component analysis" AND all:"baseline" AND (cat:cs.LG OR cat:cs.CV)',

    # Specific architecture families
    'ti:transformer AND all:"ablation" AND cat:cs.CL',
    'ti:transformer AND all:"ablation" AND cat:cs.CV',
    'ti:ResNet OR ti:DenseNet OR ti:EfficientNet AND all:"ablation"',
    'ti:diffusion AND all:"ablation" AND (cat:cs.CV OR cat:cs.LG)',
    'ti:"mixture of experts" AND all:"ablation"',
    'ti:GAN AND all:"ablation" AND cat:cs.CV',
    'ti:BERT OR ti:GPT OR ti:"language model" AND all:"ablation" AND cat:cs.CL',
]


def search_arxiv(query, max_results=100, start=0):
    """Query arXiv API and return parsed results."""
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
    ns = {'atom': 'http://www.w3.org/2005/Atom',
          'arxiv': 'http://arxiv.org/schemas/atom'}

    entries = []
    for entry in root.findall('atom:entry', ns):
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        summary = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
        arxiv_id = entry.find('atom:id', ns).text.split('/abs/')[-1]
        published = entry.find('atom:published', ns).text[:10]

        # Get categories
        categories = [c.get('term') for c in entry.findall('atom:category', ns)]

        # Get PDF link
        pdf_link = None
        for link in entry.findall('atom:link', ns):
            if link.get('title') == 'pdf':
                pdf_link = link.get('href')

        # Authors
        authors = [a.find('atom:name', ns).text
                   for a in entry.findall('atom:author', ns)]

        entries.append({
            'arxiv_id': arxiv_id,
            'title': title,
            'authors': authors[:5],  # first 5
            'published': published,
            'categories': categories,
            'pdf_url': pdf_link,
            'abstract': summary[:500],
        })

    return entries


def filter_likely_ablation(entries):
    """Score papers by likelihood of containing useful ablation tables."""
    scored = []
    for e in entries:
        score = 0
        text = (e['title'] + ' ' + e['abstract']).lower()

        # Positive signals
        if 'ablation' in text: score += 3
        if 'ablation study' in text: score += 2
        if 'ablation experiment' in text: score += 2
        if 'component analysis' in text: score += 1
        if 'we remove' in text or 'removing' in text: score += 2
        if 'without' in text and ('module' in text or 'component' in text): score += 2
        if 'table' in text and ('performance' in text or 'accuracy' in text): score += 1
        if any(kw in text for kw in ['imagenet', 'coco', 'glue', 'squad', 'wmt']): score += 1
        if 'architecture' in text: score += 1
        if 'novel' in text or 'propose' in text: score += 1

        # Negative signals (surveys, meta-analyses less useful)
        if 'survey' in e['title'].lower(): score -= 3
        if 'review' in e['title'].lower() and 'peer' not in text: score -= 2

        e['ablation_score'] = score
        if score >= 3:
            scored.append(e)

    return sorted(scored, key=lambda x: -x['ablation_score'])


def main():
    print("Searching arXiv for papers with ablation studies...")
    print(f"Running {len(QUERIES)} queries\n")

    all_entries = {}  # deduplicate by arxiv_id

    for i, query in enumerate(QUERIES):
        print(f"Query {i+1}/{len(QUERIES)}: {query[:80]}...")
        entries = search_arxiv(query, max_results=100)
        new = 0
        for e in entries:
            if e['arxiv_id'] not in all_entries:
                all_entries[e['arxiv_id']] = e
                new += 1
        print(f"  Found {len(entries)} results, {new} new")
        time.sleep(3)  # respect rate limit

    print(f"\nTotal unique papers: {len(all_entries)}")

    # Filter for likely ablation papers
    candidates = filter_likely_ablation(list(all_entries.values()))
    print(f"High-confidence ablation papers: {len(candidates)}")

    # Save results
    output_path = DATA_DIR / 'arxiv_ablation_candidates.json'
    with open(output_path, 'w') as f:
        json.dump(candidates, f, indent=2, default=str)
    print(f"\nSaved to {output_path}")

    # Print top 30
    print(f"\nTop 30 candidates:")
    print(f"{'Score':>5} {'Year':<6} {'Title':<80}")
    print('-' * 95)
    for e in candidates[:30]:
        title = e['title'][:77] + '...' if len(e['title']) > 80 else e['title']
        print(f"{e['ablation_score']:>5} {e['published'][:4]:<6} {title}")

    # Year distribution
    years = {}
    for e in candidates:
        y = e['published'][:4]
        years[y] = years.get(y, 0) + 1
    print(f"\nYear distribution of candidates:")
    for y in sorted(years):
        print(f"  {y}: {'█' * (years[y] // 2)} ({years[y]})")


if __name__ == '__main__':
    main()
