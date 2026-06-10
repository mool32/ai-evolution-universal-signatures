"""
Batch extraction for v3 candidates.
Reads from arxiv_ablation_candidates_v3.json,
appends to existing extraction_progress.json.
"""

import json
import os
import sys
import time
import subprocess
import urllib.request
from pathlib import Path

DATA_DIR = Path('/Users/teo/Desktop/research/ai_evolution/data')
PDF_DIR = DATA_DIR / 'pdfs'
PDF_DIR.mkdir(exist_ok=True)

PROGRESS_FILE = DATA_DIR / 'extraction_progress.json'

import anthropic

EXTRACTION_PROMPT = """You are extracting ablation study data from a machine learning paper.

Find ALL ablation tables/experiments where ONE component is changed at a time.
For each, extract:
1. base_model: full/best model name
2. base_metric: metric value for full model (number)
3. metric_name: what metric (e.g. "top1_accuracy_imagenet")
4. ablation_description: what was changed/removed (concise)
5. ablation_metric: metric value after change (number)
6. higher_is_better: true if higher = better
7. mutation_type: "major" (remove component), "minor" (change hyperparameter), "intermediate" (replace with simpler)

Return ONLY a JSON array. If no ablation data: []
Only include single-change experiments. Skip additions. Use exact numbers."""


def download_pdf(arxiv_id):
    clean_id = arxiv_id.replace('/', '_')
    pdf_path = PDF_DIR / f"{clean_id}.pdf"
    if pdf_path.exists():
        return pdf_path
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 research-bot'})
        with urllib.request.urlopen(req, timeout=30) as response:
            with open(pdf_path, 'wb') as f:
                f.write(response.read())
        return pdf_path
    except:
        return None


def pdf_to_text(pdf_path):
    try:
        result = subprocess.run(['pdftotext', '-layout', str(pdf_path), '-'],
                                capture_output=True, text=True, timeout=30)
        if result.returncode == 0 and len(result.stdout) > 500:
            return result.stdout
    except:
        pass
    return None


def find_ablation_section(text, max_chars=25000):
    lower = text.lower()
    positions = []
    start = 0
    while True:
        idx = lower.find('ablation', start)
        if idx < 0: break
        positions.append(idx)
        start = idx + 1
    if not positions:
        mid = len(text) // 3
        return text[mid:mid + max_chars]
    center = positions[len(positions) // 2]
    start = max(0, center - 8000)
    return text[start:start + max_chars]


def extract_with_claude(text, paper_info, client):
    focused = find_ablation_section(text)
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[{"role": "user", "content": f"""Paper: {paper_info.get('title', 'Unknown')}
Year: {paper_info.get('published', 'Unknown')[:4]}
Categories: {', '.join(paper_info.get('categories', [])[:3])}

{EXTRACTION_PROMPT}

Paper text:
---
{focused}
---"""}]
    )
    response_text = message.content[0].text
    try:
        start = response_text.find('[')
        end = response_text.rfind(']') + 1
        if start >= 0 and end > start:
            return json.loads(response_text[start:end])
    except json.JSONDecodeError:
        pass
    return []


def compute_delta(entry):
    base = float(entry['base_metric'])
    ablated = float(entry['ablation_metric'])
    higher_better = entry.get('higher_is_better', True)
    delta = (ablated - base) if higher_better else (base - ablated)
    delta_relative = delta / abs(base) if base != 0 else 0
    return delta, delta_relative


def main():
    candidates_path = DATA_DIR / 'arxiv_ablation_candidates_v3.json'
    if not candidates_path.exists():
        print("No v3 candidates yet — run scrape_arxiv_v3.py first")
        return

    with open(candidates_path) as f:
        candidates = json.load(f)

    # Load existing progress
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            progress = json.load(f)
    else:
        progress = {'processed': [], 'failed': [], 'all_ablations': []}

    processed_ids = set(progress['processed'])
    to_process = [c for c in candidates if c['arxiv_id'] not in processed_ids]

    max_papers = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    to_process = to_process[:max_papers]

    print(f"V3 candidates: {len(candidates)} total, {len(to_process)} to process")
    print(f"Existing ablations: {len(progress['all_ablations'])}")

    client = anthropic.Anthropic()

    for i, paper in enumerate(to_process):
        arxiv_id = paper['arxiv_id']
        print(f"\n[{i+1}/{len(to_process)}] {paper['title'][:55]}...")

        pdf_path = download_pdf(arxiv_id)
        if not pdf_path:
            progress['failed'].append(arxiv_id)
            progress['processed'].append(arxiv_id)
            with open(PROGRESS_FILE, 'w') as f: json.dump(progress, f, indent=2, default=str)
            continue

        text = pdf_to_text(pdf_path)
        if not text or 'ablation' not in text.lower():
            progress['processed'].append(arxiv_id)
            with open(PROGRESS_FILE, 'w') as f: json.dump(progress, f, indent=2, default=str)
            continue

        try:
            ablations = extract_with_claude(text, paper, client)
        except anthropic.RateLimitError:
            print("    Rate limited, waiting 60s...")
            time.sleep(60)
            try:
                ablations = extract_with_claude(text, paper, client)
            except Exception as e:
                print(f"    Failed: {e}")
                progress['failed'].append(arxiv_id)
                progress['processed'].append(arxiv_id)
                with open(PROGRESS_FILE, 'w') as f: json.dump(progress, f, indent=2, default=str)
                continue
        except Exception as e:
            print(f"    Error: {e}")
            progress['failed'].append(arxiv_id)
            progress['processed'].append(arxiv_id)
            with open(PROGRESS_FILE, 'w') as f: json.dump(progress, f, indent=2, default=str)
            time.sleep(5)
            continue

        if ablations:
            valid = 0
            for a in ablations:
                try:
                    delta, delta_rel = compute_delta(a)
                    a['delta'] = delta
                    a['delta_relative'] = delta_rel
                    a['arxiv_id'] = arxiv_id
                    a['paper_title'] = paper['title']
                    a['year'] = paper['published'][:4]
                    cats = paper.get('categories', [])
                    if 'cs.CV' in cats: a['domain'] = 'CV'
                    elif 'cs.CL' in cats: a['domain'] = 'NLP'
                    elif 'cs.SD' in cats: a['domain'] = 'Audio'
                    else: a['domain'] = 'Other'
                    progress['all_ablations'].append(a)
                    valid += 1
                except:
                    pass
            print(f"    ✓ {valid} entries")
        else:
            print(f"    No data")

        progress['processed'].append(arxiv_id)
        with open(PROGRESS_FILE, 'w') as f: json.dump(progress, f, indent=2, default=str)
        time.sleep(1)

    print(f"\n{'='*50}")
    print(f"Done. Total ablations: {len(progress['all_ablations'])}")


if __name__ == '__main__':
    main()
