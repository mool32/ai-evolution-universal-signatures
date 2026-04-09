"""
Batch extraction of ablation data from arXiv papers.
Processes papers in batches, saves progress incrementally.
Uses pdftotext + Claude API for extraction.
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
OUTPUT_FILE = DATA_DIR / 'extracted_ablations_v2.json'

import anthropic

EXTRACTION_PROMPT = """You are extracting ablation study data from a machine learning paper.

Find ALL ablation tables/experiments in this paper where ONE component is changed at a time.
For each experiment, extract:

1. base_model: the full/best model name
2. base_metric: the metric value for the full model (number)
3. metric_name: what metric (e.g., "top1_accuracy_imagenet", "bleu_wmt_en_de", "mAP_coco")
4. ablation_description: what was changed/removed (be specific and concise)
5. ablation_metric: the metric value after the change (number)
6. higher_is_better: true if higher metric = better performance
7. mutation_type: "major" (removing entire component/module), "minor" (changing hyperparameter/variant), or "intermediate" (replacing with simpler alternative)

Return ONLY a JSON array. Example:
[{
  "base_model": "ResNet-110",
  "base_metric": 93.57,
  "metric_name": "top1_accuracy_cifar10",
  "ablation_description": "remove skip connections",
  "ablation_metric": 84.95,
  "higher_is_better": true,
  "mutation_type": "major"
}]

Rules:
- Include EVERY row from ablation tables where a single change is made
- Skip rows that ADD new components (we want removals/substitutions/downgrades)
- Use exact numbers from the paper
- If multiple metrics, prefer the primary benchmark metric
- If no ablation data found, return: []
- Do NOT include scaling experiments (just bigger/smaller model) unless they change architecture"""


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
    except Exception as e:
        print(f"    DL fail: {e}")
        return None


def pdf_to_text(pdf_path):
    try:
        result = subprocess.run(
            ['pdftotext', '-layout', str(pdf_path), '-'],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and len(result.stdout) > 500:
            return result.stdout
    except:
        pass
    return None


def find_ablation_section(text, max_chars=25000):
    """Extract text around ablation sections for focused extraction."""
    lower = text.lower()

    # Find all ablation mentions
    positions = []
    start = 0
    while True:
        idx = lower.find('ablation', start)
        if idx < 0:
            break
        positions.append(idx)
        start = idx + 1

    if not positions:
        # Try table mentions as fallback
        for kw in ['table', 'comparison', 'baseline']:
            idx = lower.find(kw)
            if idx > 0:
                positions.append(idx)

    if not positions:
        # Just take the second half (results section)
        mid = len(text) // 3
        return text[mid:mid + max_chars]

    # Take text around the median ablation mention
    center = positions[len(positions) // 2]
    start = max(0, center - 8000)
    return text[start:start + max_chars]


def extract_with_claude(text, paper_info, client):
    focused = find_ablation_section(text)

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": f"""Paper: {paper_info.get('title', 'Unknown')}
Year: {paper_info.get('published', 'Unknown')[:4]}
Categories: {', '.join(paper_info.get('categories', [])[:3])}

{EXTRACTION_PROMPT}

Paper text (focused on ablation sections):
---
{focused}
---"""
        }]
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

    if higher_better:
        delta = ablated - base
    else:
        delta = base - ablated

    delta_relative = delta / abs(base) if base != 0 else 0
    return delta, delta_relative


def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {'processed': [], 'failed': [], 'all_ablations': []}


def save_progress(progress):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2, default=str)


def main():
    candidates_path = DATA_DIR / 'arxiv_ablation_candidates_v2.json'
    with open(candidates_path) as f:
        candidates = json.load(f)

    max_papers = int(sys.argv[1]) if len(sys.argv) > 1 else 100

    progress = load_progress()
    processed_ids = set(progress['processed'])

    client = anthropic.Anthropic()

    # Filter to unprocessed papers
    to_process = [c for c in candidates if c['arxiv_id'] not in processed_ids][:max_papers]

    print(f"Papers to process: {len(to_process)} (already done: {len(processed_ids)})")
    print(f"Existing ablation entries: {len(progress['all_ablations'])}")

    for i, paper in enumerate(to_process):
        arxiv_id = paper['arxiv_id']
        title = paper['title'][:60]
        print(f"\n[{i+1}/{len(to_process)}] {title}...")

        # Download
        pdf_path = download_pdf(arxiv_id)
        if not pdf_path:
            progress['failed'].append(arxiv_id)
            progress['processed'].append(arxiv_id)
            save_progress(progress)
            continue

        # Extract text
        text = pdf_to_text(pdf_path)
        if not text:
            print("    No text extracted")
            progress['failed'].append(arxiv_id)
            progress['processed'].append(arxiv_id)
            save_progress(progress)
            continue

        if 'ablation' not in text.lower():
            print("    No ablation mention")
            progress['processed'].append(arxiv_id)
            save_progress(progress)
            continue

        # Extract with Claude
        try:
            ablations = extract_with_claude(text, paper, client)
        except anthropic.RateLimitError:
            print("    Rate limited, waiting 60s...")
            time.sleep(60)
            try:
                ablations = extract_with_claude(text, paper, client)
            except Exception as e:
                print(f"    Failed again: {e}")
                progress['failed'].append(arxiv_id)
                progress['processed'].append(arxiv_id)
                save_progress(progress)
                continue
        except Exception as e:
            print(f"    API error: {e}")
            progress['failed'].append(arxiv_id)
            progress['processed'].append(arxiv_id)
            save_progress(progress)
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
                    a['domain'] = paper.get('domain', 'Unknown')
                    progress['all_ablations'].append(a)
                    valid += 1
                except (ValueError, KeyError, TypeError) as e:
                    pass
            print(f"    ✓ {valid} ablation entries extracted")
        else:
            print("    No ablation data found in paper")

        progress['processed'].append(arxiv_id)
        save_progress(progress)
        time.sleep(1)  # rate limit

    # Final save
    save_progress(progress)

    # Also save as clean JSON
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(progress['all_ablations'], f, indent=2)

    print(f"\n{'='*60}")
    print(f"BATCH EXTRACTION COMPLETE")
    print(f"{'='*60}")
    print(f"  Papers processed: {len(progress['processed'])}")
    print(f"  Papers failed: {len(progress['failed'])}")
    print(f"  Total ablation entries: {len(progress['all_ablations'])}")
    print(f"  Output: {OUTPUT_FILE}")


if __name__ == '__main__':
    main()
