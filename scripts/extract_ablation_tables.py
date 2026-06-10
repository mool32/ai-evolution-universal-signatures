"""
Extract ablation data from arXiv papers using:
1. Download PDF from arXiv
2. Send to Claude API to extract ablation table data
3. Parse into structured format

Requires: ANTHROPIC_API_KEY environment variable
"""

import json
import os
import sys
import time
import subprocess
import base64
import urllib.request
from pathlib import Path

DATA_DIR = Path('/Users/teo/Desktop/research/ai_evolution/data')
PDF_DIR = DATA_DIR / 'pdfs'
PDF_DIR.mkdir(exist_ok=True)

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False
    print("WARNING: anthropic package not installed. Install with: pip install anthropic")


def download_pdf(arxiv_id, output_dir=PDF_DIR):
    """Download PDF from arXiv."""
    # Clean arxiv_id
    clean_id = arxiv_id.replace('/', '_')
    pdf_path = output_dir / f"{clean_id}.pdf"

    if pdf_path.exists():
        return pdf_path

    url = f"https://arxiv.org/pdf/{arxiv_id}"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as response:
            with open(pdf_path, 'wb') as f:
                f.write(response.read())
        print(f"  Downloaded: {clean_id}")
        return pdf_path
    except Exception as e:
        print(f"  Failed to download {arxiv_id}: {e}")
        return None


def pdf_to_text(pdf_path):
    """Convert PDF to text using available tools."""
    # Try pdftotext first
    try:
        result = subprocess.run(
            ['pdftotext', '-layout', str(pdf_path), '-'],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and len(result.stdout) > 500:
            return result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Try python-based extraction
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        if len(text) > 500:
            return text
    except ImportError:
        pass

    return None


EXTRACTION_PROMPT = """You are extracting ablation study data from a machine learning paper.

Find ALL ablation tables/experiments in this paper. For each ablation experiment, extract:

1. base_model: the full/best model name
2. base_metric: the metric value for the full model
3. metric_name: what metric is being used (e.g., "top1_accuracy_imagenet", "bleu_wmt_en_de", "mAP_coco")
4. ablation_description: what was changed/removed (be specific)
5. ablation_metric: the metric value after the change
6. higher_is_better: true if higher metric = better performance

Return ONLY a JSON array. Each element:
{
  "base_model": "...",
  "base_metric": <number>,
  "metric_name": "...",
  "ablation_description": "...",
  "ablation_metric": <number>,
  "higher_is_better": true/false
}

Rules:
- Include EVERY row from ablation tables
- Only include experiments that change ONE component at a time
- Skip rows that add new components (we want removals/substitutions)
- If a table shows "+ component" (adding), skip it unless there's a corresponding "- component" (removing)
- Use exact numbers from the paper
- If multiple metrics are reported, prefer the primary one (usually the first)

If no ablation data is found, return an empty array: []"""


def extract_with_claude(text, paper_info, max_chars=30000):
    """Use Claude API to extract ablation data from paper text."""
    if not HAS_ANTHROPIC:
        return None

    client = anthropic.Anthropic()

    # Truncate if too long (focus on methods + results sections)
    if len(text) > max_chars:
        # Try to find ablation section
        lower = text.lower()
        ablation_idx = lower.find('ablation')
        if ablation_idx > 0:
            start = max(0, ablation_idx - 5000)
            text = text[start:start + max_chars]
        else:
            # Take middle portion (skip intro, include results)
            mid = len(text) // 3
            text = text[mid:mid + max_chars]

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": f"""Paper: {paper_info.get('title', 'Unknown')}
Year: {paper_info.get('published', 'Unknown')[:4]}
Domain: {', '.join(paper_info.get('categories', [])[:3])}

{EXTRACTION_PROMPT}

Paper text (may be truncated):
---
{text}
---"""
        }]
    )

    response_text = message.content[0].text

    # Parse JSON from response
    try:
        # Find JSON array in response
        start = response_text.find('[')
        end = response_text.rfind(']') + 1
        if start >= 0 and end > start:
            data = json.loads(response_text[start:end])
            return data
    except json.JSONDecodeError:
        pass

    return []


def compute_delta(entry):
    """Compute fitness effect from ablation entry."""
    base = entry['base_metric']
    ablated = entry['ablation_metric']
    higher_better = entry.get('higher_is_better', True)

    if higher_better:
        delta = ablated - base  # negative = ablation hurt
    else:
        delta = base - ablated  # for error metrics: positive base - positive ablated

    delta_relative = delta / abs(base) if base != 0 else 0
    return delta, delta_relative


def process_papers(candidates_path, max_papers=50, start_from=0):
    """Process papers and extract ablation data."""
    with open(candidates_path) as f:
        candidates = json.load(f)

    print(f"Processing {min(max_papers, len(candidates))} papers (from {len(candidates)} candidates)")

    all_ablations = []
    processed = []
    errors = []

    for i, paper in enumerate(candidates[start_from:start_from + max_papers]):
        arxiv_id = paper['arxiv_id']
        print(f"\n[{i+1}/{max_papers}] {paper['title'][:70]}...")

        # Download PDF
        pdf_path = download_pdf(arxiv_id)
        if not pdf_path:
            errors.append({'arxiv_id': arxiv_id, 'error': 'download_failed'})
            continue

        # Convert to text
        text = pdf_to_text(pdf_path)
        if not text:
            errors.append({'arxiv_id': arxiv_id, 'error': 'text_extraction_failed'})
            print("  Could not extract text")
            continue

        # Check if text mentions ablation
        if 'ablation' not in text.lower():
            print("  No ablation mention in text, skipping")
            continue

        # Extract with Claude
        try:
            ablations = extract_with_claude(text, paper)
        except Exception as e:
            errors.append({'arxiv_id': arxiv_id, 'error': str(e)})
            print(f"  API error: {e}")
            time.sleep(5)
            continue

        if ablations:
            for a in ablations:
                delta, delta_rel = compute_delta(a)
                a['delta'] = delta
                a['delta_relative'] = delta_rel
                a['arxiv_id'] = arxiv_id
                a['paper_title'] = paper['title']
                a['year'] = paper['published'][:4]
                a['categories'] = paper['categories']

            all_ablations.extend(ablations)
            processed.append(arxiv_id)
            print(f"  Extracted {len(ablations)} ablation entries")
        else:
            print("  No ablation data found")

        time.sleep(1)  # rate limit

    # Save results
    output_path = DATA_DIR / 'extracted_ablations.json'
    with open(output_path, 'w') as f:
        json.dump(all_ablations, f, indent=2)

    # Also save as CSV for analysis
    if all_ablations:
        import csv
        csv_path = DATA_DIR / 'extracted_ablations.csv'
        keys = ['arxiv_id', 'paper_title', 'year', 'base_model', 'base_metric',
                'metric_name', 'ablation_description', 'ablation_metric',
                'higher_is_better', 'delta', 'delta_relative']
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_ablations)
        print(f"\nCSV saved to {csv_path}")

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  Papers processed: {len(processed)}")
    print(f"  Errors: {len(errors)}")
    print(f"  Total ablation entries: {len(all_ablations)}")
    print(f"  Results saved to: {output_path}")

    return all_ablations


if __name__ == '__main__':
    candidates_path = DATA_DIR / 'arxiv_ablation_candidates.json'

    if not candidates_path.exists():
        print("Run scrape_arxiv_ablations.py first!")
        sys.exit(1)

    max_papers = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    process_papers(candidates_path, max_papers=max_papers)
