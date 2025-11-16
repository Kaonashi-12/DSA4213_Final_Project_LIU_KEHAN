"""
Prepare training data for retrieval model
Splits by paper, adds passage text, saves train/val/test splits
"""

import json
import pickle
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

# Paths
BASE_DIR = Path(r"E:\Github\DSA4213\Final_Project\Data")
QUERIES_FILE = BASE_DIR / "training_data" / "queries_full.json"
CORPUS_FILE = BASE_DIR / "corpus.pkl"
OUTPUT_DIR = BASE_DIR / "training_splits"

OUTPUT_DIR.mkdir(exist_ok=True)

print("="*80)
print("Data Preparation for Training")
print("="*80)

# Load data
print("\nLoading queries and corpus...")
with open(QUERIES_FILE,encoding = 'UTF-8') as f:
    queries = json.load(f)

with open(CORPUS_FILE, 'rb') as f:
    corpus = pickle.load(f)

# Build passage index
passage_index = {p['passage_id']: p['text'] for p in corpus}
print(f"Loaded {len(queries):,} queries and {len(passage_index):,} passages")

# Group queries by paper
print("\nGrouping by paper...")
papers = defaultdict(list)
for qa in queries:
    papers[qa['paper_id']].append(qa)

print(f"Found {len(papers)} unique papers")

# Split papers (80/10/10)
print("\nSplitting papers...")
paper_ids = list(papers.keys())
train_papers, temp = train_test_split(paper_ids, test_size=0.2, random_state=42)
val_papers, test_papers = train_test_split(temp, test_size=0.5, random_state=42)

# Collect QA pairs for each split
splits = {'train': train_papers, 'val': val_papers, 'test': test_papers}
results = {}

for split_name, paper_list in splits.items():
    qa_pairs = []
    
    for paper_id in paper_list:
        for qa in papers[paper_id]:
            passage_id = qa['positive']
            
            # Skip if passage not in corpus
            if passage_id not in passage_index:
                continue
            
            qa_pairs.append({
                'query': qa['query'],
                'positive': passage_index[passage_id],
                'passage_id': passage_id,
                'paper_id': paper_id
            })
    
    results[split_name] = qa_pairs

# Save splits
print("\nSaving splits...")
for split_name, qa_pairs in results.items():
    output_file = OUTPUT_DIR / f"{split_name}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
    print(f"  {split_name}: {len(qa_pairs):,} QA pairs -> {output_file.name}")

# Save statistics
stats = {
    'total_queries': len(queries),
    'total_papers': len(papers),
    'splits': {
        'train': {'papers': len(train_papers), 'qa_pairs': len(results['train'])},
        'val': {'papers': len(val_papers), 'qa_pairs': len(results['val'])},
        'test': {'papers': len(test_papers), 'qa_pairs': len(results['test'])}
    }
}

stats_file = OUTPUT_DIR / "split_statistics.json"
with open(stats_file, 'w') as f:
    json.dump(stats, f, indent=2)

# Print summary
print("\n" + "="*80)
print("Summary")
print("="*80)
print(f"Total: {len(queries):,} queries from {len(papers)} papers")
print(f"\nTrain: {len(train_papers)} papers ({len(results['train']):,} QA pairs)")
print(f"Val:   {len(val_papers)} papers ({len(results['val']):,} QA pairs)")
print(f"Test:  {len(test_papers)} papers ({len(results['test']):,} QA pairs)")
print(f"\nSaved to: {OUTPUT_DIR}")
print("="*80)
