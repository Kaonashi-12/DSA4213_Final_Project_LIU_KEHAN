"""
Hard Negative Mining
Generates hard negatives for both reranker training and retriever stage-2 training
Uses trained retriever to find top-K candidates, filters out correct answer
"""

import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
import torch.nn.functional as F
from tqdm import tqdm

# Paths
BASE_DIR = Path("/root/Final_Project/Data")
MODEL_DIR = Path("/root/Final_Project/models/retriever_bert_lora/final_model")
TRAIN_FILE = BASE_DIR / "training_splits" / "train.json"
VAL_FILE = BASE_DIR / "training_splits" / "val.json"
OUTPUT_DIR = BASE_DIR / "hard_negatives"

OUTPUT_DIR.mkdir(exist_ok=True)

# Config
TOP_K = 20  # Retrieve top-20 candidates
NUM_NEGATIVES = 19  # Keep top-19 negatives (excluding correct answer)

def mean_pooling(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

class BiEncoder:
    def __init__(self, model_path, device):
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        base_model = AutoModel.from_pretrained("bert-base-uncased")
        self.model = PeftModel.from_pretrained(base_model, model_path).to(device)
        self.device = device
        self.model.eval()
    
    def encode(self, texts, batch_size=64):
        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                encoded = self.tokenizer(batch, padding=True, truncation=True, 
                                        max_length=128, return_tensors='pt')
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                outputs = self.model(**encoded)
                embeddings = mean_pooling(outputs.last_hidden_state, encoded['attention_mask'])
                embeddings = F.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu())
        
        return torch.cat(all_embeddings, dim=0)

def mine_hard_negatives(data, model, split_name):
    """
    Mine hard negatives from retrieval results
    Returns data suitable for both reranker and stage-2 retriever training
    """
    print(f"\n{'='*80}")
    print(f"Mining hard negatives for {split_name} set")
    print(f"{'='*80}")
    
    queries = [item['query'] for item in data]
    passages = [item['positive'] for item in data]
    
    print(f"Encoding {len(queries)} queries...")
    query_embeds = model.encode(queries, batch_size=64).to(model.device)
    
    print(f"Encoding {len(passages)} passages...")
    passage_embeds = model.encode(passages, batch_size=64).to(model.device)
    
    print("Computing similarity matrix...")
    similarity_matrix = torch.matmul(query_embeds, passage_embeds.t())
    
    # Mine hard negatives
    hard_negative_data = []
    
    print("Mining hard negatives...")
    for idx in tqdm(range(len(queries))):
        query = queries[idx]
        correct_passage = passages[idx]
        correct_passage_id = data[idx]['passage_id']
        paper_id = data[idx]['paper_id']
        
        # Get top-K candidates
        scores, topk_indices = similarity_matrix[idx].topk(TOP_K)
        topk_indices = topk_indices.cpu().numpy()
        scores = scores.cpu().numpy()
        
        # Filter out correct answer and collect negatives
        hard_negatives = []
        for rank, (passage_idx, score) in enumerate(zip(topk_indices, scores)):
            if passage_idx == idx:
                # This is the correct answer
                correct_rank = rank + 1
                correct_score = float(score)
                continue
            
            if len(hard_negatives) >= NUM_NEGATIVES:
                break
            
            hard_negatives.append({
                'passage': passages[passage_idx],
                'passage_id': data[passage_idx]['passage_id'],
                'score': float(score),
                'rank': rank + 1
            })
        
        # Store in format suitable for both tasks
        sample = {
            'query': query,
            'positive': correct_passage,
            'positive_id': correct_passage_id,
            'positive_score': correct_score if 'correct_score' in locals() else None,
            'positive_rank': correct_rank if 'correct_rank' in locals() else None,
            'paper_id': paper_id,
            'hard_negatives': hard_negatives,
            'num_negatives': len(hard_negatives)
        }
        
        hard_negative_data.append(sample)
    
    return hard_negative_data

def create_reranker_dataset(hard_negative_data):
    """
    Convert to reranker format: flat list of (query, passage, label) tuples
    """
    reranker_data = []
    
    for sample in hard_negative_data:
        query = sample['query']
        
        # Positive sample
        reranker_data.append({
            'query': query,
            'passage': sample['positive'],
            'label': 1,
            'passage_id': sample['positive_id']
        })
        
        # Negative samples
        for neg in sample['hard_negatives']:
            reranker_data.append({
                'query': query,
                'passage': neg['passage'],
                'label': 0,
                'passage_id': neg['passage_id']
            })
    
    return reranker_data

def create_stage2_dataset(hard_negative_data):
    """
    Convert to stage-2 retriever format: (query, positive, negatives) tuples
    Same format as original training data but with hard negatives
    """
    stage2_data = []
    
    for sample in hard_negative_data:
        stage2_data.append({
            'query': sample['query'],
            'positive': sample['positive'],
            'positive_id': sample['positive_id'],
            'negatives': [neg['passage'] for neg in sample['hard_negatives']],
            'negative_ids': [neg['passage_id'] for neg in sample['hard_negatives']],
            'paper_id': sample['paper_id']
        })
    
    return stage2_data

def print_statistics(data, split_name):
    """Print mining statistics"""
    print(f"\n{'='*80}")
    print(f"Statistics for {split_name}")
    print(f"{'='*80}")
    
    total_queries = len(data)
    total_negatives = sum(len(s['hard_negatives']) for s in data)
    avg_negatives = total_negatives / total_queries
    
    # Analyze positive ranks
    positive_ranks = [s['positive_rank'] for s in data if s['positive_rank'] is not None]
    correct_in_topk = sum(1 for r in positive_ranks if r <= TOP_K)
    
    print(f"Total queries: {total_queries:,}")
    print(f"Total hard negatives: {total_negatives:,}")
    print(f"Avg negatives per query: {avg_negatives:.1f}")
    print(f"\nPositive answer statistics:")
    print(f"  Correct in Top-{TOP_K}: {correct_in_topk}/{len(positive_ranks)} ({correct_in_topk/len(positive_ranks)*100:.2f}%)")
    if positive_ranks:
        print(f"  Avg rank: {sum(positive_ranks)/len(positive_ranks):.1f}")
        print(f"  Median rank: {sorted(positive_ranks)[len(positive_ranks)//2]}")
    
    # Sample a few examples
    print(f"\nSample hard negatives (first query):")
    sample = data[0]
    print(f"Query: {sample['query'][:80]}...")
    print(f"Positive (rank {sample['positive_rank']}): {sample['positive'][:80]}...")
    for i, neg in enumerate(sample['hard_negatives'][:3], 1):
        print(f"Negative {i} (rank {neg['rank']}, score {neg['score']:.4f}): {neg['passage'][:80]}...")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load model
    print("\nLoading trained retriever...")
    model = BiEncoder(MODEL_DIR, device)
    
    # Process train and val sets
    for split_name, data_file in [('train', TRAIN_FILE), ('val', VAL_FILE)]:
        print(f"\nProcessing {split_name} set...")
        
        with open(data_file) as f:
            data = json.load(f)
        
        print(f"Loaded {len(data):,} samples")
        
        # Mine hard negatives
        hard_negative_data = mine_hard_negatives(data, model, split_name)
        
        # Print statistics
        print_statistics(hard_negative_data, split_name)
        
        # Save raw hard negative data
        raw_output = OUTPUT_DIR / f"{split_name}_hard_negatives.json"
        with open(raw_output, 'w', encoding='utf-8') as f:
            json.dump(hard_negative_data, f, indent=2, ensure_ascii=False)
        print(f"\nSaved raw hard negatives to {raw_output}")
        
        # Create reranker format
        reranker_data = create_reranker_dataset(hard_negative_data)
        reranker_output = OUTPUT_DIR / f"{split_name}_reranker.json"
        with open(reranker_output, 'w', encoding='utf-8') as f:
            json.dump(reranker_data, f, indent=2, ensure_ascii=False)
        print(f"Saved reranker data to {reranker_output}")
        print(f"  Format: {len(reranker_data):,} (query, passage, label) pairs")
        
        # Create stage-2 format
        stage2_data = create_stage2_dataset(hard_negative_data)
        stage2_output = OUTPUT_DIR / f"{split_name}_stage2.json"
        with open(stage2_output, 'w', encoding='utf-8') as f:
            json.dump(stage2_data, f, indent=2, ensure_ascii=False)
        print(f"Saved stage-2 data to {stage2_output}")
        print(f"  Format: {len(stage2_data):,} (query, positive, negatives) tuples")
    
    print("\n" + "="*80)
    print("Hard negative mining complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*80)

if __name__ == "__main__":
    main()
