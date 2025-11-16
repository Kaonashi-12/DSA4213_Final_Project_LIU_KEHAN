"""
Comprehensive Pipeline Evaluation: Stage 1 (Retriever) + Stage 2 (Reranker)

Features:
- Two evaluation modes: Strict (val-only) and Realistic (full-corpus)
- All checkpoints evaluation with incremental saving
- Recall@K, MRR, ranking metrics
"""

import json
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import time
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from peft import PeftModel, LoraConfig, get_peft_model

# ============================================================================
# Configuration
# ============================================================================

# Paths
BASE_DIR = Path("/root/Final_Project")
DATA_DIR = BASE_DIR / "Data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output" / "pipeline_evaluation"

# Data files
CORPUS_FILE = DATA_DIR / "corpus.pkl"
QA_FILE = DATA_DIR / "training_data" / "queries_full.json"
TRAIN_SPLIT = DATA_DIR / "training_splits" / "train.json"
VAL_SPLIT = DATA_DIR / "training_splits" / "val.json"

# Model directories
RETRIEVER_DIR = MODEL_DIR / "retriever_bert_lora"
RERANKER_DIR = MODEL_DIR / "reranker_bert_lora"
RETRIEVER_FINAL = RETRIEVER_DIR / "final_model"
RETRIEVER_CKPT_DIR = RETRIEVER_DIR / "checkpoints"
RERANKER_CKPT_DIR = RERANKER_DIR / "checkpoints"

# Training logs
RETRIEVER_LOG = RETRIEVER_DIR / "training_log.txt"
RERANKER_LOG = RERANKER_DIR / "training_log.txt"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Evaluation switches
EVAL_CONFIG = {
    'run_stage1': True,    # Evaluate retriever
    'run_stage2': True,    # Evaluate reranker
    'eval_mode': 'realistic'  # Options: 'strict', 'realistic', or 'both'
}

# Parameters
BATCH_SIZE = 2048  # Optimized for 32GB RAM  # Increased for faster processing with FP16
RETRIEVER_TOP_K = 50  # Retrieve top-50 for reranking (changed from 20)
RETRIEVER_TOP_K_EXTENDED = [50]  # Evaluate pipeline with top-50

# Caching
CACHE_DIR = OUTPUT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# ============================================================================
# Model Classes
# ============================================================================

class BiEncoder:
    """Bi-encoder retriever with LoRA"""
    
    def __init__(self, model_path, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        
        # Load base model and LoRA adapter (convert Path to str)
        base_model = AutoModel.from_pretrained("bert-base-uncased")
        self.model = PeftModel.from_pretrained(base_model, str(model_path)).to(device)
        self.model.eval()
    
    def encode(self, texts, batch_size=64):
        """Encode texts to embeddings with FP16"""
        all_embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                encoded = self.tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=128, return_tensors='pt'
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                # Use FP16 for faster inference
                with torch.cuda.amp.autocast():
                    outputs = self.model(**encoded)
                    embeddings = self._mean_pooling(
                        outputs.last_hidden_state, 
                        encoded['attention_mask']
                    )
                    embeddings = F.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu())
        
        return torch.cat(all_embeddings, dim=0)
    
    def _mean_pooling(self, token_embeddings, attention_mask):
        """Mean pooling with attention mask"""
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask


class CrossEncoder:
    """Cross-encoder reranker with LoRA"""
    
    def __init__(self, model_path, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path), num_labels=1
        ).to(device)
        self.model.eval()
    
    def score(self, queries, passages, batch_size=64):
        """Score query-passage pairs"""
        all_scores = []
        
        with torch.no_grad():
            for i in range(0, len(queries), batch_size):
                batch_q = queries[i:i+batch_size]
                batch_p = passages[i:i+batch_size]
                
                pairs = [f"{q} [SEP] {p}" for q, p in zip(batch_q, batch_p)]
                encoded = self.tokenizer(
                    pairs, padding=True, truncation=True,
                    max_length=512, return_tensors='pt'
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                logits = self.model(**encoded).logits.squeeze(-1)
                scores = torch.sigmoid(logits)
                all_scores.extend(scores.cpu().numpy())
        
        return np.array(all_scores)


# ============================================================================
# Data Loading
# ============================================================================

def load_qa_corpus():
    """Load QA pairs and build passage index"""
    print("Loading QA corpus...")
    
    with open(QA_FILE, encoding='utf-8') as f:
        qa_pairs = json.load(f)
    
    # Build passage index from QA pairs
    passage_index = {}
    for qa in qa_pairs:
        pid = qa['positive']  # passage_id
        if pid not in passage_index:
            # Load full passage text from corpus
            passage_index[pid] = None  # Will be filled later
    
    # Load corpus to get passage texts
    with open(CORPUS_FILE, 'rb') as f:
        corpus = pickle.load(f)
    
    corpus_dict = {p['passage_id']: p['text'] for p in corpus}
    
    # Fill passage texts
    for pid in passage_index:
        if pid in corpus_dict:
            passage_index[pid] = corpus_dict[pid]
    
    print(f"  QA pairs: {len(qa_pairs)}")
    print(f"  Unique passages: {len(passage_index)}")
    
    return qa_pairs, passage_index


def load_validation_split():
    """Load validation split"""
    print("Loading validation split...")
    
    with open(VAL_SPLIT) as f:
        val_data = json.load(f)
    
    # Extract validation paper IDs
    val_paper_ids = set(item['paper_id'] for item in val_data)
    
    print(f"  Val queries: {len(val_data)}")
    print(f"  Val papers: {len(val_paper_ids)}")
    
    return val_data, val_paper_ids


def prepare_eval_data(eval_mode, val_data, qa_pairs, passage_index, val_paper_ids):
    """Prepare evaluation data based on mode"""
    print(f"\nPreparing {eval_mode} evaluation data...")
    
    # Val queries
    queries = [item['query'] for item in val_data]
    ground_truth_ids = [item['passage_id'] for item in val_data]
    
    # Determine passage pool
    if eval_mode == 'strict':
        # Only passages from validation papers
        # Build passage_id -> paper_id mapping for fast lookup
        pid_to_paper = {qa['positive']: qa['paper_id'] for qa in qa_pairs}
        passage_ids = [pid for pid in passage_index.keys() 
                      if pid_to_paper.get(pid) in val_paper_ids]
    else:  # realistic
        # All passages from QA corpus
        passage_ids = list(passage_index.keys())
    
    passages = [passage_index[pid] for pid in passage_ids]
    
    print(f"  Queries: {len(queries)}")
    print(f"  Passage pool: {len(passages)}")
    
    return queries, passages, passage_ids, ground_truth_ids


def load_training_logs():
    """Load training logs"""
    logs = {}
    
    if EVAL_CONFIG['run_stage1'] and RETRIEVER_LOG.exists():
        print("Loading retriever training log...")
        logs['retriever'] = []
        with open(RETRIEVER_LOG) as f:
            lines = f.readlines()[1:]  # Skip header
            for line in lines:
                parts = line.strip().split(',')
                logs['retriever'].append({
                    'step': int(parts[0]),
                    'train_loss': float(parts[1]) if parts[1] != 'N/A' else None,
                    'val_loss': float(parts[2]),
                    'val_acc': float(parts[3])
                })
    
    if EVAL_CONFIG['run_stage2'] and RERANKER_LOG.exists():
        print("Loading reranker training log...")
        logs['reranker'] = []
        with open(RERANKER_LOG) as f:
            lines = f.readlines()[1:]
            for line in lines:
                parts = line.strip().split(',')
                logs['reranker'].append({
                    'step': int(parts[0]),
                    'train_loss': float(parts[1]) if parts[1] != 'N/A' else None,
                    'val_loss': float(parts[2]),
                    'val_acc': float(parts[3]),
                    'val_mrr': float(parts[4])
                })
    
    return logs


# ============================================================================
# Evaluation Metrics
# ============================================================================

def compute_recall_at_k(similarity_matrix, ground_truth_indices, k_values=[1,3,5,10,20,50]):
    """Compute Recall@K metrics"""
    num_queries = similarity_matrix.shape[0]
    recalls = {}
    
    for k in k_values:
        if k > similarity_matrix.shape[1]:
            recalls[k] = None
            continue
        
        # Get top-k indices for each query
        topk_indices = similarity_matrix.topk(k, dim=1)[1]
        
        # Check if ground truth is in top-k
        gt_indices = ground_truth_indices.unsqueeze(1)
        hits = (topk_indices == gt_indices).any(dim=1).sum().item()
        recalls[k] = hits / num_queries
    
    return recalls


def compute_mrr(similarity_matrix, ground_truth_indices):
    """Compute Mean Reciprocal Rank"""
    # Get sorted indices for each query
    sorted_indices = similarity_matrix.argsort(dim=1, descending=True)
    
    # Find rank of ground truth
    gt_indices = ground_truth_indices.unsqueeze(1)
    ranks = (sorted_indices == gt_indices).nonzero()[:, 1] + 1
    
    # Compute MRR
    mrr = (1.0 / ranks.float()).mean().item()
    return mrr


def compute_average_rank(similarity_matrix, ground_truth_indices):
    """Compute average rank of ground truth"""
    sorted_indices = similarity_matrix.argsort(dim=1, descending=True)
    gt_indices = ground_truth_indices.unsqueeze(1)
    ranks = (sorted_indices == gt_indices).nonzero()[:, 1] + 1
    return ranks.float().mean().item()


def compute_ranking_improvements(initial_ranks, final_ranks):
    """Compute ranking improvement statistics"""
    initial_ranks = np.array(initial_ranks)
    final_ranks = np.array(final_ranks)
    
    # Overall improvement
    improvements = initial_ranks - final_ranks
    avg_improvement = improvements.mean()
    
    # Stratified by initial rank - extended to include 21-50
    stratified = {}
    bins = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 50)]
    
    for low, high in bins:
        mask = (initial_ranks >= low) & (initial_ranks <= high)
        if mask.sum() > 0:
            if low == high:
                key = f'rank_{low}'
            else:
                key = f'rank_{low}-{high}'
            
            stratified[key] = {
                'count': int(mask.sum()),
                'avg_improvement': float(improvements[mask].mean()),
                'avg_initial_rank': float(initial_ranks[mask].mean()),
                'avg_final_rank': float(final_ranks[mask].mean()),
                'recall_at_1': float((final_ranks[mask] == 1).mean())  # What % made it to rank 1
            }
    
    return {
        'avg_improvement': float(avg_improvement),
        'stratified': stratified
    }


# ============================================================================
# Stage 1: Retriever Evaluation
# ============================================================================

def load_retriever_checkpoint(checkpoint_path, device):
    """Load retriever from LoRA checkpoint"""
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # CRITICAL: Load pretrained BERT first (not random initialization)
    base_model = AutoModel.from_pretrained("bert-base-uncased")
    
    # Apply LoRA configuration (keeps base model weights)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["query", "value"],
        lora_dropout=0.1,
        bias="none"
    )
    model = get_peft_model(base_model, lora_config)
    
    # Load ONLY LoRA weights from checkpoint (base BERT stays pretrained)
    model.load_state_dict(ckpt['model_state'], strict=False)
    model = model.to(device)
    model.eval()
    
    # Wrap in BiEncoder interface
    encoder = BiEncoder.__new__(BiEncoder)
    encoder.device = device
    encoder.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    encoder.model = model
    
    return encoder


def evaluate_retriever(retriever, queries, passages, passage_ids, ground_truth_ids, device):
    """Evaluate retriever on given data"""
    timing = {}
    
    print("  Encoding queries and passages...")
    t0 = time.time()
    
    # Encode
    query_embeds = retriever.encode(queries, batch_size=BATCH_SIZE).to(device)
    passage_embeds = retriever.encode(passages, batch_size=BATCH_SIZE).to(device)
    timing['encoding'] = time.time() - t0
    
    # Compute similarity matrix
    print("  Computing similarities...")
    t0 = time.time()
    similarity_matrix = torch.matmul(query_embeds, passage_embeds.t())
    timing['similarity'] = time.time() - t0
    
    # Map ground truth IDs to indices
    pid_to_idx = {pid: idx for idx, pid in enumerate(passage_ids)}
    ground_truth_indices = torch.tensor([pid_to_idx[pid] for pid in ground_truth_ids]).to(device)
    
    # Compute metrics
    print("  Computing metrics...")
    t0 = time.time()
    recalls = compute_recall_at_k(similarity_matrix, ground_truth_indices)
    mrr = compute_mrr(similarity_matrix, ground_truth_indices)
    avg_rank = compute_average_rank(similarity_matrix, ground_truth_indices)
    timing['metrics'] = time.time() - t0
    
    # Collect per-query detailed data
    print("  Collecting per-query data...")
    t0 = time.time()
    per_query_data = []
    sorted_indices = similarity_matrix.argsort(dim=1, descending=True)
    
    for i in range(len(queries)):
        gt_idx = ground_truth_indices[i].item()
        sorted_idx = sorted_indices[i]
        
        # Find rank of ground truth
        rank_pos = (sorted_idx == gt_idx).nonzero()
        if len(rank_pos) > 0:
            rank = rank_pos[0].item() + 1
        else:
            rank = len(passages) + 1
        
        # Get scores
        gt_score = similarity_matrix[i, gt_idx].item()
        top1_idx = sorted_idx[0].item()
        top1_score = similarity_matrix[i, top1_idx].item()
        
        # Check if in top-K
        in_top_k = {
            1: rank <= 1,
            5: rank <= 5,
            10: rank <= 10,
            20: rank <= 20,
            50: rank <= 50
        }
        
        # Get top-100 passage IDs and scores for later analysis
        top100_indices = sorted_idx[:100].cpu().numpy()
        top100_passage_ids = [passage_ids[idx] for idx in top100_indices]
        top100_scores = [similarity_matrix[i, idx].item() for idx in top100_indices]
        
        per_query_data.append({
            'query_id': i,
            'ground_truth_id': ground_truth_ids[i],
            'rank': rank,
            'gt_score': gt_score,
            'top1_score': top1_score,
            'in_top_k': in_top_k,
            'top100_passage_ids': top100_passage_ids,
            'top100_scores': top100_scores
        })
    
    timing['per_query_collection'] = time.time() - t0
    timing['total'] = sum(timing.values())
    
    return {
        'recall': recalls,
        'mrr': mrr,
        'avg_rank': avg_rank,
        'similarity_matrix': similarity_matrix,
        'ground_truth_indices': ground_truth_indices,
        'per_query_data': per_query_data,
        'timing': timing  # New: timing information
    }


def run_stage1_evaluation(eval_mode, device):
    """Run full Stage 1 evaluation"""
    print("\n" + "="*80)
    print(f"STAGE 1 EVALUATION - {eval_mode.upper()} MODE")
    print("="*80)
    
    overall_start_time = time.time()
    checkpoint_timings = {}
    
    # Load data
    qa_pairs, passage_index = load_qa_corpus()
    val_data, val_paper_ids = load_validation_split()
    queries, passages, passage_ids, ground_truth_ids = prepare_eval_data(
        eval_mode, val_data, qa_pairs, passage_index, val_paper_ids
    )
    
    # Results file
    results_file = OUTPUT_DIR / f"stage1_results_{eval_mode}.json"
    
    # Load existing results (JSON keys are always strings)
    if results_file.exists():
        with open(results_file) as f:
            all_results = json.load(f)
        completed_steps = [int(k) for k in all_results.keys() if k.isdigit()]
        print(f"Found existing results: {len(completed_steps)} checkpoints")
    else:
        all_results = {}
        completed_steps = []
    
    # Find all checkpoints and sort by step number (not string)
    checkpoints = sorted(
        RETRIEVER_CKPT_DIR.glob("checkpoint_step*.pt"),
        key=lambda x: int(x.stem.split('step')[1])
    )
    print(f"Found {len(checkpoints)} checkpoints")
    
    # Check if all checkpoints are already evaluated
    all_checkpoint_steps = [int(ckpt.stem.split('step')[1]) for ckpt in checkpoints]
    if set(all_checkpoint_steps).issubset(set(completed_steps)):
        print("All checkpoints already evaluated. Skipping evaluation.")
        print(f"Stage 1 evaluation complete. Results: {results_file}")
        return all_results
    
    # Track best checkpoint for caching
    best_recall_50 = 0
    best_step = None
    best_metrics = None
    step = None  # Initialize loop variable for scope safety
    
    # Evaluate each checkpoint
    for idx, ckpt_path in enumerate(checkpoints):
        step = int(ckpt_path.stem.split('step')[1])
        
        if step in completed_steps:
            print(f"[{idx+1}/{len(checkpoints)}] Skipping step {step} (already done)")
            continue
        
        print(f"\n[{idx+1}/{len(checkpoints)}] Evaluating checkpoint step {step}...")
        ckpt_start = time.time()
        
        # Load model
        retriever = load_retriever_checkpoint(ckpt_path, device)
        
        # Evaluate
        metrics = evaluate_retriever(
            retriever, queries, passages, passage_ids, ground_truth_ids, device
        )
        
        checkpoint_timings[str(step)] = {
            'total': time.time() - ckpt_start,
            'breakdown': metrics['timing']
        }
        
        # Track best checkpoint (by Recall@50)
        current_recall_50 = metrics['recall'].get(50, 0)
        if current_recall_50 > best_recall_50:
            best_recall_50 = current_recall_50
            best_step = step
            best_metrics = metrics
        
        # Compute failure analysis
        total_queries = len(queries)
        retriever_miss = sum(1 for d in metrics['per_query_data'] if not d['in_top_k'][20])
        retriever_miss_50 = sum(1 for d in metrics['per_query_data'] if not d['in_top_k'][50])
        
        failure_analysis = {
            'total_queries': total_queries,
            'retriever_miss_at_20': {
                'count': retriever_miss,
                'percentage': retriever_miss / total_queries
            },
            'retriever_miss_at_50': {
                'count': retriever_miss_50,
                'percentage': retriever_miss_50 / total_queries
            }
        }
        
        # Store results (remove tensors, use string key for JSON compatibility)
        all_results[str(step)] = {
            'recall': {k: float(v) if v is not None else None 
                      for k, v in metrics['recall'].items()},
            'mrr': float(metrics['mrr']),
            'avg_rank': float(metrics['avg_rank']),
            'failure_analysis': failure_analysis,
            'timing': checkpoint_timings[str(step)]
        }
        
        # Save immediately
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"  Saved results (Recall@1={metrics['recall'][1]:.4f}, Recall@20={metrics['recall'][20]:.4f}, Recall@50={metrics['recall'][50]:.4f}, MRR={metrics['mrr']:.4f})")
        print(f"  Timing: {checkpoint_timings[str(step)]['total']:.1f}s")
    
    # After all checkpoints evaluated, save detailed data for best checkpoint only
    if best_step is not None and best_metrics is not None:
        print(f"\nSaving detailed per-query data for best checkpoint (step {best_step})...")
        
        # Need to reload the best checkpoint to get per_query_data if not the last evaluated
        if best_step != step:
            print("  (Re-loading best checkpoint...)")
            best_ckpt_path = RETRIEVER_CKPT_DIR / f"checkpoint_step{best_step}.pt"
            retriever = load_retriever_checkpoint(best_ckpt_path, device)
            best_metrics = evaluate_retriever(
                retriever, queries, passages, passage_ids, ground_truth_ids, device
            )
        
        save_stage1_detailed_data(best_step, best_metrics, best_metrics['per_query_data'], eval_mode)
        print(f"  Detailed data saved for step {best_step}")
    
    
    # Save overall timing summary
    overall_time = time.time() - overall_start_time
    timing_summary = {
        'overall_time': overall_time,
        'per_checkpoint': checkpoint_timings,
        'avg_per_checkpoint': overall_time / len(checkpoint_timings) if checkpoint_timings else 0
    }
    
    timing_file = OUTPUT_DIR / f"stage1_timing_{eval_mode}.json"
    with open(timing_file, 'w') as f:
        json.dump(timing_summary, f, indent=2)
    print(f"\nTiming summary saved: {timing_file}")
    
    # Save cache for best checkpoint (for Stage 2 use)
    if best_step is not None and best_metrics is not None:
        print(f"\nCaching best checkpoint (step {best_step}, Recall@50={best_recall_50:.4f})...")
        cache_file = CACHE_DIR / f"stage1_retrieval_cache_{eval_mode}_step{best_step}.pkl"
        
        # Save top-100 results for reuse in Stage 2
        cache_data = {
            'step': best_step,
            'queries': queries,
            'passage_ids': passage_ids,
            'ground_truth_ids': ground_truth_ids,
            'per_query_data': best_metrics['per_query_data'],  # Contains top-100 IDs and scores
            'metrics': {
                'recall': best_metrics['recall'],
                'mrr': best_metrics['mrr'],
                'avg_rank': best_metrics['avg_rank']
            }
        }
        
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"  Cache saved: {cache_file}")
    
    print(f"\nStage 1 evaluation complete. Results: {results_file}")
    print(f"Total time: {overall_time:.1f}s ({overall_time/60:.1f} mins)")
    return all_results


# ============================================================================
# Stage 2: Reranker Evaluation
# ============================================================================

def load_reranker_checkpoint(checkpoint_path, device):
    """Load reranker from LoRA checkpoint"""
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # CRITICAL: Load pretrained BERT first (not random initialization)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=1
    )
    
    # Apply LoRA configuration (keeps base model weights)
    lora_config = LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules=["query", "value"],
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_CLS"
    )
    model = get_peft_model(base_model, lora_config)
    
    # Load ONLY LoRA weights from checkpoint (base BERT stays pretrained)
    model.load_state_dict(ckpt['model_state'], strict=False)
    model = model.to(device)
    model.eval()
    
    # Create temporary directory to save as regular model
    temp_dir = OUTPUT_DIR / "temp_reranker"
    temp_dir.mkdir(exist_ok=True)
    model.save_pretrained(str(temp_dir))
    
    # Load as CrossEncoder
    reranker = CrossEncoder(temp_dir, device)
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir)
    
    return reranker


def evaluate_pipeline(retriever, reranker, queries, passages, passage_ids, 
                     ground_truth_ids, device, top_k_values=[20, 50, 100]):
    """
    Evaluate retriever + reranker pipeline
    Supports multiple top-K values and returns detailed per-query data
    """
    timing = {}
    overall_start = time.time()
    
    print("  Stage 1: Retrieving...")
    t0 = time.time()
    
    # Retrieve 
    query_embeds = retriever.encode(queries, batch_size=BATCH_SIZE).to(device)
    passage_embeds = retriever.encode(passages, batch_size=BATCH_SIZE).to(device)
    similarity_matrix = torch.matmul(query_embeds, passage_embeds.t())
    timing['stage1_retrieval'] = time.time() - t0
    
    # Map ground truth
    pid_to_idx = {pid: idx for idx, pid in enumerate(passage_ids)}
    ground_truth_indices = torch.tensor([pid_to_idx[pid] for pid in ground_truth_ids])
    
    # Determine max K to retrieve
    max_k = max(top_k_values)
    max_k = min(max_k, len(passages))  # Don't exceed passage count
    
    # Get top-max_k for each query
    topk_scores, topk_indices = similarity_matrix.topk(max_k, dim=1)
    
    # Find initial ranks (before reranking)
    initial_ranks = []
    for i, gt_idx in enumerate(ground_truth_indices):
        topk = topk_indices[i]
        if gt_idx in topk:
            rank = (topk == gt_idx).nonzero()[0].item() + 1
        else:
            rank = max_k + 1
        initial_ranks.append(rank)
    
    print(f"  Stage 2: Reranking (batch processing)...")
    t0 = time.time()
    
    # Batch reranking for efficiency
    # Collect all query-passage pairs
    all_query_texts = []
    all_passage_texts = []
    query_batch_mapping = []  # Track which query each pair belongs to
    
    for i in range(len(queries)):
        query = queries[i]
        topk_idx = topk_indices[i].cpu().numpy()
        topk_passages = [passages[idx] for idx in topk_idx]
        
        all_query_texts.extend([query] * len(topk_passages))
        all_passage_texts.extend(topk_passages)
        query_batch_mapping.extend([i] * len(topk_passages))
    
    # Score all pairs in batches (much faster than one-by-one)
    all_rerank_scores = reranker.score(all_query_texts, all_passage_texts, batch_size=256)
    timing['stage2_reranking'] = time.time() - t0
    
    # Reorganize scores by query
    per_query_rerank_scores = []
    start_idx = 0
    for i in range(len(queries)):
        end_idx = start_idx + max_k
        per_query_rerank_scores.append(all_rerank_scores[start_idx:end_idx])
        start_idx = end_idx
    
    # Evaluate for each top-K value
    results_by_k = {}
    per_query_data_all_k = {}
    
    for K in top_k_values:
        if K > max_k:
            continue
        
        print(f"    Evaluating top-{K}...")
        
        final_ranks = []
        per_query_data = []
        
        for i in range(len(queries)):
            query = queries[i]
            topk_idx = topk_indices[i, :K].cpu().numpy()
            rerank_scores = per_query_rerank_scores[i][:K]
            
            # Sort by reranker scores
            sorted_order = np.argsort(-rerank_scores)
            reranked_indices = topk_idx[sorted_order]
            reranked_scores = rerank_scores[sorted_order]
            
            # Find new rank of ground truth
            gt_idx = ground_truth_indices[i].item()
            if gt_idx in reranked_indices:
                new_rank = np.where(reranked_indices == gt_idx)[0][0] + 1
            else:
                new_rank = K + 1
            
            final_ranks.append(new_rank)
            
            # Store detailed per-query data
            topk_passage_ids = [passage_ids[idx] for idx in topk_idx]
            retriever_scores_k = topk_scores[i, :K].cpu().numpy()
            
            per_query_data.append({
                'query_id': i,
                'ground_truth_id': ground_truth_ids[i],
                'initial_rank': initial_ranks[i] if initial_ranks[i] <= K else K + 1,
                'final_rank': new_rank,
                'rank_improvement': (initial_ranks[i] if initial_ranks[i] <= K else K + 1) - new_rank,
                'topk_passage_ids': topk_passage_ids,
                'retriever_scores': retriever_scores_k.tolist(),
                'reranker_scores': reranked_scores.tolist(),
                'reranked_passage_ids': [passage_ids[idx] for idx in reranked_indices]
            })
        
        # Compute metrics after reranking
        final_ranks_tensor = torch.tensor(final_ranks)
        
        recalls_after = {}
        for k in [1, 3, 5, 10, 20, 50]:
            if k <= K:
                recalls_after[k] = (final_ranks_tensor <= k).float().mean().item()
        
        # Compute MRR after reranking
        valid_ranks = final_ranks_tensor[final_ranks_tensor <= K]
        mrr_after = (1.0 / valid_ranks.float()).mean().item() if len(valid_ranks) > 0 else 0.0
        
        # Compute improvements
        initial_ranks_k = [min(r, K+1) for r in initial_ranks]
        improvements = compute_ranking_improvements(initial_ranks_k, final_ranks)
        
        results_by_k[K] = {
            'recall_after': recalls_after,
            'mrr_after': mrr_after,
            'initial_ranks': initial_ranks_k,
            'final_ranks': final_ranks,
            'improvements': improvements
        }
        
        per_query_data_all_k[K] = per_query_data
    
    timing['total'] = time.time() - overall_start
    
    return {
        'results_by_k': results_by_k,  # Results for each K value
        'per_query_data': per_query_data_all_k,  # Detailed per-query data for each K
        'initial_ranks_full': initial_ranks,  # Full initial ranks (up to max_k)
        'timing': timing  # New: timing information
    }


def run_stage2_evaluation(eval_mode, device):
    """Run full Stage 2 evaluation with multiple top-K values"""
    print("\n" + "="*80)
    print(f"STAGE 2 EVALUATION - {eval_mode.upper()} MODE")
    print("="*80)
    
    overall_start_time = time.time()
    checkpoint_timings = {}
    
    # Try to load cache from Stage 1
    cache_files = list(CACHE_DIR.glob(f"stage1_retrieval_cache_{eval_mode}_step*.pkl"))
    use_cache = False
    
    if cache_files:
        # Use the latest cache (by step number)
        cache_file = max(cache_files, key=lambda x: int(x.stem.split('step')[1]))
        print(f"Found Stage 1 cache: {cache_file.name}")
        try:
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            queries = cache_data['queries']
            passage_ids = cache_data['passage_ids']
            ground_truth_ids = cache_data['ground_truth_ids']
            print(f"  Loaded from cache (retriever step {cache_data['step']})")
            use_cache = True
        except Exception as e:
            print(f"  Error loading cache: {e}")
            print("  Will load data normally...")
            use_cache = False
    
    if not use_cache:
        # Load data normally
        qa_pairs, passage_index = load_qa_corpus()
        val_data, val_paper_ids = load_validation_split()
        queries, passages, passage_ids, ground_truth_ids = prepare_eval_data(
            eval_mode, val_data, qa_pairs, passage_index, val_paper_ids
        )
    else:
        # Still need full passage list for evaluation
        qa_pairs, passage_index = load_qa_corpus()
        val_data, val_paper_ids = load_validation_split()
        _, passages, _, _ = prepare_eval_data(
            eval_mode, val_data, qa_pairs, passage_index, val_paper_ids
        )
    
    # Load best retriever
    print("Loading best retriever...")
    retriever = BiEncoder(RETRIEVER_FINAL, device)
    
    # Results file
    results_file = OUTPUT_DIR / f"stage2_results_{eval_mode}.json"
    
    # Load existing results (JSON keys are always strings)
    if results_file.exists():
        with open(results_file) as f:
            all_results = json.load(f)
        completed_steps = [int(k) for k in all_results.keys() if k.isdigit()]
        print(f"Found existing results: {len(completed_steps)} checkpoints")
    else:
        all_results = {}
        completed_steps = []
    
    # Find all checkpoints and sort by step number (not string)
    checkpoints = sorted(
        RERANKER_CKPT_DIR.glob("checkpoint_step*.pt"),
        key=lambda x: int(x.stem.split('step')[1])
    )
    print(f"Found {len(checkpoints)} checkpoints")
    print(f"Evaluating with top-K values: {RETRIEVER_TOP_K_EXTENDED}")
    
    # Check if all checkpoints are already evaluated
    all_checkpoint_steps = [int(ckpt.stem.split('step')[1]) for ckpt in checkpoints]
    if set(all_checkpoint_steps).issubset(set(completed_steps)):
        print("All checkpoints already evaluated. Skipping evaluation.")
        print(f"Stage 2 evaluation complete. Results: {results_file}")
        return all_results
    
    # Track best checkpoint for per-query predictions
    best_recall_1 = 0
    best_step = None
    best_results = None
    step = None  # Initialize loop variable for scope safety
    
    # Evaluate each checkpoint
    for idx, ckpt_path in enumerate(checkpoints):
        step = int(ckpt_path.stem.split('step')[1])
        
        if step in completed_steps:
            print(f"[{idx+1}/{len(checkpoints)}] Skipping step {step} (already done)")
            continue
        
        print(f"\n[{idx+1}/{len(checkpoints)}] Evaluating checkpoint step {step}...")
        ckpt_start = time.time()
        
        # Load reranker
        reranker = load_reranker_checkpoint(ckpt_path, device)
        
        # Evaluate pipeline with multiple K values
        results = evaluate_pipeline(
            retriever, reranker, queries, passages, passage_ids, ground_truth_ids, 
            device, top_k_values=RETRIEVER_TOP_K_EXTENDED
        )
        
        checkpoint_timings[str(step)] = {
            'total': time.time() - ckpt_start,
            'breakdown': results['timing']
        }
        
        # Store results for all K values
        results_for_json = {}
        for K in RETRIEVER_TOP_K_EXTENDED:
            if K not in results['results_by_k']:
                continue
            
            k_results = results['results_by_k'][K]
            
            # Compute failure analysis for this K
            total_queries = len(queries)
            initial_ranks = k_results['initial_ranks']
            final_ranks = k_results['final_ranks']
            
            retriever_miss = sum(1 for r in initial_ranks if r > K)
            reranker_fail = sum(1 for i, (init_r, final_r) in enumerate(zip(initial_ranks, final_ranks)) 
                               if init_r <= K and final_r > 1)
            regression_count = sum(1 for i, (init_r, final_r) in enumerate(zip(initial_ranks, final_ranks))
                                  if init_r == 1 and final_r > 1)
            success = sum(1 for r in final_ranks if r == 1)
            
            failure_analysis = {
                'total_queries': total_queries,
                'retriever_miss': {
                    'count': retriever_miss,
                    'percentage': retriever_miss / total_queries
                },
                'reranker_fail': {
                    'count': reranker_fail,
                    'percentage': reranker_fail / total_queries,
                    'regression': regression_count  # Made it worse (was rank 1, now >1)
                },
                'success': {
                    'count': success,
                    'percentage': success / total_queries
                }
            }
            
            results_for_json[f'top{K}'] = {
                'recall_after': {str(k): float(v) for k, v in k_results['recall_after'].items()},
                'mrr_after': float(k_results['mrr_after']),
                'improvements': k_results['improvements'],
                'failure_analysis': failure_analysis
            }
            
            print(f"  Top-{K}: Recall@1={k_results['recall_after'][1]:.4f}, MRR={k_results['mrr_after']:.4f}")
        
        # Track best checkpoint (by top-50 Recall@1, changed from top-20)
        if 50 in results['results_by_k']:
            current_recall_1 = results['results_by_k'][50]['recall_after'][1]
            if current_recall_1 > best_recall_1:
                best_recall_1 = current_recall_1
                best_step = step
                best_results = results
        
        # Store all results
        all_results[str(step)] = {
            'results_by_k': results_for_json,
            'timing': checkpoint_timings[str(step)]
        }
        
        # Save immediately
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"  Timing: {checkpoint_timings[str(step)]['total']:.1f}s")
    
    # After all checkpoints evaluated, save detailed data for best checkpoint only
    if best_step is not None and best_results is not None:
        print(f"\nSaving detailed per-query data for best checkpoint (step {best_step})...")
        
        # Need to reload the best checkpoint to get data if not the last evaluated
        if best_step != step:
            print("  (Re-loading best checkpoint...)")
            best_ckpt_path = RERANKER_CKPT_DIR / f"checkpoint_step{best_step}.pt"
            reranker = load_reranker_checkpoint(best_ckpt_path, device)
            best_results = evaluate_pipeline(
                retriever, reranker, queries, passages, passage_ids, ground_truth_ids,
                device, top_k_values=RETRIEVER_TOP_K_EXTENDED
            )
        
        save_stage2_detailed_data(best_step, best_results['results_by_k'], best_results['per_query_data'], eval_mode)
        print(f"  Detailed data saved for step {best_step}")
    
    
    # Save overall timing summary
    overall_time = time.time() - overall_start_time
    timing_summary = {
        'overall_time': overall_time,
        'per_checkpoint': checkpoint_timings,
        'avg_per_checkpoint': overall_time / len(checkpoint_timings) if checkpoint_timings else 0
    }
    
    timing_file = OUTPUT_DIR / f"stage2_timing_{eval_mode}.json"
    with open(timing_file, 'w') as f:
        json.dump(timing_summary, f, indent=2)
    print(f"\nTiming summary saved: {timing_file}")
    
    # Save best checkpoint's per-query predictions
    if best_step is not None and best_results is not None:
        print(f"\nSaving best checkpoint predictions (step {best_step}, Recall@1={best_recall_1:.4f})...")
        for K in RETRIEVER_TOP_K_EXTENDED:
            if K in best_results:
                pred_file = OUTPUT_DIR / f"stage2_best_predictions_top{K}_{eval_mode}.json"
                with open(pred_file, 'w') as f:
                    json.dump(best_results[K], f, indent=2)
                print(f"  Saved top-{K} predictions: {pred_file.name}")
    
    print(f"\nStage 2 evaluation complete. Results: {results_file}")
    print(f"Total time: {overall_time:.1f}s ({overall_time/60:.1f} mins)")
    return all_results

def save_stage1_detailed_data(step, metrics, per_query_data, eval_mode):
    """Save detailed Stage 1 evaluation data"""
    step_str = str(step)
    
    # 1. Per-query results (JSONL format for easy streaming)
    per_query_file = OUTPUT_DIR / f"stage1_per_query_{eval_mode}_step{step}.jsonl"
    with open(per_query_file, 'w') as f:
        for item in per_query_data:
            # Only save top-50 to reduce file size
            item_to_save = item.copy()
            item_to_save['top50_passage_ids'] = item['top100_passage_ids'][:50]
            item_to_save['top50_scores'] = item['top100_scores'][:50]
            del item_to_save['top100_passage_ids']
            del item_to_save['top100_scores']
            json.dump(item_to_save, f)
            f.write('\n')
    
    # 2. Rank distribution
    ranks = [item['rank'] for item in per_query_data]
    rank_distribution = {
        'rank_1': sum(1 for r in ranks if r == 1),
        'rank_2-5': sum(1 for r in ranks if 2 <= r <= 5),
        'rank_6-10': sum(1 for r in ranks if 6 <= r <= 10),
        'rank_11-20': sum(1 for r in ranks if 11 <= r <= 20),
        'rank_21-50': sum(1 for r in ranks if 21 <= r <= 50),
        'rank_51-100': sum(1 for r in ranks if 51 <= r <= 100),
        'rank_>100': sum(1 for r in ranks if r > 100)
    }
    
    dist_file = OUTPUT_DIR / f"stage1_distribution_{eval_mode}_step{step}.json"
    with open(dist_file, 'w') as f:
        json.dump(rank_distribution, f, indent=2)
    
    print(f"    Saved detailed data: {per_query_file.name}, {dist_file.name}")


def save_stage2_detailed_data(step, results_by_k, per_query_data_all_k, eval_mode):
    """Save detailed Stage 2 evaluation data"""
    step_str = str(step)
    
    for K in per_query_data_all_k.keys():
        per_query_data = per_query_data_all_k[K]
        
        # 1. Per-query results (ensure all values are JSON serializable)
        per_query_file = OUTPUT_DIR / f"stage2_per_query_{eval_mode}_top{K}_step{step}.jsonl"
        with open(per_query_file, 'w') as f:
            for item in per_query_data:
                # Convert to JSON-serializable format
                serializable_item = {
                    'query_id': int(item['query_id']),
                    'ground_truth_id': str(item['ground_truth_id']),
                    'initial_rank': int(item['initial_rank']),
                    'final_rank': int(item['final_rank']),
                    'rank_improvement': int(item['rank_improvement']),
                    'topk_passage_ids': [str(pid) for pid in item['topk_passage_ids']],
                    'retriever_scores': [float(s) for s in item['retriever_scores']],
                    'reranker_scores': [float(s) for s in item['reranker_scores']],
                    'reranked_passage_ids': [str(pid) for pid in item['reranked_passage_ids']]
                }
                json.dump(serializable_item, f)
                f.write('\n')
        
        # 2. Reranking impact analysis
        improvements = [item['rank_improvement'] for item in per_query_data]
        initial_ranks = [item['initial_rank'] for item in per_query_data]
        final_ranks = [item['final_rank'] for item in per_query_data]
        
        reranking_impact = {
            'improved': sum(1 for imp in improvements if imp > 0),
            'degraded': sum(1 for imp in improvements if imp < 0),
            'unchanged': sum(1 for imp in improvements if imp == 0),
            'avg_improvement': float(np.mean(improvements)),
            'median_improvement': float(np.median(improvements)),
            
            # Impact by initial rank
            'by_initial_rank': {
                'rank_1-5': {
                    'count': sum(1 for r in initial_ranks if 1 <= r <= 5),
                    'avg_improvement': float(np.mean([imp for imp, r in zip(improvements, initial_ranks) if 1 <= r <= 5])) if any(1 <= r <= 5 for r in initial_ranks) else 0.0
                },
                'rank_6-10': {
                    'count': sum(1 for r in initial_ranks if 6 <= r <= 10),
                    'avg_improvement': float(np.mean([imp for imp, r in zip(improvements, initial_ranks) if 6 <= r <= 10])) if any(6 <= r <= 10 for r in initial_ranks) else 0.0
                },
                'rank_11-20': {
                    'count': sum(1 for r in initial_ranks if 11 <= r <= 20),
                    'avg_improvement': float(np.mean([imp for imp, r in zip(improvements, initial_ranks) if 11 <= r <= 20])) if any(11 <= r <= 20 for r in initial_ranks) else 0.0
                }
            }
        }
        
        if K >= 50:
            reranking_impact['by_initial_rank']['rank_21-50'] = {
                'count': sum(1 for r in initial_ranks if 21 <= r <= 50),
                'avg_improvement': float(np.mean([imp for imp, r in zip(improvements, initial_ranks) if 21 <= r <= 50])) if any(21 <= r <= 50 for r in initial_ranks) else 0.0
            }
        
        impact_file = OUTPUT_DIR / f"stage2_reranking_impact_{eval_mode}_top{K}_step{step}.json"
        with open(impact_file, 'w') as f:
            json.dump(reranking_impact, f, indent=2)
        
        # 3. Rank distribution (after reranking)
        rank_distribution = {
            'rank_1': sum(1 for r in final_ranks if r == 1),
            'rank_2-5': sum(1 for r in final_ranks if 2 <= r <= 5),
            'rank_6-10': sum(1 for r in final_ranks if 6 <= r <= 10),
            'rank_11-20': sum(1 for r in final_ranks if 11 <= r <= 20)
        }
        if K >= 50:
            rank_distribution['rank_21-50'] = sum(1 for r in final_ranks if 21 <= r <= 50)
        rank_distribution[f'rank_>{K}'] = sum(1 for r in final_ranks if r > K)
        
        dist_file = OUTPUT_DIR / f"stage2_distribution_{eval_mode}_top{K}_step{step}.json"
        with open(dist_file, 'w') as f:
            json.dump(rank_distribution, f, indent=2)
        
        print(f"    Saved detailed data for top-{K}: {per_query_file.name}, {impact_file.name}, {dist_file.name}")


def generate_summary_report(stage1_results, stage2_results, eval_mode):
    """Generate text summary report"""
    report_file = OUTPUT_DIR / f"summary_{eval_mode}.txt"
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"PIPELINE EVALUATION SUMMARY - {eval_mode.upper()} MODE\n")
        f.write("="*80 + "\n\n")
        
        # Stage 1 summary
        if stage1_results:
            f.write("STAGE 1: RETRIEVER\n")
            f.write("-"*80 + "\n")
            
            steps = sorted([int(k) for k in stage1_results.keys() if str(k).isdigit()])
            final_step = max(steps)
            final_metrics = stage1_results[str(final_step)]
            
            f.write(f"Final checkpoint: Step {final_step}\n")
            f.write(f"  MRR: {final_metrics['mrr']:.4f}\n")
            f.write(f"  Avg Rank: {final_metrics['avg_rank']:.2f}\n")
            f.write("  Recall@K:\n")
            for k in [1, 3, 5, 10, 20]:
                # Handle both int and str keys (JSON converts int to str)
                val = final_metrics['recall'].get(str(k)) or final_metrics['recall'].get(k)
                if val is not None:
                    f.write(f"    Recall@{k:2d}: {val:.4f}\n")
            f.write("\n")
        
        # Stage 2 summary
        if stage2_results:
            f.write("STAGE 2: RETRIEVER + RERANKER\n")
            f.write("-"*80 + "\n")
            
            steps = sorted([int(k) for k in stage2_results.keys() if str(k).isdigit()])
            final_step = max(steps)
            final_metrics = stage2_results[str(final_step)]
            
            f.write(f"Final checkpoint: Step {final_step}\n")
            f.write(f"  MRR: {final_metrics['mrr_after']:.4f}\n")
            f.write("  Recall@K (after reranking):\n")
            for k in [1, 3, 5, 10, 20]:
                # Handle both int and str keys (JSON converts int to str)
                val = final_metrics['recall_after'].get(str(k)) or final_metrics['recall_after'].get(k)
                f.write(f"    Recall@{k:2d}: {val:.4f}\n")
            
            # Improvements
            f.write("\n  Ranking Improvements:\n")
            improvements = final_metrics['improvements']
            f.write(f"    Avg improvement: {improvements['avg_improvement']:.2f} positions\n")
            
            if 'stratified' in improvements:
                f.write("    By initial rank:\n")
                for key, stats in improvements['stratified'].items():
                    f.write(f"      {key}: {stats['avg_improvement']:+.2f} positions "
                           f"({stats['avg_initial_rank']:.1f} → {stats['avg_final_rank']:.1f})\n")
            f.write("\n")
        
        # Comparison
        if stage1_results and stage2_results:
            f.write("IMPROVEMENT: STAGE 1 → STAGE 2\n")
            f.write("-"*80 + "\n")
            
            s1_final = stage1_results[str(max([int(k) for k in stage1_results.keys() if str(k).isdigit()]))]
            s2_final = stage2_results[str(max([int(k) for k in stage2_results.keys() if str(k).isdigit()]))]
            
            f.write(f"MRR: {s1_final['mrr']:.4f} → {s2_final['mrr_after']:.4f} "
                   f"(+{(s2_final['mrr_after']-s1_final['mrr'])*100:.1f}%)\n")
            
            f.write("Recall@K improvements:\n")
            for k in [1, 3, 5, 10, 20]:
                # Handle both int and str keys (JSON converts int to str)
                r1 = s1_final['recall'].get(str(k)) or s1_final['recall'].get(k)
                r2 = s2_final['recall_after'].get(str(k)) or s2_final['recall_after'].get(k)
                if r1 is not None and r2 is not None:
                    f.write(f"  Recall@{k:2d}: {r1:.4f} → {r2:.4f} "
                           f"(+{(r2-r1)*100:.1f}%)\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"Saved: summary_{eval_mode}.txt")


# ============================================================================
# Main
# ============================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Evaluation config: {EVAL_CONFIG}")
    
    # Load training logs
    logs = load_training_logs()
    
    # Determine evaluation modes
    if EVAL_CONFIG['eval_mode'] == 'both':
        modes = ['strict', 'realistic']
    else:
        modes = [EVAL_CONFIG['eval_mode']]
    
    # Run evaluations
    for mode in modes:
        stage1_results = None
        stage2_results = None
        
        # Stage 1
        if EVAL_CONFIG['run_stage1']:
            stage1_results = run_stage1_evaluation(mode, device)
        
        # Stage 2
        if EVAL_CONFIG['run_stage2']:
            stage2_results = run_stage2_evaluation(mode, device)
        
        # Summary report
        generate_summary_report(stage1_results, stage2_results, mode)
    
    # Loss curves (common for all modes)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"Results saved to: {OUTPUT_DIR}")
    print("="*80)


if __name__ == "__main__":
    main()