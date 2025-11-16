"""
RAG System Evaluation for Windows (Ollama Version)
Fixed: 
1. UTF-8 encoding
2. Use QA dataset passages (~50k) instead of full corpus (277k)
"""

import json
import pickle
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from peft import PeftModel
import requests
from tqdm import tqdm
import time

# ============================================================================
# Configuration
# ============================================================================

# Paths
BASE_DIR = Path("E:/Github/DSA4213/Final_Project/Data")
QA_FILE = BASE_DIR / "training_data" / "queries_full.json"  # For passages
CORPUS_FILE = BASE_DIR / "corpus.pkl"  # For passage texts
TEST_FILE = BASE_DIR / "training_splits" / "test.json"
RETRIEVER_MODEL = Path("E:/Github/DSA4213/Final_Project/models/retriever_bert_lora/final_model")
RERANKER_MODEL = Path("E:/Github/DSA4213/Final_Project/models/reranker_bert_lora/final_model")
OUTPUT_DIR = Path("E:/Github/DSA4213/Final_Project/output/rag_results")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# LLM Config
LLM_API_URL = "http://localhost:11434/api/chat"
LLM_MODEL_NAME = "qwen2.5:1.5b"

# Retrieval Config
RETRIEVER_TOP_K = 50
RERANKER_TOP_K = 5
TEST_LIMIT = 200

# System Configurations
SYSTEMS = {
    'baseline': {
        'use_retrieval': False,
        'description': 'LLM alone (no retrieval)'
    },
    'retriever_only': {
        'use_retrieval': True,
        'use_reranker': False,
        'top_k': RERANKER_TOP_K,
        'description': 'Bi-encoder retriever only (top-5)'
    },
    'retriever_reranker': {
        'use_retrieval': True,
        'use_reranker': True,
        'retrieve_k': RETRIEVER_TOP_K,
        'rerank_k': RERANKER_TOP_K,
        'description': 'Full pipeline: retrieve top-50, rerank to top-5'
    },
    'oracle': {
        'use_retrieval': True,
        'use_oracle': True,
        'description': 'Perfect retrieval (ground truth passage only)'
    }
}


# ============================================================================
# Models
# ============================================================================

class Retriever:
    def __init__(self, model_path, device):
        print("Loading retriever...")
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        base_model = AutoModel.from_pretrained("bert-base-uncased")
        self.model = PeftModel.from_pretrained(base_model, str(model_path)).to(device)
        self.device = device
        self.model.eval()
        print("✓ Retriever loaded")
    
    def encode(self, texts, batch_size=64):
        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                encoded = self.tokenizer(
                    batch, padding=True, truncation=True, 
                    max_length=128, return_tensors='pt'
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                outputs = self.model(**encoded)
                embeddings = self.mean_pooling(
                    outputs.last_hidden_state, 
                    encoded['attention_mask']
                )
                embeddings = F.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu())
        
        return torch.cat(all_embeddings, dim=0)
    
    def mean_pooling(self, token_embeddings, attention_mask):
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def retrieve(self, query, passages, top_k=5):
        query_embed = self.encode([query]).to(self.device)
        passage_embeds = self.encode(passages, batch_size=256).to(self.device)
        
        scores = torch.matmul(query_embed, passage_embeds.t())[0]
        topk_scores, topk_indices = scores.topk(min(top_k, len(passages)))
        
        retrieved = []
        for idx, score in zip(topk_indices.cpu().numpy(), topk_scores.cpu().numpy()):
            retrieved.append({
                'text': passages[idx],
                'score': float(score),
                'rank': len(retrieved) + 1
            })
        
        return retrieved


class Reranker:
    def __init__(self, model_path, device):
        print("Loading reranker...")
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path), num_labels=1
        ).to(device)
        self.device = device
        self.model.eval()
        print("✓ Reranker loaded")
    
    def score(self, query, passages, batch_size=64):
        all_scores = []
        
        with torch.no_grad():
            for i in range(0, len(passages), batch_size):
                batch_passages = passages[i:i+batch_size]
                pairs = [f"{query} [SEP] {p}" for p in batch_passages]
                
                encoded = self.tokenizer(
                    pairs, padding=True, truncation=True,
                    max_length=512, return_tensors='pt'
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                logits = self.model(**encoded).logits.squeeze(-1)
                scores = torch.sigmoid(logits)
                all_scores.extend(scores.cpu().numpy())
        
        return np.array(all_scores)
    
    def rerank(self, query, retrieved_passages, top_k=5):
        if not retrieved_passages:
            return []
        
        passages_text = [p['text'] for p in retrieved_passages]
        rerank_scores = self.score(query, passages_text)
        
        sorted_indices = np.argsort(-rerank_scores)[:top_k]
        
        reranked = []
        for new_rank, idx in enumerate(sorted_indices, 1):
            reranked.append({
                'text': retrieved_passages[idx]['text'],
                'retriever_score': retrieved_passages[idx]['score'],
                'reranker_score': float(rerank_scores[idx]),
                'initial_rank': retrieved_passages[idx]['rank'],
                'final_rank': new_rank
            })
        
        return reranked


# ============================================================================
# LLM Interaction
# ============================================================================

def call_llm(messages, temperature=0.7, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = requests.post(
                LLM_API_URL,
                json={
                    'model': LLM_MODEL_NAME,
                    'messages': messages,
                    'stream': False,
                    'options': {
                        'temperature': temperature,
                        'num_predict': 512
                    }
                },
                timeout=120
            )
            
            if response.status_code == 200:
                return response.json()['message']['content']
            else:
                print(f"  API error (attempt {attempt+1}): {response.status_code}")
                if attempt < max_retries - 1:
                    time.sleep(2)
        except Exception as e:
            print(f"  Request error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
    
    return "[ERROR: Failed to get response]"


def generate_baseline(query):
    messages = [
        {
            "role": "system", 
            "content": "You are a helpful AI assistant specialized in answering questions about research papers in natural language processing. Provide clear, accurate, and concise answers."
        },
        {
            "role": "user", 
            "content": f"Question: {query}\n\nPlease provide a detailed answer based on your knowledge."
        }
    ]
    
    return call_llm(messages)


def generate_with_rag(query, retrieved_passages, system_name='rag'):
    if not retrieved_passages:
        return "[ERROR: No passages retrieved]"
    
    context_parts = []
    for i, p in enumerate(retrieved_passages, 1):
        context_parts.append(f"[Passage {i}]\n{p['text']}")
    
    context = "\n\n".join(context_parts)
    
    messages = [
        {
            "role": "system", 
            "content": "You are a helpful AI assistant specialized in answering questions about research papers in natural language processing. You have access to relevant passages from papers. Provide clear, accurate, and concise answers."
        },
        {
            "role": "user", 
            "content": f"""Context from relevant research papers:

{context}

Question: {query}

Instructions:
- Use the provided context as your PRIMARY information source
- You may supplement with general knowledge if helpful, but prioritize the context
- Be specific and accurate
- Keep your answer concise (2-4 sentences)

Answer:"""
        }
    ]
    
    return call_llm(messages)


# ============================================================================
# Main Pipeline
# ============================================================================

def run_system(query, ground_truth_passage, system_config, retriever, reranker, corpus_passages, corpus_passage_ids):
    system_name = system_config['name']
    config = system_config['config']
    
    result = {
        'system': system_name,
        'description': config['description'],
        'retrieved_passages': [],
        'answer': None,
        'retrieval_quality': {}
    }
    
    if not config['use_retrieval']:
        result['answer'] = generate_baseline(query)
        return result
    
    if config.get('use_oracle'):
        result['retrieved_passages'] = [{
            'text': ground_truth_passage,
            'score': 1.0,
            'rank': 1,
            'is_ground_truth': True
        }]
        result['answer'] = generate_with_rag(query, result['retrieved_passages'], system_name)
        result['retrieval_quality']['is_oracle'] = True
        return result
    
    # Retrieve
    retrieve_k = config.get('retrieve_k', config.get('top_k', 5))
    retrieved = retriever.retrieve(query, corpus_passages, top_k=retrieve_k)
    
    gt_in_retrieved = any(ground_truth_passage in p['text'] for p in retrieved)
    gt_rank = None
    if gt_in_retrieved:
        for i, p in enumerate(retrieved, 1):
            if ground_truth_passage in p['text']:
                gt_rank = i
                break
    
    result['retrieval_quality'] = {
        'retrieved_k': len(retrieved),
        'ground_truth_in_retrieved': gt_in_retrieved,
        'ground_truth_rank': gt_rank
    }
    
    # Rerank
    if config.get('use_reranker'):
        rerank_k = config.get('rerank_k', 5)
        final_passages = reranker.rerank(query, retrieved, top_k=rerank_k)
        
        gt_in_reranked = any(ground_truth_passage in p['text'] for p in final_passages)
        gt_rank_after = None
        if gt_in_reranked:
            for i, p in enumerate(final_passages, 1):
                if ground_truth_passage in p['text']:
                    gt_rank_after = i
                    break
        
        result['retrieval_quality'].update({
            'reranked_k': len(final_passages),
            'ground_truth_in_reranked': gt_in_reranked,
            'ground_truth_rank_after_rerank': gt_rank_after
        })
    else:
        final_passages = retrieved[:config.get('top_k', 5)]
    
    result['retrieved_passages'] = final_passages
    result['answer'] = generate_with_rag(query, final_passages, system_name)
    
    return result


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*80)
    print("RAG SYSTEM EVALUATION (Windows/Ollama Version)")
    print("="*80)
    print(f"Device: {device}")
    print(f"LLM API: {LLM_API_URL}")
    print(f"LLM Model: {LLM_MODEL_NAME}")
    print(f"Test Limit: {TEST_LIMIT if TEST_LIMIT else 'Full test set'}")
    print()
    
    # Load QA pairs to get passage pool
    print("Loading QA dataset for passage pool...")
    with open(QA_FILE, encoding='utf-8') as f:
        qa_pairs = json.load(f)
    
    # Build passage index
    passage_index = {}
    for qa in qa_pairs:
        pid = qa['positive']
        if pid not in passage_index:
            passage_index[pid] = None
    
    print(f"  Found {len(passage_index)} unique passages in QA dataset")
    
    # Load corpus to get passage texts
    print("Loading corpus for passage texts...")
    with open(CORPUS_FILE, 'rb') as f:
        corpus = pickle.load(f)
    
    corpus_dict = {p['passage_id']: p['text'] for p in corpus}
    
    # Fill passage texts
    for pid in passage_index:
        if pid in corpus_dict:
            passage_index[pid] = corpus_dict[pid]
    
    corpus_passages = [text for text in passage_index.values() if text is not None]
    corpus_passage_ids = [pid for pid, text in passage_index.items() if text is not None]
    
    print(f"✓ Passage pool ready: {len(corpus_passages):,} passages from QA dataset")
    
    # Load test data
    print("\nLoading test data...")
    with open(TEST_FILE, encoding='utf-8') as f:
        test_data = json.load(f)
    
    if TEST_LIMIT:
        test_data = test_data[:TEST_LIMIT]
    
    print(f"✓ Test data loaded: {len(test_data)} samples")
    
    # Load models
    retriever = Retriever(RETRIEVER_MODEL, device)
    reranker = Reranker(RERANKER_MODEL, device)
    
    # Test Ollama
    print("\nTesting Ollama connection...")
    test_response = call_llm([{"role": "user", "content": "Hi"}], temperature=0.1)
    if "[ERROR" in test_response:
        print("✗ Ollama connection failed!")
        print("Please ensure Ollama is running and model is pulled")
        return
    else:
        print("✓ Ollama connection successful")
    
    # Run evaluation
    print("\n" + "="*80)
    print("GENERATING ANSWERS")
    print("="*80)
    print(f"Systems to evaluate: {list(SYSTEMS.keys())}")
    print()
    
    all_results = []
    
    for i, item in enumerate(tqdm(test_data, desc="Processing queries"), 1):
        query = item['query']
        ground_truth = item['positive']
        passage_id = item.get('passage_id', 'unknown')
        
        sample_result = {
            'id': i,
            'query': query,
            'ground_truth_passage': ground_truth,
            'passage_id': passage_id,
            'systems': {}
        }
        
        for system_name, system_config in SYSTEMS.items():
            try:
                result = run_system(
                    query, ground_truth, 
                    {'name': system_name, 'config': system_config},
                    retriever, reranker, 
                    corpus_passages, corpus_passage_ids
                )
                sample_result['systems'][system_name] = result
            except Exception as e:
                print(f"\n  Error in {system_name} for sample {i}: {e}")
                sample_result['systems'][system_name] = {
                    'system': system_name,
                    'answer': f"[ERROR: {str(e)}]",
                    'error': str(e)
                }
        
        all_results.append(sample_result)
        
        if i % 20 == 0:
            with open(OUTPUT_DIR / "results_partial.json", 'w', encoding='utf-8') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            print(f"\n  Progress saved ({i}/{len(test_data)})")
    
    # Save final
    output_file = OUTPUT_DIR / "results_final.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    for system_name in SYSTEMS.keys():
        success_count = sum(
            1 for r in all_results 
            if system_name in r['systems'] 
            and '[ERROR' not in r['systems'][system_name].get('answer', '')
        )
        print(f"{system_name:20s}: {success_count}/{len(all_results)} successful")
    
    print("\nRetrieval Quality (for retriever_reranker):")
    retrieval_stats = []
    for r in all_results:
        if 'retriever_reranker' in r['systems']:
            qual = r['systems']['retriever_reranker'].get('retrieval_quality', {})
            retrieval_stats.append(qual)
    
    if retrieval_stats:
        gt_in_retrieved = sum(s.get('ground_truth_in_retrieved', False) for s in retrieval_stats)
        gt_in_reranked = sum(s.get('ground_truth_in_reranked', False) for s in retrieval_stats)
        
        print(f"  Ground truth in top-{RETRIEVER_TOP_K}: {gt_in_retrieved}/{len(retrieval_stats)} ({gt_in_retrieved/len(retrieval_stats)*100:.1f}%)")
        print(f"  Ground truth in top-{RERANKER_TOP_K} (after rerank): {gt_in_reranked}/{len(retrieval_stats)} ({gt_in_reranked/len(retrieval_stats)*100:.1f}%)")
    
    print(f"\n✓ Complete! Results saved to: {output_file}")
    print("="*80)


if __name__ == "__main__":
    main()