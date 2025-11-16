"""
Evaluate RAG System with Improved Metrics
- Answer quality evaluation (not passage similarity)
- LLM-as-judge for all samples
- Retrieval quality metrics
- Comparative analysis across systems
"""

import json
import numpy as np
import requests
from pathlib import Path
from tqdm import tqdm
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Paths
RESULTS_FILE = Path("E:/Github/DSA4213/Final_Project/Output/rag_results/results_final.json")
OUTPUT_FILE = Path("E:/Github/DSA4213/Final_Project/Output/rag_results/evaluation.json")

# DeepSeek API
import os
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

# Evaluation Config
EVAL_SAMPLE_SIZE = None  # None = evaluate all samples
MAX_WORKERS = 20  # Number of parallel threads


# ============================================================================
# Retrieval Quality Metrics
# ============================================================================

def compute_retrieval_metrics(results):
    """Compute retrieval quality metrics"""
    metrics = {}
    
    for system_name in ['retriever_only', 'retriever_reranker']:
        system_results = []
        
        for sample in results:
            if system_name not in sample['systems']:
                continue
            
            system_data = sample['systems'][system_name]
            qual = system_data.get('retrieval_quality', {})
            
            if qual:
                system_results.append(qual)
        
        if not system_results:
            continue
        
        # Compute metrics
        total = len(system_results)
        
        if system_name == 'retriever_only':
            gt_in_retrieved = sum(r.get('ground_truth_in_retrieved', False) for r in system_results)
            avg_rank = np.mean([r.get('ground_truth_rank', 999) for r in system_results if r.get('ground_truth_rank') is not None])
            
            metrics[system_name] = {
                'total_samples': total,
                'recall': gt_in_retrieved / total,
                'average_rank': float(avg_rank),
                'mrr': float(np.mean([1.0/r.get('ground_truth_rank', 999) if r.get('ground_truth_rank') else 0 for r in system_results]))
            }
        
        elif system_name == 'retriever_reranker':
            gt_in_retrieved = sum(r.get('ground_truth_in_retrieved', False) for r in system_results)
            gt_in_reranked = sum(r.get('ground_truth_in_reranked', False) for r in system_results)
            
            ranks_before = [r.get('ground_truth_rank', 999) for r in system_results if r.get('ground_truth_rank') is not None]
            ranks_after = [r.get('ground_truth_rank_after_rerank', 999) for r in system_results if r.get('ground_truth_rank_after_rerank') is not None]
            
            metrics[system_name] = {
                'total_samples': total,
                'recall_after_retrieval': gt_in_retrieved / total,
                'recall_after_reranking': gt_in_reranked / total,
                'average_rank_before_rerank': float(np.mean(ranks_before)) if ranks_before else None,
                'average_rank_after_rerank': float(np.mean(ranks_after)) if ranks_after else None,
                'mrr_before': float(np.mean([1.0/r if r < 999 else 0 for r in ranks_before])) if ranks_before else None,
                'mrr_after': float(np.mean([1.0/r if r < 999 else 0 for r in ranks_after])) if ranks_after else None
            }
    
    return metrics


# ============================================================================
# LLM-as-Judge Evaluation
# ============================================================================

def evaluate_single_answer(query, ground_truth, answer, system_name, api_key):
    """
    Evaluate a single answer quality (BLIND evaluation - no reference material)
    Focus on: correctness, completeness, relevance, clarity
    """
    if '[ERROR' in answer:
        return {
            'correctness': 0,
            'completeness': 0,
            'relevance': 0,
            'clarity': 0,
            'overall': 0.0,
            'error': True
        }
    
    prompt = f"""You are an expert evaluator for question-answering systems about research papers in NLP.

Question: {query}

Answer to evaluate:
{answer}

Evaluate this answer on the following criteria (rate 1-5 for each):

1. **Correctness** (1-5): Is the answer logically sound and reasonable?
   - 5: Completely reasonable and well-reasoned
   - 3: Mostly reasonable with minor logical issues
   - 1: Contains logical errors or unreasonable claims

2. **Completeness** (1-5): Does the answer fully address the question?
   - 5: Fully addresses all aspects of the question
   - 3: Addresses main points but missing some details
   - 1: Incomplete or misses key aspects

3. **Relevance** (1-5): Is the answer focused on the question?
   - 5: Highly relevant, directly answers what was asked
   - 3: Somewhat relevant with minor off-topic content
   - 1: Off-topic or doesn't answer the question

4. **Clarity** (1-5): Is the answer clear and well-structured?
   - 5: Very clear, concise, easy to understand
   - 3: Understandable but could be clearer or more concise
   - 1: Confusing, verbose, or poorly structured

Respond ONLY with a JSON object (no other text):
{{
  "correctness": <1-5>,
  "completeness": <1-5>,
  "relevance": <1-5>,
  "clarity": <1-5>,
  "overall": <average of above 4 scores as decimal>,
  "brief_justification": "<one sentence>"
}}"""

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(
                DEEPSEEK_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1
                },
                timeout=60
            )
            
            if response.status_code != 200:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                return None
            
            content = response.json()['choices'][0]['message']['content']
            
            # Parse JSON
            import re
            json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return result
            
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            
            return None
            
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            print(f"    Error in evaluation: {e}")
            return None
    
    return None



# ============================================================================
# Main Evaluation
# ============================================================================

def main():
    print("="*80)
    print("RAG SYSTEM EVALUATION")
    print("="*80)
    
    # Load results
    print("\nLoading results...")
    with open(RESULTS_FILE, encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"Total samples: {len(results)}")
    
    # Determine samples to evaluate
    if EVAL_SAMPLE_SIZE:
        import random
        eval_samples = random.sample(results, min(EVAL_SAMPLE_SIZE, len(results)))
        print(f"Evaluating {len(eval_samples)} samples (sampled)")
    else:
        eval_samples = results
        print(f"Evaluating all {len(eval_samples)} samples")
    
    # Get available systems
    systems_available = set()
    for sample in results:
        systems_available.update(sample['systems'].keys())
    
    print(f"\nSystems found: {list(systems_available)}")
    
    # ========================================================================
    # PART 1: Retrieval Quality Metrics
    # ========================================================================
    print("\n" + "="*80)
    print("PART 1: RETRIEVAL QUALITY METRICS")
    print("="*80)
    
    retrieval_metrics = compute_retrieval_metrics(results)
    
    for system_name, metrics in retrieval_metrics.items():
        print(f"\n{system_name.upper()}:")
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric_name}: {value:.4f}")
            else:
                print(f"  {metric_name}: {value}")
    
    # ========================================================================
    # PART 2: LLM-as-Judge Answer Quality Evaluation
    # ========================================================================
    print("\n" + "="*80)
    print("PART 2: LLM-AS-JUDGE ANSWER QUALITY EVALUATION")
    print("="*80)
    
    if not DEEPSEEK_API_KEY:
        print("No API key provided. Skipping LLM evaluation.")
        return
    
    print(f"Evaluating {len(eval_samples)} samples with DeepSeek API...")
    print(f"Using {MAX_WORKERS} threads for parallel evaluation.\n")
    
    llm_evaluations = []
    save_lock = threading.Lock()
    
    def evaluate_sample(sample, idx, total):
        """Evaluate a single sample (all systems)"""
        query = sample['query']
        ground_truth = sample['ground_truth_passage']
        
        sample_eval = {
            'id': sample['id'],
            'query': query[:100] + '...' if len(query) > 100 else query,
            'systems': {}
        }
        
        # Evaluate each system's answer
        for system_name, system_data in sample['systems'].items():
            answer = system_data.get('answer', '')
            
            eval_result = evaluate_single_answer(
                query, ground_truth, answer, system_name, DEEPSEEK_API_KEY
            )
            
            if eval_result:
                sample_eval['systems'][system_name] = eval_result
        
        return sample_eval
    
    # Parallel evaluation with ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(evaluate_sample, sample, i+1, len(eval_samples)): (i, sample)
            for i, sample in enumerate(eval_samples)
        }
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Evaluation"):
            idx, sample = futures[future]
            sample_eval = future.result()
            
            # INCREMENTAL SAVE (thread-safe)
            with save_lock:
                llm_evaluations.append(sample_eval)
                
                # Real-time output
                print(f"\n✓ Sample #{sample_eval['id']} done:", end=" ")
                for sys_name, result in sample_eval['systems'].items():
                    if not result.get('error'):
                        print(f"{sys_name}={result['overall']:.2f}", end=" ")
                
                partial_output = OUTPUT_FILE.parent / "evaluation_incremental.json"
                with open(partial_output, 'w', encoding='utf-8') as f:
                    json.dump({
                        'retrieval_metrics': retrieval_metrics,
                        'llm_evaluations': llm_evaluations,
                        'progress': {
                            'completed': len(llm_evaluations),
                            'total': len(eval_samples),
                            'percentage': f'{len(llm_evaluations)/len(eval_samples)*100:.1f}%'
                        }
                    }, f, indent=2, ensure_ascii=False)
                
                if len(llm_evaluations) % 10 == 0:
                    print(f"\n📊 Progress: {len(llm_evaluations)}/{len(eval_samples)} ({len(llm_evaluations)/len(eval_samples)*100:.1f}%)", end="")
    
    # ========================================================================
    # PART 3: Aggregate LLM Evaluation Results
    # ========================================================================
    print("\n" + "="*80)
    print("PART 3: AGGREGATE LLM EVALUATION RESULTS")
    print("="*80)
    
    # Aggregate scores by system
    system_scores = defaultdict(lambda: defaultdict(list))
    
    for sample_eval in llm_evaluations:
        for system_name, scores in sample_eval['systems'].items():
            if scores.get('error'):
                continue
            
            for criterion in ['correctness', 'completeness', 'relevance', 'clarity', 'overall']:
                if criterion in scores:
                    system_scores[system_name][criterion].append(scores[criterion])
    
    # Compute averages
    system_averages = {}
    for system_name, criteria_scores in system_scores.items():
        system_averages[system_name] = {
            criterion: {
                'mean': float(np.mean(scores)),
                'std': float(np.std(scores)),
                'count': len(scores)
            }
            for criterion, scores in criteria_scores.items()
        }
    
    # Print results
    print("\nAverage Scores by System (1-5 scale):")
    print(f"{'System':<25} {'Correct':<10} {'Complete':<10} {'Relevant':<10} {'Clear':<10} {'Overall':<10}")
    print("-"*85)
    
    for system_name in ['baseline', 'retriever_only', 'retriever_reranker', 'oracle']:
        if system_name not in system_averages:
            continue
        
        avgs = system_averages[system_name]
        print(f"{system_name:<25} "
              f"{avgs['correctness']['mean']:>8.2f}  "
              f"{avgs['completeness']['mean']:>8.2f}  "
              f"{avgs['relevance']['mean']:>8.2f}  "
              f"{avgs['clarity']['mean']:>8.2f}  "
              f"{avgs['overall']['mean']:>8.2f}")
    
    # ========================================================================
    # Save Final Results
    # ========================================================================
    evaluation_results = {
        'summary': {
            'total_samples': len(results),
            'evaluated_samples': len(eval_samples),
            'systems': list(systems_available)
        },
        'retrieval_metrics': retrieval_metrics,
        'llm_evaluation': {
            'sample_size': len(llm_evaluations),
            'system_averages': system_averages,
            'detailed_evaluations': llm_evaluations
        }
    }
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"✓ Results saved to: {OUTPUT_FILE}")
    print("="*80)


if __name__ == "__main__":
    main()