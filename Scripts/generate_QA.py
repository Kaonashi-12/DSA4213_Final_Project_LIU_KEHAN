"""
Query Generation - Full Corpus Pipeline
Processes all papers in corpus (or first N papers)
No filtering by passage count
"""

import os
import json
import pickle
import time
import argparse
from pathlib import Path
from openai import OpenAI
from typing import List, Dict
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

class Config:
    BASE_DIR = Path(r"E:\Github\DSA4213\Final_Project\Data")
    CORPUS_PATH = BASE_DIR / "corpus.pkl"
    OUTPUT_DIR = BASE_DIR / "training_data"
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
    
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    DEEPSEEK_BASE_URL = "https://api.deepseek.com"
    MODEL = "deepseek-chat"
    
    # Will be set by argparse
    MAX_PAPERS = None
    MAX_WORKERS = 100
    MAX_RETRIES = 3
    RETRY_DELAY = 5
    RATE_LIMIT_DELAY = 0.2

class DeepSeekClient:
    def __init__(self):
        self.client = OpenAI(
            api_key=Config.DEEPSEEK_API_KEY,
            base_url=Config.DEEPSEEK_BASE_URL
        )
        self.total_tokens = 0
        self.total_calls = 0
        self.lock = threading.Lock()
    
    def call(self, messages: List[Dict], paper_id: str, retry_count: int = 0) -> tuple[Dict, int]:
        try:
            response = self.client.chat.completions.create(
                model=Config.MODEL,
                messages=messages,
                temperature=0.2,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            tokens = response.usage.total_tokens
            
            with self.lock:
                self.total_tokens += tokens
                self.total_calls += 1
            
            return result, tokens
            
        except Exception as e:
            if retry_count < Config.MAX_RETRIES:
                sleep_time = Config.RETRY_DELAY * (retry_count + 1)
                print(f"\n  {paper_id} retry {retry_count+1}: {str(e)[:80]}")
                time.sleep(sleep_time)
                return self.call(messages, paper_id, retry_count + 1)
            else:
                raise

def get_system_prompt() -> str:
    return """You are an expert at generating search queries for academic NLP retrieval systems.

ABSOLUTE REQUIREMENT: Generate ONLY queries that are 100% self-contained and make sense WITHOUT any paper context.

================================================================================
FORBIDDEN PATTERNS (NEVER USE):
================================================================================

NEVER use these phrases:
- "the approach", "the method", "the model", "the system", "the framework"
- "the study", "the paper", "the research", "the work", "the authors"
- "this approach", "proposed method", "described system"

ALWAYS use specific names:
- Algorithms: "BERT", "Transformer", "contrastive learning", "attention mechanism"
- Tasks: "neural machine translation", "named entity recognition", "sentiment analysis"
- Problems: "word omission errors", "out-of-vocabulary words", "long-range dependencies"

================================================================================
EXCLUDED QUERY TYPES (DO NOT GENERATE):
================================================================================

1. MATHEMATICAL FORMULAS:
   - Do NOT ask about specific formulas, equations, or mathematical expressions
   - Reason: Formulas often have formatting issues and lack context
   - If passage is mostly mathematical notation -> SKIP

2. DATASET QUERIES:
   - Do NOT ask "what datasets are used/evaluated"
   - Reason: Too trivial, factoid questions without depth
   - Dataset mentions are OK in other contexts, just don't make them the main query

================================================================================
PREFERRED QUERY TYPES:
================================================================================

Focus on these high-value questions:
1. HOW questions: mechanisms, algorithms, architectures
2. WHY questions: motivations, advantages, design choices
3. WHAT questions: concepts, problems, challenges (NOT datasets/formulas)
4. COMPARISON questions: X vs Y, differences, trade-offs

================================================================================
QUERY STRUCTURE REQUIREMENT:
================================================================================

Every query must include ALL of these:
1. Specific algorithm/method/model name (NEVER "the X")
2. Specific task or problem domain
3. Clear question aspect (how/what/why/which)

Test: Can this query work as a Google Scholar search? If NO -> REJECT

================================================================================
EXAMPLES OF GOOD QUERIES:
================================================================================

"How does contrastive learning address word omission errors in neural machine translation?"
"Why is byte pair encoding more effective than word-level tokenization for low-resource languages?"
"What is the main limitation of LSTM models for long-distance dependencies in text?"
"How does the attention mechanism in Transformers differ from traditional RNN attention?"
"What challenges does transfer learning face in cross-lingual natural language processing?"
"How do convolutional neural networks capture local context in sentiment analysis?"

================================================================================
PASSAGE MATCHING REQUIREMENT:
================================================================================

The passage MUST fully answer the query:
- Query asks "how X works" -> Passage explains mechanism
- Query asks "why X is better" -> Passage provides reasoning
- Query asks "what challenge" -> Passage describes the challenge

REJECT if:
- Passage only partially answers
- Passage is mostly formulas/tables
- Query asks method but passage gives results (or vice versa)

================================================================================
QUALITY OVER QUANTITY:
================================================================================

- 0 QA pairs is ACCEPTABLE if no passage meets standards
- Better 3 high-quality pairs than 10 mediocre pairs
- Even ONE query that fails requirements is UNACCEPTABLE
- When in doubt -> REJECT

================================================================================
RETURN FORMAT (JSON):
================================================================================

{
  "qa_pairs": [
    {
      "passage_number": 5,
      "passage_id": "P19-1623_para5",
      "query": "fully self-contained query following all rules",
      "confidence": "high"
    }
  ],
  "total_passages_reviewed": 46,
  "rejected_count": 38,
  "rejection_summary": "Most failed self-containment or were formulas/datasets"
}

Remember: NO formulas, NO datasets, Quality > Quantity."""

def load_corpus() -> Dict[str, List[Dict]]:
    """Load and group corpus by paper"""
    print("Loading corpus...")
    with open(Config.CORPUS_PATH, 'rb') as f:
        corpus_list = pickle.load(f)
    
    papers = {}
    for passage in corpus_list:
        paper_id = passage['paper_id']
        if paper_id not in papers:
            papers[paper_id] = []
        papers[paper_id].append(passage)
    
    print(f"Loaded {len(papers)} papers")
    return papers

def select_papers(papers: Dict[str, List[Dict]], max_papers: int = None) -> List[tuple[str, List[Dict]]]:
    """Select papers - no filtering, just take first N"""
    all_papers = list(papers.items())
    
    if max_papers:
        selected = all_papers[:max_papers]
        print(f"Processing first {len(selected)} papers (limited by max_papers={max_papers})")
    else:
        selected = all_papers
        print(f"Processing all {len(selected)} papers")
    
    return selected

def format_paper(passages: List[Dict]) -> tuple[str, Dict]:
    """Format paper with numbered passages"""
    metadata = {
        'paper_id': passages[0]['paper_id'],
        'title': passages[0].get('title', 'Unknown'),
        'abstract': passages[0].get('abstract', '')
    }
    
    paper_content = f"""PAPER TITLE: {metadata['title']}

ABSTRACT:
{metadata['abstract']}

{'='*80}
NUMBERED PASSAGES:
{'='*80}

"""
    
    for idx, passage in enumerate(passages, 1):
        paper_content += f"""
{'='*80}
Passage {idx}
ID: {passage['passage_id']}
Section: {passage.get('section', 'unknown')}
{'='*80}
{passage['text']}

"""
    
    return paper_content, metadata

def process_paper(paper_id: str, passages: List[Dict], client: DeepSeekClient) -> Dict:
    """Process single paper"""
    try:
        paper_content, metadata = format_paper(passages)
        system_prompt = get_system_prompt()
        
        user_prompt = f"""{paper_content}

---

TASK: Generate strictly self-contained query-passage pairs in JSON format.

CRITICAL REMINDERS:
1. NO "the approach", "the method" - use SPECIFIC NAMES only
2. NO formula queries, NO dataset queries
3. Every query must be understandable WITHOUT paper context
4. Focus on: HOW, WHY, WHAT (concepts/challenges), COMPARISONS
5. 0 QA pairs is acceptable; 1 bad query is NOT

Total passages: 1 to {len(passages)}

Return JSON with qa_pairs array (or empty if none qualify)."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        result, tokens = client.call(messages, paper_id)
        qa_pairs_raw = result.get('qa_pairs', [])
        
        # Validate
        passage_map = {p['passage_id']: p for p in passages}
        qa_pairs_valid = []
        
        for pair in qa_pairs_raw:
            passage_num = pair.get('passage_number')
            passage_id = pair.get('passage_id')
            
            if not passage_num or passage_num < 1 or passage_num > len(passages):
                continue
            
            if passage_id not in passage_map:
                continue
            
            actual_passage = passages[passage_num - 1]
            if actual_passage['passage_id'] != passage_id:
                continue
            
            qa_pairs_valid.append({
                'query': pair['query'],
                'positive': passage_id,
                'passage_text': actual_passage['text'],
                'confidence': pair.get('confidence', 'unknown')
            })
        
        return {
            'paper_id': paper_id,
            'title': metadata['title'],
            'num_passages': len(passages),
            'generated': len(qa_pairs_raw),
            'valid': len(qa_pairs_valid),
            'tokens': tokens,
            'qa_pairs': qa_pairs_valid,
            'status': 'success'
        }
        
    except Exception as e:
        return {
            'paper_id': paper_id,
            'title': passages[0].get('title', 'Unknown')[:50],
            'num_passages': len(passages),
            'error': str(e)[:300],
            'status': 'failed'
        }

def save_checkpoint(results: List[Dict], checkpoint_num: int):
    """Save checkpoint"""
    Config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_file = Config.CHECKPOINT_DIR / f"checkpoint_{checkpoint_num}.json"
    
    with open(checkpoint_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

def main():
    parser = argparse.ArgumentParser(description='Generate queries from corpus')
    parser.add_argument('--max_papers', type=int, default=None,
                       help='Maximum number of papers to process (default: all)')
    parser.add_argument('--workers', type=int, default=50,
                       help='Number of parallel workers (default: 50)')
    args = parser.parse_args()
    
    Config.MAX_PAPERS = args.max_papers
    Config.MAX_WORKERS = args.workers
    
    print("="*80)
    print("Query Generation - Full Corpus Pipeline")
    print(f"Max papers: {args.max_papers if args.max_papers else 'ALL'}")
    print(f"Workers: {args.workers}")
    print("="*80)
    
    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    Config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    
    papers = load_corpus()
    selected_papers = select_papers(papers, args.max_papers)
    
    client = DeepSeekClient()
    
    print("\nProcessing papers...")
    print("="*80)
    
    results = []
    successful = 0
    failed = 0
    total_qa_pairs = 0
    
    with ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_paper, pid, passes, client): (pid, passes)
            for pid, passes in selected_papers
        }
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Papers"):
            result = future.result()
            results.append(result)
            
            if result['status'] == 'success':
                successful += 1
                total_qa_pairs += result['valid']
                if result['valid'] > 0:
                    print(f"  + {result['paper_id']}: {result['valid']} QA, {result['num_passages']}p ({result['tokens']}t)")
            else:
                failed += 1
                print(f"  X {result['paper_id']}: {result['num_passages']}p FAILED")
            
            # Checkpoint every 50 papers
            if len(results) % 50 == 0:
                save_checkpoint(results, len(results))
            
            time.sleep(Config.RATE_LIMIT_DELAY)
    
    print("\n" + "="*80)
    print("Saving final results...")
    
    all_qa_pairs = []
    for result in results:
        if result['status'] == 'success':
            for qa in result['qa_pairs']:
                all_qa_pairs.append({
                    'query': qa['query'],
                    'positive': qa['positive'],
                    'paper_id': result['paper_id']
                })
    
    output_file = Config.OUTPUT_DIR / "queries_full.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_qa_pairs, f, indent=2, ensure_ascii=False)
    
    stats = {
        'config': {
            'max_papers': args.max_papers,
            'max_workers': args.workers,
            'total_papers_in_corpus': len(papers),
            'papers_processed': len(selected_papers)
        },
        'results': {
            'successful': successful,
            'failed': failed,
            'total_qa_pairs': len(all_qa_pairs),
            'avg_qa_per_paper': len(all_qa_pairs) / successful if successful > 0 else 0,
            'total_tokens': client.total_tokens,
            'total_calls': client.total_calls,
            'estimated_cost_usd': client.total_tokens * 0.00014 / 1000  # DeepSeek pricing
        },
        'paper_details': results
    }
    
    stats_file = Config.OUTPUT_DIR / "statistics_full.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"Papers: {successful} success / {failed} failed")
    print(f"QA Pairs: {total_qa_pairs} ({total_qa_pairs/successful:.1f}/paper)" if successful else "QA: 0")
    print(f"Tokens: {client.total_tokens:,}")
    print(f"Est. Cost: ${stats['results']['estimated_cost_usd']:.2f}")
    print(f"\nSaved to: {Config.OUTPUT_DIR}")
    print("="*80)

if __name__ == "__main__":
    main()
