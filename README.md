# A Domain-Adaptive RAG Framework for Scientific Literature

A two-stage retrieval system for academic paper search, combining bi-encoder retrieval with cross-encoder reranking and RAG-based question answering.
Final project for DSA4213 Natural Language Processing for Data Science.

## Project Overview

This project implements a complete pipeline for semantic search over academic papers in natural language processing. The system consists of:

1. **Data Preprocessing**: Corpus construction from ACL papers
2. **Query Generation**: Automated QA pair generation using LLM
3. **Two-Stage Retrieval**: 
   - Stage 1: Bi-encoder retriever with LoRA fine-tuning
   - Stage 2: Cross-encoder reranker with hard negative mining
4. **RAG System**: Retrieval-augmented generation for question answering
5. **Comprehensive Evaluation**: Multi-metric assessment of retrieval and generation quality

## Pipeline Architecture

```
Raw Papers -> Preprocessing -> Corpus -> Query Generation -> Training Data
                                  |                             |
                                  v                             v
                            Retriever Training         Reranker Training
                                  |                             |
                                  v                             v
                            Stage 1 Model              Stage 2 Model
                                  |                             |
                                  +-------> Inference <---------+
                                              |
                                              v
                                         RAG System
```

## Core Components

### 1. Data Preprocessing (`preprocess.py`)

Builds the document corpus from ACL paper JSON files.

**Key Features**:
- Filters papers by citation count and availability
- Extracts structured text from paper sections
- Splits long paragraphs while maintaining context
- Creates passage-level corpus with metadata

**Configuration**:
- `TOP_N_PAPERS`: Number of papers to select by citations
- `MIN_YEAR`, `MAX_YEAR`: Year range filter
- `MIN_PARAGRAPH_LENGTH`, `MAX_PARAGRAPH_LENGTH`: Text length constraints

**Output**:
- `corpus.json`: Full corpus in JSON format
- `corpus.pkl`: Serialized corpus for fast loading
- `corpus_stats.json`: Corpus statistics

### 2. Query Generation (`generate_QA.py`)

Generates training queries from papers using DeepSeek API.

**Strategy**:
- Processes papers with numbered passages
- Uses LLM to generate self-contained queries
- Validates query-passage alignment
- Filters out formula-based and dataset queries

**Configuration**:
- `MAX_PAPERS`: Limit number of papers to process
- `MAX_WORKERS`: Parallel processing threads
- `RATE_LIMIT_DELAY`: API rate limiting

**Output**:
- `queries_full.json`: All generated QA pairs
- `statistics_full.json`: Generation statistics
- `checkpoints/`: Incremental saves during generation

### 3. Data Splitting (`process_QA_dataset.py`)

Prepares training, validation, and test splits.

**Splitting Strategy**:
- Groups queries by paper ID
- Splits papers (80/10/10) to prevent data leakage
- Adds passage text to each query
- Maintains paper-level separation across splits

**Output**:
- `train.json`: Training set
- `val.json`: Validation set
- `test.json`: Test set
- `split_statistics.json`: Split statistics

### 4. Stage 1: Retriever Training (`train_retriever.py`)

Trains bi-encoder retrieval model with LoRA.

**Model Architecture**:
- Base: BERT-base-uncased
- Method: Bi-encoder with mean pooling
- Optimization: LoRA (r=16, alpha=32) for efficient fine-tuning

**Training Configuration**:
- Loss: InfoNCE with in-batch negatives
- Temperature: 0.05
- Batch size: 32
- Learning rate: 2e-5
- Max epochs: 10 with early stopping (patience=3)
- Evaluation: Every 300 steps

**Features**:
- Full retrieval evaluation (not just in-batch accuracy)
- Checkpoint saving at each evaluation
- Early stopping based on validation accuracy

**Output**:
- `final_model/`: Final LoRA adapter weights
- `checkpoints/`: Training checkpoints
- `training_log.txt`: Step-wise metrics

### 5. Hard Negative Mining (`hard_negative_mining.py`)

Mines challenging negatives for improved training.

**Process**:
1. Loads trained Stage 1 retriever
2. Retrieves top-K candidates for each query
3. Filters out correct answer
4. Collects top-19 hard negatives

**Configuration**:
- `TOP_K`: Number of candidates to retrieve (20)
- `NUM_NEGATIVES`: Hard negatives to keep (19)

**Output**:
- `train_hard_negatives.json`, `val_hard_negatives.json`: Raw mined data
- `train_reranker.json`, `val_reranker.json`: Reranker training format (query, passage, label)
- `train_stage2.json`, `val_stage2.json`: Stage 2 retriever format (optional)

### 6. Stage 2: Reranker Training (`train_reranker.py`)

Trains cross-encoder reranker with hard negatives.

**Model Architecture**:
- Base: BERT-base-uncased
- Method: Cross-encoder with binary classification
- Optimization: LoRA (r=32, alpha=32) on attention layers

**Training Configuration**:
- Loss: BCE with positive weight=19.0 (for class imbalance)
- Max length: 512 tokens
- Batch size: 64
- Learning rate: 2e-5
- Max epochs: 5 with early stopping (patience=3)
- Evaluation metric: MRR (Mean Reciprocal Rank)

**Data Sampling**:
- Training: 100% of data
- Validation: 50% of data (for faster evaluation)

**Output**:
- `final_model/`: Final LoRA adapter + classifier weights
- `checkpoints/`: Training checkpoints
- `training_log.txt`: Step-wise metrics

### 7. Pipeline Evaluation (`evaluate.py`)

Comprehensive evaluation of the two-stage retrieval pipeline.

**Evaluation Modes**:
- **Strict**: Validation set only (closed-world)
- **Realistic**: Full corpus retrieval (open-world)

**Metrics Computed**:
- Recall@K for multiple K values
- Mean Reciprocal Rank (MRR)
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)
- Ranking distribution analysis
- Score calibration statistics

**Features**:
- Evaluates all checkpoints from both stages
- Incremental result saving
- FP16 inference for efficiency
- Result caching to avoid re-computation

**Configuration**:
- `RETRIEVER_TOP_K`: Candidates for reranking (50)
- `EVAL_CONFIG`: Control which stages to evaluate
- `BATCH_SIZE`: Batch size for encoding

**Output**:
- `strict_results/`: Strict mode evaluation
- `realistic_results/`: Realistic mode evaluation
- Various CSV and visualization files

### 8. RAG Inference (`rag_inference.py`)

Implements retrieval-augmented generation for QA.

**System Configurations**:
- **Baseline**: LLM alone (no retrieval)
- **Retriever Only**: Bi-encoder top-5
- **Retriever + Reranker**: Top-50 retrieve, rerank to top-5
- **Oracle**: Perfect retrieval (ground truth only)

**Workflow**:
1. Encode query and passage pool
2. Retrieve top-K candidates
3. (Optional) Rerank to top-K
4. Generate answer using LLM with retrieved context

**LLM Integration**:
- Uses Ollama API for local LLM inference
- Configurable model and temperature
- Retry logic for API failures

**Configuration**:
- `RETRIEVER_TOP_K`: Initial retrieval candidates (50)
- `RERANKER_TOP_K`: Final passages for generation (5)
- `TEST_LIMIT`: Number of test samples to process

**Output**:
- `results_final.json`: All system answers
- `results_partial.json`: Incremental saves

### 9. RAG Evaluation (`evaluate_rag.py`)

Evaluates RAG system output quality using LLM-as-judge.

**Evaluation Dimensions**:
- **Correctness**: Logical soundness of answer
- **Completeness**: Coverage of question aspects
- **Relevance**: Focus on the question
- **Clarity**: Structure and conciseness

**Features**:
- Parallel evaluation with ThreadPoolExecutor
- Blind evaluation (no reference needed)
- Uses DeepSeek API for judgment
- Incremental result saving

**Metrics**:
- Per-system average scores (1-5 scale)
- Retrieval quality metrics (recall, MRR)
- Comparative analysis across systems

**Configuration**:
- `EVAL_SAMPLE_SIZE`: Number of samples to evaluate
- `MAX_WORKERS`: Parallel evaluation threads

**Output**:
- `evaluation.json`: Complete evaluation results
- `evaluation_incremental.json`: Real-time progress

## Training Pipeline

### Step 1: Data Preparation
```bash
python preprocess.py              # Build corpus
python generate_QA.py             # Generate queries
python process_QA_dataset.py      # Create splits
```

### Step 2: Stage 1 Training
```bash
python train_retriever.py         # Train bi-encoder
```

### Step 3: Hard Negative Mining
```bash
python hard_negative_mining.py    # Mine hard negatives
```

### Step 4: Stage 2 Training
```bash
python train_reranker.py          # Train cross-encoder
```

## Evaluation Pipeline

### Retrieval Evaluation
```bash
python evaluate.py                # Full pipeline metrics
```

### RAG Evaluation
```bash
python rag_inference.py           # Generate answers
python evaluate_rag.py            # Evaluate with LLM-as-judge
```

## Model Architecture Details

### Bi-Encoder (Stage 1)
- Shared BERT encoder for queries and passages
- Mean pooling over token embeddings
- L2 normalization of embeddings
- Cosine similarity for scoring
- LoRA fine-tuning on attention layers (query, value)

### Cross-Encoder (Stage 2)
- Concatenated query-passage input with [SEP] token
- BERT encoder with classification head
- Sigmoid output for relevance scoring
- LoRA fine-tuning + classifier training

## Key Design Decisions

1. **LoRA Fine-tuning**: Reduces trainable parameters while maintaining performance
2. **Hard Negative Mining**: Improves model discrimination on challenging cases
3. **Two-Stage Pipeline**: Balances efficiency (bi-encoder) with accuracy (cross-encoder)
4. **Paper-Level Splits**: Prevents data leakage in evaluation
5. **Early Stopping**: Prevents overfitting with patience-based monitoring
6. **FP16 Inference**: Speeds up evaluation without accuracy loss

## Dependencies

- PyTorch
- Transformers (Hugging Face)
- PEFT (LoRA implementation)
- scikit-learn
- NumPy, Pandas
- tqdm
- Requests (for API calls)

## Notes

- All paths in scripts may need adjustment for your environment
- API keys required for query generation and evaluation
- Checkpoints saved incrementally to prevent data loss
