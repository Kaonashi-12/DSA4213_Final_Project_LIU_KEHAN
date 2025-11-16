"""
Train Cross-Encoder Reranker with LoRA
Optimized: 50% train data, 20% val data, 10 negatives per query
"""

import json
import random
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
import numpy as np
# Paths
BASE_DIR = Path("/root/Final_Project/Data")
TRAIN_FILE = BASE_DIR / "hard_negatives" / "train_reranker.json"
VAL_FILE = BASE_DIR / "hard_negatives" / "val_reranker.json"
OUTPUT_DIR = Path("/root/Final_Project/models") / "reranker_bert_lora"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)

# Config
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 64
LEARNING_RATE = 2e-5
EPOCHS = 5
EVAL_STEPS = 5000
MAX_LENGTH = 512
EARLY_STOP_PATIENCE = 3

# Data sampling
TRAIN_SAMPLE_RATIO = 1  # Use 100% of training data
VAL_SAMPLE_RATIO = 0.5    # Use 50% of validation data
RANDOM_SEED = 42

# LoRA config
LORA_R = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0.1

# Class imbalance weight (1 positive + 9 negatives = 10 samples per query)
POS_WEIGHT = 19.0

class RerankDataset(Dataset):
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return {
            'query': self.data[idx]['query'],
            'passage': self.data[idx]['passage'],
            'label': float(self.data[idx]['label'])
        }

class CrossEncoder:
    def __init__(self, model_name, device, use_lora=True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=1
        ).to(device)
        self.device = device
        
        if use_lora:
            lora_config = LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                target_modules=["query", "value"],
                lora_dropout=LORA_DROPOUT,
                bias="none",
                task_type="SEQ_CLS"
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
    
    def forward(self, queries, passages):
        pairs = [f"{q} [SEP] {p}" for q, p in zip(queries, passages)]
        
        encoded = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt'
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        
        outputs = self.model(**encoded)
        return outputs.logits.squeeze(-1)

def evaluate_reranker(model, val_data):
    """Evaluate reranker on validation set"""
    model.model.eval()
    val_loader = DataLoader(RerankDataset(val_data), batch_size=BATCH_SIZE, shuffle=False)
    
    total_loss = 0
    all_preds = []
    all_labels = []
    
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT]).to(model.device))
    
    with torch.no_grad():
        for batch in val_loader:
            queries = batch['query']
            passages = batch['passage']
            labels = batch['label'].to(model.device)
            
            logits = model.forward(queries, passages)
            loss = loss_fn(logits, labels)
            
            total_loss += loss.item()
            
            preds = torch.sigmoid(logits)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    
    # Compute accuracy
    import numpy as np
    preds_binary = (np.array(all_preds) > 0.5).astype(int)
    accuracy = (preds_binary == np.array(all_labels)).mean()
    
    # Compute MRR
    query_scores = {}
    for i, item in enumerate(val_data):
        query = item['query']
        if query not in query_scores:
            query_scores[query] = {'scores': [], 'labels': []}
        query_scores[query]['scores'].append(all_preds[i])
        query_scores[query]['labels'].append(all_labels[i])
    
    reciprocal_ranks = []
    for query, data in query_scores.items():
        scores = np.array(data['scores'])
        labels = np.array(data['labels'])
        
        sorted_indices = np.argsort(-scores)
        sorted_labels = labels[sorted_indices]
        
        relevant_positions = np.where(sorted_labels == 1)[0]
        if len(relevant_positions) > 0:
            rank = relevant_positions[0] + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
    
    mrr = np.mean(reciprocal_ranks)
    
    return avg_loss, accuracy, mrr

def save_checkpoint(model, optimizer, global_step, epoch, train_loss, val_loss, val_acc, val_mrr):
    checkpoint_path = CHECKPOINT_DIR / f"checkpoint_step{global_step}.pt"
    
    # Extract LoRA weights AND classifier weights from model state
    full_state_dict = model.model.state_dict()
    lora_state_dict = {}
    for key, value in full_state_dict.items():
        # Save LoRA adapters + classifier head (both are trained)
        if any(lora_key in key for lora_key in ['lora_A', 'lora_B', 'lora_embedding']) or \
           'classifier' in key:
            lora_state_dict[key] = value
    
    torch.save({
        'step': int(global_step),
        'epoch': int(epoch),
        'model_state': lora_state_dict,
        'optimizer_state': optimizer.state_dict(),
        'train_loss': float(train_loss),
        'val_loss': float(val_loss),
        'val_acc': float(val_acc),
        'val_mrr': float(val_mrr)
    }, checkpoint_path)
    return checkpoint_path

def train():
    # train()函数开头加：
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading data...")
    with open(TRAIN_FILE) as f:
        train_data_full = json.load(f)
    with open(VAL_FILE) as f:
        val_data_full = json.load(f)
    
    print(f"Full train: {len(train_data_full):,} pairs")
    print(f"Full val:   {len(val_data_full):,} pairs")
    
    # Sample data
    random.seed(RANDOM_SEED)
    train_data = random.sample(train_data_full, int(len(train_data_full) * TRAIN_SAMPLE_RATIO))
    val_data = random.sample(val_data_full, int(len(val_data_full) * VAL_SAMPLE_RATIO))
    
    print(f"\nSampled train: {len(train_data):,} pairs ({TRAIN_SAMPLE_RATIO*100:.0f}%)")
    print(f"Sampled val:   {len(val_data):,} pairs ({VAL_SAMPLE_RATIO*100:.0f}%)")
    
    # Create datasets
    train_dataset = RerankDataset(train_data)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Initialize model
    print(f"\nInitializing model: {MODEL_NAME} with LoRA")
    model = CrossEncoder(MODEL_NAME, device, use_lora=True)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LEARNING_RATE)
    
    # Loss function
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT]).to(device))
    
    total_steps = len(train_loader) * EPOCHS
    print(f"\nTraining for max {EPOCHS} epochs ({total_steps:,} steps)")
    print(f"Batch size: {BATCH_SIZE}, LR: {LEARNING_RATE}, Max length: {MAX_LENGTH}")
    print(f"LoRA: r={LORA_R}, alpha={LORA_ALPHA}")
    print(f"Positive weight: {POS_WEIGHT}")
    print(f"Eval every {EVAL_STEPS} steps")
    print(f"Early stopping: patience={EARLY_STOP_PATIENCE}\n")
    
    # Initialize log
    log_file = OUTPUT_DIR / "training_log.txt"
    with open(log_file, 'w') as f:
        f.write("step,train_loss,val_loss,val_acc,val_mrr\n")
    
    # Baseline evaluation
    print("="*80)
    print("Baseline evaluation...")
    val_loss, val_acc, val_mrr = evaluate_reranker(model, val_data)
    print(f"Step     0 | Train Loss:   N/A  | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val MRR: {val_mrr:.4f}")
    
    with open(log_file, 'a') as f:
        f.write(f"0,N/A,{val_loss:.4f},{val_acc:.4f},{val_mrr:.4f}\n")
    
    save_checkpoint(model, optimizer, 0, 0, float('nan'), val_loss, val_acc, val_mrr)
    print("="*80 + "\n")
    
    # Early stopping tracker
    best_val_mrr = val_mrr
    patience_counter = 0
    
    # Training loop
    global_step = 0
    early_stopped = False
    
    for epoch in range(EPOCHS):
        if early_stopped:
            break
        
        model.model.train()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch in pbar:
            queries = batch['query']
            passages = batch['passage']
            labels = batch['label'].to(device)
            
            # Forward pass
            logits = model.forward(queries, passages)
            loss = loss_fn(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            global_step += 1
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'patience': f'{patience_counter}/{EARLY_STOP_PATIENCE}'
            })
            
            # Evaluation
            if global_step % EVAL_STEPS == 0:
                print(f"\n{'='*80}")
                print(f"Evaluation at step {global_step}...")
                val_loss, val_acc, val_mrr = evaluate_reranker(model, val_data)
                
                print(f"Step {global_step:5d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val MRR: {val_mrr:.4f}")
                
                # Early stopping check
                if val_mrr > best_val_mrr:
                    best_val_mrr = val_mrr
                    patience_counter = 0
                    print(f"  New best val MRR: {best_val_mrr:.4f}")
                else:
                    patience_counter += 1
                    print(f"  No improvement. Patience: {patience_counter}/{EARLY_STOP_PATIENCE}")
                
                if patience_counter >= EARLY_STOP_PATIENCE:
                    print(f"\nEarly stopping triggered at step {global_step}")
                    early_stopped = True
                
                print(f"{'='*80}\n")
                
                with open(log_file, 'a') as f:
                    f.write(f"{global_step},{loss.item():.4f},{val_loss:.4f},{val_acc:.4f},{val_mrr:.4f}\n")
                
                save_checkpoint(model, optimizer, global_step, epoch, 
                               loss.item(), val_loss, val_acc, val_mrr)
                
                model.model.train()
                
                if early_stopped:
                    break
        
        if not early_stopped:
            print(f"\nEpoch {epoch+1} complete")
    
    # Final evaluation
    print("\n" + "="*80)
    if early_stopped:
        print(f"Training stopped early (best val MRR: {best_val_mrr:.4f})")
    else:
        print("Training complete. Final evaluation...")
        val_loss, val_acc, val_mrr = evaluate_reranker(model, val_data)
        print(f"Final Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val MRR: {val_mrr:.4f}")
    
    # Save final model
    final_path = OUTPUT_DIR / "final_model"
    model.model.save_pretrained(final_path)
    model.tokenizer.save_pretrained(final_path)
    print(f"Saved final model to {final_path}")
    print("="*80)

if __name__ == "__main__":
    train()