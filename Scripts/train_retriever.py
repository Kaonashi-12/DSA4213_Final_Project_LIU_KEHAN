"""
Train BERT retrieval model with LoRA
10 epochs with early stopping (patience=3)
"""

import json
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
import torch.nn.functional as F

# Paths
BASE_DIR = Path("/root/Final_Project/Data")
TRAIN_FILE = BASE_DIR / "training_splits" / "train.json"
VAL_FILE = BASE_DIR / "training_splits" / "val.json"
OUTPUT_DIR = Path("/root/Final_Project/models") / "retriever_bert_lora"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)

# Config
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
EPOCHS = 10
EVAL_STEPS = 300
WARMUP_RATIO = 0.1
EARLY_STOP_PATIENCE = 3  # Stop if no improvement for 3 evals

# LoRA config
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1

class RetrievalDataset(Dataset):
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return {
            'query': self.data[idx]['query'],
            'passage': self.data[idx]['positive']
        }

def mean_pooling(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

class BiEncoder:
    def __init__(self, model_name, device, use_lora=True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.device = device
        
        if use_lora:
            lora_config = LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                target_modules=["query", "value"],
                lora_dropout=LORA_DROPOUT,
                bias="none"
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
    
    def encode(self, texts, batch_size=32):
        self.model.eval()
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
    
    def forward(self, queries, passages):
        q_encoded = self.tokenizer(queries, padding=True, truncation=True, 
                                   max_length=128, return_tensors='pt')
        q_encoded = {k: v.to(self.device) for k, v in q_encoded.items()}
        q_outputs = self.model(**q_encoded)
        q_embeds = mean_pooling(q_outputs.last_hidden_state, q_encoded['attention_mask'])
        q_embeds = F.normalize(q_embeds, p=2, dim=1)
        
        p_encoded = self.tokenizer(passages, padding=True, truncation=True,
                                   max_length=128, return_tensors='pt')
        p_encoded = {k: v.to(self.device) for k, v in p_encoded.items()}
        p_outputs = self.model(**p_encoded)
        p_embeds = mean_pooling(p_outputs.last_hidden_state, p_encoded['attention_mask'])
        p_embeds = F.normalize(p_embeds, p=2, dim=1)
        
        return q_embeds, p_embeds

def compute_loss(q_embeds, p_embeds, temperature=0.05):
    scores = torch.matmul(q_embeds, p_embeds.t()) / temperature
    labels = torch.arange(scores.size(0)).to(scores.device)
    loss = F.cross_entropy(scores, labels)
    return loss, scores

def evaluate_full_retrieval(model, val_data):
    model.model.eval()
    
    queries = [item['query'] for item in val_data]
    passages = [item['positive'] for item in val_data]
    
    print(f"  Encoding {len(queries)} queries and {len(passages)} passages...")
    
    query_embeds = model.encode(queries, batch_size=64)
    passage_embeds = model.encode(passages, batch_size=64)
    
    query_embeds = query_embeds.to(model.device)
    passage_embeds = passage_embeds.to(model.device)
    
    similarity_matrix = torch.matmul(query_embeds, passage_embeds.t())
    top1_indices = similarity_matrix.argmax(dim=1)
    correct_indices = torch.arange(len(queries)).to(model.device)
    correct = (top1_indices == correct_indices).sum().item()
    accuracy = correct / len(queries)
    
    # Compute validation loss
    total_loss = 0
    val_loader = DataLoader(RetrievalDataset(val_data), batch_size=32, shuffle=False)
    
    with torch.no_grad():
        for batch in val_loader:
            q_embeds, p_embeds = model.forward(batch['query'], batch['passage'])
            loss, _ = compute_loss(q_embeds, p_embeds)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(val_loader)
    return avg_loss, accuracy

def save_checkpoint(model, optimizer, global_step, epoch, train_loss, val_loss, val_acc):
    checkpoint_path = CHECKPOINT_DIR / f"checkpoint_step{global_step}.pt"
    
    # Extract only LoRA weights from model state
    full_state_dict = model.model.state_dict()
    lora_state_dict = {}
    for key, value in full_state_dict.items():
        if any(lora_key in key for lora_key in ['lora_A', 'lora_B', 'lora_embedding']):
            lora_state_dict[key] = value
    
    torch.save({
        'step': int(global_step),
        'epoch': int(epoch),
        'model_state': lora_state_dict,
        'optimizer_state': optimizer.state_dict(),
        'train_loss': float(train_loss),
        'val_loss': float(val_loss),
        'val_acc': float(val_acc)
    }, checkpoint_path)
    return checkpoint_path

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading data...")
    with open(TRAIN_FILE) as f:
        train_data = json.load(f)
    with open(VAL_FILE) as f:
        val_data = json.load(f)
    
    print(f"Train: {len(train_data):,} pairs")
    print(f"Val:   {len(val_data):,} pairs")
    
    # Create datasets
    train_dataset = RetrievalDataset(train_data)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Initialize model
    print(f"\nInitializing model: {MODEL_NAME} with LoRA")
    model = BiEncoder(MODEL_NAME, device, use_lora=True)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LEARNING_RATE)
    
    total_steps = len(train_loader) * EPOCHS
    print(f"\nTraining for max {EPOCHS} epochs ({total_steps:,} steps)")
    print(f"Batch size: {BATCH_SIZE}, LR: {LEARNING_RATE}")
    print(f"LoRA: r={LORA_R}, alpha={LORA_ALPHA}")
    print(f"Eval every {EVAL_STEPS} steps")
    print(f"Early stopping: patience={EARLY_STOP_PATIENCE}\n")
    
    # Initialize log
    log_file = OUTPUT_DIR / "training_log.txt"
    with open(log_file, 'w') as f:
        f.write("step,train_loss,val_loss,val_acc\n")
    
    # Baseline evaluation
    print("="*80)
    print("Baseline evaluation...")
    val_loss, val_acc = evaluate_full_retrieval(model, val_data)
    print(f"Step     0 | Train Loss:   N/A  | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
    
    with open(log_file, 'a') as f:
        f.write(f"0,N/A,{val_loss:.4f},{val_acc:.4f}\n")
    
    save_checkpoint(model, optimizer, 0, 0, float('nan'), val_loss, val_acc)
    print("="*80 + "\n")
    
    # Early stopping tracker
    best_val_acc = val_acc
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
            
            # Forward pass
            q_embeds, p_embeds = model.forward(queries, passages)
            loss, _ = compute_loss(q_embeds, p_embeds)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            global_step += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'patience': f'{patience_counter}/{EARLY_STOP_PATIENCE}'})
            
            # Evaluation
            if global_step % EVAL_STEPS == 0:
                print(f"\n{'='*80}")
                print(f"Evaluation at step {global_step}...")
                val_loss, val_acc = evaluate_full_retrieval(model, val_data)
                
                print(f"Step {global_step:5d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
                
                # Early stopping check
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                    print(f"  New best val accuracy: {best_val_acc:.4f}")
                else:
                    patience_counter += 1
                    print(f"  No improvement. Patience: {patience_counter}/{EARLY_STOP_PATIENCE}")
                
                if patience_counter >= EARLY_STOP_PATIENCE:
                    print(f"\nEarly stopping triggered at step {global_step}")
                    early_stopped = True
                
                print(f"{'='*80}\n")
                
                with open(log_file, 'a') as f:
                    f.write(f"{global_step},{loss.item():.4f},{val_loss:.4f},{val_acc:.4f}\n")
                
                save_checkpoint(model, optimizer, global_step, epoch, 
                               loss.item(), val_loss, val_acc)
                
                model.model.train()
                
                if early_stopped:
                    break
        
        if not early_stopped:
            print(f"\nEpoch {epoch+1} complete")
    
    # Final evaluation
    print("\n" + "="*80)
    if early_stopped:
        print(f"Training stopped early (best val acc: {best_val_acc:.4f})")
    else:
        print("Training complete. Final evaluation...")
        val_loss, val_acc = evaluate_full_retrieval(model, val_data)
        print(f"Final Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
    
    # Save final model
    final_path = OUTPUT_DIR / "final_model"
    model.model.save_pretrained(final_path)
    model.tokenizer.save_pretrained(final_path)
    print(f"Saved final model to {final_path}")
    print("="*80)

if __name__ == "__main__":
    train()
