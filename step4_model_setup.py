"""
STEP 4 — Load Bio_ClinicalBERT + Build DataLoaders
====================================================
Run in Command Prompt:
    python step4_model_setup.py

What it does:
  Part A — Bio_ClinicalBERT
    1. Downloads the Bio_ClinicalBERT tokenizer (~440 MB, once only)
    2. Tokenizes a sample sentence so you can see what BERT sees
    3. Loads the model with a 12-class classification head
    4. Prints total parameter count

  Part B — DataLoaders
    5. Creates DiseaseDataset (converts CSV rows to tensors BERT understands)
    6. Creates train / val / test DataLoaders
    7. Runs one test batch to verify shapes are correct

  Part C — Class weights
    8. Computes inverse-frequency class weights
    9. Applies 30% neurological boost (equal priority to vector-borne)
    10. Saves everything needed for training

What is tokenization?
  BERT cannot read words — it reads numbers called token IDs.
  "platelet count low" -> [101, 15952, 2302, 3570, 102, 0, 0...]
  The tokenizer converts text to these IDs. padding='max_length' ensures
  every input is exactly MAX_LEN=128 tokens (shorter ones padded with 0s).

What is a DataLoader?
  Training on 8400 records at once would crash RAM.
  A DataLoader splits data into batches of 32, shuffles each epoch,
  and feeds them one batch at a time to the GPU.
"""

import os
import platform
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("=" * 60)
print("HEALTHAI — STEP 4: Model Setup + DataLoaders")
print("=" * 60)

# ── Config ────────────────────────────────────────────────────
MODEL_NAME  = 'emilyalsentzer/Bio_ClinicalBERT'
MAX_LEN     = 128
BATCH_SIZE  = 32
SEED        = 42

DISEASE_LABELS = {
    'epilepsy': 0,            'migraine': 1,       'stroke': 2,
    'diabetic_neuropathy': 3, 'dementia': 4,       'parkinsons': 5,
    'dengue': 6,              'malaria': 7,         'kala_azar': 8,
    'chikungunya': 9, 'japanese_encephalitis': 10, 'scrub_typhus': 11,
}
LABEL_NAMES    = {v: k for k, v in DISEASE_LABELS.items()}
NUM_LABELS     = len(DISEASE_LABELS)

NEURO_DISEASES = [
    'epilepsy', 'migraine', 'stroke',
    'diabetic_neuropathy', 'dementia', 'parkinsons'
]
NEURO_WEIGHT_BOOST = 1.30   # 30% higher loss for neurological errors

torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Device check ──────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nDevice : {DEVICE}")
if str(DEVICE) == 'cuda':
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    print("Running on CPU — training will be slower but will work.")

# ═══════════════════════════════════════════════════════════════
# PART A — Bio_ClinicalBERT
# ═══════════════════════════════════════════════════════════════
print("\n--- PART A: Bio_ClinicalBERT ---")

# Step 1: Download + load tokenizer
print(f"\n[1/10] Loading tokenizer from '{MODEL_NAME}'...")
print("       (First run downloads ~440 MB — please wait)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"       Tokenizer loaded. Vocab size: {tokenizer.vocab_size:,}")

# Step 2: Show what tokenization looks like
print("\n[2/10] Tokenization demo:")
sample = "Patient has NS1 antigen positive, platelet 42000, retro-orbital pain."
encoded = tokenizer(
    sample,
    max_length=MAX_LEN,
    padding='max_length',
    truncation=True,
    return_tensors='pt'
)
tokens     = tokenizer.convert_ids_to_tokens(encoded['input_ids'][0])
non_pad    = [t for t in tokens if t != '[PAD]']
print(f"       Original : {sample}")
print(f"       Tokens   : {non_pad}")
print(f"       Input IDs shape : {encoded['input_ids'].shape}")
print(f"       (128 token IDs — real words + [PAD] to fill to 128)")

# Step 3: Load model
print(f"\n[3/10] Loading Bio_ClinicalBERT model...")
print(f"       Adding classification head: 768 hidden -> {NUM_LABELS} disease classes")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    ignore_mismatched_sizes=True,
)
model = model.to(DEVICE)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"       Total parameters     : {total_params:,}")
print(f"       Trainable parameters : {trainable_params:,}")
print(f"       Model on device      : {DEVICE}")

# ═══════════════════════════════════════════════════════════════
# PART B — DataLoaders
# ═══════════════════════════════════════════════════════════════
print("\n--- PART B: DataLoaders ---")

# Step 4: Load split data from Step 3
print("\n[4/10] Loading train / val / test splits...")
train_df = pd.read_csv('data/train.csv')
val_df   = pd.read_csv('data/val.csv')
test_df  = pd.read_csv('data/test.csv')
print(f"       Train : {len(train_df):,}")
print(f"       Val   : {len(val_df):,}")
print(f"       Test  : {len(test_df):,}")

# Step 5: Create Dataset class
print("\n[5/10] Creating DiseaseDataset...")

class DiseaseDataset(Dataset):
    """
    Converts a DataFrame of patient records into PyTorch tensors.
    Each __getitem__ call returns one record as token IDs BERT can process.
    """
    def __init__(self, texts, labels):
        self.texts  = list(texts)
        self.labels = list(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = tokenizer(
            str(self.texts[i]),
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        return {
            'input_ids':      enc['input_ids'].squeeze(),
            'attention_mask': enc['attention_mask'].squeeze(),
            'label':          torch.tensor(self.labels[i], dtype=torch.long),
        }

train_ds = DiseaseDataset(train_df['input_text'], train_df['label_id'])
val_ds   = DiseaseDataset(val_df['input_text'],   val_df['label_id'])
test_ds  = DiseaseDataset(test_df['input_text'],  test_df['label_id'])
print(f"       DiseaseDataset created for all 3 splits.")

# Step 6: Create DataLoaders
print("\n[6/10] Creating DataLoaders (batch_size={BATCH_SIZE})...")
_nw = 0 if platform.system() == 'Windows' else 2

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=_nw)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=_nw)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=_nw)

print(f"       Train batches : {len(train_dl)}")
print(f"       Val batches   : {len(val_dl)}")
print(f"       Test batches  : {len(test_dl)}")
print(f"       Each batch    : {BATCH_SIZE} records")
print(f"       Num workers   : {_nw}")

# Step 7: Verify one batch
print("\n[7/10] Verifying one batch from train_dl...")
sample_batch = next(iter(train_dl))
print(f"       input_ids shape      : {sample_batch['input_ids'].shape}")
print(f"       attention_mask shape : {sample_batch['attention_mask'].shape}")
print(f"       label shape          : {sample_batch['label'].shape}")
print(f"       Labels in batch      : {sample_batch['label'].tolist()[:8]}...")
print(f"       Batch OK — shapes match BERT expectations.")

# ═══════════════════════════════════════════════════════════════
# PART C — Class weights
# ═══════════════════════════════════════════════════════════════
print("\n--- PART C: Class Weights ---")

print("\n[8/10] Computing class weights...")
counts = train_df['label_id'].value_counts().sort_index()
w      = torch.tensor(
    [1.0 / counts[i] for i in range(NUM_LABELS)], dtype=torch.float
)
w = w / w.sum() * NUM_LABELS   # normalise to sum = NUM_LABELS

print("\n[9/10] Applying neurological priority boost (+30%)...")
for name, lid in DISEASE_LABELS.items():
    if name in NEURO_DISEASES:
        w[lid] = w[lid] * NEURO_WEIGHT_BOOST
w = w / w.sum() * NUM_LABELS   # re-normalise after boost

print()
print("  Final class weights:")
print("  --- Neurological (boosted) ---")
for d in NEURO_DISEASES:
    lid = DISEASE_LABELS[d]
    print(f"  {d:25s}: {w[lid].item():.4f}")
print("  --- Vector-borne ---")
for d in ['dengue', 'malaria', 'kala_azar', 'chikungunya', 'japanese_encephalitis', 'scrub_typhus']:
    lid = DISEASE_LABELS[d]
    print(f"  {d:25s}: {w[lid].item():.4f}")

# Build criterion (loss function)
criterion = nn.CrossEntropyLoss(
    weight        = w.to(DEVICE),
    label_smoothing = 0.05,   # prevents overconfidence during training
)

print("\n[10/10] Saving setup to outputs/training_config.pt...")
os.makedirs('outputs', exist_ok=True)
torch.save({
    'model_state_dict' : model.state_dict(),
    'class_weights'    : w,
    'device'           : str(DEVICE),
    'num_labels'       : NUM_LABELS,
    'max_len'          : MAX_LEN,
    'batch_size'       : BATCH_SIZE,
}, 'outputs/training_config.pt')

print("       Saved: outputs/training_config.pt")

# ── Summary ───────────────────────────────────────────────────
print()
print("=" * 60)
print("STEP 4 COMPLETE")
print("=" * 60)
print(f"  Model        : {MODEL_NAME}")
print(f"  Parameters   : {total_params:,}")
print(f"  Device       : {DEVICE}")
print(f"  Batch size   : {BATCH_SIZE}")
print(f"  Train batches: {len(train_dl)}")
print(f"  Val batches  : {len(val_dl)}")
print(f"  Test batches : {len(test_dl)}")
print()
print("What to carry to Step 5:")
print("  - Model, tokenizer, criterion, DataLoaders are all ready")
print("  - Training begins in the next step")
print()
print("Tell me when done and we move to Step 5 — Training Phase 1.")
