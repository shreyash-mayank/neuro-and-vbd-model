"""
STEP 5 — TRAINING PHASE 1: Classifier Head Only
================================================
What happens here:
  - We FREEZE all of Bio_ClinicalBERT's 108M parameters
  - Only the final classification layer (768 → 12) trains
  - Fast: only ~9,216 parameters update instead of 108M
  - Purpose: warm up the classifier head safely

Why two phases?
  If we trained all 108M parameters at once with a random
  classifier head, the large gradients would destroy BERT's
Run:  python step5_train_phase1.py
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys, json, time, pickle
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd

# ── Reproducibility ───────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Config (must match Step 4) ────────────────────────────────────────────
MODEL_NAME    = "emilyalsentzer/Bio_ClinicalBERT"
MAX_LEN       = 128
BATCH_SIZE    = 32
PHASE1_EPOCHS = 3        # just warm-up, 3 epochs is enough
PHASE1_LR     = 2e-3     # higher LR is safe when BERT is frozen
NEURO_BOOST   = 1.30     # 30 % extra penalty for neurological errors

DISEASE_LABELS = [
    "epilepsy", "migraine", "stroke",
    "diabetic_neuropathy", "dementia", "parkinsons",
    "dengue", "malaria", "kala_azar",
    "chikungunya", "japanese_encephalitis", "scrub_typhus"
]
NEURO_DISEASES = {
    "epilepsy", "migraine", "stroke",
    "diabetic_neuropathy", "dementia", "parkinsons"
}
NUM_LABELS = len(DISEASE_LABELS)
label2id   = {d: i for i, d in enumerate(DISEASE_LABELS)}
id2label   = {i: d for d, i in label2id.items()}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Paths ─────────────────────────────────────────────────────────────────
DATA_CSV     = os.path.join("data", "disease_dataset.csv")
PROFILER_PKL = os.path.join("profiler", "tfidf_profiler.pkl")
CKPT_DIR     = "checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────
# 1. Load dataset
# ─────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 5 -- TRAINING PHASE 1")
print("=" * 60)

print("\n[1/7] Loading dataset...")
# Try common CSV names in the data/ folder
possible = [
    os.path.join("data", "disease_dataset.csv"),
    os.path.join("data", "dataset.csv"),
    os.path.join("data", "health_dataset.csv"),
    os.path.join("data", "healthai_scraped_dataset_12000.csv"),
]
csv_path = None
for p in possible:
    if os.path.exists(p):
        csv_path = p
        break
if csv_path is None:
    # grab first csv found
    for f in os.listdir("data"):
        if f.endswith(".csv") and 'test' not in f and 'train' not in f and 'val' not in f:
            csv_path = os.path.join("data", f)
            break
if csv_path is None:
    csv_path = os.path.join("data", "healthai_scraped_dataset_12000.csv")

df = pd.read_csv(csv_path)
print(f"  File     : {csv_path}")
print(f"  Shape    : {df.shape}")

# Normalise column names
df.columns = [c.strip().lower() for c in df.columns]
text_col  = next((c for c in df.columns if c in ("input_text","text","symptoms","description")), df.columns[-1])
label_col = next((c for c in df.columns if c in ("label","disease","diagnosis","class")),        df.columns[1])
print(f"  Text col : '{text_col}'")
print(f"  Label col: '{label_col}'")

df = df[[text_col, label_col]].dropna()
df.columns = ["text", "label"]
df["label"] = df["label"].str.strip().str.lower()

# Map labels to ids
df["label_id"] = df["label"].map(label2id)
missing = df["label_id"].isna().sum()
if missing:
    unknown = df[df["label_id"].isna()]["label"].unique()
    sys.exit(f"ERROR: {missing} rows have unknown labels: {unknown[:5]}")

print(f"  Records  : {len(df):,}")
print(f"  Diseases : {df['label'].nunique()}")

# ─────────────────────────────────────────────────────────────────────────
# 2. Train / Val / Test split  (70 / 15 / 15)
# ─────────────────────────────────────────────────────────────────────────
print("\n[2/7] Splitting data 70/15/15...")
train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=SEED, stratify=df["label_id"])
val_df, test_df   = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label_id"])

print(f"  Train : {len(train_df):,}")
print(f"  Val   : {len(val_df):,}")
print(f"  Test  : {len(test_df):,}")

# Save split indices so later steps use identical splits
split_info = {
    "train_idx": train_df.index.tolist(),
    "val_idx":   val_df.index.tolist(),
    "test_idx":  test_df.index.tolist(),
}
with open(os.path.join(CKPT_DIR, "split_info.json"), "w") as f:
    json.dump(split_info, f)

# ─────────────────────────────────────────────────────────────────────────
# 3. Tokenizer
# ─────────────────────────────────────────────────────────────────────────
print("\n[3/7] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"  Tokenizer: {MODEL_NAME}")
sample_enc = tokenizer("fever and headache", max_length=MAX_LEN,
                       truncation=True, padding="max_length",
                       return_tensors="pt")
print(f"  Sample input_ids shape: {sample_enc['input_ids'].shape}")

# ─────────────────────────────────────────────────────────────────────────
# 4. Dataset class
# ─────────────────────────────────────────────────────────────────────────
class DiseaseDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len):
        self.texts  = dataframe["text"].tolist()
        self.labels = dataframe["label_id"].tolist()
        self.tok    = tokenizer
        self.max    = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(
            str(self.texts[idx]),
            max_length=self.max,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }

print("\n[4/7] Building DataLoaders...")
train_ds = DiseaseDataset(train_df, tokenizer, MAX_LEN)
val_ds   = DiseaseDataset(val_df,   tokenizer, MAX_LEN)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=DEVICE.type == "cuda")
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=DEVICE.type == "cuda")

print(f"  Train batches : {len(train_loader)}")
print(f"  Val   batches : {len(val_loader)}")

# ─────────────────────────────────────────────────────────────────────────
# 5. Model — freeze BERT, train classifier head only
# ─────────────────────────────────────────────────────────────────────────
print("\n[5/7] Loading Bio_ClinicalBERT and freezing BERT layers...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# Freeze everything except the classifier head
for name, param in model.named_parameters():
    if "classifier" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"  Total params    : {total:,}")
print(f"  Trainable (head): {trainable:,}  ({trainable/total*100:.2f}%)")
print(f"  BERT frozen     : YES")

model = model.to(DEVICE)
print(f"  Device          : {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────
# 6. Class weights (neurological diseases get 30% boost)
# ─────────────────────────────────────────────────────────────────────────
counts  = train_df["label"].value_counts()
weights = []
for d in DISEASE_LABELS:
    w = len(train_df) / (NUM_LABELS * counts.get(d, 1))
    if d in NEURO_DISEASES:
        w *= NEURO_BOOST
    weights.append(w)
weights = torch.tensor(weights, dtype=torch.float).to(DEVICE)
# re-normalise
weights = weights / weights.sum() * NUM_LABELS
criterion = nn.CrossEntropyLoss(weight=weights)

print("\n  Class weights (top 6 shown):")
for i, (d, w) in enumerate(zip(DISEASE_LABELS, weights.cpu().tolist())):
    tag = " <-- neuro boost" if d in NEURO_DISEASES else ""
    print(f"    {d:<25} {w:.3f}{tag}")

# ─────────────────────────────────────────────────────────────────────────
# 7. Optimizer + scheduler
# ─────────────────────────────────────────────────────────────────────────
optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=PHASE1_LR,
    weight_decay=0.01,
)
total_steps   = len(train_loader) * PHASE1_EPOCHS
warmup_steps  = total_steps // 10
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps,
)

# ─────────────────────────────────────────────────────────────────────────
# 8. Training loop
# ─────────────────────────────────────────────────────────────────────────
print(f"\n[6/7] Training Phase 1 -- {PHASE1_EPOCHS} epochs...")
print(f"  LR           : {PHASE1_LR}")
print(f"  Total steps  : {total_steps}")
print(f"  Warmup steps : {warmup_steps}")
print("-" * 60)

history = {"train_loss": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0

for epoch in range(1, PHASE1_EPOCHS + 1):
    # ── Train ──────────────────────────────────────────────────────────
    model.train()
    train_loss = 0.0
    t0 = time.time()

    for step, batch in enumerate(train_loader, 1):
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss    = criterion(outputs.logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        train_loss += loss.item()

        if step % 50 == 0 or step == len(train_loader):
            avg = train_loss / step
            elapsed = time.time() - t0
            print(f"  Epoch {epoch}/{PHASE1_EPOCHS}  "
                  f"Step {step:>3}/{len(train_loader)}  "
                  f"Loss: {avg:.4f}  "
                  f"Time: {elapsed:.0f}s", end="\r")

    avg_train_loss = train_loss / len(train_loader)

    # ── Validate ───────────────────────────────────────────────────────
    model.eval()
    val_loss, correct, total_val = 0.0, 0, 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            outputs  = model(input_ids=input_ids, attention_mask=attention_mask)
            loss     = criterion(outputs.logits, labels)
            val_loss += loss.item()

            preds    = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total_val += labels.size(0)

    avg_val_loss = val_loss / len(val_loader)
    val_acc      = correct / total_val * 100

    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["val_acc"].append(val_acc)

    print(f"\n  -- Epoch {epoch}/{PHASE1_EPOCHS} --")
    print(f"     Train Loss : {avg_train_loss:.4f}")
    print(f"     Val   Loss : {avg_val_loss:.4f}")
    print(f"     Val   Acc  : {val_acc:.2f}%")

    # Save best checkpoint
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(),
                   os.path.join(CKPT_DIR, "phase1_best.pt"))
        print(f"     [OK] Best model saved (val_acc={val_acc:.2f}%)")

print("-" * 60)

# ─────────────────────────────────────────────────────────────────────────
# 9. Save tokenizer + history
# ─────────────────────────────────────────────────────────────────────────
print("\n[7/7] Saving artifacts...")
tokenizer.save_pretrained(os.path.join(CKPT_DIR, "tokenizer"))
with open(os.path.join(CKPT_DIR, "phase1_history.json"), "w") as f:
    json.dump(history, f, indent=2)
with open(os.path.join(CKPT_DIR, "label_map.json"), "w") as f:
    json.dump({"id2label": id2label, "label2id": label2id}, f, indent=2)

print(f"  Tokenizer  -> checkpoints/tokenizer/")
print(f"  Best model -> checkpoints/phase1_best.pt")
print(f"  History    -> checkpoints/phase1_history.json")
print(f"  Label map  -> checkpoints/label_map.json")

# ─────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 COMPLETE")
print(f"  Epochs trained : {PHASE1_EPOCHS}")
print(f"  Best Val Acc   : {best_val_acc:.2f}%")
print(f"  Phase 1 Note   : BERT was fully FROZEN -- only the")
print(f"                   classifier head was trained.")
print(f"  Expected range : 40-70% val acc at this stage.")
print(f"                   Phase 2 full fine-tuning will")
print(f"                   push this to 85-95%+.")
print("=" * 60)
print("\nPaste the output above here and we move to Step 6 -- Phase 2 Full Fine-tuning.")
