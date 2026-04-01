"""
STEP 6 — TRAINING PHASE 2: Full Fine-tuning
============================================
What happens here:
  - Load the best classifier head saved in Phase 1
  - UNFREEZE all 108M parameters of Bio_ClinicalBERT
  - Train everything together with a very small LR (2e-5)
  - This is where accuracy jumps from ~60% to 85-95%+

Why such a small learning rate?
  BERT already knows medical language. We don't want to
  overwrite that knowledge — we want to gently nudge it
  toward your 12 diseases. A large LR would destroy the
  pre-trained weights. 2e-5 is the standard fine-tuning
  rate recommended in the original BERT paper.

  Phase 1 = warm up the classifier head (9K params)
  Phase 2 = fine-tune everything together (108M params)

Run:  python step6_train_phase2.py
Expected time: 3-4 hours on CPU, 20-30 min on GPU
"""

import os, sys, json, time, pickle
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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

# ── Config ────────────────────────────────────────────────────────────────
MODEL_NAME     = "emilyalsentzer/Bio_ClinicalBERT"
MAX_LEN        = 128
BATCH_SIZE     = 16          # smaller batch = less RAM pressure when unfrozen
PHASE2_EPOCHS  = 5
PHASE2_LR      = 2e-5        # standard BERT fine-tuning LR — do not increase
WARMUP_RATIO   = 0.1
NEURO_BOOST    = 1.30
GRAD_CLIP      = 1.0

# ── MUST match Phase 1 exactly ────────────────────────────────────────────
DISEASE_LABELS = [
    "epilepsy", "migraine", "stroke",
    "diabetic_neuropathy", "dementia", "parkinsons",
    "dengue", "malaria", "kala_azar",
    "chikungunya", "japanese_encephalitis", "scrub_typhus",
]
NEURO_DISEASES = {
    "epilepsy", "migraine", "stroke",
    "diabetic_neuropathy", "dementia", "parkinsons",
}
NUM_LABELS = len(DISEASE_LABELS)
label2id   = {d: i for i, d in enumerate(DISEASE_LABELS)}
id2label   = {i: d for d, i in label2id.items()}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Paths ─────────────────────────────────────────────────────────────────
CKPT_DIR    = "checkpoints"
OUTPUT_DIR  = "outputs"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 6 — TRAINING PHASE 2: Full Fine-tuning")
print("=" * 60)
print(f"\n  Device : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    print("  GPU    : None (CPU mode — expect 3-4 hours)")

# ─────────────────────────────────────────────────────────────────────────
# 1. Load dataset + use SAME split as Phase 1
# ─────────────────────────────────────────────────────────────────────────
print("\n[1/7] Loading dataset and split from Phase 1...")

# Find CSV
csv_path = None
for name in ["healthai_scraped_dataset_12000.csv", "disease_dataset.csv", "dataset.csv"]:
    p = os.path.join("data", name)
    if os.path.exists(p):
        csv_path = p
        break
if csv_path is None:
    for f in os.listdir("data"):
        if f.endswith(".csv"):
            csv_path = os.path.join("data", f)
            break
if csv_path is None:
    sys.exit("ERROR: No CSV found in data/")

df = pd.read_csv(csv_path)
df.columns = [c.strip().lower() for c in df.columns]
text_col  = next((c for c in df.columns if c in ("input_text","text","symptoms","description")), df.columns[-1])
label_col = next((c for c in df.columns if c in ("label","disease","diagnosis","class")),        df.columns[1])
df = df[[text_col, label_col]].dropna()
df.columns = ["text", "label"]
df["label"] = df["label"].str.strip().str.lower()
df["label_id"] = df["label"].map(label2id)
missing = df["label_id"].isna().sum()
if missing:
    unknown = df[df["label_id"].isna()]["label"].unique()
    sys.exit(f"ERROR: {missing} rows have unknown labels: {unknown}")

# Re-use the exact same split from Phase 1
split_path = os.path.join(CKPT_DIR, "split_info.json")
if os.path.exists(split_path):
    with open(split_path) as f:
        split = json.load(f)
    train_df = df.loc[split["train_idx"]].reset_index(drop=True)
    val_df   = df.loc[split["val_idx"]].reset_index(drop=True)
    test_df  = df.loc[split["test_idx"]].reset_index(drop=True)
    print("  Loaded split from Phase 1 (no data leakage).")
else:
    print("  WARNING: split_info.json not found — re-splitting with same seed.")
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["label_id"])
    val_df, test_df   = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label_id"])

print(f"  CSV   : {csv_path}")
print(f"  Train : {len(train_df):,}")
print(f"  Val   : {len(val_df):,}")
print(f"  Test  : {len(test_df):,}")

# ─────────────────────────────────────────────────────────────────────────
# 2. Tokenizer
# ─────────────────────────────────────────────────────────────────────────
print("\n[2/7] Loading tokenizer...")
tok_path = os.path.join(CKPT_DIR, "tokenizer")
if os.path.exists(tok_path):
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    print("  Loaded from checkpoints/tokenizer/")
else:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"  Downloaded from {MODEL_NAME}")

# ─────────────────────────────────────────────────────────────────────────
# 3. Dataset + DataLoaders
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

print("\n[3/7] Building DataLoaders...")
train_loader = DataLoader(DiseaseDataset(train_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(DiseaseDataset(val_df,   tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(DiseaseDataset(test_df,  tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"  Batch size     : {BATCH_SIZE}")
print(f"  Train batches  : {len(train_loader)}")
print(f"  Val   batches  : {len(val_loader)}")

# ─────────────────────────────────────────────────────────────────────────
# 4. Load model + restore Phase 1 head + UNFREEZE ALL
# ─────────────────────────────────────────────────────────────────────────
print("\n[4/7] Loading model and unfreezing all layers...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# Load the best Phase 1 weights (warm classifier head) — BEFORE unfreezing
phase1_ckpt = os.path.join(CKPT_DIR, "phase1_best.pt")
if os.path.exists(phase1_ckpt):
    state = torch.load(phase1_ckpt, map_location="cpu")
    model.load_state_dict(state)
    print(f"  Loaded Phase 1 weights from {phase1_ckpt}")
else:
    print("  WARNING: phase1_best.pt not found — starting from pretrained weights.")

# UNFREEZE everything (after loading weights)
for param in model.parameters():
    param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable params : {trainable:,}  (ALL unfrozen)")
model = model.to(DEVICE)

# ─────────────────────────────────────────────────────────────────────────
# 5. Class-weighted loss with neurological boost
# ─────────────────────────────────────────────────────────────────────────
counts  = train_df["label"].value_counts()
weights = []
for d in DISEASE_LABELS:
    w = len(train_df) / (NUM_LABELS * counts.get(d, 1))
    if d in NEURO_DISEASES:
        w *= NEURO_BOOST
    weights.append(w)
weights = torch.tensor(weights, dtype=torch.float).to(DEVICE)
weights = weights / weights.sum() * NUM_LABELS
criterion = nn.CrossEntropyLoss(weight=weights)

# ─────────────────────────────────────────────────────────────────────────
# 6. Optimizer — layer-wise LR decay: BERT gets 2e-5, head gets 2e-4
# ─────────────────────────────────────────────────────────────────────────
print("\n[5/7] Setting up optimizer with layer-wise LR decay...")
bert_params = [p for n, p in model.named_parameters() if "classifier" not in n]
head_params = [p for n, p in model.named_parameters() if "classifier"     in n]

optimizer = AdamW(
    [
        {"params": bert_params, "lr": PHASE2_LR},
        {"params": head_params, "lr": PHASE2_LR * 10},
    ],
    weight_decay=0.01,
)

total_steps  = len(train_loader) * PHASE2_EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)
scheduler    = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps,
)

print(f"  BERT LR        : {PHASE2_LR}")
print(f"  Head LR        : {PHASE2_LR * 10}")
print(f"  Total steps    : {total_steps}")
print(f"  Warmup steps   : {warmup_steps}")

# ─────────────────────────────────────────────────────────────────────────
# 7. Training loop
# ─────────────────────────────────────────────────────────────────────────
print(f"\n[6/7] Training Phase 2 — {PHASE2_EPOCHS} epochs...")
print("-" * 60)

history      = {"train_loss": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0
best_epoch   = 0

for epoch in range(1, PHASE2_EPOCHS + 1):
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        train_loss += loss.item()

        if step % 50 == 0 or step == len(train_loader):
            avg     = train_loss / step
            elapsed = time.time() - t0
            remain  = (elapsed / step) * (len(train_loader) - step)
            print(
                f"  Epoch {epoch}/{PHASE2_EPOCHS}  "
                f"Step {step:>3}/{len(train_loader)}  "
                f"Loss: {avg:.4f}  "
                f"Elapsed: {elapsed:.0f}s  "
                f"ETA: {remain:.0f}s",
                end="\r",
            )

    avg_train_loss = train_loss / len(train_loader)

    # ── Validate ───────────────────────────────────────────────────────
    model.eval()
    val_loss, correct, total_v = 0.0, 0, 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            outputs   = model(input_ids=input_ids, attention_mask=attention_mask)
            loss      = criterion(outputs.logits, labels)
            val_loss += loss.item()

            preds    = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total_v += labels.size(0)

    avg_val_loss = val_loss / len(val_loader)
    val_acc      = correct / total_v * 100
    epoch_time   = time.time() - t0

    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["val_acc"].append(val_acc)

    print(f"\n  -- Epoch {epoch}/{PHASE2_EPOCHS} ({epoch_time:.0f}s) --")
    print(f"     Train Loss : {avg_train_loss:.4f}")
    print(f"     Val   Loss : {avg_val_loss:.4f}")
    print(f"     Val   Acc  : {val_acc:.2f}%")

    # Save best checkpoint
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch   = epoch
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, "phase2_best.pt"))
        print(f"     [OK] Best model saved  (epoch {epoch}, val_acc={val_acc:.2f}%)")
    else:
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, "phase2_latest.pt"))

print("-" * 60)

# ─────────────────────────────────────────────────────────────────────────
# 8. Test-set evaluation with best model
# ─────────────────────────────────────────────────────────────────────────
print("\n[7/7] Evaluating best model on test set...")
model.load_state_dict(torch.load(
    os.path.join(CKPT_DIR, "phase2_best.pt"), map_location=DEVICE))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for batch in test_loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)
        outputs        = model(input_ids=input_ids, attention_mask=attention_mask)
        preds          = outputs.logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

test_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels) * 100

print(f"\n  Test Accuracy : {test_acc:.2f}%")
print(f"\n  Per-disease accuracy:")
for i, disease in enumerate(DISEASE_LABELS):
    idx     = [j for j, l in enumerate(all_labels) if l == i]
    correct = sum(1 for j in idx if all_preds[j] == i)
    acc     = correct / len(idx) * 100 if idx else 0
    tag     = " <- neuro" if disease in NEURO_DISEASES else ""
    print(f"    {disease:<25} {acc:5.1f}%{tag}")

# ─────────────────────────────────────────────────────────────────────────
# 9. Save final artifacts for deployment
# ─────────────────────────────────────────────────────────────────────────
torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))

with open(os.path.join(CKPT_DIR, "phase2_history.json"), "w") as f:
    json.dump(history, f, indent=2)

print(f"\n  Final model -> outputs/best_model.pt")
print(f"  Tokenizer   -> outputs/tokenizer/")
print(f"  History     -> checkpoints/phase2_history.json")

print("\n" + "=" * 60)
print("STEP 6 COMPLETE")
print(f"  Phase 2 epochs    : {PHASE2_EPOCHS}")
print(f"  Best epoch        : {best_epoch}")
print(f"  Best Val Acc      : {best_val_acc:.2f}%")
print(f"  Test  Acc         : {test_acc:.2f}%")
print(f"  Model saved at    : outputs/best_model.pt")
print("=" * 60)
print("\nNext: Run Step 7 — confusion matrix + full evaluation report.")
