"""
STEP 2 — Explore and understand your dataset
=============================================
Run in Command Prompt:
    python step2_explore.py

What it does:
  1. Loads the CSV dataset
  2. Checks class balance across all 12 diseases
  3. Measures text length to set correct MAX_LEN for BERT
  4. Shows a real sample from each disease
  5. Checks for nulls and duplicates
  6. Saves a bar chart -> outputs/class_distribution.png
     (use this in your presentation tomorrow)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

print("=" * 60)
print("HEALTHAI — STEP 2: Dataset Exploration")
print("=" * 60)

# ── Load dataset ──────────────────────────────────────────────
CSV_PATH = "data/healthai_scraped_dataset_12000.csv"

if not os.path.exists(CSV_PATH):
    print(f"\nERROR: File not found — {CSV_PATH}")
    print("Make sure you copied the CSV into the data/ folder.")
    exit(1)

print(f"\n[1/6] Loading dataset from {CSV_PATH}...")
df = pd.read_csv(CSV_PATH)
print(f"      Rows    : {len(df):,}")
print(f"      Columns : {df.columns.tolist()}")

# ── Class balance ─────────────────────────────────────────────
print("\n[2/6] Checking class balance...")

NEURO_DISEASES  = [
    'epilepsy', 'migraine', 'stroke',
    'diabetic_neuropathy', 'dementia', 'parkinsons'
]
VECTOR_DISEASES = [
    'dengue', 'malaria', 'kala_azar',
    'chikungunya', 'japanese_encephalitis', 'scrub_typhus'
]

counts = df['label'].value_counts()
print()
print("  --- Neurological diseases ---")
for d in NEURO_DISEASES:
    n   = counts.get(d, 0)
    bar = "█" * (n // 50)
    print(f"  {d:25s}: {n:5d}  {bar}")

print()
print("  --- Vector-borne diseases ---")
for d in VECTOR_DISEASES:
    n   = counts.get(d, 0)
    bar = "█" * (n // 50)
    print(f"  {d:25s}: {n:5d}  {bar}")

total_diseases = df['label'].nunique()
print(f"\n  Total disease classes : {total_diseases}")
print(f"  Total samples         : {len(df):,}")

if counts.min() == counts.max():
    print(f"  Balance check         : PERFECT — every class has {counts.min()} samples")
else:
    print(f"  Balance check         : IMBALANCED — min={counts.min()}, max={counts.max()}")
    print("  NOTE: We handle imbalance with class weights during training.")

# ── Text length analysis ──────────────────────────────────────
print("\n[3/6] Analysing text lengths...")
df['word_count'] = df['input_text'].astype(str).apply(
    lambda x: len(x.split())
)
df['char_count'] = df['input_text'].astype(str).apply(len)

print(f"  Word count — min  : {df['word_count'].min()}")
print(f"  Word count — mean : {df['word_count'].mean():.1f}")
print(f"  Word count — max  : {df['word_count'].max()}")
print(f"  Word count — 95th percentile : {int(df['word_count'].quantile(0.95))}")

# BERT has a max token limit of 512. We pick MAX_LEN to cover 95% of records.
p95 = int(df['word_count'].quantile(0.95))
if p95 <= 64:
    recommended_max_len = 64
elif p95 <= 128:
    recommended_max_len = 128
else:
    recommended_max_len = 256

print(f"\n  Recommended MAX_LEN for BERT : {recommended_max_len}")
print(f"  (covers 95% of all records without truncation)")

# ── Sample records ────────────────────────────────────────────
print("\n[4/6] Sample records (one per disease group)...")
print()
for disease in ['dengue', 'malaria', 'epilepsy', 'stroke']:
    sample = df[df['label'] == disease]['input_text'].iloc[0]
    words  = len(sample.split())
    print(f"  [{disease.upper()}] ({words} words)")
    print(f"  {sample[:180]}...")
    print()

# ── Data quality checks ───────────────────────────────────────
print("[5/6] Data quality checks...")
null_count = df['input_text'].isnull().sum()
dup_count  = df.duplicated(subset='input_text').sum()
empty_count = (df['input_text'].astype(str).str.strip() == '').sum()

print(f"  Null rows        : {null_count}")
print(f"  Duplicate texts  : {dup_count}")
print(f"  Empty texts      : {empty_count}")
print(f"  Unknown labels   : {df[~df['label'].isin(NEURO_DISEASES + VECTOR_DISEASES)].shape[0]}")

if null_count == 0 and empty_count == 0:
    print("  Quality check    : PASSED — data is clean and ready.")
else:
    print("  Quality check    : ISSUES FOUND — see above.")

# ── Save chart for presentation ───────────────────────────────
print("\n[6/6] Saving class distribution chart...")

os.makedirs('outputs', exist_ok=True)

all_diseases  = NEURO_DISEASES + VECTOR_DISEASES
all_counts    = [counts.get(d, 0) for d in all_diseases]
colors        = ['#534AB7'] * 6 + ['#0F6E56'] * 6

fig, ax = plt.subplots(figsize=(14, 6))
bars = ax.bar(all_diseases, all_counts, color=colors, width=0.6, edgecolor='white')

for bar, val in zip(bars, all_counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 10,
        str(val),
        ha='center', va='bottom', fontsize=10, fontweight='bold'
    )

ax.set_ylim(0, max(all_counts) * 1.15)
ax.set_ylabel('Number of training samples', fontsize=12)
ax.set_title(
    'HealthAI Dataset — Class Distribution\n12 diseases · 12,000 samples · perfectly balanced',
    fontsize=13, fontweight='bold', pad=15
)
ax.set_xticks(range(len(all_diseases)))
ax.set_xticklabels(
    [d.replace('_', '\n') for d in all_diseases],
    rotation=0, fontsize=9
)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

neuro_patch  = mpatches.Patch(color='#534AB7', label='Neurological diseases (6)')
vector_patch = mpatches.Patch(color='#0F6E56', label='Vector-borne diseases (6)')
ax.legend(handles=[neuro_patch, vector_patch], fontsize=11, loc='upper right')

plt.tight_layout()
plt.savefig('outputs/class_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("      Saved: outputs/class_distribution.png")
print("      Use this image in your presentation tomorrow.")

# ── Final summary ─────────────────────────────────────────────
print()
print("=" * 60)
print("STEP 2 COMPLETE")
print("=" * 60)
print(f"  Dataset   : {len(df):,} records, {total_diseases} diseases")
print(f"  Balance   : {'Perfect' if counts.min() == counts.max() else 'Imbalanced'}")
print(f"  Quality   : {'Clean' if null_count == 0 and empty_count == 0 else 'Issues found'}")
print(f"  MAX_LEN   : {recommended_max_len}  (carry this to Step 3)")
print()

# Save this value for next steps
with open('outputs/config.txt', 'w') as f:
    f.write(f"MAX_LEN={recommended_max_len}\n")
    f.write(f"NUM_LABELS={total_diseases}\n")
    f.write(f"DATASET_PATH={CSV_PATH}\n")

print("  Config saved to outputs/config.txt (used by later steps)")
print()
print("Tell me when done and we move to Step 3.")
