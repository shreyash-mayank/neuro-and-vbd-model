"""
STEP 1 — Setup and verify environment
======================================
Run this in Command Prompt (NOT PowerShell):
    python step1_setup.py

What it does:
  1. Creates the Anti Gravity project folder structure
  2. Installs all required libraries
  3. Verifies every import works
  4. Checks if you have a GPU (important for training speed)
  5. Confirms your dataset file is in the right place
"""

import os
import sys
import subprocess

print("=" * 60)
print("HEALTHAI — STEP 1: Environment Setup")
print("=" * 60)

# ── 1. Create folder structure ────────────────────────────────
print("\n[1/5] Creating folder structure...")
folders = ['data', 'checkpoints', 'outputs', 'profiler']
for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print(f"      Created: {folder}/")

# ── 2. Install libraries ──────────────────────────────────────
print("\n[2/5] Installing libraries (this may take 2-3 minutes)...")
libraries = [
    'torch',
    'transformers',
    'scikit-learn',
    'pandas',
    'numpy',
    'matplotlib',
    'seaborn',
    'accelerate',
    'openpyxl',
]
subprocess.check_call(
    [sys.executable, '-m', 'pip', 'install', '--quiet'] + libraries
)
print("      All libraries installed.")

# ── 3. Verify imports ─────────────────────────────────────────
print("\n[3/5] Verifying imports...")
try:
    import torch
    import transformers
    import sklearn
    import pandas
    import numpy
    import matplotlib
    import seaborn
    print(f"      torch          : {torch.__version__}")
    print(f"      transformers   : {transformers.__version__}")
    print(f"      scikit-learn   : {sklearn.__version__}")
    print(f"      pandas         : {pandas.__version__}")
    print(f"      numpy          : {numpy.__version__}")
    print("      All imports OK.")
except ImportError as e:
    print(f"      ERROR: {e}")
    print("      Try running: pip install torch transformers scikit-learn")
    sys.exit(1)

# ── 4. Check GPU ──────────────────────────────────────────────
print("\n[4/5] Checking GPU...")
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram     = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"      GPU found : {gpu_name}")
    print(f"      VRAM      : {vram:.1f} GB")
    print("      Training will be FAST (GPU mode).")
else:
    print("      No GPU found — training will use CPU.")
    print("      CPU training is slow (~8x slower than GPU).")
    print("      If you have Google Colab, use that instead.")

# ── 5. Check dataset ──────────────────────────────────────────
print("\n[5/5] Checking dataset...")
dataset_files = [
    'data/healthai_scraped_dataset_12000.csv',
    'data/healthai_scraped_dataset_12000.json',
    'data/healthai_scraped_dataset_12000.xlsx',
]
found = []
for f in dataset_files:
    if os.path.exists(f):
        size_mb = os.path.getsize(f) / 1e6
        print(f"      Found : {f}  ({size_mb:.1f} MB)")
        found.append(f)

if not found:
    print()
    print("  ACTION NEEDED:")
    print("  Copy your dataset files into the 'data' folder:")
    print("    healthai_scraped_dataset_12000.csv")
    print("    healthai_scraped_dataset_12000.json")
    print("    healthai_scraped_dataset_12000.xlsx")
    print()
    print("  Then run this script again.")
else:
    print("      Dataset files ready.")

# ── Summary ───────────────────────────────────────────────────
print()
print("=" * 60)
if found:
    print("STEP 1 COMPLETE — Tell me and we move to Step 2.")
else:
    print("STEP 1 INCOMPLETE — Copy dataset to data/ folder first.")
print("=" * 60)