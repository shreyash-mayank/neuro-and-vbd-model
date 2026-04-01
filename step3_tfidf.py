"""
STEP 3 — Build the TF-IDF Disease Profiler
===========================================
Run in Command Prompt:
    python step3_tfidf.py

What it does:
  1. Splits data: 70% train / 15% val / 15% test
  2. Fits TF-IDF on TRAINING data only (no leakage)
  3. Builds a document-term matrix (samples x vocabulary)
  4. Computes a disease centroid (mean TF-IDF vector) for each disease
  5. Shows top signature words per disease
  6. Live-tests with "fever and headache" to prove the dengue fix
  7. Saves profiler -> profiler/tfidf_profiler.pkl
  8. Saves split data -> data/train.csv, data/val.csv, data/test.csv

Key concepts used here:
  - TF  = how often a word appears in THIS document / total words in document
  - IDF = log(total documents / documents containing this word)
  - TF-IDF = TF x IDF  (high = important & unique to this document)
  - Centroid = average TF-IDF vector of all records for one disease
  - Cosine similarity = angle between two vectors (0=unrelated, 1=identical)
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("HEALTHAI — STEP 3: TF-IDF Profiler")
print("=" * 60)

# ── Config (carries forward from Step 2) ──────────────────────
CSV_PATH = "data/healthai_scraped_dataset_12000.csv"
SEED     = 42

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
VECTOR_DISEASES = [
    'dengue', 'malaria', 'kala_azar',
    'chikungunya', 'japanese_encephalitis', 'scrub_typhus'
]

# Neurological boost applied during ambiguous predictions
NEURO_TFIDF_BOOST = 1.25

os.makedirs('profiler', exist_ok=True)
os.makedirs('data',     exist_ok=True)

# ── Load data ─────────────────────────────────────────────────
print("\n[1/7] Loading dataset...")
df = pd.read_csv(CSV_PATH)
df = df[df['label'].isin(DISEASE_LABELS)].copy()
df['label_id']   = df['label'].map(DISEASE_LABELS)
df['input_text'] = df['input_text'].astype(str).str.strip()
print(f"      Loaded {len(df):,} valid records")

# ── Split data ────────────────────────────────────────────────
print("\n[2/7] Splitting data (70% train / 15% val / 15% test)...")
train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=SEED, stratify=df['label_id']
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_df['label_id']
)

print(f"      Train : {len(train_df):,} records  (used for TF-IDF fit)")
print(f"      Val   : {len(val_df):,} records  (used during training to monitor)")
print(f"      Test  : {len(test_df):,} records  (held out — never seen during training)")

# Save splits for later steps
train_df.to_csv('data/train.csv', index=False)
val_df.to_csv('data/val.csv',     index=False)
test_df.to_csv('data/test.csv',   index=False)
print("      Saved: data/train.csv, data/val.csv, data/test.csv")

# ── Fit TF-IDF ────────────────────────────────────────────────
print("\n[3/7] Fitting TF-IDF vectorizer on TRAINING data only...")
print("      Building document-term matrix...")

vectorizer = TfidfVectorizer(
    max_features=8000,      # keep top 8000 words by frequency
    ngram_range=(1, 2),     # single words AND pairs (e.g. "NS1 antigen")
    sublinear_tf=True,      # use 1+log(TF) — dampens very frequent words
    min_df=2,               # ignore words appearing in < 2 documents
    stop_words='english',   # remove "the", "is", "a" etc.
)

# This creates the document-term matrix: shape = (8400 training rows x vocab size)
tfidf_matrix = vectorizer.fit_transform(train_df['input_text'].tolist())
feature_names = vectorizer.get_feature_names_out()

print(f"      Document-term matrix shape : {tfidf_matrix.shape}")
print(f"      Vocabulary size            : {len(feature_names):,} unique terms")
print(f"      Matrix density             : {tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1]) * 100:.2f}%")
print(f"      (most cells are 0 — sparse matrix stored efficiently)")

# ── Build disease centroids ───────────────────────────────────
print("\n[4/7] Building disease centroids (mean TF-IDF vector per disease)...")
centroids = {}
for label_id in range(NUM_LABELS):
    mask     = (train_df['label_id'].values == label_id)
    # Average all TF-IDF vectors for this disease into one centroid vector
    centroid = np.asarray(tfidf_matrix[mask].mean(axis=0))
    centroids[label_id] = centroid

print(f"      Built {len(centroids)} centroids.")
print(f"      Each centroid shape : {list(centroids.values())[0].shape}")

# ── Show signature words ──────────────────────────────────────
print("\n[5/7] Top-5 signature words per disease (highest TF-IDF centroid weight):")
print()
print("  --- Neurological diseases ---")
for disease in NEURO_DISEASES:
    lid       = DISEASE_LABELS[disease]
    top_idx   = np.argsort(centroids[lid][0])[-5:][::-1]
    top_terms = [feature_names[i] for i in top_idx]
    print(f"  {disease:25s}: {', '.join(top_terms)}")

print()
print("  --- Vector-borne diseases ---")
for disease in VECTOR_DISEASES:
    lid       = DISEASE_LABELS[disease]
    top_idx   = np.argsort(centroids[lid][0])[-5:][::-1]
    top_terms = [feature_names[i] for i in top_idx]
    print(f"  {disease:25s}: {', '.join(top_terms)}")


# ── TFIDFDiseaseProfiler class ────────────────────────────────
class TFIDFDiseaseProfiler:
    """
    The full TF-IDF disease profiler used at prediction time.
    Stored inside this class: vectorizer + centroids.
    Call .score(text) to get cosine similarity vs all 12 diseases.
    """
    def __init__(self, vectorizer, centroids, num_labels,
                 disease_labels, label_names,
                 neuro_diseases, neuro_boost):
        self.vectorizer     = vectorizer
        self.centroids      = centroids
        self.num_labels     = num_labels
        self.disease_labels = disease_labels
        self.label_names    = label_names
        self.neuro_diseases = neuro_diseases
        self.neuro_boost    = neuro_boost
        self.feature_names  = vectorizer.get_feature_names_out()

    def score(self, text, boost_neuro=False):
        """
        Compute cosine similarity between the input text and
        each disease centroid. Returns normalised array (sums to 1).
        """
        vec  = self.vectorizer.transform([str(text)])
        sims = np.zeros(self.num_labels, dtype=np.float64)
        for lid, centroid in self.centroids.items():
            sims[lid] = float(cosine_similarity(vec, centroid)[0, 0])
        # Optionally boost neurological scores to equal vector-borne priority
        if boost_neuro:
            for name, lid in self.disease_labels.items():
                if name in self.neuro_diseases:
                    sims[lid] *= self.neuro_boost
        total = sims.sum()
        if total > 1e-10:
            sims /= total
        return sims


# ── Live test ─────────────────────────────────────────────────
print("\n[6/7] Live test — cosine similarity for sample queries:")

profiler = TFIDFDiseaseProfiler(
    vectorizer     = vectorizer,
    centroids      = centroids,
    num_labels     = NUM_LABELS,
    disease_labels = DISEASE_LABELS,
    label_names    = LABEL_NAMES,
    neuro_diseases = NEURO_DISEASES,
    neuro_boost    = NEURO_TFIDF_BOOST,
)

test_queries = [
    ("fever and headache",
     "Generic — should score LOW for all diseases (no fingerprints)"),
    ("NS1 antigen positive platelet 42000 thrombocytopenia retro-orbital pain",
     "Dengue markers — should score HIGH for dengue only"),
    ("blood smear vivax trophozoites RDT pLDH positive cyclic fever rigors",
     "Malaria markers — should score HIGH for malaria"),
    ("eschar axilla Weil-Felix OXK rural scrub typhus exposure",
     "Scrub typhus markers — should score HIGH for scrub typhus"),
    ("seizures EEG spike wave levetiracetam AED subtherapeutic",
     "Epilepsy markers — should score HIGH for epilepsy"),
    ("sudden weakness aphasia CT haemorrhage MRI DWI infarct",
     "Stroke markers — should score HIGH for stroke"),
]

for query, description in test_queries:
    sims  = profiler.score(query, boost_neuro=False)
    top3  = [(LABEL_NAMES[i], round(float(sims[i]) * 100, 1))
             for i in sims.argsort()[-3:][::-1]]
    top1  = top3[0]
    print(f"\n  Query : \"{query}\"")
    print(f"  Note  : {description}")
    print(f"  Top 3 : {top3}")
    if top1[1] < 15:
        print(f"  Result: SPREAD FLAT — no fingerprints found (correct for generic input)")
    else:
        print(f"  Result: {top1[0].upper()} dominates at {top1[1]}%")

# ── Save profiler ─────────────────────────────────────────────
print("\n[7/7] Saving profiler to disk...")
with open('profiler/tfidf_profiler.pkl', 'wb') as f:
    pickle.dump(profiler, f)

size_kb = os.path.getsize('profiler/tfidf_profiler.pkl') / 1024
print(f"      Saved: profiler/tfidf_profiler.pkl  ({size_kb:.0f} KB)")

# ── Summary ───────────────────────────────────────────────────
print()
print("=" * 60)
print("STEP 3 COMPLETE")
print("=" * 60)
print(f"  Train / Val / Test  : {len(train_df)} / {len(val_df)} / {len(test_df)}")
print(f"  Vocabulary size     : {len(feature_names):,} terms")
print(f"  Disease centroids   : {len(centroids)} built")
print(f"  Profiler saved      : profiler/tfidf_profiler.pkl")
print()
print("What to carry to Step 4:")
print("  - data/train.csv, data/val.csv, data/test.csv  (splits)")
print("  - profiler/tfidf_profiler.pkl                  (TF-IDF profiler)")
print("  - MAX_LEN = 128                                (from Step 2)")
print()
print("Tell me when done and we move to Step 4.")
