"""
healthai_predict.py (v5.0 - Fair Distribution)
==============================================
Clinical Precision Inference Engine for HealthAI.
Includes the V5 "Fair Distribution" algorithm for Dengue bias mitigation.
"""

import os
import json
import pickle
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Global Configuration ──────────────────────────────────────────────────
MODEL_NAME = 'emilyalsentzer/Bio_ClinicalBERT'
MAX_LEN    = 128

DISEASE_LABELS = {
    'epilepsy': 0, 'migraine': 1, 'stroke': 2, 'diabetic_neuropathy': 3,
    'dementia': 4, 'parkinsons': 5,
    'dengue': 6, 'malaria': 7, 'kala_azar': 8,
    'chikungunya': 9, 'japanese_encephalitis': 10, 'scrub_typhus': 11,
}
LABEL_NAMES = {v: k for k, v in DISEASE_LABELS.items()}

NEURO_DISEASES = [
    'epilepsy', 'migraine', 'stroke',
    'diabetic_neuropathy', 'dementia', 'parkinsons',
]

# V5 Architecture Hyperparameters
NEURO_TFIDF_BOOST   = 1.25   # multiplier for neuro cosine scores in blend
DENGUE_GATE_PENALTY  = 0.20   # multiplier for dengue prob if no markers found
TFIDF_BLEND_ALPHA    = 0.65   # BERT weight in blend (TF-IDF gets 1 - alpha)
AMBIGUITY_THRESHOLD  = 0.55   # blend when BERT top-prob < this
DENGUE_OVERRIDE_CAP  = 0.72   # blend when dengue pred AND conf < this

DENGUE_SPECIFIC_MARKERS = [
    'ns1', 'ns1 antigen', 'platelet', 'thrombocytopenia', 'leucopenia',
    'retro-orbital', 'retro orbital', 'tourniquet', 'dengue fever', 'rash',
]

WARN_BELOW_CONF = 40.0
DENGUE_WARN_MSG = (
    "Symptoms overlap multiple conditions. "
    "Dengue specificity gate triggered. Please provide more clinical markers "
    "(e.g. Platelet count, NS1 test, or rash pattern)."
)

class HealthAIPredictor:
    def __init__(
        self,
        model_dir: str = '.',
        model_weights: str = 'checkpoints/phase1_best.pt',
        profiler_path: str = 'profiler/tfidf_profiler.pkl',
        device: str = None,
    ):
        self.device = torch.device(
            device if device
            else ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        print(f'[HealthAI v5.0] Loading on {self.device}...')

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        # Load model
        num_labels = len(DISEASE_LABELS)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=num_labels, ignore_mismatched_sizes=True
        )
        weights_path = os.path.abspath(os.path.join(model_dir, model_weights))
        if not os.path.exists(weights_path):
            print(f"[ERROR] Weights not found at {weights_path}. Running with uninitialized weights.")
        else:
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
            print(f"[HealthAI V5.0] Weights loaded from {model_weights}")
            
        self.model.to(self.device)
        self.model.eval()

        # Load TF-IDF profiler
        profiler_path = os.path.abspath(os.path.join(model_dir, profiler_path))
        if not os.path.exists(profiler_path):
             print(f"[WARNING] Profiler not found at {profiler_path}. Disambiguation disabled.")
             self.profiler = None
        else:
            with open(profiler_path, 'rb') as f:
                self.profiler = pickle.load(f)
            print(f'[HealthAI v5.0] Profiler loaded.')

    @staticmethod
    def _compute_alpha(bert_conf):
        """Sliding alpha: high BERT confidence → trust BERT more (α→0.85),
        low confidence → trust TF-IDF more (α→0.50)."""
        return 0.50 + (bert_conf * 0.35)

    def predict(self, text: str) -> dict:
        text = str(text).lower().strip()
        if not text:
            return self._empty_result()

        # ── 1. BERT Phase ─────────────────────────────────────────────
        enc = self.tokenizer(
            text, max_length=MAX_LEN, padding='max_length',
            truncation=True, return_tensors='pt'
        )
        with torch.no_grad():
            out = self.model(
                input_ids=enc['input_ids'].to(self.device),
                attention_mask=enc['attention_mask'].to(self.device),
            )
        bert_probs = torch.softmax(out.logits, dim=1).cpu().numpy()[0]
        bert_conf  = float(bert_probs.max())
        dengue_id  = DISEASE_LABELS['dengue']

        # ── 2. ALWAYS-BLEND Phase (Fix #2) ────────────────────────────
        # TF-IDF always contributes. Alpha controls the weight.
        blend_applied = False
        if self.profiler is not None:
            tfidf_scores = self.profiler.score(text)
            for name, lid in DISEASE_LABELS.items():
                if name in NEURO_DISEASES:
                    tfidf_scores[lid] *= NEURO_TFIDF_BOOST

            tfidf_total = tfidf_scores.sum()
            if tfidf_total > 1e-10:
                tfidf_scores /= tfidf_total

            alpha = self._compute_alpha(bert_conf)
            final_probs = alpha * bert_probs + (1.0 - alpha) * tfidf_scores
            final_probs /= final_probs.sum()   # Fix #4: re-normalise
            blend_applied = True
        else:
            final_probs = bert_probs.copy()

        # ── 3. Probability padding (prevent 100% artifacts) ──────────
        PROB_EPSILON = 0.077
        final_probs = (final_probs + PROB_EPSILON) / (1.0 + len(DISEASE_LABELS) * PROB_EPSILON)
        final_probs /= final_probs.sum()   # Fix #4: re-normalise

        # ── 4. Dengue Specificity Gate on final_probs (Fix #3) ────────
        gate_triggered = False
        if LABEL_NAMES[int(final_probs.argmax())] == 'dengue':
            has_marker = any(m in text for m in DENGUE_SPECIFIC_MARKERS)
            if not has_marker:
                # V5 "Fair Distribution" — hard-cap at 45%, redistribute
                TARGET_DENGUE_MAX = 0.45
                current_dengue_val = final_probs[dengue_id]

                if current_dengue_val > TARGET_DENGUE_MAX:
                    excess = current_dengue_val - TARGET_DENGUE_MAX
                    final_probs[dengue_id] = TARGET_DENGUE_MAX

                    other_mask = np.ones(len(final_probs), dtype=bool)
                    other_mask[dengue_id] = False
                    other_sum = final_probs[other_mask].sum()

                    if other_sum > 1e-10:
                        final_probs[other_mask] += (final_probs[other_mask] / other_sum) * excess
                    else:
                        final_probs[other_mask] += excess / (len(final_probs) - 1)

                final_probs /= final_probs.sum()   # Fix #4: re-normalise
                gate_triggered = True

        # ── 5. Build result from ONE source: final_probs (Fix #1) ─────
        top3_indices = final_probs.argsort()[::-1][:3]
        final_pred   = int(top3_indices[0])
        disease      = LABEL_NAMES[final_pred]
        conf         = round(float(final_probs[final_pred]) * 100, 1)

        top3 = [(LABEL_NAMES[int(i)].replace('_', ' ').title(),
                 round(float(final_probs[i]) * 100, 1))
                for i in top3_indices]

        warning = None
        if gate_triggered:
            warning = DENGUE_WARN_MSG
        elif conf < WARN_BELOW_CONF:
            warning = "Symptoms overlap multiple conditions. Consider providing more clinical details."

        return {
            'disease':              disease.replace('_', ' ').title(),
            'confidence':           conf,
            'top3':                 top3,
            'tfidf_blend_applied':  blend_applied,
            'dengue_gate_active':   gate_triggered,
            'warning':              warning,
        }

    @staticmethod
    def _empty_result():
        return {
            'disease': None, 'confidence': 0.0, 'top3': [],
            'tfidf_blend_applied': False, 'dengue_gate_active': False,
            'warning': 'No symptoms provided.',
        }

_predictor_singleton = None

def get_predictor(**kwargs) -> HealthAIPredictor:
    global _predictor_singleton
    if _predictor_singleton is None:
        _predictor_singleton = HealthAIPredictor(**kwargs)
    return _predictor_singleton
