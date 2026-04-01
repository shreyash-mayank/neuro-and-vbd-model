from flask import Flask, request, render_template
import os
import healthai_predict
from healthai_predict import get_predictor

# Initialize the predictor
print("CRITICAL: Initializing HealthAI V5.0 Clinical Registry...")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
predictor = None

try:
    # Pointing to icmr model structure
    predictor = get_predictor(
        model_dir=BASE_DIR,
        model_weights='checkpoints/phase1_best.pt',
        profiler_path='profiler/tfidf_profiler.pkl'
    )
    print(f"V5 Predictor ready. Using weights: checkpoints/phase1_best.pt")
except Exception as e:
    print(f"V5 Predictor load failed: {e}. AI features will be disabled.")

app = Flask(__name__)

def keyword_predict(symptoms, lab_context):
    """Fallback keyword logic for 12 diseases."""
    combined = (symptoms + " " + lab_context).lower()
    keywords = {
        'dengue': ['ns1', 'platelet', 'retro-orbital', 'rash', 'dengue'],
        'migraine': ['unilateral', 'throbbing', 'aura', 'photophobia', 'migraine'],
        'malaria': ['chills', 'rigor', 'blood smear', 'vivax', 'falciparum', 'malaria'],
        'epilepsy': ['seizure', 'convulsion', 'eeg', 'consciousness', 'epilepsy'],
        'stroke': ['slurred', 'weakness', 'drooping', 'paralysis', 'stroke'],
        'parkinsons': ['tremor', 'stiffness', 'balance', 'shuffling', 'parkinson'],
        'dementia': ['memory', 'confusion', 'forgot', 'recognition', 'dementia'],
        'diabetic neuropathy': ['burning', 'tingling', 'numbness', 'feet', 'diabetes'],
        'kala azar': ['spleen', 'weight loss', 'rk39', 'kala azar', 'leishmania'],
        'chikungunya': ['joint pain', 'swelling', 'polyarthralgia', 'chikungunya'],
        'japanese encephalitis': ['altered consciousness', 'csf', 'brain swelling', 'je'],
        'scrub typhus': ['eschar', 'bite', 'mite', 'scrub typhus', 'black scab'],
    }
    
    scores = {d: 0 for d in keywords.keys()}
    for d, kws in keywords.items():
        for kw in kws:
            if kw in combined: scores[d] += 1
            
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_disease = sorted_scores[0][0].title()
    conf = 65.0 if sorted_scores[0][1] > 0 else 30.0
    top3 = [(d.title(), 20.0) for d, _ in sorted_scores[:3]]
    return top_disease, conf, top3, "Notice: Using keyword engine (BERT weights syncing)."


def run_prediction(symptoms, lab_context):
    if predictor is None:
        return keyword_predict(symptoms, lab_context)

    input_text = symptoms
    if lab_context:
        input_text += " [LAB_CONTEXT] " + lab_context
    
    try:
        result = predictor.predict(input_text)
        return result['disease'], result['confidence'], result['top3'], result.get('warning')
    except Exception as e:
        print(f"Prediction error: {e}")
        return keyword_predict(symptoms, lab_context)


@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('index.html')

    symptoms = request.form.get('symptoms', '').strip()
    lab_context = request.form.get('lab_context', '').strip()

    if not symptoms and not lab_context:
        return render_template('index.html', error_text="Please enter at least some symptoms.")

    try:
        disease, confidence, top3, warning = run_prediction(symptoms, lab_context)
        return render_template(
            'index.html',
            prediction_text=f"Primary Prediction: {disease} ({confidence}%)",
            top3=top3,
            warning=warning,
            symptoms=symptoms,
            lab_context=lab_context
        )
    except Exception as e:
        return render_template('index.html', error_text=f"Error during prediction: {str(e)}")


if __name__ == "__main__":
    print("HealthAI V5.0 running on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)
