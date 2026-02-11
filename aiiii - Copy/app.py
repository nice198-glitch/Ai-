import os, pickle, time, re, pandas as pd, numpy as np, h5py
from flask import Flask, render_template, request, jsonify
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import InputLayer

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class MyInputLayer(InputLayer):
    def __init__(self, *args, **kwargs):
        for k in ['shape', 'batch_shape', 'dtype']: kwargs.pop(k, None)
        super().__init__(batch_input_shape=[None, 100], **kwargs)

def load_model_fix(p):
    try:
        with h5py.File(p, 'r+') as f:
            if 'model_config' in f.attrs:
                c = f.attrs['model_config'].decode('utf-8') if isinstance(f.attrs['model_config'], bytes) else f.attrs['model_config']
                f.attrs['model_config'] = c.replace('"dtype": "string"', '"dtype": "float32"').encode('utf-8')
        return load_model(p, compile=False, custom_objects={'InputLayer': MyInputLayer})
    except: return load_model(p, compile=False)

m, t, l, d, kt, kl = None, None, None, pd.DataFrame(), "", ""

try:
    m = load_model_fix(os.path.join(BASE_DIR, 'model_berita.h5'))
    with open(os.path.join(BASE_DIR, 'tokenizer.pkl'), 'rb') as f: t = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'label_encoder.pkl'), 'rb') as f: l = pickle.load(f)
    d = pd.read_csv(os.path.join(BASE_DIR, 'dataset_berita.csv'))
    d.columns = [c.strip() for c in d.columns]
    kt = next((c for c in d.columns if any(x in c.lower() for x in ['teks', 'text'])), d.columns[0])
    kl = next((c for c in d.columns if any(x in c.lower() for x in ['kat', 'label'])), d.columns[1])
    d['tc'] = d[kt].astype(str).str.lower()
    print("✅ OK")
except Exception as e: print(f"❌ {e}")

@app.route('/')
def home():
    return render_template('index.html', dataset=d[[kt, kl]].head(999).values.tolist() if not d.empty else [], cols=[kt, kl])

@app.route('/run', methods=['POST'])
def run():
    s = time.time()
    q = request.form.get('q', '').strip()
    if not q or not m: return jsonify({"error": "Sistem belum siap!"})
    try:
        tx = re.sub(r'\s+', ' ', re.sub(r'[^a-z\s]', '', q.lower())).strip()
        ct = {}
        for w in [w for w in tx.split() if len(w) >= 4]:
            for c in d[d['tc'].str.contains(w, na=False)][kl]:
                ct[c] = ct.get(c, 0) + 1
        mn = max(ct, key=ct.get) if ct else None
        sq = t.texts_to_sequences([tx])[0]
        pd = np.zeros((1, 100))
        if sq: pd[0, :len(sq[-100:])] = sq[-100:]
        pr = m.predict(pd, verbose=0)[0]
        ai = str(l.inverse_transform([np.argmax(pr)])[0])
        cf = pr[np.argmax(pr)]
        rs = mn if mn and cf < 0.65 else ai
        return jsonify({"prediksi": rs, "akurasi": f"{cf*100:.2f}%", "metode": "Dataset" if rs == mn else "AI", "kecepatan": f"{round(time.time()-s, 4)} detik"})
    except Exception as e: return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)