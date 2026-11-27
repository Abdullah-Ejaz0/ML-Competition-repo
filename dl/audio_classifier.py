"""Audio classification (speech commands, sounds, emotion, machine faults, ...).

Data: folder per class (data/audio/<class>/*.wav) or --csv with (filename,label) + --audio_dir.

  features  MFCC + delta + mel + spectral stats -> LightGBM (fallback LogisticRegression), CV-scored. Fast CPU baseline.
              python dl/audio_classifier.py features --data data/audio
  embed     Frozen pretrained audio transformer -> mean-pooled embeddings -> LogisticRegression (C tuned by CV).
              python dl/audio_classifier.py embed --data data/audio --encoder ast
  predict   python dl/audio_classifier.py predict --file clip.wav

Encoders: ast (Audio Spectrogram Transformer, AudioSet; best for sounds/music, 87M),
          wav2vec2 (speech, 95M), hubert (speech/emotion, 95M), whisper_tiny (speech, encoder only, 8M; multilingual).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)
SR = 16000
ENCODERS = {"ast": "MIT/ast-finetuned-audioset-10-10-0.4593", "wav2vec2": "facebook/wav2vec2-base",
            "hubert": "facebook/hubert-base-ls960", "whisper_tiny": "openai/whisper-tiny"}
EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def items(a):
    if a.csv:
        import pandas as pd
        df = pd.read_csv(a.csv)
        return [str(Path(a.audio_dir) / f) for f in df.iloc[:, 0]], df.iloc[:, 1].astype(str).tolist()
    paths, labels = [], []
    for d in sorted(p for p in Path(a.data).iterdir() if p.is_dir()):
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in EXTS:
                paths.append(str(f))
                labels.append(d.name)
    return paths, labels


def load_audio(path, sr=SR, max_sec=10):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True, duration=max_sec)
    return y if len(y) else np.zeros(sr, dtype=np.float32)


def handcrafted(y, sr=SR):
    import librosa
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    feats = [mf, librosa.feature.delta(mf), librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)),
             librosa.feature.spectral_centroid(y=y, sr=sr), librosa.feature.spectral_bandwidth(y=y, sr=sr),
             librosa.feature.spectral_rolloff(y=y, sr=sr), librosa.feature.zero_crossing_rate(y),
             librosa.feature.rms(y=y), librosa.feature.chroma_stft(y=y, sr=sr)]
    out = []
    for f in feats:
        out += [f.mean(1), f.std(1)]
    out.append([len(y) / sr])
    return np.concatenate(out).astype(np.float32)


def _model(n_rows: int):
    """LightGBM for >= 300 clips; below that trees can't split reliably -> scaled LogisticRegression (C tuned by CV)."""
    if n_rows >= 300:
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, class_weight="balanced",
                                  verbose=-1, random_state=42)
        except ImportError:
            pass
    return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
                        {"logisticregression__C": np.logspace(-3, 1, 9)}, scoring="f1_macro",
                        cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=4)


def _evaluate_and_save(X, y, clf, extra, name):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    if isinstance(clf, GridSearchCV):
        clf.fit(Xtr, ytr)
        cv_score, final = clf.best_score_, clf.best_estimator_
    else:
        cv_score = cross_val_score(clf, Xtr, ytr, cv=cv, scoring="f1_macro").mean()
        final = clf.fit(Xtr, ytr)
    p = final.predict(Xte)
    m = {**extra, "cv_f1_macro": float(cv_score), "train_f1_macro": float(f1_score(ytr, final.predict(Xtr), average="macro")),
         "holdout_f1_macro": float(f1_score(yte, p, average="macro")), "holdout_acc": float(accuracy_score(yte, p)),
         "report": classification_report(yte, p, output_dict=True, zero_division=0)}
    final.fit(X, y)  # refit on all data for deployment
    joblib.dump({**extra, "clf": final}, ART / name)
    json.dump(m, open(ART / "audio_metrics.json", "w"), indent=2, default=str)
    print({k: v for k, v in m.items() if k != "report"})


def features(a):
    paths, labels = items(a)
    X = np.stack([handcrafted(load_audio(p)) for p in paths])
    _evaluate_and_save(X, np.array(labels), _model(len(X)), {"method": "features"}, "audio_model.joblib")


class Embedder:
    def __init__(self, enc):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        self.torch, self.name = torch, ENCODERS.get(enc, enc)
        self.fe = AutoFeatureExtractor.from_pretrained(self.name)
        m = AutoModel.from_pretrained(self.name)
        self.model = (m.encoder if "whisper" in self.name else m).eval()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev)

    def __call__(self, y):
        with self.torch.no_grad():
            inp = self.fe(y, sampling_rate=SR, return_tensors="pt")
            inp = {k: v.to(self.dev) for k, v in inp.items() if k in ("input_values", "input_features", "attention_mask")}
            h = self.model(**inp).last_hidden_state
            return h.mean(1)[0].float().cpu().numpy()


def embed(a):
    paths, labels = items(a)
    emb = Embedder(a.encoder)
    X = np.stack([emb(load_audio(p)) for p in paths])
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
                      {"logisticregression__C": np.logspace(-3, 1, 9)}, scoring="f1_macro",
                      cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=4)
    _evaluate_and_save(X, np.array(labels), gs, {"method": "embed", "encoder": emb.name}, "audio_model.joblib")


class AudioPredictor:
    def __init__(self):
        self.b = joblib.load(ART / "audio_model.joblib")
        self.emb = Embedder(self.b["encoder"]) if self.b["method"] == "embed" else None

    def predict(self, path_or_array) -> dict:
        y = load_audio(path_or_array) if isinstance(path_or_array, (str, Path)) else path_or_array
        x = (self.emb(y) if self.emb else handcrafted(y))[None]
        p = self.b["clf"].predict_proba(x)[0]
        cls = list(map(str, self.b["clf"].classes_))
        return {"prediction": cls[int(p.argmax())], "probabilities": dict(zip(cls, p.round(4).tolist()))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "embed", "predict"])
    ap.add_argument("--data", default="data/audio")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--audio_dir", default="data/audio")
    ap.add_argument("--encoder", default="ast")
    ap.add_argument("--file", default=None)
    a = ap.parse_args()
    {"features": features, "embed": embed}.get(a.cmd, lambda a: print(AudioPredictor().predict(a.file)))(a)
