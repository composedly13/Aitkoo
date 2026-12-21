#!/usr/bin/env python3
"""Evaluate the activity classifier (NORMAL / MOVE / FALL) on the 97 on-site recordings in ai/data/raw.

1. shipped:  the deployed model (ai/models/activity_cnn_int8.tflite) on every 20-frame window, preprocessed exactly
             as the running service does (ai/src/activity_engine/preprocessing.py). The model was trained on these
             recordings, so this only shows that the shipped file works as deployed.
2. held_out: the same network (ai/tools/train.py) retrained 5 times, each time on 4/5 of the recordings, and tested on
             the recordings it never saw (stratified, grouped by recording; 20 epochs, no early stopping, seed 0).
             This is the estimate of performance on new recordings in the same room and sensor layout.

Outputs: evaluation/results/metrics.json, evaluation/results/confusion.png
Usage:   python evaluation/evaluate_model.py            (about 20 min on 2 CPU cores)"""
import glob
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ai" / "tools"))
sys.path.insert(0, str(REPO / "ai" / "src"))

import tensorflow as tf  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

import train  # noqa: E402  (build_model, preprocess, LABELS, WINDOW)
from activity_engine.preprocessing import Preprocessor  # noqa: E402

DATA = REPO / "ai" / "data" / "raw"
MODEL = REPO / "ai" / "models" / "activity_cnn_int8.tflite"
OUT = REPO / "evaluation" / "results"
LABELS = train.LABELS
EPOCHS, BATCH, SEED, FOLDS = 20, 64, 0, 5


def recordings():
    recs = []
    for f in sorted(glob.glob(str(DATA / "*.npy"))):
        name = Path(f).name
        recs.append({"file": name, "label": LABELS.index(name.split("_")[0]), "x": np.load(f).astype(np.float32)})
    return recs


def service_windows(x):
    """Windows exactly as the running service builds them, frame by frame."""
    p, out = Preprocessor(), []
    for frame in x:
        w = p.push(frame.tolist())
        if w is not None:
            out.append(w[0])
    return np.array(out, dtype=np.float32)


def training_windows(x):
    """Windows as ai/tools/train.py builds them (subcarrier 32 interpolated)."""
    x = x.copy()
    x[:, 32] = (x[:, 31] + x[:, 33]) / 2.0
    return train.preprocess(np.array([x[i:i + train.WINDOW] for i in range(len(x) - train.WINDOW + 1)], dtype=np.float32))


def summarize(y, p, rec_ids=None):
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    out = {"windows": int(len(y)), "accuracy": float((y == p).mean()),
           "recall": {LABELS[i]: float(cm[i, i] / cm[i].sum()) for i in range(3)},
           "confusion": cm.tolist()}
    if rec_ids is not None:   # one decision per recording: majority of its windows
        rv = {}
        for r, yy, pp in zip(rec_ids, y, p):
            rv.setdefault(r, (yy, []))[1].append(pp)
        ry = np.array([v[0] for v in rv.values()])
        rp = np.array([np.bincount(v[1], minlength=3).argmax() for v in rv.values()])
        rcm = confusion_matrix(ry, rp, labels=[0, 1, 2])
        out["recordings"] = {"n": int(len(ry)), "accuracy": float((ry == rp).mean()),
                             "recall": {LABELS[i]: float(rcm[i, i] / rcm[i].sum()) for i in range(3)},
                             "confusion": rcm.tolist()}
    return out


def shipped(recs):
    it = tf.lite.Interpreter(model_path=str(MODEL))
    it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    y, p, rid = [], [], []
    for k, r in enumerate(recs):
        for w in service_windows(r["x"]):
            it.set_tensor(i_in, w[None])
            it.invoke()
            p.append(int(np.argmax(it.get_tensor(i_out)[0])))
            y.append(r["label"])
            rid.append(k)
    return summarize(np.array(y), np.array(p), rid)


def held_out(recs):
    y_rec = np.array([r["label"] for r in recs])
    X = [training_windows(r["x"]) for r in recs]
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    Y, P, R, per_fold = [], [], [], []
    for f, (tr, te) in enumerate(folds.split(np.zeros(len(recs)), y_rec, groups=np.arange(len(recs)))):
        tf.keras.utils.set_random_seed(SEED + f)
        Xtr = np.concatenate([X[i] for i in tr])
        ytr = np.concatenate([[y_rec[i]] * len(X[i]) for i in tr]).astype(np.int32)
        cw = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
        model = train.build_model()
        model.fit(Xtr, ytr, epochs=EPOCHS, batch_size=BATCH, class_weight=dict(enumerate(cw)), verbose=0, shuffle=True)
        yf, pf = [], []
        for i in te:
            pi = np.argmax(model.predict(X[i], verbose=0), axis=1)
            yf += [y_rec[i]] * len(pi)
            pf += pi.tolist()
            R += [i] * len(pi)
        Y += yf
        P += pf
        s = summarize(np.array(yf), np.array(pf))
        per_fold.append({"test_recordings": int(len(te)), "accuracy": s["accuracy"], "recall": s["recall"]})
        print(f"fold {f}: {len(te)} recordings, window accuracy {s['accuracy']:.3f}", flush=True)
    out = summarize(np.array(Y), np.array(P), R)
    out["folds"] = per_fold
    out["setup"] = {"folds": FOLDS, "epochs": EPOCHS, "batch": BATCH, "seed": SEED, "class_weight": "balanced"}
    return out


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for ax, (key, title) in zip(axs, [("shipped", "Shipped model, training recordings"),
                                      ("held_out", "Retrained, unseen recordings (5-fold)")]):
        cm = np.array(res[key]["confusion"], dtype=float)
        rn = cm / cm.sum(1, keepdims=True)
        ax.imshow(rn, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{rn[i, j]:.0%}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                        color="white" if rn[i, j] > 0.6 else "black")
        ax.set_xticks(range(3), LABELS, fontsize=8)
        ax.set_yticks(range(3), LABELS, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
        ax.set_title(f"{title}\nwindow accuracy {res[key]['accuracy']:.1%}", fontsize=9)
    fig.savefig(OUT / "confusion.png", dpi=200)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    recs = recordings()
    counts = {l: int(sum(r["label"] == i for r in recs)) for i, l in enumerate(LABELS)}
    frames = {l: int(sum(len(r["x"]) for r in recs if r["label"] == i)) for i, l in enumerate(LABELS)}
    print("recordings", counts, "frames", frames, flush=True)
    res = {"data": {"recordings": counts, "frames": frames, "rate_hz": 20, "window_frames": train.WINDOW},
           "shipped": shipped(recs)}
    print("shipped", res["shipped"]["accuracy"], res["shipped"]["recall"], flush=True)
    res["held_out"] = held_out(recs)
    print("held_out", res["held_out"]["accuracy"], res["held_out"]["recall"], res["held_out"]["recordings"], flush=True)
    json.dump(res, open(OUT / "metrics.json", "w"), indent=1)
    plot(res)


if __name__ == "__main__":
    main()
