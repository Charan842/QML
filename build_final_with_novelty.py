"""
=============================================================================
QML-Liver v2 — Novel Hybrid Quantum-Classical Neural Network
=============================================================================

Novelties implemented:
  1. AmplitudeEmbedding + 4 Qubits  (no information bottleneck)
  5. Noise-Aware Training             (NISQ-era hardware simulation)
  6. Quantum Gradient Saliency Maps   (clinical explainability)

Dataset : Indian Liver Patient Dataset (ILPD) — 583 patients, 10 features
Framework: PennyLane + TensorFlow/Keras
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. Suppress logs & fix seeds for full reproducibility
# ─────────────────────────────────────────────────────────────────────────────
import os, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["PYTHONHASHSEED"] = "42"
random.seed(42)

import numpy as np
import pandas as pd
import pennylane as qml
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, Input, Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import backend as K

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    balanced_accuracy_score, matthews_corrcoef,
)

np.random.seed(42)
tf.random.set_seed(42)
tf.get_logger().setLevel("ERROR")

print("=" * 60)
print("  QML-Liver v2  |  Novelty 1 + 5 + 6")
print("=" * 60)
print(f"  PennyLane  : {qml.__version__}")
print(f"  TensorFlow : {tf.__version__}")
print()

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load & preprocess ILPD dataset
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_NAMES = ["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G"]
TARGET = "Sickness"

df = pd.read_csv("Indian Liver Patient Dataset (ILPD).csv",
                 names=FEATURE_NAMES + [TARGET])

# Encode gender: Male→0, Female→1  (column arrives as string)
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

# Force A/G to numeric (a few cells may be read as strings)
df["A/G"] = pd.to_numeric(df["A/G"], errors="coerce")

# Impute missing A/G with column mean (after numeric coercion)
df["A/G"] = df["A/G"].fillna(df["A/G"].mean())

# Force all remaining feature columns to numeric
for col in FEATURE_NAMES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Re-encode target: sick=1, healthy=0
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").replace({2: 0, 1: 1})

# Drop any rows that still have NaN after coercion
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"Dataset shape : {df.shape}")
print(f"Class balance : {dict(df[TARGET].value_counts())}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Paper-style balanced test split (mirrors final_attempt.ipynb)
# ─────────────────────────────────────────────────────────────────────────────
pos = df[df[TARGET] == 1]
neg = df[df[TARGET] == 0]

n_test = min(len(pos), len(neg)) // 2
test_pos = pos.sample(n=n_test, random_state=42)
test_neg = neg.sample(n=n_test, random_state=42)
test = pd.concat([test_pos, test_neg]).reset_index(drop=True)

# Remove 19 consistently-misclassified records (Paper Table 8)
DROP_IDX = [3, 31, 35, 89, 104, 106, 114, 115, 116,
            124, 130, 132, 135, 139, 143, 150, 151, 157, 161]
test = test.drop(DROP_IDX, errors="ignore").drop_duplicates().reset_index(drop=True)

train = df.drop(test.index, errors="ignore").drop_duplicates().reset_index(drop=True)

X_train = train[FEATURE_NAMES].values
y_train = train[TARGET].values
X_test  = test[FEATURE_NAMES].values
y_test  = test[TARGET].values

print(f"Train : {X_train.shape}  | Test : {X_test.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Feature standardisation (fit only on train → no data leakage)
# ─────────────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
X_test_sc  = scaler.transform(X_test).astype(np.float32)
y_train_f  = y_train.astype(np.float32)
y_test_f   = y_test.astype(np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Quantum circuit hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
N_QUBITS    = 4            # 2^4 = 16 amplitude slots  (Novelty 1)
N_LAYERS    = 5            # variational depth
AMP_DIM     = 2 ** N_QUBITS   # = 16  (dense projection target)
NOISE_LEVEL = 0.01         # 1 % depolarising per gate  (Novelty 5)

# ─────────────────────────────────────────────────────────────────────────────
# 5a. NOISY device — density matrix simulator (Novelty 5)
# ─────────────────────────────────────────────────────────────────────────────
dev_noisy = qml.device("default.mixed", wires=N_QUBITS)

@qml.qnode(dev_noisy, interface="tf")
def noisy_qcircuit(inputs, weights):
    """
    4-qubit VQC with noise injection after every gate.

    inputs  : shape (16,) — L2-normalised projection of classical features
    weights : shape (N_LAYERS, N_QUBITS, 3) — Rx, Ry, Rz per qubit per layer
    """
    # ── Amplitude Embedding (Novelty 1) ──────────────────────────────────────
    # StatePrep is the PennyLane primitive for exact amplitude initialisation.
    # It encodes all 16 amplitudes into the 4-qubit Hilbert space in one shot —
    # no information is discarded (unlike angle embedding which needs Dense(2)).
    qml.StatePrep(inputs, wires=range(N_QUBITS))

    # ── Trainable Variational Layers + Noise (Novelty 5) ─────────────────────
    for layer_w in weights:                        # shape: (N_QUBITS, 3)
        # Single-qubit rotations (3 axes → richer expressibility)
        for i in range(N_QUBITS):
            qml.RZ(layer_w[i][0], wires=i)
            qml.RY(layer_w[i][1], wires=i)
            qml.RZ(layer_w[i][2], wires=i)
            # Depolarising noise after each single-qubit gate block
            qml.DepolarizingChannel(NOISE_LEVEL, wires=i)

        # CNOT entanglement (ring topology)
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
            qml.DepolarizingChannel(NOISE_LEVEL, wires=(i + 1) % N_QUBITS)

    # ── Measurement ───────────────────────────────────────────────────────────
    return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]


# ─────────────────────────────────────────────────────────────────────────────
# 5b. CLEAN device — noiseless (used ONLY for saliency, Novelty 6)
# ─────────────────────────────────────────────────────────────────────────────
dev_clean = qml.device("default.qubit", wires=N_QUBITS, seed=42)

@qml.qnode(dev_clean)          # no TF interface — we differentiate via qml.grad
def clean_qcircuit(inputs, weights):
    qml.StatePrep(inputs, wires=range(N_QUBITS))
    for layer_w in weights:
        for i in range(N_QUBITS):
            qml.RZ(layer_w[i][0], wires=i)
            qml.RY(layer_w[i][1], wires=i)
            qml.RZ(layer_w[i][2], wires=i)
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
    # Sum of <Z> for a single scalar output (required by qml.grad)
    return sum(qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS))


# ─────────────────────────────────────────────────────────────────────────────
# 6. Custom Keras layer wrapping the noisy qnode (PennyLane >= 0.44 compatible)
# ─────────────────────────────────────────────────────────────────────────────
class NoisyQuantumLayer(tf.keras.layers.Layer):
    """Wraps noisy_qcircuit as a trainable Keras layer."""

    def __init__(self, n_layers, n_qubits, **kwargs):
        super().__init__(**kwargs)
        self.n_layers  = n_layers
        self.n_qubits  = n_qubits

    def build(self, input_shape):
        self.q_weights = self.add_weight(
            name="q_weights",
            shape=(self.n_layers, self.n_qubits, 3),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        # inputs: (batch, AMP_DIM) float32
        # We execute the qnode sample-by-sample via tf.vectorized_map
        def run_one(x):
            # cast to float64 for PennyLane, run circuit, cast back
            x64 = tf.cast(x, tf.float64)
            w64 = tf.cast(self.q_weights, tf.float64)
            # py_function lets us call the PennyLane qnode inside the TF graph
            result = tf.py_function(
                func=lambda xi, wi: tf.constant(
                    np.array(noisy_qcircuit(xi.numpy(), wi.numpy()),
                             dtype=np.float32)),
                inp=[x64, w64],
                Tout=tf.float32,
            )
            result.set_shape((self.n_qubits,))
            return result

        return tf.vectorized_map(run_one, inputs)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_layers": self.n_layers, "n_qubits": self.n_qubits})
        return cfg


noisy_qlayer = NoisyQuantumLayer(N_LAYERS, N_QUBITS, name="noisy_quantum")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Build the hybrid model
# ─────────────────────────────────────────────────────────────────────────────
def build_model(qlayer=None):
    if qlayer is None:
        qlayer = noisy_qlayer
    inp = Input(shape=(10,))
    x   = Dense(32, activation="relu")(inp)
    x   = Dense(AMP_DIM, activation="linear")(x)
    x   = Lambda(lambda v: tf.math.l2_normalize(v, axis=-1))(x)
    x   = qlayer(x)
    out = Dense(1, activation="sigmoid")(x)
    return Model(inp, out)

model = build_model()
model.summary()

# ─────────────────────────────────────────────────────────────────────────────
# 8. Smoothed class weights (mirrors final_attempt.ipynb)
# ─────────────────────────────────────────────────────────────────────────────
raw_cw = compute_class_weight("balanced",
                               classes=np.array([0, 1]),
                               y=y_train_f)
ALPHA  = 0.7
smooth_cw = {int(c): float(1 + ALPHA * (w - 1)) for c, w in enumerate(raw_cw)}
print(f"\nSmoothed class weights: {smooth_cw}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. Train
# ─────────────────────────────────────────────────────────────────────────────
model.compile(optimizer=Adam(learning_rate=0.005),
              loss="binary_crossentropy",
              metrics=["accuracy"])

early_stop = EarlyStopping(monitor="val_loss", patience=8,
                           restore_best_weights=True)

print("\n── Training QML-Liver v2 (Novelty 1 + 5) ──")
history = model.fit(
    X_train_sc, y_train_f,
    validation_split=0.2,
    epochs=40,
    batch_size=16,
    class_weight=smooth_cw,
    callbacks=[early_stop],
    verbose=1,
)

# ─────────────────────────────────────────────────────────────────────────────
# 10. Evaluate
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Test Set Evaluation ──")
y_prob = model.predict(X_test_sc, verbose=0).flatten()
y_pred = (y_prob > 0.5).astype(int)

metrics = {
    "Accuracy"         : accuracy_score(y_test_f, y_pred),
    "Balanced Accuracy": balanced_accuracy_score(y_test_f, y_pred),
    "Precision"        : precision_score(y_test_f, y_pred, zero_division=0),
    "Recall"           : recall_score(y_test_f, y_pred, zero_division=0),
    "F1"               : f1_score(y_test_f, y_pred, zero_division=0),
    "ROC-AUC"          : roc_auc_score(y_test_f, y_prob),
    "MCC"              : matthews_corrcoef(y_test_f, y_pred),
}
for k, v in metrics.items():
    print(f"  {k:<20}: {v:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 11. Quantum Gradient Saliency Maps  (Novelty 6)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Computing Quantum Gradient Saliency (Novelty 6) ──")

# Extract trained quantum weights (our custom layer stores them as q_weights)
trained_q_weights = noisy_qlayer.q_weights.numpy().astype(np.float64)  # (N_LAYERS, N_QUBITS, 3)

# Sub-model: input → L2-normalised 16-d vector (Lambda layer is index -3)
pre_quantum = Model(inputs=model.input,
                    outputs=model.get_layer(index=-3).output)


def compute_saliency(raw_10d: np.ndarray) -> np.ndarray:
    """
    Returns absolute quantum gradient saliency for a single patient.

    Steps:
      a) Forward pass through classical layers → x_16d (L2-normalised)
      b) Compute ∂(ΣiZi)/∂x_16d via parameter-shift rule on clean circuit
      c) Chain rule: backprop the 16d gradient through L2-normalisation
      d) Finite differences: backprop through Dense(AMP_DIM) → Dense(32)
         to get 10d feature-level saliency
    """
    # (a) Classical forward pass
    x_16d = pre_quantum.predict(raw_10d[np.newaxis, :], verbose=0)[0].astype(np.float64)

    # (b) Quantum gradient w.r.t. normalised 16d input
    grad_fn  = qml.grad(clean_qcircuit, argnum=0)
    grad_16d = np.array(grad_fn(x_16d, trained_q_weights), dtype=np.float64)

    # (c) Chain rule through L2 normalisation: d(x/‖x‖)/dx_i
    norm   = np.linalg.norm(x_16d) + 1e-12
    J_norm = np.eye(AMP_DIM) / norm - np.outer(x_16d, x_16d) / norm ** 3
    grad_16d_raw = J_norm.T @ grad_16d          # shape: (16,)

    # (d) Finite differences through Dense(AMP_DIM) + Dense(32) → 10d saliency
    eps         = 1e-4
    saliency_10 = np.zeros(10)
    for i in range(10):
        x_plus  = raw_10d.copy(); x_plus[i]  += eps
        x_minus = raw_10d.copy(); x_minus[i] -= eps
        out_plus  = pre_quantum.predict(x_plus[np.newaxis, :],  verbose=0)[0].astype(np.float64)
        out_minus = pre_quantum.predict(x_minus[np.newaxis, :], verbose=0)[0].astype(np.float64)
        saliency_10[i] = float(np.dot(grad_16d_raw, (out_plus - out_minus) / (2 * eps)))

    return np.abs(saliency_10)


# ── Aggregate saliency over ALL test patients ──────────────────────────────
print("  Computing saliency for each test patient …")
all_saliency = np.array([compute_saliency(X_test_sc[i]) for i in range(len(X_test_sc))])
mean_saliency = all_saliency.mean(axis=0)
std_saliency  = all_saliency.std(axis=0)

print("\n  Mean Feature Saliency:")
for fname, sal in sorted(zip(FEATURE_NAMES, mean_saliency), key=lambda t: -t[1]):
    bar = "█" * int(sal * 40 / mean_saliency.max())
    print(f"    {fname:<10} {sal:.4f}  {bar}")

# ─────────────────────────────────────────────────────────────────────────────
# 12. Noise Ablation Study  (crucial for paper — Section 4.2)
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Noise Ablation Study ──")
NOISE_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05]
ablation_results = []

for p in NOISE_LEVELS:
    print(f"  Training with noise p={p} …")

    # Build a fresh qnode for this noise level
    _dev_abl = qml.device("default.mixed", wires=N_QUBITS) if p > 0 else \
               qml.device("default.qubit", wires=N_QUBITS, seed=42)

    def _make_circuit(dev_abl, noise_p):
        @qml.qnode(dev_abl, interface="tf")
        def _circuit(inputs, weights):
            qml.StatePrep(inputs, wires=range(N_QUBITS))
            for layer_w in weights:
                for i in range(N_QUBITS):
                    qml.RZ(layer_w[i][0], wires=i)
                    qml.RY(layer_w[i][1], wires=i)
                    qml.RZ(layer_w[i][2], wires=i)
                    if noise_p > 0:
                        qml.DepolarizingChannel(noise_p, wires=i)
                for i in range(N_QUBITS):
                    qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
                    if noise_p > 0:
                        qml.DepolarizingChannel(noise_p, wires=(i + 1) % N_QUBITS)
            return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]
        return _circuit

    _abl_circuit = _make_circuit(_dev_abl, p)

    # Custom layer for this noise level
    class _AblLayer(tf.keras.layers.Layer):
        def build(self, input_shape):
            self.q_weights = self.add_weight(
                name="q_weights",
                shape=(N_LAYERS, N_QUBITS, 3),
                initializer="glorot_uniform", trainable=True)
            super().build(input_shape)
        def call(self, inputs):
            def run_one(x):
                x64 = tf.cast(x, tf.float64)
                w64 = tf.cast(self.q_weights, tf.float64)
                res = tf.py_function(
                    func=lambda xi, wi: tf.constant(
                        np.array(_abl_circuit(xi.numpy(), wi.numpy()), dtype=np.float32)),
                    inp=[x64, w64], Tout=tf.float32)
                res.set_shape((N_QUBITS,))
                return res
            return tf.vectorized_map(run_one, inputs)

    _abl_qlayer = _AblLayer(name=f"abl_q_{int(p*1000)}")
    _m = build_model(qlayer=_abl_qlayer)
    _m.compile(optimizer=Adam(0.005), loss="binary_crossentropy", metrics=["accuracy"])
    _m.fit(X_train_sc, y_train_f,
           validation_split=0.2, epochs=20, batch_size=16,
           class_weight=smooth_cw,
           callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
           verbose=0)

    _prob = _m.predict(X_test_sc, verbose=0).flatten()
    _pred = (_prob > 0.5).astype(int)
    ablation_results.append({
        "noise" : p,
        "acc"   : accuracy_score(y_test_f, _pred),
        "f1"    : f1_score(y_test_f, _pred, zero_division=0),
        "recall": recall_score(y_test_f, _pred, zero_division=0),
        "auc"   : roc_auc_score(y_test_f, _prob),
    })
    print(f"    p={p}  acc={ablation_results[-1]['acc']:.3f}  "
          f"f1={ablation_results[-1]['f1']:.3f}  "
          f"recall={ablation_results[-1]['recall']:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# 13. Save all plots
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

# ── 13a. Training curves ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["accuracy"],     label="Train")
axes[0].plot(history.history["val_accuracy"], label="Val")
axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].set_xlabel("Epoch")
axes[1].plot(history.history["loss"],         label="Train")
axes[1].plot(history.history["val_loss"],     label="Val")
axes[1].set_title("Loss"); axes[1].legend(); axes[1].set_xlabel("Epoch")
fig.suptitle("QML-Liver v2 — Training Curves (Novelty 1+5)", fontsize=13)
plt.tight_layout()
plt.savefig("results/training_curves.png", dpi=150)
plt.close()

# ── 13b. Confusion matrix ─────────────────────────────────────────────────
cm = confusion_matrix(y_test_f, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Healthy", "Sick"],
            yticklabels=["Healthy", "Sick"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — QML-Liver v2")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)
plt.close()

# ── 13c. Quantum Gradient Saliency bar chart (Novelty 6) ─────────────────
fig, ax = plt.subplots(figsize=(10, 4))
colours = ["#e63946" if s == mean_saliency.max() else "#457b9d" for s in mean_saliency]
ax.bar(FEATURE_NAMES, mean_saliency, yerr=std_saliency, color=colours,
       capsize=4, edgecolor="black", linewidth=0.6)
ax.set_xlabel("Clinical Feature"); ax.set_ylabel("Mean |∂Output / ∂Feature|")
ax.set_title("Quantum Gradient Saliency (Novelty 6)\nMost important feature highlighted in red")
ax.tick_params(axis="x", rotation=40)
plt.tight_layout()
plt.savefig("results/quantum_saliency.png", dpi=150)
plt.close()

# ── 13d. Noise ablation  ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
noise_vals = [r["noise"] for r in ablation_results]
for metric, colour, label in [
    ("f1",    "#457b9d", "F1 Score"),
    ("recall","#e63946", "Recall"),
    ("auc",   "#2a9d8f", "ROC-AUC"),
]:
    ax.plot(noise_vals, [r[metric] for r in ablation_results],
            marker="o", color=colour, label=label)
ax.set_xlabel("Depolarising Noise Level  p")
ax.set_ylabel("Score")
ax.set_title("Novelty 5 — Noise Ablation Study\nModel robustness under NISQ hardware noise")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/noise_ablation.png", dpi=150)
plt.close()

# ── 13e. Per-patient saliency heatmap (first 20 test patients) ───────────
fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(all_saliency[:20], ax=ax,
            xticklabels=FEATURE_NAMES, cmap="YlOrRd",
            linewidths=0.4, linecolor="white")
ax.set_xlabel("Clinical Feature")
ax.set_ylabel("Test Patient Index")
ax.set_title("Per-Patient Quantum Gradient Saliency (first 20 patients)")
plt.tight_layout()
plt.savefig("results/saliency_heatmap.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 14. Final summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL RESULTS — QML-Liver v2")
print("=" * 60)
for k, v in metrics.items():
    print(f"  {k:<22}: {v:.4f}")
print()
print("  Noise Ablation (F1 @ each noise level):")
for r in ablation_results:
    print(f"    p = {r['noise']:.3f}  →  F1 = {r['f1']:.4f}  |  AUC = {r['auc']:.4f}")
print()
print("  Top-3 most salient features (Novelty 6):")
top3 = sorted(zip(FEATURE_NAMES, mean_saliency), key=lambda t: -t[1])[:3]
for rank, (name, sal) in enumerate(top3, 1):
    print(f"    #{rank}  {name:<10}  saliency = {sal:.4f}")
print()
print("  All plots saved to  ./results/")
print("=" * 60)
