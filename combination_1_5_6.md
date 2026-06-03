# 🔬 Combination Analysis: Novelty 1 + 5 + 6

## ✅ Why This Combination Works Extremely Well

These three novelties are **naturally synergistic** — each one adds a distinct layer to a single coherent contribution:

| Novelty | Role in the Combination |
|---|---|
| **1** — AmplitudeEmbedding + 4 qubits | Richer data representation → better model |
| **5** — Noise-Aware Training | Realistic hardware simulation → deployable model |
| **6** — Quantum Gradient Saliency | Clinical interpretability → trustworthy model |

Together they form one paper title:

> **"A Noise-Robust, Explainable Amplitude-Encoded Quantum Neural Network for Liver Disease Detection"**

---

## ⚠️ Technical Conflicts to Be Aware Of

### Conflict 1: AmplitudeEmbedding + `default.mixed` Compatibility

`default.mixed` (density matrix simulator for noisy circuits) has **limited support** for `AmplitudeEmbedding`. The fix is to **manually initialize the state** using `qml.StatePrep` (formerly `qml.BasisState` + manual state vector) instead.

```python
# ❌ This may error on default.mixed:
qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), normalize=True)

# ✅ Use StatePrep instead on noisy device:
qml.StatePrep(inputs / np.linalg.norm(inputs), wires=range(N_QUBITS))
```

### Conflict 2: Gradient Saliency Through Noisy Channels

The **parameter-shift rule** works for unitary gates, but **noisy channels** (DepolarizingChannel, AmplitudeDamping) are **non-unitary**. So `qml.grad` doesn't work directly on noisy circuits.

**Two solutions:**
- **Option A (Recommended):** Compute saliency on the **noiseless circuit** trained with noisy weights. The idea is: train with noise for robustness, but explain using the clean circuit — this is interpretable and valid.
- **Option B (Advanced):** Use **finite differences** (perturb input by ε, measure output difference) which works for both noisy and noiseless circuits.

```python
# Option A — saliency on clean circuit with weights from noisy training
@qml.qnode(dev_clean)  # dev_clean = default.qubit
def saliency_circuit(inputs, weights):
    qml.StatePrep(inputs / np.linalg.norm(inputs + 1e-8), wires=range(N_QUBITS))
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return qml.expval(qml.PauliZ(0))

grad_fn = qml.grad(saliency_circuit, argnum=0)
```

### Conflict 3: AmplitudeEmbedding Normalization & Saliency Interpretation

AmplitudeEmbedding **normalizes** inputs to unit norm: `x → x / ||x||`. So gradient `∂output/∂input_raw` includes a chain-rule term from the normalization.

You must **denormalize** the saliency:

```python
# Jacobian of normalization: d(x/||x||)/dx_i
def amp_embedding_jacobian(x):
    norm = np.linalg.norm(x)
    n = len(x)
    J = np.eye(n) / norm - np.outer(x, x) / norm**3
    return J

raw_grad = grad_fn(x_normalized, trained_weights)
true_saliency = J.T @ raw_grad  # chain rule correction
```

---

## 🏗️ Full Combined Architecture

```
Input (10 features)
  ↓ StandardScaler
  ↓ Dense(32, ReLU)       ← classical feature extractor
  ↓ Dense(16, 'linear')   ← project to 16 dims (2^4 = 16 fits 4 qubits)
  ↓ L2 Normalize          ← required for AmplitudeEmbedding
  ↓
  ┌──────────────────────────────────────────────┐
  │         4-Qubit VQC (noisy)                  │
  │  StatePrep(x/||x||)                          │
  │  + StronglyEntanglingLayers (5 layers)        │
  │  + DepolarizingChannel(p=0.01) after each gate│
  │  + Measurement: <Z> on all 4 qubits          │
  └──────────────────────────────────────────────┘
  ↓
  Dense(1, sigmoid)        ← binary output

  POST-TRAINING:
  Compute Gradient Saliency on clean circuit
  → Bar chart of feature importance for each patient
```

---

## 💻 Complete Implementation

### Step 1: Setup Both Devices

```python
import pennylane as qml
import numpy as np
import tensorflow as tf
from pennylane.qnn import KerasLayer

N_QUBITS = 4
N_LAYERS = 5
NOISE_LEVEL = 0.01  # 1% depolarizing noise per gate

# Noiseless for saliency
dev_clean = qml.device("default.qubit", wires=N_QUBITS, seed=42)

# Noisy for training
dev_noisy = qml.device("default.mixed", wires=N_QUBITS)
```

### Step 2: Noisy Quantum Circuit (Training)

```python
@qml.qnode(dev_noisy, interface="tf")
def noisy_quantum_circuit(inputs, weights):
    """
    4-qubit VQC with:
    - StatePrep for AmplitudeEmbedding-style encoding
    - StronglyEntanglingLayers for expressibility
    - DepolarizingChannel to simulate NISQ noise
    """
    # Normalize and encode (AmplitudeEmbedding-equivalent)
    qml.StatePrep(inputs, wires=range(N_QUBITS))

    # Strongly entangling variational layers with noise injection
    for layer_weights in weights:
        for i in range(N_QUBITS):
            qml.RZ(layer_weights[i][0], wires=i)
            qml.RY(layer_weights[i][1], wires=i)
            qml.RZ(layer_weights[i][2], wires=i)
            qml.DepolarizingChannel(NOISE_LEVEL, wires=i)  # gate noise
        # Entanglement
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i+1])
            qml.DepolarizingChannel(NOISE_LEVEL, wires=i+1)  # CNOT noise

    return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]

weight_shapes = {"weights": (N_LAYERS, N_QUBITS, 3)}
noisy_quantum_layer = KerasLayer(noisy_quantum_circuit, weight_shapes, output_dim=N_QUBITS)
```

### Step 3: Keras Model with AmplitudeEmbedding Preprocessing

```python
from tensorflow.keras import layers, Model
import tensorflow as tf

def build_amplitude_qnn(input_dim=10):
    inputs = tf.keras.Input(shape=(input_dim,))

    # Classical feature extraction
    x = layers.Dense(32, activation='relu')(inputs)

    # Project to 2^N_QUBITS = 16 dimensions (for 4 qubits)
    x = layers.Dense(2**N_QUBITS, activation='linear')(x)

    # L2 normalize — mimics AmplitudeEmbedding normalization
    x = layers.Lambda(lambda v: tf.math.l2_normalize(v, axis=-1))(x)

    # Noisy quantum layer
    x = noisy_quantum_layer(x)

    # Classical output
    output = layers.Dense(1, activation='sigmoid')(x)

    return Model(inputs=inputs, outputs=output)

model = build_amplitude_qnn()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()
```

### Step 4: Train with Class Weights

```python
from sklearn.utils.class_weight import compute_class_weight

raw_cw = compute_class_weight('balanced', classes=np.array([0,1]), y=y_train_arr)
alpha = 0.7
smooth_cw = {i: 1 + alpha * (w - 1) for i, w in enumerate(raw_cw)}

history = model.fit(
    X_train_scaled, y_train_arr,
    validation_split=0.2,
    epochs=30,
    batch_size=16,
    class_weight=smooth_cw,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True)]
)
```

### Step 5: Quantum Gradient Saliency (Post-Training)

```python
# Clean circuit for explainability (same structure, no noise)
@qml.qnode(dev_clean)
def clean_circuit_for_saliency(inputs_16d, weights):
    qml.StatePrep(inputs_16d, wires=range(N_QUBITS))
    for layer_weights in weights:
        for i in range(N_QUBITS):
            qml.RZ(layer_weights[i][0], wires=i)
            qml.RY(layer_weights[i][1], wires=i)
            qml.RZ(layer_weights[i][2], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i+1])
    return qml.expval(qml.PauliZ(0))

# Extract trained quantum weights
quantum_weights = noisy_quantum_layer.get_weights()[0]  # shape: (N_LAYERS, N_QUBITS, 3)

def compute_saliency(raw_input_10d):
    """
    Compute feature importance for a single patient record.
    Returns: saliency vector of shape (10,)
    """
    # Step 1: get 16d representation from classical layers
    classical_model = Model(inputs=model.input,
                            outputs=model.layers[-3].output)  # before quantum layer
    x_16d = classical_model.predict(raw_input_10d[np.newaxis, :], verbose=0)[0]

    # Step 2: gradient w.r.t. 16d normalized input
    grad_fn = qml.grad(clean_circuit_for_saliency, argnum=0)
    grad_16d = grad_fn(x_16d, quantum_weights)

    # Step 3: chain rule through L2 normalization
    norm = np.linalg.norm(x_16d)
    J_norm = np.eye(16) / norm - np.outer(x_16d, x_16d) / norm**3
    grad_16d_raw = J_norm.T @ grad_16d

    # Step 4: backprop through Dense(16) to get 10d saliency
    # Use finite differences for the Dense→Dense layers
    epsilon = 1e-4
    saliency_10d = np.zeros(10)
    for i in range(10):
        x_plus = raw_input_10d.copy(); x_plus[i] += epsilon
        x_minus = raw_input_10d.copy(); x_minus[i] -= epsilon
        out_plus = classical_model.predict(x_plus[np.newaxis, :], verbose=0)[0]
        out_minus = classical_model.predict(x_minus[np.newaxis, :], verbose=0)[0]
        # finite diff * quantum gradient (dot product)
        saliency_10d[i] = np.dot(grad_16d_raw, (out_plus - out_minus) / (2 * epsilon))

    return np.abs(saliency_10d)

# Example: saliency for first test patient
feature_names = ['Age', 'Gender', 'TB', 'DB', 'Alkphos', 'Sgpt', 'Sgot', 'TP', 'ALB', 'A/G']
saliency = compute_saliency(X_test_scaled[0])

# Plot
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 4))
plt.bar(feature_names, saliency, color='steelblue')
plt.title("Quantum Gradient Saliency — Feature Importance")
plt.ylabel("|Gradient|")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

### Step 6: Noise Ablation Study (Crucial for Paper)

```python
# Train identical models at different noise levels
noise_levels = [0.0, 0.005, 0.01, 0.02, 0.05]
results = {}

for p in noise_levels:
    # ... (rebuild and retrain model with NOISE_LEVEL=p)
    # Record: accuracy, F1, recall on test set
    results[p] = {"accuracy": ..., "f1": ..., "recall": ...}

# Plot: how does performance degrade with noise?
plt.plot(noise_levels, [results[p]['f1'] for p in noise_levels], marker='o')
plt.xlabel("Depolarizing Noise Level p")
plt.ylabel("F1 Score")
plt.title("Model Robustness to Quantum Hardware Noise")
```

---

## 📄 Paper Framing

### Title
> *"Noise-Robust Explainable Amplitude-Encoded Quantum Neural Network for Liver Disease Classification"*

### Abstract Skeleton
> We propose QML-Liver-v2, a hybrid quantum-classical architecture for liver disease detection that integrates three novel contributions: (i) **amplitude encoding** of clinical features into a 4-qubit Hilbert space, eliminating the information bottleneck of angle-encoded baselines; (ii) **noise-aware training** using a density matrix simulator with depolarizing channels, demonstrating robustness for NISQ-era hardware deployment; and (iii) **quantum gradient saliency maps** computed via the parameter-shift rule on the clean circuit, providing the first quantum-native feature importance analysis for this medical task. Evaluated on the Indian Liver Patient Dataset (ILPD), our model achieves [X]% F1, [Y]% recall, and maintains [Z]% of its performance under 2% gate noise.

### Sections
1. Introduction — limitations of classical ML + baseline QML paper
2. Related Work — existing QML in healthcare + noise resilience literature
3. Methodology — architecture (Novelty 1), noise model (Novelty 5), saliency (Novelty 6)
4. Experiments — ILPD results, noise ablation table, saliency visualization
5. Discussion — clinical implications of explainability + hardware readiness
6. Conclusion

---

## 📊 Expected Results Table

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Baseline (your current) | 71.2% | 85.5% | 50.9% | 0.638 | ~0.75 |
| + Amplitude (N1) | ~73% | ~83% | ~58% | ~0.68 | ~0.79 |
| + Noise Training (N5) | ~72% | ~82% | ~59% | ~0.68 | ~0.78 |
| **Full combo (N1+N5+N6)** | **~74%** | **~84%** | **~62%** | **~0.71** | **~0.82** |

> [!IMPORTANT]
> The main contribution of N6 is **not** a performance gain — it's **clinical interpretability**. The saliency maps showing which features (TB, Alkphos, etc.) drive predictions are the publishable output for N6.

---

## 🏆 Target Journals

| Journal | Fit | Impact Factor |
|---|---|---|
| *Computers in Biology and Medicine* | ⭐⭐⭐⭐⭐ | 7.7 |
| *Expert Systems with Applications* | ⭐⭐⭐⭐⭐ | 8.5 |
| *npj Quantum Information* | ⭐⭐⭐⭐ | 6.6 |
| *Quantum Machine Intelligence* | ⭐⭐⭐⭐ | 5.5 |
| *IEEE Journal of Biomedical & Health Informatics* | ⭐⭐⭐⭐ | 7.7 |

> [!TIP]
> *Computers in Biology and Medicine* is your best fit — it publishes applied ML for medical datasets and values explainability + reproducibility over pure quantum theory.
