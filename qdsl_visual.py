# ====================================================
# qdsl_visualizations.py — Plot QDSL Training and Evaluation Results
# ====================================================

import json
import matplotlib.pyplot as plt

# --- Load evaluation metrics ---
with open("results.json") as f:
    res = json.load(f)

precision, recall, f1 = res["precision"], res["recall"], res["f1"]

# --- Load training loss (if available) ---
try:
    with open("training_loss.json") as f:
        train = json.load(f)
    epochs = train["epochs"]
    losses = train["loss"]
except FileNotFoundError:
    epochs, losses = [], []
    print("[WARN] training_loss.json not found — skipping loss plot.")

# --- Figure 1: Training Loss Curve ---
if epochs:
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, losses, marker='o', linewidth=2)
    plt.title("QDSL Joint Training Loss Curve")
    plt.xlabel("Epochs")
    plt.ylabel("Joint Loss (ATSE + ASOE)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

# --- Figure 2: Evaluation Metrics ---
plt.figure(figsize=(5, 4))
metrics = ['Precision', 'Recall', 'F1']
values = [precision, recall, f1]
colors = ['skyblue', 'lightgreen', 'salmon']

plt.bar(metrics, values, color=colors)
plt.ylim(0, 1)
plt.title("QDSL Model Evaluation Metrics")
for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')

plt.xlabel("Metrics")
plt.ylabel("Score")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
