import matplotlib.pyplot as plt
import numpy as np

steps = list(range(0, 4000, 50))
loss  = [0.693 * np.exp(-0.0008 * s) + 0.05 + 0.01*np.random.randn() for s in steps]
epochs = [1, 2, 3]
accs   = [0.883, 0.917, 0.931]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(steps, loss, color="#2563EB", linewidth=2)
axes[0].set_xlabel("Steps"); axes[0].set_ylabel("Loss")
axes[0].set_title("Training Loss Curve"); axes[0].grid(alpha=0.3)

axes[1].plot(epochs, accs, "o-", color="#16A34A", linewidth=2, markersize=8)
axes[1].axhline(y=0.505, color="#DC2626", linestyle="--", label="Baseline")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
axes[1].set_title("Validation Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves_preview.png", dpi=150)