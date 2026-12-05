import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Bloom taxonomy labels
labels = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]

# Confusion matrix (rows = actual/source, columns = predicted/target)
cm = np.array([
    [55,  9,  0,  0,  0,  0],
    [ 0, 57,  1,  3,  0,  0],
    [ 0,  0, 47,  0,  2,  0],
    [ 0,  3,  0, 50,  0,  0],
    [ 0,  0,  0,  0, 62,  0],
    [ 0,  0,  7,  0,  1, 54]
])

# Output directory
output_dir = r"C:\Users\tahiy\PycharmProjects\Eduguard\experiments\multitask_bloom_rewrite\results\v3_9\test\qwen15b_multitask_eduguard_v3_9_20261127_test"
os.makedirs(output_dir, exist_ok=True)

# Create figure and axes
fig, ax = plt.subplots(figsize=(9, 7))

# Confusion matrix heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    linewidths=0.5,
    linecolor="white",
    cbar=True,
    annot_kws={"size": 12},
    ax=ax
)

ax.set_xlabel("Predicted Target Level", fontsize=12, labelpad=10)
ax.set_ylabel("Actual Target Level", fontsize=12, labelpad=10)
ax.set_title("Target-Level Confusion Matrix", fontsize=14, pad=15)

plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

fig.tight_layout()

# Save PNG (600 DPI)
fig.savefig(
    os.path.join(output_dir, "rewrite_confusion_matrix.png"),
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

# Save PDF (vector format)
fig.savefig(
    os.path.join(output_dir, "rewrite_confusion_matrix.pdf"),
    format="pdf",
    bbox_inches="tight",
    facecolor="white"
)

# Display AFTER saving
plt.show()

plt.close(fig)

print(f"Saved successfully to: {output_dir}")