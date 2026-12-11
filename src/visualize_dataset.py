import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

classes = sorted(DATA_DIR.iterdir())

fig, axes = plt.subplots(
    len(classes),
    15,
    figsize=(18, 12)
)

for row, folder in enumerate(classes):

    images = sorted(folder.glob("*.png"))

    for col in range(15):

        ax = axes[row, col]

        if col < len(images):
            image = Image.open(images[col]).convert("L")
            ax.imshow(image, cmap="gray")

        ax.axis("off")

    axes[row, 0].set_ylabel(
        folder.name,
        rotation=0,
        labelpad=35,
        fontsize=10
    )

plt.suptitle("Dataset Overview")
plt.tight_layout()
plt.savefig(
    PROJECT_ROOT / "dataset_preview.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
