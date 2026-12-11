import matplotlib.pyplot as plt

from dataset import get_dataloaders

train_loader, val_loader, test_loader = get_dataloaders()

images, labels = next(iter(train_loader))

print("\nBatch shape:", images.shape)
print("Labels:", labels.tolist())

fig, axes = plt.subplots(4, 4, figsize=(8, 8))

for i, ax in enumerate(axes.flat):

    image = images[i].squeeze() * 0.5 + 0.5

    ax.imshow(image, cmap="gray")
    ax.set_title(f"Class: {labels[i].item()}")
    ax.axis("off")

plt.tight_layout()
plt.show()
