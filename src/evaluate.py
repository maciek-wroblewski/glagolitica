import torch
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from model import GlagoliticaCNN
from dataset import get_dataloaders


CLASS_NAMES = [
    "A", "B", "V", "G", "D",
    "E", "ZH", "DZ", "Z", "I",
    "I_PLAIN", "DJERVI", "K", "L", "M",
    "N", "O", "P", "R", "S",
    "T", "U", "F", "H", "OMEGA",
    "SHTA", "TSI", "CHRIVI", "SHA", "YERU",
    "YATI", "YU",
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "glagolitica_model.pth"

    _, _, test_loader = get_dataloaders(batch_size=16)

    model = GlagoliticaCNN(num_classes=32).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    correct = sum(
        p == y for p, y in zip(all_predictions, all_labels)
    )
    accuracy = correct / len(all_labels)

    print(f"\nTest accuracy: {accuracy:.2%}")
    print(f"Correct classifications: {correct}/{len(all_labels)}")

    print("\nClassification report:")
    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(32)),
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(32))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    fig, ax = plt.subplots(figsize=(32, 8))
    display.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()
    show_misclassified(model, test_loader, device)


def show_misclassified(model, test_loader, device):
    model.eval()

    wrong_images = []
    wrong_labels = []
    wrong_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1).cpu()

            for image, label, prediction in zip(images, labels, predictions):
                if label != prediction:
                    wrong_images.append(image)
                    wrong_labels.append(label.item())
                    wrong_predictions.append(prediction.item())

    if not wrong_images:
        print("No incorrect classifications!")
        return

    fig, axes = plt.subplots(
        1, len(wrong_images),
        figsize=(3 * len(wrong_images), 4)
    )

    if len(wrong_images) == 1:
        axes = [axes]

    for ax, image, true_label, prediction in zip(
        axes, wrong_images, wrong_labels, wrong_predictions
    ):
        image = image.squeeze() * 0.5 + 0.5

        ax.imshow(image, cmap="gray")
        ax.set_title(
            f"True: {CLASS_NAMES[true_label]}\n"
            f"Predicted: {CLASS_NAMES[prediction]}"
        )
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
