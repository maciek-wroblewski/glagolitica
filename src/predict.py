import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image

from model import GlagoliticaCNN
from dataset import preprocess_image, test_transform


CLASS_NAMES = [
    "A", "B", "V", "G", "D",
    "E", "ZH", "DZ", "Z", "I",
    "I_PLAIN", "DJERVI", "K", "L", "M",
    "N", "O", "P", "R", "S",
    "T", "U", "F", "H", "OMEGA",
    "SHTA", "TSI", "CHRIVI", "SHA", "YERU",
    "YATI", "YU",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "glagolitica_model.pth"


class GlagoliticaPredictor:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = GlagoliticaCNN(num_classes=32).to(self.device)

        self.model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.eval()

    def predict(self, image):
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        image = preprocess_image(image)

        tensor = test_transform(image)
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_class = probabilities.max(dim=1)

        return {
            "class": CLASS_NAMES[predicted_class.item()],
            "confidence": confidence.item(),
            "probabilities": {
                name: probabilities[0][i].item()
                for i, name in enumerate(CLASS_NAMES)
            }
        }


if __name__ == "__main__":
    predictor = GlagoliticaPredictor()

    image_path = PROJECT_ROOT / "data" / "raw" / "0_A" / "sample_001.png"

    result = predictor.predict(image_path)

    print(f"Recognized symbol: {result['class']}")
    print(f"Confidence: {result['confidence']:.2%}")

    print("\nOther probable symbols:")

    for name, probability in sorted(
        result["probabilities"].items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{name}: {probability:.2%}")
