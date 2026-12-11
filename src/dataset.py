import random
from pathlib import Path

import torch
from PIL import Image, ImageOps

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

IMAGE_SIZE = 64
RANDOM_SEED = 42
BATCH_SIZE = 16


def preprocess_image(image):
    image = image.convert("L")

    inverted = ImageOps.invert(image)
    bbox = inverted.getbbox()

    if bbox is None:
        raise ValueError("Empty image!")

    image = image.crop(bbox)

    width, height = image.size
    side = max(width, height)

    padding = int(side * 0.2)
    side += padding * 2

    canvas = Image.new("L", (side, side), 255)

    x = (side - width) // 2
    y = (side - height) // 2

    canvas.paste(image, (x, y))

    image = canvas.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    return image


class GlagoliticaDataset(Dataset):

    def __init__(self, samples, transform=None):

        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path)

        image = preprocess_image(image)

        if self.transform:
            image = self.transform(image)

        return image, label

train_transform = transforms.Compose([

    transforms.RandomAffine(
        degrees=7,
        translate=(0.05, 0.05),
        scale=(0.9, 1.1),
        shear=3,
        fill=255
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        (0.5,),
        (0.5,)
    )
])


test_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        (0.5,),
        (0.5,)
    )
])


def load_samples():

    samples = []
    rng = random.Random(RANDOM_SEED)

    class_folders = sorted(
        [
            folder
            for folder in DATA_DIR.iterdir()
            if folder.is_dir()
        ],
        key=lambda folder: int(folder.name.split("_")[0])
    )

    for folder in class_folders:

        class_id = int(folder.name.split("_")[0])

        images = sorted(folder.glob("*.png"))

        if len(images) < 3:
            raise ValueError(
                f"Not enough samples in {folder.name}"
            )

        images = list(images)
        rng.shuffle(images)

        train_count = int(len(images) * 0.70)
        val_count = int(len(images) * 0.15)

        train_images = images[:train_count]

        val_images = images[
            train_count:train_count + val_count
        ]

        test_images = images[
            train_count + val_count:
        ]

        samples.append({
            "train": [
                (path, class_id) for path in train_images
            ],
            "val": [
                (path, class_id) for path in val_images
            ],
            "test": [
                (path, class_id) for path in test_images
            ]
        })

    train_samples = [
        item for group in samples for item in group["train"]
    ]

    val_samples = [
        item for group in samples for item in group["val"]
    ]

    test_samples = [
        item for group in samples for item in group["test"]
    ]

    return train_samples, val_samples, test_samples


def get_dataloaders(batch_size=BATCH_SIZE):

    train_samples, val_samples, test_samples = load_samples()

    train_dataset = GlagoliticaDataset(
        train_samples,
        transform=train_transform
    )

    val_dataset = GlagoliticaDataset(
        val_samples,
        transform=test_transform
    )

    test_dataset = GlagoliticaDataset(
        test_samples,
        transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    print("Dataset loaded successfully!")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    return train_loader, val_loader, test_loader
