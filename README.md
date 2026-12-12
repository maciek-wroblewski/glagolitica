<p align="center">
  <img src="frontend/public/logo.png" alt="Glagolitica logo" width="110">
</p>

<h1 align="center">GLAGOLITICA</h1>

<p align="center">
  <strong>Handwritten Angular Glagolitic Character Recognition</strong>
</p>

<p align="center">
  A neural network application for recognizing handwritten characters from the Angular Glagolitic alphabet and predicting their Latin counterparts.
</p>

------------------------------------------------------------------------

## Overview

Glagolitica is a character recognition project developed as part of a university course on Artificial Intelligence Methods.

The application uses a Convolutional Neural Network (CNN) trained from scratch to classify handwritten symbols belonging to a 32-character Angular Glagolitic alphabet.

Unlike projects based on established datasets such as MNIST, Glagolitica uses a custom dataset collected specifically for this project. The samples were created manually using a dedicated data collection tool.

The project combines image processing, machine learning and a web interface into a single recognition system.

## Features

-   Recognition of 32 Angular Glagolitic characters.
-   Custom handwritten dataset collected specifically for the project.
-   Image preprocessing and data augmentation.
-   CNN model implemented using PyTorch.
-   Prediction confidence and class probability distribution.
-   Interactive drawing canvas.
-   REST API built with FastAPI.
-   React and TypeScript frontend.

## Application

The interface allows users to draw a character directly on the canvas and submit it for recognition.

The result panel displays the predicted Latin character, its Unicode reference glyph and the probability distribution across all supported classes.

The application also includes a short introduction to the Angular Glagolitic script and its Unicode references.

## Model and Dataset

The recognition model is a custom CNN implemented in PyTorch.

Its architecture consists of three convolutional blocks, each containing:

-   Convolutional layer
-   Batch normalization
-   ReLU activation
-   Max pooling

The classifier uses adaptive average pooling, dropout and a fully connected output layer.

| Parameter | Value |
|---|---|
| Architecture | Custom CNN |
| Framework | PyTorch |
| Input size | 64 × 64 pixels |
| Input channels | 1 (grayscale) |
| Number of classes | 32 |
| Original samples | 1,280 |
| Samples per class | 40 |
| Optimizer | Adam |
| Loss function | Cross-Entropy Loss |

The dataset consists of manually drawn samples. Image preprocessing includes grayscale conversion, cropping, padding and resizing. Data augmentation is applied during training to improve robustness to variations in handwriting.

### Evaluation

In the latest recorded experiment, the model achieved:

| Metric | Result |
|---|---:|
| Test accuracy | 97.92% |
| Correct predictions | 188 / 192 |

These results come from a small, custom dataset and should be treated as experimental rather than as a measure of general performance on arbitrary handwriting.

All original samples were collected from a single author, which limits the model's ability to generalize to different handwriting styles.

## Tech Stack

| Component | Technology |
|---|---|
| Machine Learning | Python, PyTorch |
| Image Processing | Pillow, NumPy |
| Model Evaluation | Scikit-learn, Matplotlib |
| Backend | FastAPI |
| Frontend | React, TypeScript |
| Styling | Tailwind CSS |
| Development Tools | Git, Vite |

## Project Structure

``` text
glagolitica/
├── models/
│   └── glagolitica_model.pth
├── src/
|   ├── collect_data.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── model.py
│   ├── predict.py
│   ├── test_dataset.py
|   ├── test_model.py
|   ├── train.py
│   └── visualize_dataset.py
├── backend/
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── public/
│   └── src/
├── .gitignore
└── README.md
```

## Getting Started

### Requirements

-   Python 3.10 or newer
-   Node.js and npm
-   PyTorch
-   Git

### 1. Clone the repository

``` bash
git clone https://github.com/maciek-wroblewski/glagolitica.git
cd glagolitica
```

### 2. Set up the Python environment

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 3. Start the backend

From the project root directory:

``` powershell
uvicorn backend.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 4. Start the frontend

Open another terminal:

``` bash
cd frontend
npm install
npm run dev
```

The application will be available at:

`http://localhost:5173`

Make sure the trained model file is available at
`models/glagolitica_model.pth` before starting the backend.

## Limitations

-   The model recognizes only the 32 character classes included in its
    training dataset.
-   Recognition is designed specifically for the Angular Glagolitic
    variant.
-   Rounded Glagolitic characters are not currently supported.
-   The dataset is relatively small and was collected from a single
    author.
-   Performance on handwriting from other people has not yet been
    independently evaluated.

## Future Improvements

Potential future improvements include collecting more samples from different contributors, improving generalization across handwriting styles, recognizing complete words and sentences, and decoding Glagolitic inscriptions from photographs.
