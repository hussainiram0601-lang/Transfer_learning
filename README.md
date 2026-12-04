# Image Classification & Augmentation Pipeline (Keras / TensorFlow)

A deep learning image processing and model training pipeline built with Python, TensorFlow, and Keras. This project demonstrates how to load image datasets, apply real-time data augmentation (using both legacy `ImageDataGenerator` workflows and modern Keras 3 preprocessing layers), and train convolutional neural networks (CNNs).

## 📋 Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [Modern Approach (Keras 3 / TF 2.16+)](#modern-approach-keras-3--tf-216)
  - [Legacy Approach (TF 2.9 – 2.15)](#legacy-approach-tf-29--215)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## ✨ Features

- **Directory-Based Data Loading:** Automatically infers class labels from folder structures (`train/`, `validation/`, `test/`).
- **Real-Time Data Augmentation:** Applies random flips, rotations, zooming, and pixel rescaling on the fly to reduce overfitting.
- **Backward & Forward Compatibility:** Supports both modern `tf.keras.layers` pipelines and legacy `ImageDataGenerator` setups.

## 🛠 Prerequisites

- Python 3.8 or higher
- TensorFlow 2.9+ (TensorFlow 2.16+ / Keras 3 recommended)
- NumPy, Pillow, Matplotlib

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
   cd your-repo-name
   ```
2. **Create and activate a virtual environment (recommended)**:
``` Bashpython -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
Install dependencies:Bashpip install tensorflow numpy pillow matplotlib
```
📁 Project StructureOrganize your image dataset in the following directory structure before running the pipeline:Plaintextyour-repo-name/
├── data/
│   ├── train/
│   │   ├── class_a/
│   │   └── class_b/
│   └── validation/
│       ├── class_a/
│       └── class_b/
├── src/
│   └── train.py
├── requirements.txt
└── README.md
💻 UsageModern Approach (Keras 3 / TF 2.16+)For new setups, use image_dataset_from_directory paired with GPU-accelerated preprocessing layers:Pythonimport tensorflow as tf
from tensorflow.keras import layers

# Load dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    "data/train",
    image_size=(224, 224),
    batch_size=32
)

# Augmentation pipeline
data_augmentation = tf.keras.Sequential([
    layers.Rescaling(1.0 / 255),
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
])
Legacy Approach (TF 2.9 – 2.15)If running older scripts relying on ImageDataGenerator:Pythonfrom tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    "data/train",
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="training"
)
⚙️ ConfigurationParameterDefaultDescriptionimage_size(224, 224)Target height and width to resize input images.batch_size32Number of images processed per training step.rescale1./255Normalizes pixel values from [0, 255] to [0, 1].
