# Blood Cancer (Leukemia & Myeloma) Classification

This repository contains a Machine Learning project developed to classify microscopic blood cell images into two types of blood cancer/leukemia: Acute Lymphoblastic Leukemia (ALL) and Multiple Myeloma (MM). It compares a custom Convolutional Neural Network (CNN) built from scratch against a Transfer Learning model using the ResNet50 architecture.

## Overview

Leukemia and Myeloma are two severe forms of blood cancer. Automated microscopic analysis helps in the rapid and early screening of these diseases. This project implements and compares two deep learning approaches:
* **Custom CNN**: A baseline convolutional neural network trained entirely from scratch.
* **ResNet50 Transfer Learning**: A model leveraging features learned on ImageNet with a custom classification head.

The ResNet50 model achieves a high classification accuracy of **97.5%**, significantly outperforming the custom baseline model.

## Dataset Structure

The dataset contains blood cell microscopic images split into training and testing folders. Due to the dataset size (~2.96 GB of uncompressed high-resolution BMP files), it is excluded from Git tracking via `.gitignore`.

The directory layout is structured as follows:
* `TRAINING/`
  * `ALL/`: Microscopic images of Acute Lymphoblastic Leukemia cells.
  * `MM/`: Microscopic images of Multiple Myeloma cells.
* `TESTING/`
  * `ALL/`: Microscopic images for testing.
  * `MM/`: Microscopic images for testing.

## Model Architectures

**1. Custom CNN Model**
* **Data Augmentation**: Random horizontal flip, random rotation (10%), and random zoom (10%) to prevent overfitting.
* **Normalization**: Rescaling layer dividing input pixel values by 255.
* **Feature Extractor**: Three convolutional blocks with ReLU activation and MaxPooling (32 filters -> 64 filters -> 128 filters).
* **Classifier Head**: Dense layer with 128 neurons (ReLU), a Dropout layer (rate = 0.5) for regularization, and a final Sigmoid dense layer for binary output.

**2. ResNet50 Transfer Learning Model**
* **Data Augmentation**: Same random flip, rotation, and zoom layers.
* **Preprocessing**: Uses ResNet50's default image preprocessing function.
* **Feature Extractor**: Frozen ResNet50 base pretrained on ImageNet (weights are not updated during training).
* **Classifier Head**: Global Average Pooling 2D layer, Dense layer with 128 neurons (ReLU), a Dropout layer (0.5), and a final Sigmoid dense layer.

## Training Details

Both models were trained using the following parameters:
* **Image dimensions**: 224 x 224 pixels
* **Batch size**: 32
* **Epochs**: 20
* **Loss function**: Binary Crossentropy (ideal for two-class outputs)
* **Optimization**: Adam optimizer (Custom CNN uses default rate, ResNet50 uses a fine-tuned learning rate of 0.0001)

## Evaluation & Performance Comparison

Based on evaluation of the test set (40 images: 19 ALL, 21 MM), the transfer learning approach shows a massive improvement in performance.

**Custom CNN (Scratch Baseline)**
* **Final Training Accuracy**: ~88.2%
* **Test Accuracy**: ~53.0%
* **Test Loss**: 4.78
* **Analysis**: Shows significant overfitting. The model performs well on the training data but fails to generalize to test data.
* **Class Performance**:
  * ALL: 0.50 Precision, 0.84 Recall
  * MM: 0.62 Precision, 0.24 Recall

**ResNet50 Transfer Learning Model**
* **Final Training Accuracy**: 100.0%
* **Test Accuracy**: **97.5%**
* **Test Loss**: 0.087
* **Analysis**: Demonstrates excellent generalization and robustness. The pre-trained features from ImageNet transfer exceptionally well to medical blood cell imaging.
* **Class Performance**:
  * ALL: 1.00 Precision, 0.95 Recall
  * MM: 0.95 Precision, 1.00 Recall

## Visualizations

### Custom CNN Baseline Results

**Training History (Accuracy & Loss)**
![Custom CNN Training History](Custom_CNN_Model_training_history.png)

**Confusion Matrix**
![Custom CNN Confusion Matrix](Custom_CNN_Model_confusion_matrix.png)

---

### ResNet50 Transfer Learning Results

**Training History (Accuracy & Loss)**
![ResNet50 Training History](ResNet50_Transfer_Model_training_history.png)

**Confusion Matrix**
![ResNet50 Confusion Matrix](ResNet50_Transfer_Model_confusion_matrix.png)

## How to Run

1. **Install Dependencies**:
   Ensure you have Python installed, then install the required packages:
   ```bash
   pip install tensorflow matplotlib seaborn scikit-learn numpy
   ```

2. **Organize the Dataset**:
   Place your `TRAINING` and `TESTING` image folders in the same directory as the script.

3. **Train and Evaluate**:
   Run the main script to train both models, plot their learning curves, and save their confusion matrices:
   ```bash
   python train_leukemia_models.py
   ```
