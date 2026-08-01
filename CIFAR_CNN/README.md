# CIFAR‑10 Image Classification with a CNN

This project builds a Convolutional Neural Network (CNN) in Keras/TensorFlow to classify images from the CIFAR‑10 dataset.  
The model achieves **~80%+ test accuracy** using data augmentation, batch normalisation, and dropout.

## Architecture
- **Data augmentation** (random flip, rotation, zoom) applied on the fly.
- **3 convolutional blocks**, each consisting of:
  - Conv2D + BatchNormalization
  - Conv2D + BatchNormalization
  - MaxPooling2D
  - Dropout
- **Flatten** + **Dense** (256 units) + Dropout (0.5)
- **Softmax** output layer (10 classes)

Filters: 32 → 64 → 128.  
Total trainable parameters: ~1.1 million.

## Results
- **Final test accuracy**: ~82% (may vary slightly with different runs)
- The confusion matrix shows the most common misclassifications are between **cat/dog** and **automobile/truck** – these pairs share similar visual features.

## How to Run
1. Install the required packages (see `requirements.txt`).
2. Open `cifar10_cnn.ipynb` in Jupyter Notebook / JupyterLab.
3. Run all cells – the data will be downloaded automatically via Keras.
4. The trained model is saved as `models/cifar10_cnn.keras`.

## Dependencies
- TensorFlow 2.x
- NumPy, Matplotlib, Seaborn, Scikit‑learn