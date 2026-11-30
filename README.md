# Parkinson's Disease Detection (Image Classification)

An AIML course project that classifies hand-drawn spiral and wave images as **healthy** or **parkinson**, and compares three deep learning models.

> This is a learning project, not a medical device. Clinical diagnosis requires a qualified neurologist.

## Dataset

- Source: [Parkinson Disease detection](https://universe.roboflow.com/gokul-vscgs/parkinson-disease-detection) by Gokul, Roboflow Universe (Public Domain)
- Task: binary image classification (`healthy`, `parkinson`)
- 204 images in total, exported in Roboflow's **Folder Structure** format
- Split: train 143 (71 healthy, 72 parkinson), valid 41 (21 healthy, 20 parkinson), test 20 (10 + 10)
- The images are hand-drawn spirals and waves of different sizes (about 253 to 512 px wide).

## Project pipeline

1. **Load** the dataset with the Roboflow API.
2. **Explore** class balance, image sizes and channels, a sample grid and pixel intensity histograms.
3. **Clean** corrupt files, and check for duplicate images across splits (data leakage).
4. **Preprocess** by resizing to 224x224 and batching (16 images per batch).
5. **Augment** the training split only: horizontal flip, small rotation (10 degrees), zoom, translation, brightness and contrast. Validation and test data are never augmented.
6. **Train** three models (below).
7. **Evaluate** every model on the same test set and compare.
8. **Analyse errors** by looking at misclassified test images.

## Models

| Model | Description |
|---|---|
| CNN from scratch | 3 Conv blocks (32, 64, 128 filters) with BatchNorm and MaxPool, then Dropout 0.5, Dense 64 and a sigmoid output |
| VGG16 | ImageNet weights, two-phase transfer learning |
| ResNet50 | ImageNet weights, two-phase transfer learning |

Transfer learning phases: (1) freeze the base and train only the new head with Adam 1e-3; (2) unfreeze the last 20 layers (BatchNorm layers stay frozen) and fine-tune with Adam 1e-5.
Callbacks: EarlyStopping, ReduceLROnPlateau and ModelCheckpoint, all monitoring validation loss.

## Results (test set, 20 images)

| Model | Accuracy | Precision | Recall | F1 | Specificity | AUC |
|---|---|---|---|---|---|---|
| CNN from scratch | 0.550 | 0.538 | 0.700 | 0.609 | 0.400 | 0.460 |
| VGG16 | **0.750** | 0.778 | 0.700 | **0.737** | 0.800 | **0.900** |
| ResNet50 | 0.650 | 0.714 | 0.500 | 0.588 | 0.800 | 0.870 |

**Best model: VGG16** (selected by F1), with a recall of 0.70 for the parkinson class.

## Key findings

- Pretrained models (VGG16, ResNet50) clearly beat the CNN trained from scratch. With only 143 training images, the scratch CNN performs close to chance (AUC 0.46).
- In screening, **recall matters most**, because missing a real case costs more than a false alarm.
- VGG16 gives the best balance of accuracy, F1 and AUC.

## Limitations

- Only 204 images in total, and a **20-image test set**, so one wrong prediction changes accuracy by 5%. Results should be read with caution (cross-validation would be better).
- Images were resized to 224x224, which may slightly stretch the drawings.
- The dataset has no published description, so how the labels were made is unconfirmed.
- Results may not generalise to new patients or different drawing conditions.

## How to run

1. Open `Parkinsons_Disease_Detection.ipynb` in Google Colab.
2. Fork the dataset on Roboflow Universe and create a version, then export it in **Folder Structure** format.
3. Put your own Roboflow API key in the first cell (`api_key="YOUR_API_KEY"`). Never commit a real key.
4. Run all cells (Runtime, then Run all).

## Tech

Python, TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib, Pillow, Roboflow, Google Colab.

## Reference

Gokul, "Parkinson Disease detection Dataset", Roboflow Universe, 2024.
https://universe.roboflow.com/gokul-vscgs/parkinson-disease-detection
