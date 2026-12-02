# HelmNet: Safety Helmet Detection with Computer Vision

An image classification model that detects whether a worker is wearing a safety helmet, comparing a convolutional neural network built from scratch against three transfer-learning models based on VGG-16.

Academic project from the Postgraduate Program in Artificial Intelligence and Machine Learning, University of Texas at Austin (McCombs School of Business).

## The problem

On construction sites and in industrial plants, helmet compliance is usually checked by people, which is slow and inconsistent across large operations. An automated classifier could flag non-compliance from camera images and let safety teams focus on the cases that need attention.

## Data

- 631 colour images of 200 x 200 pixels
- Two balanced classes: 311 with helmet and 320 without helmet
- Varied environments, lighting, angles and worker activities
- Split 80 / 10 / 10 into training (504), validation (63) and test (64) sets, stratified by class

The dataset was provided by the program and is not included in this repository.

## Approach

1. **Exploration:** sample images from each class and a class balance check.
2. **Preprocessing:** pixel values scaled to the 0 to 1 range.
3. **Modelling:** four models of increasing complexity, each trained for 10 epochs.

| Model | Description |
|---|---|
| 1. Simple CNN | Convolution and pooling layers trained from scratch |
| 2. VGG-16 base | Pre-trained ImageNet features, frozen, with one dense output layer |
| 3. VGG-16 + FFNN | Frozen VGG-16 features with a feed-forward classification head |
| 4. VGG-16 + FFNN + augmentation | Model 3 trained with rotation, shift, shear and zoom augmentation |

Models were compared on accuracy, recall, precision and F1 score.

## Results

All four models reached 1.0 on accuracy, recall, precision and F1 on both the training and validation sets.

The simple CNN was selected as the final model because it matched the transfer-learning models with a much smaller network. On the held-out test set of 64 images it also scored 1.0 on accuracy, recall, precision and F1.

## Limitations

- A perfect score on 63 validation images shows the two classes are easy to separate in this dataset. It does not show how the model would perform on real site footage.
- The dataset is small, so results could change with different images, cameras or conditions such as occlusion, distance and other headwear.
- Before any real use, the model would need testing on a larger, independent set of images from the target sites.

## How to run

1. Open `HelmNet_Project.ipynb` in Google Colab with a GPU runtime.
2. Provide the image array and labels file and update the two file paths in the data loading cell.
3. Run the cells in order.

## Tech stack

Python, TensorFlow and Keras, OpenCV, scikit-learn, NumPy, pandas, Matplotlib, seaborn
