# Glove Detection
## The problem
You are building a safety compliance system that checks whether workers are wearing gloves. This will be deployed on video streams or snapshots from factory cameras.

Your task is to detect:

- gloved_hand
- bare_hand

## Overview
Detect if a person is wearing gloves on their hands from an image using CNN. It detects two classes: bare_hand and gloved_hand. This project does not use any pretrained model as base, it has been trained from scratch. It achieves a _94.8% training accuracy and 95.6% validation accuracy.__

## Dataset
It uses datasets from two sources.
Kaggle: https://www.kaggle.com/datasets/yashdev01/gloves-and-bare-hands-datasets, and
Roboflow: https://universe.roboflow.com/moksha-me3nv/gloves-and-bare-hands-detection-pxk9g
The data was combined and reorganized, some manually, some with a python script.

It has two categories: `bare_hand` and `gloved_hand`.
The training set contains 1,474 bare handed images (`bare_hand`) and 1,159 images of hands in gloves (`gloved_hand`).

## Model Used
A custom CNN, since CNN's generally work great with images.This particular model has one `data_augmentation` layer, 3 sets of `Conv2D` and `MaxPooling` layers, one `Flatten` layer, then two `Dense` layer sandwiching a `Dropout` layer. It has 11,169,218 parameters and 'weighs' 42.61 MB. It has been trained for 20 epochs and achieves a 0.95 F1 score. Further details are in the notebook.
It has been saved and attached as 'hand_classifier.keras'

## Preprocessing and Training
- The images are converted to keras datasets using `keras.utils.image_dataset_from_directory` and train/validation split.
- Resized to 224x224.
- Flipped, rotated, zoomed, contrast varied in the `data_augmentation` layer.
- Model compiled using `adam` optimizer. Used `sigmoid` as final layer's activation function and `binary_crossentropy` as loss function.
- Trained on a laptop RTX 4060.
- For the detection script, the images are resized to 224x224 and converted to RGB as well.
- Output is stored in './outputs' and detection.json is in './logs' as expected.

## What worked well
- Obtained a well balanced cleanly defined dataset.
- Obtained _another_ well balanced cleanly defined dataset so I could combine them fairly easily.
- Importing it to keras was easy and straightforward.
- Batch training with augmentation improved generalization.

## What didn't work so well
- The initially obtained dataset was small.
- Adjusting the augmentation and model layers to achieve high accuracy was a challenge. It either underfit or overfit.
- Detection script had errors. Double rescaling caused all predictions to collapse to one class.  
- Multiprocessing with TensorFlow GPU inference led to CUDA context errors — solved by switching to batch inference.

## How to run
Check out the notebook.
Have tensorflow and numpy installed.
Run 'detection_script.py'.
Run with CLI arguments as you wish. By default, it will search for input images in 'test_images' folder in the same location as the script, and expect the 'hand_classifier.keras' to be there too.
`--input, default="./test_images", help="Input folder with .jpg images"`
`--output, default="./output", help="Output folder for annotated images"`
`--logs, default="./logs", help="Logs folder for JSON detections"`
`--model, default="./hand_classifier.keras", help="Path to trained Keras model (.h5 or SavedModel or .keras)"`
`--classes, default="bare_hand, gloved_hand", help="Comma-separated class names"`
`--confidence, type=float, default=0.5, help="Confidence threshold"`

Example:
```bash
python detect.py \
  --input ./test_images \
  --output ./output \
  --confidence 0.7
```
## Future improvements
- The boxes to detect multiple hands.
- Video processing.
- Hyperparameter tuning to improve the model further.
- Deployment.
