# Sign Language Recognition

A webcam-based system that recognizes hand signs in real time. It uses MediaPipe to detect 21 hand landmarks per frame, then a Random Forest classifier to predict the sign.

## Files

- collect.py: records hand landmark data for one sign from the webcam and saves it to data.csv
- train.py: trains the classifier on data.csv, prints accuracy and a confusion matrix, and saves sign_model.pkl
- predict.py: runs the webcam and shows the predicted sign on screen
- data.csv: collected training samples

## Requirements

- 64-bit Python 3.11
- A webcam

Install the packages:

    python -m pip install opencv-python mediapipe scikit-learn pandas joblib

## How to run

1. Collect samples for each sign (for example A, B, C):

       python collect.py A
       python collect.py B
       python collect.py C

2. Train the model:

       python train.py

3. Start real-time recognition (press q to quit):

       python predict.py

## Tips

- Collect samples under the same lighting and background you'll use in the demo.
- If two signs are often confused, collect more samples for those signs and retrain.
