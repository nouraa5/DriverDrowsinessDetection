import cv2
import os
from tensorflow.keras.models import load_model
import numpy as np
from pygame import mixer
import time
import pickle
import matplotlib.pyplot as plt

try:
    with open("training_history1.pkl", "rb") as file:
        history = pickle.load(file)
    
        # Plot Accuracy and Loss
    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Training Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    
    plt.ylabel('Accuracy')
    plt.legend()
    plt.ylim(0, 1)  # Set y-axis limits for accuracy

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.ylim(0, 1)  # Set y-axis limits for accuracy

    plt.tight_layout()
    plt.show()

except FileNotFoundError:
    print("Training history file not found. Please run train_model.py first.")

# Initialize the alarm sound
mixer.init()
sound = mixer.Sound('alarm.wav')

# Load Haar cascades
face = cv2.CascadeClassifier('haarcascade/haarcascade_frontalface_alt.xml')
leye = cv2.CascadeClassifier('haarcascade/haarcascade_lefteye_2splits.xml')
reye = cv2.CascadeClassifier('haarcascade/haarcascade_righteye_2splits.xml')
eyes = cv2.CascadeClassifier('haarcascade/haarcascade_eye.xml')

# Load the trained model
model = load_model('CNN__model_Final.h5')

lbl = ['Closed eyes', 'Open eyes']
font = cv2.FONT_HERSHEY_COMPLEX_SMALL
path = os.getcwd()

# Function to handle drowsiness detection
def detect_drowsiness():
    cap = cv2.VideoCapture(0)  # Initialize video capture from camera
    count = 0
    score = 0
    thicc = 2
    rpred = [99]
    lpred = [99]

    if not cap.isOpened():
        print("Error: Unable to access the camera.")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Unable to read video feed. Exiting...")
                break

            height, width = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
            left_eye = leye.detectMultiScale(gray)
            right_eye = reye.detectMultiScale(gray)

            cv2.rectangle(frame, (0, height - 50), (200, height), (0, 0, 0), thickness=cv2.FILLED)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (150, 150, 150), 1)

            for (x, y, w, h) in right_eye:
                r_eye = frame[y:y + h, x:x + w]
                r_eye = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
                r_eye = cv2.resize(r_eye, (100, 100))
                r_eye = r_eye / 255
                r_eye = r_eye.reshape(100, 100, -1)
                r_eye = np.expand_dims(r_eye, axis=0)
                rpred = (model.predict(r_eye) > 0.5).astype("int32")
                break

            for (x, y, w, h) in left_eye:
                l_eye = frame[y:y + h, x:x + w]
                l_eye = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
                l_eye = cv2.resize(l_eye, (100, 100))
                l_eye = l_eye / 255
                l_eye = l_eye.reshape(100, 100, -1)
                l_eye = np.expand_dims(l_eye, axis=0)
                lpred = (model.predict(l_eye) > 0.5).astype("int32")
                break

            if rpred[0] == 0 and lpred[0] == 0:
                score += 1
                cv2.putText(frame, "Closed", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                score -= 1
                cv2.putText(frame, "Open", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

            score = max(0, score)
            cv2.putText(frame, f"Score: {score}", (100, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

            if score > 10:
                try:
                    sound.play()
                except:
                    pass
                thicc = min(thicc + 2, 16)
                cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), thicc)
            else:
                thicc = max(thicc - 2, 2)

            cv2.imshow('Driver Drowsiness Detection', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):  # Exit on 'q'
                print("Exiting...")
                break

    except KeyboardInterrupt:
        print("Process interrupted by user.")

    finally:
        cap.release()  # Release the video capture object
        cv2.destroyAllWindows()  # Close all OpenCV windows
        print("Resources released. Program terminated.")

# Run detection
detect_drowsiness()