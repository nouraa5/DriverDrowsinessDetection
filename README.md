# Driver Drowsiness Detection using Deep Learning  

## Overview  
This project is a deep learning-based driver drowsiness detection system using OpenCV and TensorFlow. The model is trained on a dataset from Kaggle to classify drowsy and non-drowsy states. The system can detect drowsiness in real-time using a webcam.  

## Dataset  
The dataset used for training is sourced from Kaggle. You can find it at the following link:  
[MRL Eye Dataset](https://www.kaggle.com/datasets/tauilabdelilah/mrl-eye-dataset)  

## Project Files  
- **train_model.py**: This script trains the model and saves:  
  - Training history in `training_history.pkl` for later visualization.  
  - The trained model in `CNN_model_Final.h5` for inference.  
  - Training stopped early at **epoch 18** due to early stopping.  

- **detection.py**: This script performs drowsiness detection.  
  - First, it displays a plot of accuracy and loss curves from training.  
  - After closing the plot, the webcam starts for real-time detection.  
  - Press `q` to close the detection window.  

## Requirements  
Make sure you have the following installed:  
- Python 3.x  
- TensorFlow  
- OpenCV  
- NumPy  
- Matplotlib  
- Pickle  

You can install the required dependencies using:  
```sh  
pip install tensorflow opencv-python numpy matplotlib pickle5  
```  

## How to Run  
1. Train the model (optional if you use the pretrained one):  
   ```sh  
   python train_model.py  
   ```  
2. Run the detection script:  
   ```sh  
   python detection.py  
   ```  

## Demo  
The system uses real-time webcam input for drowsiness detection.  
