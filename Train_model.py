from keras.models import Sequential
from keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Flatten, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import pickle

# Data Augmentation & Preprocessing
train = ImageDataGenerator(rescale=1/255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
validation = ImageDataGenerator(rescale=1/255)

# Load and preprocess the training dataset
train_image_gen = train.flow_from_directory(
    'data/Train dataset', 
    target_size=(100, 100), 
    batch_size=32, 
    color_mode='grayscale', 
    class_mode='binary'
)

# Load and preprocess the validation dataset
valid_image_gen = validation.flow_from_directory(
    'data/Valid dataset', 
    target_size=(100, 100), 
    batch_size=32, 
    color_mode='grayscale', 
    class_mode='binary'
)

# Define input shape for CNN model
input_layer = Input(shape=(100, 100, 1))

# Calculate steps per epoch and validation steps
batch_size = 32
SPE = len(train_image_gen.classes) // batch_size
VS = len(valid_image_gen.classes) // batch_size
print(SPE, VS)
print(train_image_gen.class_indices)

# Define the CNN Model
model = Sequential([
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)), # to reduce spatial dimensions
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Conv2D(16, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Conv2D(16, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Flatten(), # flatten the feature map into a 1D vector
    Dropout(0.5), # to reduce overfitting (50% dropout rate)
    Dense(128, activation="relu"),
    Dropout(0.2),
    Dense(64, activation="relu"), # Fully connected layer with 64 neurons
    Dropout(0.2),
    Dense(1, activation='sigmoid') # Output layer with binary classification
])

#compile the model
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])


early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True) #Waits 5 epochs before stopping if no improvement is seen 

results = model.fit(
    train_image_gen,
    validation_data=valid_image_gen,
    epochs=50,
    steps_per_epoch=SPE,
    validation_steps=VS,
    callbacks=[early_stopping] 
)


model.save("CNN__model_Final.h5")

# Save training history
with open("training_history.pkl", "wb") as file:
    pickle.dump(results.history, file)

# Plot Accuracy and Loss
plt.figure(figsize=(12, 5))

# Accuracy Plot
plt.subplot(1, 2, 1)
plt.plot(results.history['accuracy'], label='Training Accuracy')
plt.plot(results.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.ylim(0, 1)

# Loss Plot
plt.subplot(1, 2, 2)
plt.plot(results.history['loss'], label='Training Loss')
plt.plot(results.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.ylim(0, max(max(results.history['loss']), max(results.history['val_loss'])) * 1.1)

plt.tight_layout()
plt.show()
