# train_model.py

# Step 1: Import Necessary Libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.utils import to_categorical

# Step 2: Load and Preprocess the FER-2013 Dataset
# Load the dataset
data = pd.read_csv('fer2013.csv')


# Emotion labels (from FER-2013 dataset)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Preprocessing function
def preprocess_data(data):
    images = []
    labels = []

    # Loop through each image and its associated label
    for index, row in data.iterrows():
        # Convert the pixel string to a numpy array (48x48 image)
        pixels = np.fromstring(row['pixels'], sep=' ').reshape(48, 48)
        images.append(pixels)
        labels.append(int(row['emotion']))  # emotion label

    # Convert to numpy arrays
    images = np.array(images)
    labels = np.array(labels)

    # Normalize pixel values to range [0, 1]
    images = images.astype('float32') / 255.0

    # Expand dimensions to fit the input shape for CNN (48, 48, 1)
    images = np.expand_dims(images, axis=-1)

    return images, labels

# Preprocess the dataset
images, labels = preprocess_data(data)

# Step 3: Split Dataset into Training and Validation Sets
X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42)

# Convert labels to one-hot encoding (for categorical classification)
y_train = to_categorical(y_train, num_classes=7)
y_val = to_categorical(y_val, num_classes=7)

# Step 4: Define the CNN Model
model = Sequential()

# Add convolutional layers and max-pooling layers
model.add(Conv2D(64, (3, 3), activation='relu', input_shape=(48, 48, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(256, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten the output from convolutional layers
model.add(Flatten())

# Add fully connected layers
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.5))  # Dropout layer for regularization
model.add(Dense(7, activation='softmax'))  # Output layer (7 emotions)

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Print model summary
model.summary()

# Step 5: Train the Model
history = model.fit(X_train, y_train, epochs=30, batch_size=64, validation_data=(X_val, y_val))

# Save the trained model to a file
model.save('emotion_detection_model.h5')

# Step 6: Evaluate the Model
val_loss, val_acc = model.evaluate(X_val, y_val)
print(f"Validation Accuracy: {val_acc * 100:.2f}%")

