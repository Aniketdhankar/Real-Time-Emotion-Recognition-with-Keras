import cv2
import numpy as np
from keras.models import load_model

# Emotion labels (same as before)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Load the trained model
model = load_model('emotion_detection_model.h5')

# Load OpenCV's Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Function to detect emotion in the webcam feed
def detect_emotion(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Initialize a list to store probabilities of each emotion
    emotion_probabilities = np.zeros(len(emotion_labels))

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(face, (48, 48))  # Resize face to 48x48
        face = face.astype('float32') / 255.0
        face = np.expand_dims(face, axis=-1)  # Add channel dimension
        face = np.expand_dims(face, axis=0)  # Add batch dimension

        # Predict emotion
        emotion_pred = model.predict(face)
        emotion_probabilities = emotion_pred[0]  # Get the probabilities

        # Find the index of the max probability
        emotion_index = np.argmax(emotion_probabilities)
        emotion = emotion_labels[emotion_index]

        # Display the detected emotion on the frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return frame, emotion_probabilities

# Function to display the emotion probabilities in a new window
def display_probability_table(emotion_probabilities):
    # Create a blank white image for the table
    table_frame = np.ones((300, 400, 3), dtype=np.uint8) * 255  # White background

    # Add a header to the table
    cv2.putText(table_frame, "Emotion Probabilities", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    # List the emotions and their probabilities
    for i, label in enumerate(emotion_labels):
        probability = emotion_probabilities[i] * 100  # Convert to percentage
        cv2.putText(table_frame, f"{label}: {probability:.2f}%", (10, 60 + (i * 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # Show the table in a separate window
    cv2.imshow("Emotion Probabilities Table", table_frame)

# Open the webcam and start emotion detection
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect and get emotion probabilities
    frame, emotion_probabilities = detect_emotion(frame)

    # Display the emotion probability table in the separate window
    display_probability_table(emotion_probabilities)

    # Show the webcam feed with emotion detection
    cv2.imshow("Emotion Detection", frame)

    # Quit the program when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
