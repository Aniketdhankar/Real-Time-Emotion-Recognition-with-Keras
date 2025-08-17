

---

# 😊 Real-Time Emotion Recognition with Keras

This project performs **real-time facial emotion recognition** using **Keras** (TensorFlow backend) and **OpenCV**.
It is trained on the **FER-2013 dataset** and recognizes **7 emotions**:

👉 Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral

---

## 📂 Project Structure

```
.
├── train.py                     # Train CNN model on FER-2013
├── main.py                      # Real-time emotion recognition via webcam
├── emotion_detection_model.h5   # Saved trained model (generated after training)
├── fer2013.csv                  # FER-2013 dataset (download separately)
└── README.md                    # Documentation
```

---

## ⚙️ Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/Aniketdhankar/Real-Time-Emotion-Recognition-with-Keras.git
   cd Real-Time-Emotion-Recognition-with-Keras
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

---

## 📊 Dataset: FER-2013

This project uses the **FER-2013 dataset** (Facial Expression Recognition).

* Download from Kaggle: [FER-2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)
* Place `fer2013.csv` in the project root.

---

## 🏋️ Training the Model

Run:

```bash
python train.py
```

This will:

* Preprocess the dataset
* Train a CNN on FER-2013
* Save the trained model as `emotion_detection_model.h5`

---

## ▶️ Running Real-Time Emotion Recognition

Run:

```bash
python main.py
```

* Opens webcam feed
* Detects faces with OpenCV Haar Cascade
* Predicts emotions in real time using the trained model
* Displays both:

  * Webcam feed with bounding boxes + predicted emotion
  * A separate window showing **emotion probability table**

Press **Q** to exit.



## 📌 Requirements

* Python 3.7+
* TensorFlow / Keras
* OpenCV
* NumPy
* Pandas
* scikit-learn



## 🚀 Future Improvements

* Replace Haar Cascade with **DNN-based face detection** for better accuracy
* Use **transfer learning (ResNet/VGG/EmotionNet)** for improved recognition
* Deploy as a **Flask/Django web app**

---

## 📜 License

This project is open-source under the **MIT License**.

