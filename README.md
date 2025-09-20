# Handwritten Digit Classification with CNN (MNIST)

This project trains a Convolutional Neural Network (CNN) on the **MNIST dataset** (handwritten digits 0–9) to experiment with different hyperparameter settings.

---

## 📂 Project Structure

CNN TASK/
│
├── .gradio/                # auto-generated Gradio files
├── venv/                   # virtual environment
├── .gitignore              # git ignore file
├── app.py                  # training script
├── CNN.ipynb               # Jupyter notebook
├── digit_cnn_model.h5      # saved CNN model
├── requirements.txt        # dependencies
└── train.csv               # MNIST dataset


---

## ⚙️ Requirements

Install the required libraries:

pip install pandas scikit-learn tensorflow

---

## 🚀 How to Run

python app.py

---

## 🧠 Model Architecture

**Each CNN uses the following structure:**

**Conv2D (filters = f1, kernel = 3x3, ReLU)**

**MaxPooling2D (2x2)**

**Conv2D (filters = f2, kernel = 3x3, ReLU)**

**MaxPooling2D (2x2)**

**Flatten**

**Dense (d_units, ReLU)**

**Dropout (drop)**

**Dense (10 units, Softmax)**

---

## 🔧 Hyperparameter Experiments

The script trains with three parameter sets:

params = [
    (32, 64, 128, 0.5, 'adam'),
    (64, 128, 256, 0.4, 'rmsprop'),
    (32, 64, 512, 0.3, 'sgd')
]

(32, 64, 128, 0.5, 'adam') **Val Acc: 0.9832 Train Acc: 0.9956**
(64, 128, 256, 0.4, 'rmsprop') **Val Acc: 0.9841 Train Acc: 0.9972**
(32, 64, 512, 0.3, 'sgd') **Val Acc: 0.9750 Train Acc: 0.9855**

---

## 📈 Improvements / Next Steps

Train for more epochs (10–20) for higher accuracy.

Add learning rate schedules or callbacks (EarlyStopping, ReduceLROnPlateau).

Try data augmentation for better generalization.

Save trained models with model.save("model.h5").

---
**Author: KAVINKUMAR T**

---
