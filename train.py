import pickle
import numpy as np
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Dropout, Flatten
from tensorflow.keras.utils import to_categorical


print("Loading dataset...")

with open("data/RML2016.10a_dict.pkl", 'rb') as f:
    data = pickle.load(f, encoding='latin1')

print("Dataset loaded successfully.")



selected_mods = ['BPSK', 'QPSK', 'QAM16', 'AM-DSB', 'WBFM']
print("Selected Modulations:", selected_mods)

X = []
y = []

for (mod, snr), samples in data.items():
    # 🔥 TRAIN ONLY HIGH SNR (>= 10)
    if mod in selected_mods and snr >= 10:
        for sample in samples:
            X.append(sample.T)  # shape (128,2)
            y.append(mod)

X = np.array(X)
y = np.array(y)

print("Total samples after filtering:", X.shape[0])


X = X / np.max(np.abs(X))


le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

print("Classes:", le.classes_)



X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])



model = Sequential([
    Conv1D(64, 3, activation='relu', input_shape=(128, 2)),
    MaxPooling1D(2),

    Conv1D(128, 3, activation='relu'),
    MaxPooling1D(2),


    Conv1D(256, 3, activation='relu'),
    MaxPooling1D(2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(len(selected_mods), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


history = model.fit(
    X_train, y_train,
    epochs=20,           
    batch_size=256,
    validation_data=(X_test, y_test)
)



loss, acc = model.evaluate(X_test, y_test)
print("\nFinal Test Accuracy:", acc)



if not os.path.exists("models"):
    os.makedirs("models")

model.save("models/rf_cnn_model_improved.h5")
print("Improved model saved successfully.")



y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("\nClassification Report:")
print(classification_report(y_true_classes, y_pred_classes, target_names=le.classes_))
