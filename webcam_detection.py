import cv2
import numpy as np
import tensorflow as tf
from collections import Counter

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
MODEL_PATH   = "best_model.h5"
CASCADE_PATH = "haarcascade_frontalface_default.xml"
LABELS       = {0: "Neutre", 1: "Other"}
COLORS       = {0: (0, 255, 150), 1: (0, 100, 255)}  # vert / orange

# ─────────────────────────────────────────────
# CHARGEMENT DU MODELE ET DU DETECTEUR
# ─────────────────────────────────────────────
print("Chargement du modele...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Modele charge !")

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise FileNotFoundError(f"Fichier cascade introuvable : {CASCADE_PATH}")

# ─────────────────────────────────────────────
# COMPTEURS
# ─────────────────────────────────────────────
counters = {"Neutre": 0, "Other": 0}

# ─────────────────────────────────────────────
# WEBCAM
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Impossible d'ouvrir la webcam !")

print("Webcam ouverte. Appuie sur Q pour quitter.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detection des visages
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )

    for (x, y, w, h) in faces:
        # Extraire et preparer le visage
        face_roi = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_roi, (48, 48))
        face_input = face_resized.astype("float32") / 255.0
        face_input = face_input.reshape(1, 48, 48, 1)

        # Prediction
        probs = model.predict(face_input, verbose=0)[0]
        pred  = int(np.argmax(probs))
        label = LABELS[pred]
        confidence = probs[pred] * 100

        # Mettre a jour les compteurs
        counters[label] += 1

        # Couleur selon la classe
        color = COLORS[pred]

        # Rectangle autour du visage
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Label + confiance au dessus du visage
        text = f"{label}  {confidence:.1f}%"
        cv2.rectangle(frame, (x, y-35), (x+w, y), color, -1)
        cv2.putText(frame, text, (x+5, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # ── Affichage des compteurs en haut a gauche ──
    total = sum(counters.values())
    cv2.rectangle(frame, (10, 10), (260, 100), (30, 30, 30), -1)
    cv2.putText(frame, f"Neutre : {counters['Neutre']}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 150), 2)
    cv2.putText(frame, f"Other  : {counters['Other']}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
    cv2.putText(frame, f"Total  : {total}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # ── Instructions ──
    cv2.putText(frame, "Appuie Q pour quitter", (10, frame.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    cv2.imshow("Detection Emotions - Neutre / Other", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ─────────────────────────────────────────────
# FIN
# ─────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()

print("\n" + "="*36)
print("  RESULTATS FINAUX")
print("="*36)
total = sum(counters.values())
for label, count in counters.items():
    pct = (count / total * 100) if total > 0 else 0
    bar = "#" * int(pct / 5)
    print(f"  {label:<8} : {count:>5}  {pct:>5.1f}%  {bar}")
print(f"  TOTAL    : {total:>5}")
print("="*36)
