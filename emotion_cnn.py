import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from collections import Counter


class EmotionCounter:
    LABELS = {0: "Neutre", 1: "Other"}

    def __init__(self):
        self.reset()

    def reset(self):
        self.counts = {"Neutre": 0, "Other": 0}
        self.total = 0

    def update(self, predictions):
        for pred in predictions:
            label = self.LABELS[int(pred)]
            self.counts[label] += 1
            self.total += 1

    def display(self):
        print("\n" + "=" * 36)
        print("  COMPTEURS D EMOTIONS")
        print("=" * 36)
        for label, count in self.counts.items():
            pct = (count / self.total * 100) if self.total > 0 else 0
            bar = "#" * int(pct / 5)
            print(f"  {label:<8} : {count:>5}  {pct:>5.1f}%  {bar}")
        print(f"  TOTAL    : {self.total:>5}")
        print("=" * 36)


def load_images_from_folder(folder_path):
    emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    X, y = [], []

    for emotion in emotions:
        emotion_path = os.path.join(folder_path, emotion)
        if not os.path.exists(emotion_path):
            print(f"  [!] Dossier manquant : {emotion_path}")
            continue

        label = 0 if emotion == "neutral" else 1
        count = 0

        for img_file in os.listdir(emotion_path):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(emotion_path, img_file)
            try:
                img = load_img(img_path, color_mode="grayscale", target_size=(48, 48))
                arr = img_to_array(img).astype("uint8").squeeze()
                X.append(arr)
                y.append(label)
                count += 1
            except Exception:
                continue

        print(f"  {emotion:<10} : {count} images")

    return np.array(X), np.array(y)


def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=2):
    model = models.Sequential(name="EmotionCNN_fast")
    model.add(layers.Input(shape=input_shape))

    # Bloc 1
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Dropout(0.25))

    # Bloc 2
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Dropout(0.25))

    # Bloc 3
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Dropout(0.30))

    # Tete de classification
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def prepare_data(X, y):
    X = X.astype("float32") / 255.0
    if X.ndim == 3:
        X = X[..., np.newaxis]
    return X, y.astype("int32")


def get_callbacks():
    return [
        callbacks.ModelCheckpoint(
            "best_model.h5",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        ),
    ]


def predict_with_counters(model, X_raw, counter):
    X, _ = prepare_data(X_raw, np.zeros(len(X_raw)))
    probs = model.predict(X, verbose=0)
    preds = np.argmax(probs, axis=1)
    counter.update(preds)
    return preds, probs, counter


def demo():
    base = os.path.dirname(os.path.abspath(__file__))
    TRAIN_PATH = os.path.join(base, "dataset", "train")
    TEST_PATH  = os.path.join(base, "dataset", "test")

    print(f"\nChemin train : {TRAIN_PATH}")
    print(f"Existe       : {os.path.exists(TRAIN_PATH)}")

    print("\n[1] Chargement des images train...")
    X_train_raw, y_train_raw = load_images_from_folder(TRAIN_PATH)
    print(f"     Total : {len(X_train_raw)} images")

    if len(X_train_raw) == 0:
        print("ERREUR : aucune image chargee.")
        return None, None

    dist = Counter(y_train_raw.tolist())
    print(f"     Neutre={dist[0]}  Other={dist[1]}")

    print("\n[2] Chargement des images test...")
    X_test_raw, y_test_raw = load_images_from_folder(TEST_PATH)
    print(f"     Total : {len(X_test_raw)} images")

    idx = np.random.permutation(len(X_train_raw))
    X_train_raw = X_train_raw[idx]
    y_train_raw = y_train_raw[idx]

    X_train, y_train = prepare_data(X_train_raw, y_train_raw)
    X_test,  y_test  = prepare_data(X_test_raw,  y_test_raw)

    # Augmentation legere
    print("\n[3] Augmentation des donnees...")
    datagen = ImageDataGenerator(
        rotation_range=10,
        horizontal_flip=True,
        zoom_range=0.1,
        validation_split=0.1
    )

    train_gen = datagen.flow(X_train, y_train, batch_size=64, subset="training")
    val_gen   = datagen.flow(X_train, y_train, batch_size=64, subset="validation")

    print("\n[4] Construction du modele...")
    model = build_emotion_cnn()
    model.summary()

    print("\n[5] Entrainement...")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=30,
        callbacks=get_callbacks(),
        verbose=1
    )

    print("\n[6] Evaluation...")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"     Perte: {loss:.4f}   Precision: {acc*100:.2f}%")

    print("\n[7] Predictions avec compteurs...")
    counter = EmotionCounter()
    predict_with_counters(model, X_test_raw, counter)
    counter.display()

    return model, counter


if __name__ == "__main__":
    model, counter = demo()