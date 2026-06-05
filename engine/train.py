import os, cv2, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models

def run(
        IMG_SIZE = 256,
        img_dir = "engine/images/augmented_training/images",
        mask_dir = "engine/images/augmented_training/masks"
    ):

    X, Y = [], []
    for fname in os.listdir(img_dir):
        if not fname.endswith((".jpg", ".png")):
            continue
        base = os.path.splitext(fname)[0]
        mask_name = f"{base}_mask.png"
        mask_path = os.path.join(mask_dir, mask_name)
        if not os.path.exists(mask_path): continue

        img = cv2.imread(os.path.join(img_dir, fname))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        mask = np.expand_dims(mask, axis=-1)

        X.append(img / 255.0)
        Y.append(mask / 255.0)

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)

    # train 
    X_train, X_val = X[:int(0.8*len(X))], X[int(0.8*len(X)):]
    Y_train, Y_val = Y[:int(0.8*len(Y))], Y[int(0.8*len(Y)):]

    # unet
    def unet_model(input_shape=(IMG_SIZE,IMG_SIZE,3)):
        inputs = layers.Input(input_shape)
        c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(inputs)
        c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(c1)
        p1 = layers.MaxPooling2D()(c1)

        c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(p1)
        c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(c2)
        p2 = layers.MaxPooling2D()(c2)

        c3 = layers.Conv2D(64, 3, activation='relu', padding='same')(p2)
        c3 = layers.Conv2D(64, 3, activation='relu', padding='same')(c3)

        u1 = layers.UpSampling2D()(c3)
        u1 = layers.Concatenate()([u1, c2])
        c4 = layers.Conv2D(32, 3, activation='relu', padding='same')(u1)
        c4 = layers.Conv2D(32, 3, activation='relu', padding='same')(c4)

        u2 = layers.UpSampling2D()(c4)
        u2 = layers.Concatenate()([u2, c1])
        c5 = layers.Conv2D(16, 3, activation='relu', padding='same')(u2)
        c5 = layers.Conv2D(16, 3, activation='relu', padding='same')(c5)

        outputs = layers.Conv2D(1, 1, activation='sigmoid')(c5)
        return models.Model(inputs, outputs)

    # train
    model = unet_model()
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train, Y_train, validation_data=(X_val, Y_val), batch_size=4, epochs=25)

    model.save("engine/models/trained_model.h5")
