import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops
from tensorflow.keras.models import load_model


def process_folder(IMG_SIZE, model_path, img_folder):
    model = load_model(model_path)
    count = 1

    for fname in os.listdir(img_folder):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        #load
        img_path = os.path.join(img_folder, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_norm = img_resized / 255.0

        # Predict mask
        pred = model.predict(np.expand_dims(img_norm, axis=0))[0]
        mask_pred = (pred > 0.5).astype(np.uint8) * 255
        mask_pred = cv2.resize(mask_pred, (img.shape[1], img.shape[0]))

        # build lesion clusters
        labeled = label(mask_pred > 0)
        props = regionprops(labeled)

        # sort (clusters, top to bottom then left to right orientation)
        props_sorted = sorted(props, key=lambda p: (int(p.centroid[0] // 10), int(p.centroid[1] // 10)))

        # Visualize
        orig_disp = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Predicted mask with numbers
        mask_rgb = cv2.cvtColor(mask_pred, cv2.COLOR_GRAY2BGR)
        for i, reg in enumerate(props_sorted):
            y, x = map(int, reg.centroid)
            cv2.putText(mask_rgb, str(i + 1), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 14, (255, 0, 0), 10)
            print(f"{count}: Chunk {i+1} — Area: {reg.area}")
            count += 1
        mask_disp = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)


        overlay = img.copy()
        overlay[mask_pred > 0] = (0, 0, 255)
        blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
        overlay_disp = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)

        #show side by side
        plt.figure(figsize=(15, 6))
        plt.subplot(1, 3, 1)
        plt.imshow(orig_disp)
        plt.title("Original")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(mask_disp)
        plt.title("Predicted Mask (with chunk #s)")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(overlay_disp)
        plt.title("Overlay")
        plt.axis("off")

        plt.tight_layout()
        plt.show()
