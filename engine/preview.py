import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

def run_img(IMG_SIZE=512, model_path="engine/models/trained_model.h5", test_image_path="engine/images/infer/corrected_img_1.jpg"):
    # Load trained model
    model = load_model(model_path)

    # Read and preprocess the image
    img = cv2.imread(test_image_path)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized / 255.0

    # Predict mask
    pred = model.predict(np.expand_dims(img_norm, axis=0))[0]

    # Post-process prediction
    mask = (pred > 0.5).astype(np.uint8) * 255  # threshold to binary
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))  # resize back to original dimensions

    # Overlay mask on original
    overlay = img.copy()
    overlay[mask > 0] = (0, 0, 255)  # red overlay
    blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

    # Display results
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask.squeeze(), cmap='gray')
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
    plt.title("Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

# Example usage:
# run_img(512, r"C:\Users\shafa\OneDrive\Desktop\Dataset\botrytis_unet_model.h5",
#              r"C:\Users\shafa\OneDrive\Desktop\Dataset\test_images\corrected_IMG_1038.jpg")
