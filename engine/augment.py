import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def run(
        img_dir="engine/images/training_images/images", 
        mask_dir="engine/images/training_images/masks", 
        out_img_dir="engine/images/augmented_training/images", 
        out_mask_dir="engine/images/augmented_training/masks"
    ):

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    # Safe augmentation settings for segmentation
    seed = 42
    data_gen_args = dict(
        rotation_range=30,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )

    # A single datagen used for both image and mask
    datagen = ImageDataGenerator(**data_gen_args)

    def augment_pair(img, mask, seed):
        """
        Ensures the SAME transform is applied to both image and mask.
        """
        # Expand dims to make batch of 1
        img = np.expand_dims(img, 0)
        mask = np.expand_dims(mask, -1)   # add channel → (H, W, 1)
        mask = np.expand_dims(mask, 0)    # batch dimension → (1, H, W, 1)


        # Create synchronized generators
        img_gen = datagen.flow(img, batch_size=1, seed=seed)
        mask_gen = datagen.flow(mask, batch_size=1, seed=seed)

        # Apply transformation
        img_aug = next(img_gen)[0].astype(np.uint8)
        mask_aug = next(mask_gen)[0].astype(np.uint8)

        # Re-binarize the mask to fix interpolation artifacts
        mask_aug = (mask_aug > 127).astype(np.uint8) * 255

        return img_aug, mask_aug


    # Process each image
    for fname in os.listdir(img_dir):
        if not fname.lower().startswith("corrected_") or not fname.lower().endswith((".jpg", ".png")):
            continue

        base = os.path.splitext(fname)[0]
        img_path = os.path.join(img_dir, fname)
        mask_path = os.path.join(mask_dir, f"{base}_mask.png")

        if not os.path.exists(mask_path):
            print(f"⚠️ Mask not found for {fname}")
            continue

        # Read originals
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Save original (clean)
        cv2.imwrite(os.path.join(out_img_dir, f"{base}.png"), img)
        cv2.imwrite(os.path.join(out_mask_dir, f"{base}_mask.png"), mask)

        # Create 5 augmentations
        for i in range(5):
            img_aug, mask_aug = augment_pair(img, mask, seed + i)

            cv2.imwrite(os.path.join(out_img_dir, f"{base}_aug{i}.png"), img_aug)
            cv2.imwrite(os.path.join(out_mask_dir, f"{base}_aug{i}_mask.png"), mask_aug)


