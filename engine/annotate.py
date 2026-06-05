import json, os, cv2, numpy as np

def organize(image_dir="engine/images/training_images/images"):
    numb = 1
    for fname in sorted(os.listdir(image_dir)):
        f = fname.lower()
        if f.endswith((".jpg", ".png")):
            old_path = os.path.join(image_dir, fname)
            ext = os.path.splitext(fname)[1]
            new_name = f"corrected_img_{numb}{ext}"
            new_path = os.path.join(image_dir, new_name)
            os.rename(old_path, new_path)
            numb += 1
    

def run(
        json_path="engine/annotations/marked.json",
        image_dir="engine/images/training_images/images",
        output_dir="engine/images/training_images/masks"
    ):
    # Load annotations
    with open(json_path, 'r') as f:
        data = json.load(f)

    annotations = data.get('_via_img_metadata', data)

    for img_id, img_data in annotations.items():
        filename = img_data['filename']
        regions = img_data.get('regions', [])

        img_path = os.path.join(image_dir, filename)
        if not os.path.exists(img_path):
            print(f"⚠️ Image not found: {filename}")
            continue

        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        mask = np.zeros((h, w), dtype=np.uint8)

        for region in regions:
            shape = region['shape_attributes']
            name = shape.get('name')

            # polygon
            if name == 'polygon':
                pts = np.array(list(zip(
                    shape['all_points_x'],
                    shape['all_points_y']
                )), dtype=np.int32)
                cv2.fillPoly(mask, [pts], 255)

            # rect
            elif name == 'rect':
                x = int(shape['x'])
                y = int(shape['y'])
                w_rect = int(shape['width'])
                h_rect = int(shape['height'])
                cv2.rectangle(mask, (x, y), (x + w_rect, y + h_rect), 255, -1)

            # circ
            elif name == 'circle':
                cx = int(shape['cx'])
                cy = int(shape['cy'])
                r = int(shape['r'])
                cv2.circle(mask, (cx, cy), r, 255, -1)

            # ellipse
            elif name == 'ellipse':
                cx = int(shape['cx'])
                cy = int(shape['cy'])
                rx = int(shape['rx'])
                ry = int(shape['ry'])
                angle = float(shape.get('theta', 0))  # VIA stores angle in radians sometimes
                cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)

            # polyline (dont use)
            elif name == 'polyline':
                pts = np.array(list(zip(
                    shape['all_points_x'],
                    shape['all_points_y']
                )), dtype=np.int32)
                cv2.polylines(mask, [pts], False, 255, 2)

        # Save mask
        out_path = os.path.join(
            output_dir,
            os.path.splitext(filename)[0] + "_mask.png"
        )
        cv2.imwrite(out_path, mask)
        print(f"Saved mask: {out_path}")

    print("All masks generated successfully!")

