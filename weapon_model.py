from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────
# PART 1: Train the model
# ─────────────────────────────────────────────────────────────
def train_weapon_model():
    # Load YOLOv8 nano — smallest and fastest version
    
    model = YOLO('yolov8n.pt')

    model.train(
        data='datasets/weapon/data.yaml',  # Config file we created above
        epochs=10,                         # Train for 10 rounds
        imgsz=416,                         # Image size YOLO expects
        batch=8,                           # Process 8 images at a time
        name='weapon_detector',            # Name for saving results
        patience=10                        # Stop early if not improving
    )
    
    print('✅ Weapon model trained!')

# ─────────────────────────────────────────────────────────────
# PART 2: Predict on a new image
# ─────────────────────────────────────────────────────────────
def predict_weapon(image_path):
    
    model = YOLO('runs/detect/weapon_detector3/weights/best.pt')

    # Run prediction
    # conf=0.5 means: only report detections if model is 50%+ confident
    results = model(image_path, conf=0.5, verbose=False)

    weapon_detected = False
    confidence = 0.0

    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            weapon_detected = True
            confidence = float(result.boxes.conf.max())

    return {
        'weapon_detected': weapon_detected,
        'confidence':      round(confidence, 2)
    }
