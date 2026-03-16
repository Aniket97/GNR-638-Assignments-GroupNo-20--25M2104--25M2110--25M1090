import os
import cv2
import final_arch

def load_and_process_image(image_path):
    """Load an image with OpenCV, normalize to [0,1], and flatten it for C++ processing"""
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    if image is None:
        print(f"Failed to load image: {image_path}")
        return None

    # grayscale, shape will be (H, W). Expand to (H, W, 1).
    if len(image.shape) == 2:
        image = image[:, :, None]

    # keep first 3 channels
    if image.shape[2] > 3:
        image = image[:, :, :3]

    height, width = image.shape[:2]
    channels = image.shape[2]

    # Convert image to float32, normalize to [0, 1], 
    # and reorder to channel-first (C, H, W)
    image_float = image.astype('float32') / 255.0
    image_ch_first = image_float.transpose(2, 0, 1)

    image_flat = image_ch_first.flatten().tolist()

    return image_flat, channels, height, width

# Load a few samples
train_dir = "data_1"
class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
samples = []

for label, cls in enumerate(class_names[:2]):  # Just first 2 classes for debug
    cls_dir = os.path.join(train_dir, cls)
    count = 0
    for fname in os.listdir(cls_dir):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            samples.append((os.path.join(cls_dir, fname), label))
            count += 1
            if count >= 2:
                break

print(f"Loaded {len(samples)} samples from {len(class_names)} classes")

# Initialize trainer
trainer = final_arch.AdamTrainer(num_classes=len(class_names), learning_rate=0.001)

# Test single forward pass
for i, (path, label) in enumerate(samples[:3]):
    image_flat, channels, height, width = load_and_process_image(path)
    loss, correct = trainer.forward_step(image_flat, channels, height, width, label)
    print(f"Sample {i}: Label={label}, Loss={loss:.6f}, Correct={correct}")
