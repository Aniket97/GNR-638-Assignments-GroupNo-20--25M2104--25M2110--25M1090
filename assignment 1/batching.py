import os
import time
import random
import csv
import cv2
import final_arch
from concurrent.futures import ThreadPoolExecutor

def load_dataset(root_dir):
    """
    Returns:
        samples = [(image_path, label), ...]
        num_classes = number of classes
    """
    samples = []
    class_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    num_classes = len(class_names)

    for label, cls in enumerate(class_names):
        cls_dir = os.path.join(root_dir, cls)
        if not os.path.isdir(cls_dir):
            continue

        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                samples.append((os.path.join(cls_dir, fname), label))

    return samples, num_classes


class BatchGenerator:
    def __init__(self, samples, batch_size, seed=None):
        self.samples = samples
        self.batch_size = batch_size
        self.N = len(samples)
        self.rng = random.Random(seed)

    def __iter__(self):
        indices = list(range(self.N))
        self.rng.shuffle(indices)

        for start in range(0, self.N, self.batch_size):
            end = min(start + self.batch_size, self.N)
            batch = [self.samples[i] for i in indices[start:end]]

            paths = [p for p, _ in batch]
            labels = [y for _, y in batch]

            yield paths, labels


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


def load_single_image(path_label_tuple):
    """Load a single image from a path-label tuple"""
    path, label = path_label_tuple
    result = load_and_process_image(path)
    if result is not None:
        image_flat, channels, height, width = result
        return (image_flat, channels, height, width), label
    return None, label


# ************** Input ***********
print("\n=== CNN Training with Evaluation ===")
train_dir = input("Enter path to training data directory (e.g., data_1/ or data_2/): ").strip()
if not train_dir:
    train_dir = "data_1"
    print(f"Using default: {train_dir}")

test_dir = input("Enter path to test data directory (e.g., data_test) (Press enter if you want to skip): ").strip()
if not test_dir:
    test_dir = None
    print("No test directory specified. Evaluation will be skipped.")

# ************** Configs ***********
val_split = 0
num_epochs = 6
batch_size = 32
skip_validation = True  # set to True to skip validation
data_sample_fraction = 1.0  # Use 1.0 for 100%
num_workers = 8  # num of threads for parallel loading

data, num_classes = load_dataset(train_dir)
print(f"Dataset: {train_dir}")
print(f"Number of classes: {num_classes}")
print(f"Total samples: {len(data)}")

# split data into train and val (just from file paths)
val_size = int(len(data) * val_split)
train_size = len(data) - val_size

indices = list(range(len(data)))
random.shuffle(indices)

train_indices = indices[:train_size]
val_indices = indices[train_size:]

train_data = [data[i] for i in train_indices]
val_data = [data[i] for i in val_indices]

print(f"Train/Validation split: {len(train_data)}/{len(val_data)}")


# ========== sampling data before loading ==========
if data_sample_fraction < 1.0:
    sample_size = max(1, int(len(train_data) * data_sample_fraction))
    train_data = random.sample(train_data, sample_size)
    print(f"Sampling {len(train_data)} training images ({data_sample_fraction*100:.0f}%)")

if data_sample_fraction < 1.0:
    sample_size = max(1, int(len(val_data) * data_sample_fraction))
    val_data = random.sample(val_data, sample_size)
    print(f"Sampling {len(val_data)} validation images ({data_sample_fraction*100:.0f}%)")

# ========== parallel image loading ==========
print(f"\nLoading all training images in parallel (workers={num_workers})...")
start_load_time = time.time()
with ThreadPoolExecutor(max_workers=num_workers) as executor:
    results = list(executor.map(load_single_image, train_data))

all_train_images = []
all_train_labels = []
for image_data, label in results:
    if image_data is not None:
        all_train_images.append(image_data)
        all_train_labels.append(label)

load_time = time.time() - start_load_time
print(f"Loaded {len(all_train_images)} training images in {load_time:.2f}s")

print(f"\nLoading all validation images in parallel (workers={num_workers})...")
start_load_time = time.time()
with ThreadPoolExecutor(max_workers=num_workers) as executor:
    results = list(executor.map(load_single_image, val_data))

all_val_images = []
all_val_labels = []
for image_data, label in results:
    if image_data is not None:
        all_val_images.append(image_data)
        all_val_labels.append(label)

load_time = time.time() - start_load_time
print(f"Loaded {len(all_val_images)} validation images in {load_time:.2f}s")

# ========== initailizing trainer ==========
print(f"Initializing trainer with {num_classes} classes...")
learning_rate = 0.001
trainer = final_arch.AdamTrainer(num_classes=num_classes, learning_rate=learning_rate)
print(f"Configured training with batch size: {batch_size}")

# logging
csv_filename = f"training_logs_{train_dir}.csv"
csv_file = open(csv_filename, 'w', newline='', buffering=1)  # Line buffering for real-time output
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['Epoch', 'Batch', 'Batch Loss', 'Batch Accuracy'])
csv_file.flush()


train_images_epoch = all_train_images
train_labels_epoch = all_train_labels


start_time = time.time()

for epoch in range(num_epochs):
    train_loss = 0.0
    train_correct = 0
    
    # shuffle training data indices
    train_indices_shuffled = list(range(len(train_images_epoch)))
    random.shuffle(train_indices_shuffled)
    

    total_batches = (len(train_images_epoch) + batch_size - 1) // batch_size
    
    for batch_num, batch_start in enumerate(range(0, len(train_images_epoch), batch_size)):
        batch_end = min(batch_start + batch_size, len(train_images_epoch))
        batch_indices = train_indices_shuffled[batch_start:batch_end]
        actual_batch_size = len(batch_indices)
        
        # ========== batch forward and backward ==========
        batch_images = []
        batch_channels = []
        batch_heights = []
        batch_widths = []
        batch_labels = []
        
        for idx in batch_indices:
            image_flat, channels, height, width = train_images_epoch[idx]
            batch_images.append(image_flat)
            batch_channels.append(channels)
            batch_heights.append(height)
            batch_widths.append(width)
            batch_labels.append(train_labels_epoch[idx])
        
        # Reset gradients
        trainer.reset_gradients()
        
        losses, corrects = trainer.forward_step_batch(
            batch_images, batch_channels, batch_heights, batch_widths, batch_labels
        )
        trainer.backward_step_batch(actual_batch_size)
        
        trainer.update_weights()
        
        # batch metrics
        train_loss += sum(losses)
        train_correct += sum(corrects)
        
        avg_batch_loss = sum(losses) / actual_batch_size if actual_batch_size > 0 else 0.0
        batch_accuracy = (sum(corrects) / actual_batch_size * 100.0) if actual_batch_size > 0 else 0.0
        
        if (batch_num + 1) % 1 == 0:
            elapsed = time.time() - start_time
            print(f"  Batch {batch_num + 1}/{total_batches} - Elapsed: {elapsed:.1f}s - Loss: {avg_batch_loss:.6f} - Acc: {batch_accuracy:.2f}%")
            
            # Log batch to CSV immediately
            csv_writer.writerow([epoch+1, batch_num+1, f"{avg_batch_loss:.6f}", f"{batch_accuracy:.2f}"])
            csv_file.flush()

    avg_train_loss = train_loss / len(train_images_epoch) if len(train_images_epoch) > 0 else 0
    train_accuracy = (train_correct / len(train_images_epoch) * 100.0) if len(train_images_epoch) > 0 else 0
    
    # ***** validation (skip for speed) ******
    if skip_validation:
        avg_val_loss = 0.0
        val_accuracy = 0.0
        print("  Validation: SKIPPED")
    else:
        val_loss = 0.0
        val_correct = 0
        
        for val_idx in range(len(all_val_images)):
            image_flat, channels, height, width = all_val_images[val_idx]
            target_label = all_val_labels[val_idx]
            
            loss, correct = trainer.forward_step(
                image_flat, channels, height, width, target_label
            )
            
            val_loss += loss
            val_correct += correct
        
        avg_val_loss = val_loss / len(all_val_images) if len(all_val_images) > 0 else 0
        val_accuracy = (val_correct / len(all_val_images) * 100.0) if len(all_val_images) > 0 else 0
    
    # ***** logging *****
    epoch_time = time.time() - start_time
    
    print(f"\nEpoch [{epoch+1}/{num_epochs}] - Total Time: {epoch_time:.2f}s")
    print(f"  Train Loss: {avg_train_loss:.6f} - Train Accuracy: {train_accuracy:.2f}%")
    print(f"  Val Loss:   {avg_val_loss:.6f} - Val Accuracy:   {val_accuracy:.2f}%\n\n")

csv_file.close()
print(f"\nTraining complete!")
print(f"Training logs saved to: {csv_filename}")

# ========== eval on test data ==========
def evaluate_on_test_data(test_data_dir, trainer, num_workers=4):
    """
    Load and evaluate on test dataset
    """
    if test_data_dir is None or not os.path.isdir(test_data_dir):
        print(f"\nTest directory '{test_data_dir}' not found. Skipping evaluation.")
        return
    
    print(f"\n=== Evaluating on Test Data ===")
    print(f"Loading test images from: {test_data_dir}")
    
    # load test dataset
    test_samples, test_num_classes = load_dataset(test_data_dir)
    
    if len(test_samples) == 0:
        print(f"No test images found in {test_data_dir}")
        return
    
    print(f"Found {len(test_samples)} test images ({test_num_classes} classes)")
    
    # Load all test images in parallel
    start_load_time = time.time()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(load_single_image, test_samples))
    
    test_images = []
    test_labels = []
    for image_data, label in results:
        if image_data is not None:
            test_images.append(image_data)
            test_labels.append(label)
    
    load_time = time.time() - start_load_time
    print(f"Loaded {len(test_images)} test images in {load_time:.2f}s")
    
    print(f"\nEvaluating {len(test_images)} test images...")
    test_loss = 0.0
    test_correct = 0
    start_eval_time = time.time()
    
    for idx in range(len(test_images)):
        image_flat, channels, height, width = test_images[idx]
        target_label = test_labels[idx]
        
        loss, correct = trainer.forward_step(
            image_flat, channels, height, width, target_label
        )
        
        test_loss += loss
        test_correct += correct
        
        if (idx + 1) % 1000 == 0:
            elapsed = time.time() - start_eval_time
            print(f"  Evaluated {idx + 1}/{len(test_images)} in {elapsed:.2f}s")
    
    avg_test_loss = test_loss / len(test_images) if len(test_images) > 0 else 0
    test_accuracy = (test_correct / len(test_images) * 100.0) if len(test_images) > 0 else 0
    
    eval_time = time.time() - start_eval_time
    print(f"\n=== Test Results ===")
    print(f"  Average Loss: {avg_test_loss:.6f}")
    print(f"  Accuracy: {test_accuracy:.2f}% ({test_correct}/{len(test_images)})")
    print(f"  Evaluation time: {eval_time:.2f}s")
    
    return avg_test_loss, test_accuracy

# run evaluation if test directory is provided
if test_dir:
    evaluate_on_test_data(test_dir, trainer, num_workers=num_workers)
else:
    print(f"\nNo test directory provided. Skipping test evaluation.")

if __name__ == '__main__':
    pass