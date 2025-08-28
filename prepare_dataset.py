import os
import shutil
from pathlib import Path
from PIL import Image
from transformers import AutoModelForCausalLM

# Initialize Moondream model once
print("Loading Moondream model...")
model = AutoModelForCausalLM.from_pretrained(
    "vikhyatk/moondream2",
    revision="2025-06-21",
    trust_remote_code=True,
    device_map="mps" # Change to "cpu" if no GPU
)
print("Model loaded successfully!")

def moondream_to_yolo(bbox, class_id=0):
    """Convert Moondream bounding box to YOLO format"""
    x_min = bbox['x_min']
    y_min = bbox['y_min'] 
    x_max = bbox['x_max']
    y_max = bbox['y_max']
    
    # Calculate YOLO format
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min
    
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"

def prepare_yolo_dataset(images_directory, output_directory, train_split=0.8):
    """
    Process all images and create YOLOv8 dataset structure
    
    Args:
        images_directory: Path to folder containing your 500 vehicle images
        output_directory: Path where the dataset will be created
        train_split: Percentage of images for training (0.8 = 80%)
    """
    
    images_dir = Path(images_directory)
    output_dir = Path(output_directory)
    
    # Create dataset structure
    print("Creating dataset structure...")
    folders = ["images/train", "images/val", "labels/train", "labels/val"]
    for folder in folders:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    all_images = []
    for ext in image_extensions:
        all_images.extend(list(images_dir.glob(ext)))
        all_images.extend(list(images_dir.glob(ext.upper())))
    
    print(f"Found {len(all_images)} images to process")
    
    if len(all_images) == 0:
        print("No images found! Check your directory path.")
        return
    
    # Split images into train/val
    num_train = int(len(all_images) * train_split)
    train_images = all_images[:num_train]
    val_images = all_images[num_train:]
    
    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(val_images)}")
    
    # Process training images
    print("\nProcessing training images...")
    processed_count = 0
    skipped_count = 0
    
    for img_path in train_images:
        try:
            # Load image
            image = Image.open(img_path)
            
            # Detect license plates
            objects = model.detect(image, "license plate")["objects"]
            
            if not objects:
                print(f"⚠️ No license plate found in {img_path.name} - skipping")
                skipped_count += 1
                continue
            
            # Copy image to train folder
            train_img_path = output_dir / "images/train" / img_path.name
            shutil.copy2(img_path, train_img_path)
            
            # Create annotation file
            label_path = output_dir / "labels/train" / f"{img_path.stem}.txt"
            with open(label_path, "w") as f:
                for bbox in objects:
                    yolo_line = moondream_to_yolo(bbox, class_id=0)
                    f.write(yolo_line + "\n")
            
            processed_count += 1
            if processed_count % 50 == 0:
                print(f"✅ Processed {processed_count} training images...")
                
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")
            skipped_count += 1
    
    # Process validation images
    print("\nProcessing validation images...")
    
    for img_path in val_images:
        try:
            # Load image
            image = Image.open(img_path)
            
            # Detect license plates
            objects = model.detect(image, "license plate")["objects"]
            
            if not objects:
                print(f"⚠️ No license plate found in {img_path.name} - skipping")
                skipped_count += 1
                continue
            
            # Copy image to val folder
            val_img_path = output_dir / "images/val" / img_path.name
            shutil.copy2(img_path, val_img_path)
            
            # Create annotation file
            label_path = output_dir / "labels/val" / f"{img_path.stem}.txt"
            with open(label_path, "w") as f:
                for bbox in objects:
                    yolo_line = moondream_to_yolo(bbox, class_id=0)
                    f.write(yolo_line + "\n")
                    
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")
            skipped_count += 1
    
    # Create data.yaml file
    yaml_content = f"""# YOLOv8 Dataset Configuration for License Plate Detection
path: {output_dir.absolute()}
train: images/train
val: images/val

# Number of classes
nc: 1

# Class names
names:
  0: license_plate
"""
    
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    
    print(f"\n🎉 Dataset preparation completed!")
    print(f"📊 Successfully processed: {processed_count} images")
    print(f"⚠️ Skipped (no license plate): {skipped_count} images") 
    print(f"📁 Dataset created at: {output_dir}")
    print(f"📄 Configuration file: {yaml_path}")
    
    # Show final structure
    train_images_count = len(list((output_dir / "images/train").glob("*")))
    val_images_count = len(list((output_dir / "images/val").glob("*")))
    train_labels_count = len(list((output_dir / "labels/train").glob("*.txt")))
    val_labels_count = len(list((output_dir / "labels/val").glob("*.txt")))
    
    print(f"\n📈 Final dataset statistics:")
    print(f"   Training: {train_images_count} images, {train_labels_count} labels")
    print(f"   Validation: {val_images_count} images, {val_labels_count} labels")

# Usage - UPDATE THESE PATHS!
if __name__ == "__main__":
    # Change these paths to match your setup
    IMAGES_FOLDER = "Input_dataset"  # Your folder with 500 vehicle images
    OUTPUT_FOLDER = "license_plate_dataset"  # Where to create the dataset
    
    # Run the dataset preparation
    prepare_yolo_dataset(IMAGES_FOLDER, OUTPUT_FOLDER)
    
    print("\n🚀 Ready to train! Use this command:")
    print(f"yolo train model=yolov8n.pt data={OUTPUT_FOLDER}/data.yaml epochs=100 imgsz=640")
