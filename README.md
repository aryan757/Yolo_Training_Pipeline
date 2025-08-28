# YOLO Training Pipeline for License Plate Detection

This repository contains a complete pipeline for training YOLOv8 models to detect license plates in vehicle images using the Moondream vision-language model for automatic annotation.

## 🎯 Overview

The pipeline automates the entire process from raw vehicle images to a trained YOLOv8 model for license plate detection:

1. **Automatic Annotation**: Uses Moondream model to detect license plates in images
2. **Dataset Preparation**: Converts annotations to YOLO format and splits into train/validation sets
3. **Model Training**: Trains YOLOv8 models with MLflow tracking
4. **Pipeline Orchestration**: Automated execution of all steps

## 📁 Project Structure

```
Yolo_training_Pipeline/
├── main.py                     # Main pipeline orchestrator
├── prepare_dataset.py          # Dataset preparation and annotation
├── model_traning.py           # YOLOv8 model training
├── yolov8s.pt                 # YOLOv8 small pre-trained model (22MB)
├── yolov8m.pt                 # YOLOv8 medium pre-trained model (50MB)
├── Input_dataset/             # Raw vehicle images for training
├── license_plate_dataset/     # Processed YOLO dataset
│   ├── images/
│   │   ├── train/            # Training images
│   │   └── val/              # Validation images
│   ├── labels/
│   │   ├── train/            # Training annotations
│   │   └── val/              # Validation annotations
│   └── data.yaml             # Dataset configuration
├── SAI_ANPR_TRAINING/        # Training outputs and logs
├── license_plate_project/    # Alternative project outputs
└── runs/                     # YOLO training runs
```

## 🚀 Quick Start

### Prerequisites

1. **Python Environment**: Python 3.8+ with pip
2. **Dependencies**: Install required packages:
   ```bash
   pip install ultralytics transformers pillow torch torchvision
   ```
3. **Hardware**: 
   - GPU recommended (MPS for Apple Silicon, CUDA for NVIDIA)
   - At least 8GB RAM
   - 10GB+ free disk space

### Running the Pipeline

1. **Place your images**: Add vehicle images to the `Input_dataset/` folder
2. **Run the pipeline**:
   ```bash
   python main.py
   ```

The pipeline will automatically:
- Load the Moondream model
- Process all images in `Input_dataset/`
- Create YOLO annotations for license plates
- Split data into train/validation sets
- Train a YOLOv8 model
- Save results and logs

## 📋 Detailed Workflow

### 1. Dataset Preparation (`prepare_dataset.py`)

**Purpose**: Automatically annotate vehicle images and prepare YOLO dataset

**Key Features**:
- Uses Moondream vision-language model for license plate detection
- Converts bounding boxes to YOLO format
- Splits data into train/validation sets (80/20 by default)
- Creates proper YOLO dataset structure
- Generates `data.yaml` configuration file

**Configuration**:
```python
IMAGES_FOLDER = "Input_dataset"      # Source images
OUTPUT_FOLDER = "license_plate_dataset"  # Output dataset
train_split = 0.8                    # Training split ratio
```

**Output Structure**:
```
license_plate_dataset/
├── images/
│   ├── train/          # Training images
│   └── val/            # Validation images
├── labels/
│   ├── train/          # Training annotations (.txt files)
│   └── val/            # Validation annotations (.txt files)
└── data.yaml           # Dataset configuration
```

### 2. Model Training (`model_traning.py`)

**Purpose**: Train YOLOv8 models with MLflow experiment tracking

**Features**:
- Uses YOLOv8s (small) model for faster training
- MLflow integration for experiment tracking
- Remote MLflow server configuration
- Automatic model saving and evaluation

**Training Configuration**:
```python
model = YOLO("yolov8s.pt")  # Small model
results = model.train(
    data="./license_plate_dataset/data.yaml",
    epochs=5,                # Training epochs
    imgsz=640,              # Image size
    batch=8,                # Batch size
    patience=50,            # Early stopping patience
    device="mps",           # Device (mps/cpu/cuda)
    project="SAI_ANPR_TRAINING",
    name="SAI_ANPR_TRAINING_yolov8s"
)
```

**MLflow Integration**:
- Remote tracking server: `https://modelregistry.variphi.com`
- Experiment name: `SAI_ANPR_TRAINING`
- Automatic logging of metrics, parameters, and artifacts

### 3. Pipeline Orchestration (`main.py`)

**Purpose**: Coordinate the entire training pipeline

**Features**:
- Sequential execution of preparation and training scripts
- Error handling and status reporting
- Progress tracking with visual indicators

**Execution Flow**:
1. Run `prepare_dataset.py`
2. Run `model_traning.py`
3. Report success/failure status

## 🔧 Configuration Options

### Dataset Preparation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `train_split` | 0.8 | Percentage of images for training |
| `class_id` | 0 | YOLO class ID for license plates |
| `device_map` | "mps" | Device for Moondream model |

### Model Training

| Parameter | Default | Description |
|-----------|---------|-------------|
| `epochs` | 5 | Number of training epochs |
| `imgsz` | 640 | Input image size |
| `batch` | 8 | Batch size |
| `patience` | 50 | Early stopping patience |
| `device` | "mps" | Training device |

### MLflow Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `MLFLOW_TRACKING_URI` | `https://modelregistry.variphi.com` | Remote MLflow server |
| `MLFLOW_EXPERIMENT_NAME` | `SAI_ANPR_TRAINING` | Experiment name |
| `MLFLOW_RUN` | `SAI_ANPR_TRAINING_yolov8s` | Run name |

## 📊 Expected Outputs

### Training Results
- **Model weights**: Saved in `SAI_ANPR_TRAINING/SAI_ANPR_TRAINING_yolov8s/weights/`
- **Training plots**: Confusion matrix, loss curves, etc.
- **Validation metrics**: mAP, precision, recall
- **MLflow artifacts**: Logged to remote server

### Dataset Statistics
- **Training images**: ~80% of total images
- **Validation images**: ~20% of total images
- **Annotation format**: YOLO format (class_id x_center y_center width height)
- **Class**: Single class (0: license_plate)

## 🛠️ Customization

### Using Different Models
- **YOLOv8n**: Smallest, fastest (change `yolov8s.pt` to `yolov8n.pt`)
- **YOLOv8m**: Medium size (change to `yolov8m.pt`)
- **YOLOv8l**: Large (change to `yolov8l.pt`)
- **YOLOv8x**: Extra large (change to `yolov8x.pt`)

### Adjusting Training Parameters
```python
# In model_traning.py
results = model.train(
    data="./license_plate_dataset/data.yaml",
    epochs=100,           # More epochs for better performance
    imgsz=640,           # Larger images for better accuracy
    batch=16,            # Larger batch if memory allows
    patience=20,         # Shorter patience for faster training
    device="mps",        # Change to "cpu" or "cuda"
)
```

### Local MLflow Setup
```python
# For local MLflow tracking
os.environ['MLFLOW_TRACKING_URI'] = 'http://localhost:5000'
# Remove username/password for local setup
```

## 🐛 Troubleshooting

### Common Issues

1. **No license plates detected**:
   - Check image quality and license plate visibility
   - Verify Moondream model loaded correctly
   - Try different image formats (JPG, PNG)

2. **Memory errors**:
   - Reduce batch size in `model_traning.py`
   - Use smaller model (YOLOv8n instead of YOLOv8s)
   - Process fewer images at once

3. **MLflow connection issues**:
   - Check network connectivity
   - Verify MLflow server credentials
   - Use local MLflow for testing

4. **Device compatibility**:
   - Change `device="mps"` to `device="cpu"` for CPU-only systems
   - Use `device="cuda"` for NVIDIA GPUs

### Performance Tips

- **Faster training**: Use YOLOv8n model, reduce epochs, increase batch size
- **Better accuracy**: Use YOLOv8m/l/x models, increase epochs, larger image size
- **Memory optimization**: Reduce batch size, use smaller models
- **Data quality**: Ensure clear, well-lit license plate images

## 📈 Monitoring Training

### MLflow Dashboard
Access training metrics at: `https://modelregistry.variphi.com/#/experiments`

### Local Logs
Check training progress in:
- `SAI_ANPR_TRAINING/SAI_ANPR_TRAINING_yolov8s/` - Training outputs
- `runs/` - YOLO training runs

### Key Metrics to Monitor
- **mAP@0.5**: Mean Average Precision at IoU=0.5
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **Loss**: Training and validation loss curves

## 🤝 Contributing

To contribute to this pipeline:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is part of the SAI ANPR (Automatic Number Plate Recognition) system.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review MLflow logs
3. Verify configuration parameters
4. Contact the development team

---

**Note**: This pipeline is specifically designed for license plate detection in vehicle images. For other object detection tasks, modify the class names and detection prompts in `prepare_dataset.py`.
