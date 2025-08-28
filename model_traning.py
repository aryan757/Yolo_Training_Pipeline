# import os
# from ultralytics import YOLO
# from ultralytics import settings

# # Set MLflow experiment and run names (optional but recommended)
# os.environ['MLFLOW_EXPERIMENT_NAME'] = 'license_plate_detection'
# os.environ['MLFLOW_RUN'] = 'yolov8m_training_run_1'

# # Enable MLflow logging in Ultralytics settings
# print("Enabling MLflow logging...")
# settings.update({"mlflow": True})

# # Verify MLflow is enabled
# print(f"MLflow enabled: {settings['mlflow']}")

# # Load YOLOv8 medium model
# print("Loading YOLOv8m model...")
# model = YOLO("yolov8m.pt")

# # Train the model with MLflow tracking
# print("Starting training with MLflow tracking...")
# results = model.train(
#     data="./license_plate_dataset/data.yaml",
#     epochs=100,
#     imgsz=640,
#     batch=16,
#     patience=50,
#     save=True,
#     plots=True,
#     device="mps",
#     project="license_plate_project",  # MLflow project name
#     name="yolov8m_run_1"             # MLflow run name
# )

# print("Training completed!")
# print("Check MLflow UI at: http://127.0.0.1:5000")


import os
from ultralytics import YOLO
from ultralytics import settings

# Configure MLflow to use your team's remote server
os.environ['MLFLOW_TRACKING_URI'] = 'https://modelregistry.variphi.com'


# Add these if authentication is required
os.environ['MLFLOW_TRACKING_USERNAME'] = 'admin'
os.environ['MLFLOW_TRACKING_PASSWORD'] = 'password1234'


# Set experiment and run names
os.environ['MLFLOW_EXPERIMENT_NAME'] = 'SAI_ANPR_TRAINING'
os.environ['MLFLOW_RUN'] = 'SAI_ANPR_TRAINING_yolov8s'

# Enable MLflow logging in Ultralytics settings
print("Enabling MLflow logging...")
settings.update({"mlflow": True})

# Verify MLflow is enabled and show tracking URI
print(f"MLflow enabled: {settings['mlflow']}")
print(f"MLflow tracking URI: {os.environ.get('MLFLOW_TRACKING_URI')}")

# Change this line:
model = YOLO("yolov8s.pt")  # Small model instead of medium

# Keep batch size reasonable:
results = model.train(
    data="./license_plate_dataset/data.yaml",
    epochs=5,
    imgsz=640,
    batch=8,         # Can use higher batch with smaller model
    patience=50,
    save=True,
    plots=True,
    device="mps",
    project="SAI_ANPR_TRAINING",
    name="SAI_ANPR_TRAINING_yolov8s"
)


print("Training completed!")
print("Check your results at: https://modelregistry.variphi.com/#/experiments")
