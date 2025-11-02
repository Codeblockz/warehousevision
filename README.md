# WarehouseVision - AI-Powered Object Detection for Logistics

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-enabled-blue.svg)](https://www.docker.com/)

An end-to-end object detection pipeline built for real-world warehouse and logistics environments. WarehouseVision leverages YOLO-based deep learning to detect 20 object classes in real-time video streams, featuring advanced techniques like hard negative mining, NMS optimization, and comprehensive model evaluation frameworks.

## Features

- **Real-time YOLO Object Detection**: High-performance inference pipeline detecting 20 logistics-relevant object classes
- **Multi-Model Evaluation**: Comprehensive model comparison framework with mAP metrics and per-class analysis
- **Hard Negative Mining**: Automated training improvement using false positive detection and re-training
- **NMS Threshold Optimization**: Systematic analysis to balance precision vs. recall for production deployment
- **Data Augmentation Pipeline**: Advanced augmentation strategies with impact analysis on model performance
- **Docker Deployment**: Production-ready containerized deployment with UDP video streaming
- **Extensive Testing**: Comprehensive unit test suite covering all core components

## Performance Highlights

| Metric | Value | Notes |
|--------|-------|-------|
| **mAP@0.5** | 55.79% | Model 2 (recommended) on 9,525 images |
| **Performance Gain** | +6.44% | Improvement over baseline model |
| **Object Classes** | 20 | Logistics-specific classes (safety, vehicles, etc.) |
| **Inference Speed** | ~0.027s/frame | Real-time capable on standard hardware |
| **Top Performing Classes** | QR code (82%), Van/Truck (82%) | High-confidence detections |

**Key Safety Classes**: person, helmet, safety vest, gloves, fire, smoke
**Vehicle Classes**: forklift, truck, van, car
**Logistics Classes**: cardboard box, wood pallet, freight container, barcode, QR code

## Demo

### Detection Results
Model 2 demonstrates strong performance across diverse warehouse scenarios:

![Precision-Recall Curves](analysis/figures/task1_pr_curve.png)
*Figure: Model 2 (blue) shows improved precision-recall characteristics across most recall ranges*

![Per-Class Performance](analysis/figures/task1_per_class_delta.png)
*Figure: Per-class AP improvements - 14 of 20 classes show >1 point gain with Model 2*

### Real-World Application
The system processes live video streams via UDP, applying detection and NMS filtering in real-time to support:
- Safety compliance monitoring (helmet, vest detection)
- Warehouse traffic management (forklift, vehicle tracking)
- Inventory recognition (barcode, QR code scanning)
- Hazard detection (fire, smoke alerts)

## Quick Start

### Prerequisites
- Python 3.8+
- Docker (optional, for containerized deployment)
- CUDA-capable GPU (recommended for optimal performance)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/warehousevision.git
cd warehousevision
```

2. **Download datasets and models**
```bash
./setup.sh
```

3. **Install dependencies**
```bash
pip install -r techtrack/requirements.txt
```

### Running Inference

**Option 1: Direct Python Execution**
```bash
cd techtrack/
python app.py
```

**Option 2: Docker Deployment**
```bash
cd techtrack/
docker build -t warehousevision .
docker run -p 23000:23000 warehousevision
```

### Testing the System

**Stream a test video** (requires two terminals):

Terminal 1 - Display stream:
```bash
ffplay udp:127.0.0.1:23000
```

Terminal 2 - Send test video:
```bash
ffmpeg -re -i ./test_videos/worker-zone-detection.mp4 -r 30 -vcodec mpeg4 -f mpegts udp://127.0.0.1:23000
```

### Running Unit Tests
```bash
cd test/
python grade_runner.py <test_method_name> <test_type>
# test_type: 1 for basic tests (Detector, NMS, mAP)
# test_type: 2 for advanced tests (Loss, Hard Negative Mining)
```

## Project Structure

```
warehousevision/
├── techtrack/                      # Main application package
│   ├── app.py                      # Main inference service
│   ├── modules/
│   │   ├── inference/              # Detection pipeline
│   │   │   ├── model.py           # YOLO Detector class
│   │   │   ├── nms.py             # Non-Maximum Suppression
│   │   │   └── preprocessing.py   # Video capture and preprocessing
│   │   ├── rectification/         # Model improvement
│   │   │   ├── hard_negative_mining.py
│   │   │   └── augmentation.py    # Data augmentation utilities
│   │   └── utils/                 # Core utilities
│   │       ├── metrics.py         # mAP calculation and evaluation
│   │       └── loss.py            # YOLO loss functions
│   ├── storage/                   # Data and model storage
│   │   ├── yolo_model_1/         # Baseline YOLO model
│   │   ├── yolo_model_2/         # Improved YOLO model
│   │   ├── logistics/            # Training dataset (not included)
│   │   └── detections/           # Output directory
│   └── Dockerfile                 # Container configuration
├── analysis/                      # Jupyter notebooks
│   ├── task1.ipynb               # Model comparison analysis
│   ├── task2.ipynb               # Dataset sampling strategy
│   ├── task3.ipynb               # NMS threshold optimization
│   ├── task4.ipynb               # Augmentation impact analysis
│   └── task5.ipynb               # Hard negative mining study
├── test/                          # Unit test suite
│   └── grade_runner.py           # Custom test runner
├── CASE_ANALYSIS.md              # Detailed technical analysis
└── README.md                      # This file
```

## Architecture

WarehouseVision follows a modular pipeline architecture:

### 1. Inference Pipeline
```
Video Stream → Preprocessing → YOLO Detection → NMS Filtering → Output
```

- **Preprocessing**: Captures UDP video frames, resizes/normalizes for model input
- **Detector**: YOLO-based object detection using OpenCV DNN module
- **NMS**: Filters overlapping detections to reduce false positives
- **Output**: Saves annotated frames with bounding boxes and class labels

### 2. Model Improvement Loop
```
Base Model → Inference on Dataset → Hard Negative Mining → Retraining → Improved Model
```

- **Hard Negative Mining**: Identifies false positives, adds them to training set
- **Augmentation**: Applies transformations (crop, rotate, flip, brightness) to expand dataset
- **Evaluation**: Measures mAP@0.5 with per-class precision-recall analysis

### 3. Key Components

**Detector** (`model.py`): YOLO model wrapper handling:
- Model initialization with configuration and weights
- Blob preprocessing (416x416 input, normalization)
- Forward pass and confidence/box post-processing

**NMS** (`nms.py`): Non-Maximum Suppression implementing:
- IoU-based overlap computation
- Greedy selection of highest-confidence boxes
- Configurable threshold tuning (optimal: 0.4-0.5 range)

**Metrics** (`metrics.py`): Evaluation suite providing:
- mAP@0.5 calculation with 11-point interpolation
- Per-class Average Precision (AP)
- Precision-Recall curve generation

## Analysis & Results

For comprehensive technical analysis including:
- Model comparison methodology and statistical validation
- Stratified sampling strategy for efficient evaluation
- NMS threshold optimization experiments (0.0-1.0 sweep)
- Data augmentation impact studies (6 transformation types)
- Hard negative mining implementation and results

See **[CASE_ANALYSIS.md](CASE_ANALYSIS.md)** for detailed findings and visualizations.

### Key Insights

1. **Model Selection**: Model 2 outperforms baseline by 6.44 mAP points, particularly on safety-critical classes (helmet +8.55%, forklift +17.74%)

2. **NMS Optimization**: Threshold of 0.4-0.5 provides optimal balance; 0.4 maximizes mAP while maintaining detection count

3. **Data Augmentation**: Brightness and rotation provide best performance improvements; combined augmentation yields +2-3% mAP gains

4. **Hard Negative Mining**: Iterative HNM reduces false positives by ~15-20% while maintaining recall on true positives

## Technologies Used

**Core Framework**:
- Python 3.8+
- OpenCV (DNN module for YOLO inference)
- NumPy (numerical operations)

**Deep Learning**:
- YOLO (You Only Look Once) architecture
- Pre-trained weights on logistics dataset
- Custom loss functions (confidence, localization, classification)

**Data Processing**:
- Matplotlib/Seaborn (visualization)
- Pandas (data analysis)
- FFmpeg (video streaming)

**Deployment**:
- Docker (containerization)
- UDP streaming (real-time video)
- pytest (unit testing)

## Data & Model Files

**Important Note**: Due to file size constraints, the following are **not included** in this repository:
- Pre-trained YOLO model weights (`.weights` files)
- Full logistics dataset (~9,525 images)
- Test video files

### Setup Instructions
Run `./setup.sh` to download required model files and datasets. Alternatively, contact me for access to trained models.

## Future Enhancements

Potential improvements for production deployment:

- [ ] GPU acceleration with TensorRT or ONNX Runtime
- [ ] Multi-stream concurrent processing for multiple cameras
- [ ] Real-time alerting system for safety violations (missing helmet/vest)
- [ ] Integration with warehouse management systems (WMS)
- [ ] Model quantization for edge device deployment
- [ ] Active learning pipeline for continuous model improvement
- [ ] REST API for cloud-based inference service

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Ryan Ellis**

Interested in discussing object detection, computer vision, or AI systems? Feel free to reach out!

---

## Acknowledgments

Built as a comprehensive portfolio project demonstrating:
- End-to-end ML pipeline development
- Production-ready software engineering practices
- Computer vision algorithm implementation
- Docker containerization and deployment
- Systematic experimental design and analysis

For recruiters: This project showcases skills in Python, OpenCV, deep learning, Docker, software architecture, and technical communication through detailed analysis documentation.
