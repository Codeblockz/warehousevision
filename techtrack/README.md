# WarehouseVision - Object Detection Inference Service

WarehouseVision is a real-time object detection system designed for logistics and warehouse environments. It uses YOLO-based inference with Non-Maximum Suppression (NMS) filtering to detect objects in video streams.

## Quick Start Guide

### Prerequisites

- Docker installed on your system
- FFmpeg installed (for video streaming)
- Test video files (provided in `storage/test_videos/`)
- Pre-trained YOLO models (provided in `storage/yolo_models/`)

### 1. Build the Docker Image

Navigate to the techtrack directory and build the Docker image:

```bash
cd techtrack/
docker build -t warehousevision .
```

### 2. Run the Docker Container

Start the container with port 23000 exposed for UDP streaming:

```bash
docker run -p 23000:23000 warehousevision
```

The service will start and listen for UDP video streams on port 23000.

### 3. Stream Video with FFmpeg

In a separate terminal, stream a test video to the inference service:

```bash
# Stream the test video at 30 fps
ffmpeg -re -i ./storage/test_videos/worker-zone-detection.mp4 -r 30 -vcodec mpeg4 -f mpegts udp://127.0.0.1:23000
```

**FFmpeg Parameters:**
- `-re`: Read input at its native frame rate
- `-i`: Input file path
- `-r 30`: Set output frame rate to 30 fps
- `-vcodec mpeg4`: Use MPEG-4 video codec
- `-f mpegts`: Output format as MPEG transport stream
- `udp://127.0.0.1:23000`: Send to UDP port 23000

### 4. View the Stream (Optional)

To display the video stream while it's being processed:

```bash
ffplay udp:127.0.0.1:23000
```

### 5. Monitor Output

The inference service will:
- Process incoming video frames
- Detect objects using YOLO
- Apply Non-Maximum Suppression filtering
- Print detection results to console
- Save processed frames with bounding boxes to `storage/detections/`

Example console output:
```
[INFO] Processing frame 1
[DETECTIONS] Frame 1: 3 objects detected
  Detection 1: bbox=(120, 150, 80, 120), class_id=0, score=0.892
  Detection 2: bbox=(300, 200, 60, 100), class_id=1, score=0.756
  Detection 3: bbox=(450, 180, 90, 140), class_id=2, score=0.643
[INFO] Frame 1 saved at storage/detections/frame_1.jpg
```

## Testing with Different Videos

You can test with different video files by changing the input path:

```bash
# Use a different test video
ffmpeg -re -i ./storage/test_videos/your_video.mp4 -r 30 -vcodec mpeg4 -f mpegts udp://127.0.0.1:23000
```

## Configuration Options

### Model Configuration
The service uses the following default configuration (in `app.py`):
- **YOLO Model**: `yolov4-tiny-logistics_size_416_1`
- **Score Threshold**: 0.5
- **IoU Threshold**: 0.4 (for NMS)
- **Frame Drop Rate**: 60 (processes every 60th frame)

### Changing Frame Processing Rate
To process more or fewer frames, modify the `drop_rate` parameter in `app.py`:
```python
stream = Preprocessing(VIDEO_SOURCE, drop_rate=30)  # Process every 30th frame
```

## Output

Processed frames with bounding box overlays are saved to:
```
storage/detections/
├── frame_1.jpg
├── frame_2.jpg
├── frame_3.jpg
└── ...
```

## Troubleshooting

### Common Issues

1. **"Unable to open video file" error**
   - Ensure FFmpeg is streaming to the correct UDP port
   - Check that the container is running and port 23000 is properly exposed

2. **No detections found**
   - Verify YOLO model files are present in `storage/yolo_models/`
   - Check if score threshold is too high (try lowering to 0.3)

3. **Container exits immediately**
   - Ensure all model files are present and accessible
   - Check Docker logs: `docker logs <container_id>`

4. **Port already in use**
   - Stop any existing containers using port 23000
   - Use a different port: `docker run -p 23001:23000 warehousevision`

### Testing Endpoints

You can verify the service is running by checking if it's listening on UDP port 23000:

```bash
# Check if port is open
netstat -an | grep 23000

# Test with a simple UDP packet (Linux/Mac)
echo "test" | nc -u 127.0.0.1 23000
```

## Development

### Running Locally (without Docker)

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
python app.py
```

### Modifying for Different Use Cases

- **Change input source**: Modify `VIDEO_SOURCE` in `app.py` to use different video files or camera inputs
- **Adjust detection sensitivity**: Modify `SCORE_THRESHOLD` and `IOU_THRESHOLD` parameters
- **Use different models**: Replace model files in `storage/yolo_models/` and update paths in `app.py`

## Architecture

The system consists of three main components:
1. **Preprocessing**: Captures and processes video frames
2. **Detection**: YOLO-based object detection
3. **Post-processing**: Non-Maximum Suppression and result filtering

For more details, see the main project documentation.