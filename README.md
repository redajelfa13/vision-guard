# VisionGuard: Real-Time Road Scene Detection

**A Flask web app that detects road signs, vehicles and pedestrians in images and videos using YOLOv5.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)

## Features

- **Two detection models you can switch between in the UI:**
  - **Road signs:** YOLOv5 fine-tuned on 4 classes: `trafficlight`, `stop`, `speedlimit`, `crosswalk`
  - **General scene:** pretrained YOLOv5s (COCO) for vehicles, pedestrians and other everyday objects
- **Image detection:** upload a photo and get it back with bounding boxes
- **Video detection:** upload a video; every frame is annotated with OpenCV and returned as an MP4
- Runs on GPU (CUDA) when available, otherwise on CPU

## How it works

1. **Dataset preparation:** `CONVERT.PY` converts Pascal VOC XML annotations to YOLO label format (normalized `x, y, w, h`).
2. **Training:** YOLOv5 fine-tuned with `road_signs.yaml` (4 classes).
3. **Serving:** `app.py` loads both models through `torch.hub` and serves the Flask pages in `templates/`.

```
├── app.py              # Flask app: routes for image and video detection
├── CONVERT.PY          # VOC XML → YOLO label converter
├── road_signs.yaml     # YOLOv5 dataset config (4 classes)
├── templates/          # landing, image and video pages
└── styles/             # CSS
```

## Run locally

```bash
git clone https://github.com/redajelfa13/vision-guard.git
cd vision-guard
git clone https://github.com/ultralytics/yolov5.git
pip install -r yolov5/requirements.txt flask opencv-python
```

Point `custom_model` in `app.py` to your fine-tuned weights (`best.pt` from `yolov5/runs/train/<exp>/weights/`), then run:

```bash
python app.py
# open http://127.0.0.1:5000
```

> The fine-tuned road-sign weights are not included in this repository. To retrain, follow the [YOLOv5 training guide](https://docs.ultralytics.com/yolov5/tutorials/train_custom_data/) with `road_signs.yaml`.

## Author

Reda Jelfa, [LinkedIn](https://linkedin.com/in/reda-jelfa)
