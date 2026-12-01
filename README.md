# VisionGuard

Flask app for detecting road signs, vehicles and pedestrians in images and videos with YOLOv5.

- Road signs: YOLOv5 fine-tuned on 4 classes (traffic light, stop, speed limit, crosswalk)
- General scene: pretrained YOLOv5s (COCO)
- Video frames are annotated with OpenCV and returned as MP4. Uses CUDA when available.

## Files

```
app.py            Flask routes for image and video detection
CONVERT.PY        Pascal VOC XML → YOLO labels
road_signs.yaml   dataset config
templates/        pages
styles/           CSS
```

## Run

```bash
git clone https://github.com/ultralytics/yolov5.git
pip install -r yolov5/requirements.txt flask opencv-python
python app.py   # http://127.0.0.1:5000
```

The fine-tuned road-sign weights are not in the repo. Train with `road_signs.yaml` following the [YOLOv5 guide](https://docs.ultralytics.com/yolov5/tutorials/train_custom_data/), then point `custom_model` in `app.py` to your `best.pt`.
