# VisionGuard

This is a prototype. No benchmark results (mAP, precision, recall, speed) are included yet.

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
python app.py --weights path/to/best.pt   # with your road-sign weights
```

The fine-tuned road-sign weights are not in the repo, so without them only the COCO model is available. To train them, put your images and labels in `datasets/road_signs/` (`images/train`, `images/val`, `labels/train`, `labels/val`), use `road_signs.yaml` with the [YOLOv5 guide](https://docs.ultralytics.com/yolov5/tutorials/train_custom_data/), then pass your `best.pt` with `--weights` or copy it to `weights/best.pt`.
