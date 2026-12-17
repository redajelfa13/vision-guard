import argparse
import os
import random
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import torch
import cv2

app = Flask(__name__)

# Folders
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Use GPU if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Load models
# Fine-tuned road-sign weights are not in the repo: pass --weights or put them in weights/best.pt
parser = argparse.ArgumentParser()
parser.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'best.pt'))
weights = parser.parse_known_args()[0].weights

custom_model = None
if os.path.isfile(weights):
    custom_model = torch.hub.load('yolov5', 'custom', path=weights, source='local')
    custom_model.to(device).eval()
else:
    print(f"No road-sign weights at {weights}: only the COCO model is available")
coco_model = torch.hub.load('yolov5', 'yolov5s', source='local')
coco_model.to(device).eval()

NO_WEIGHTS = 'The road-sign model is not loaded. Start the app with --weights path/to/best.pt, or choose the COCO model.'


@app.route('/')
def landing():
    return render_template('landing.html')


@app.route('/detect-image', methods=['GET', 'POST'])
def detect_image():
    from PIL import Image

    if request.method == 'POST':
        if 'file' not in request.files or 'model_choice' not in request.form:
            return redirect(url_for('detect_image'))

        file = request.files['file']
        model_choice = request.form['model_choice']

        if file.filename == '':
            return redirect(url_for('detect_image'))

        img_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(img_path)

        model = custom_model if model_choice == 'custom' else coco_model
        if model is None:
            return NO_WEIGHTS, 400
        results = model(img_path)
        results.render()

        output_path = os.path.join(OUTPUT_FOLDER, 'output.jpg')
        Image.fromarray(results.ims[0]).convert("RGB").save(output_path)

        return render_template('detect-image.html', result_img=True, random=random.random(), model_used=model_choice)

    return render_template('detect-image.html')


@app.route('/detect-video')
def detect_video():
    return render_template('detect-video.html')


@app.route('/process-video', methods=['POST'])
def process_video():
    if 'file' not in request.files or 'model_choice' not in request.form:
        return redirect(url_for('detect_video'))

    file = request.files['file']
    model_choice = request.form['model_choice']

    if file.filename == '':
        return redirect(url_for('detect_video'))

    video_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(video_path)

    model = custom_model if model_choice == 'custom' else coco_model
    if model is None:
        return NO_WEIGHTS, 400

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    output_video_path = os.path.join(OUTPUT_FOLDER, 'output_video.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection on the frame
        results = model(frame)

        # Check what was detected (optional debug)
        # print(results.pandas().xyxy[0])  # Uncomment for debugging

        # Render results
        results.render()

        # Annotated frame is in results.ims[0]
        annotated_frame = results.ims[0]

        # Resize to match output video resolution if needed
        if annotated_frame.shape[:2] != (height, width):
            annotated_frame = cv2.resize(annotated_frame, (width, height))

        out.write(annotated_frame)

    cap.release()
    out.release()

    return render_template(
        'detect-video.html',
        result_video=True,
        model_used=model_choice,
        random=random.random()
    )


@app.route('/styles/<path:filename>')
def serve_styles(filename):
    return send_from_directory('styles', filename)


if __name__ == '__main__':
    app.run(debug=True)