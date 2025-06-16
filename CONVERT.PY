import os
import xml.etree.ElementTree as ET

# Define your 4 classes
classes = ['trafficlight', 'stop', 'speedlimit', 'crosswalk']

# Set your directories
input_dir = 'annotations'  # Folder with XML files
output_dir = 'labels'      # Folder to save YOLO .txt files
os.makedirs(output_dir, exist_ok=True)

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    return x*dw, y*dh, w*dw, h*dh

# Process each XML file
for file in os.listdir(input_dir):
    if not file.endswith('.xml'):
        continue

    xml_path = os.path.join(input_dir, file)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Get image dimensions
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    # Prepare output lines
    yolo_lines = []
    for obj in root.iter('object'):
        cls_name = obj.find('name').text.strip().lower().replace(" ", "")
        if cls_name not in classes:
            print(f"⚠️ Unknown class '{cls_name}' in {file}, skipping...")
            continue
        cls_id = classes.index(cls_name)

        xmlbox = obj.find('bndbox')
        b = [
            int(xmlbox.find('xmin').text),
            int(xmlbox.find('ymin').text),
            int(xmlbox.find('xmax').text),
            int(xmlbox.find('ymax').text)
        ]
        bb = convert((w, h), b)
        yolo_lines.append(f"{cls_id} {' '.join(map(str, bb))}")

    # Save YOLO annotation
    txt_file = os.path.join(output_dir, file.replace('.xml', '.txt'))
    with open(txt_file, 'w') as f:
        f.write("\n".join(yolo_lines))
