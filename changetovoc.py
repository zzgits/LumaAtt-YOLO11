import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from glob import glob
from PIL import Image

# 您的12个类别（顺序必须与YOLO的class_id对应）
CLASS_NAMES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", 
    "Cat", "Chair", "Cup", "Dog", "Motorbike", 
    "People", "Table"
]

def find_image(base_name, search_dirs):
    """智能查找图像文件（支持多格式）"""
    for dir_path in search_dirs:
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            img_path = os.path.join(dir_path, base_name + ext)
            if os.path.exists(img_path):
                return img_path
    return None

def yolo_to_voc(yolo_paths, voc_anno_dir, img_search_dirs):
    os.makedirs(voc_anno_dir, exist_ok=True)
    
    for yolo_file in yolo_paths:
        base_name = os.path.splitext(os.path.basename(yolo_file))[0]
        img_file = find_image(base_name, img_search_dirs)
        
        if not img_file:
            print(f"[警告] 未找到图像: {base_name}")
            continue

        try:
            with Image.open(img_file) as img:
                width, height = img.size
        except Exception as e:
            print(f"[错误] 无法读取 {img_file}: {e}")
            continue

        # 创建XML结构
        anno = ET.Element('annotation')
        ET.SubElement(anno, 'filename').text = os.path.basename(img_file)
        
        size = ET.SubElement(anno, 'size')
        ET.SubElement(size, 'width').text = str(width)
        ET.SubElement(size, 'height').text = str(height)
        ET.SubElement(size, 'depth').text = '3'

        # 解析YOLO标签
        with open(yolo_file, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                
                # 转换为VOC坐标
                xmin = int((x - w/2) * width)
                ymin = int((y - h/2) * height)
                xmax = int((x + w/2) * width)
                ymax = int((y + h/2) * height)
                
                # 边界检查
                xmin, ymin = max(0, xmin), max(0, ymin)
                xmax, ymax = min(width-1, xmax), min(height-1, ymax)
                
                # 添加对象
                obj = ET.SubElement(anno, 'object')
                ET.SubElement(obj, 'name').text = CLASS_NAMES[class_id]
                ET.SubElement(obj, 'difficult').text = '0'
                
                bbox = ET.SubElement(obj, 'bndbox')
                ET.SubElement(bbox, 'xmin').text = str(xmin)
                ET.SubElement(bbox, 'ymin').text = str(ymin)
                ET.SubElement(bbox, 'xmax').text = str(xmax)
                ET.SubElement(bbox, 'ymax').text = str(ymax)

        # 保存XML
        xml_str = minidom.parseString(ET.tostring(anno)).toprettyxml(indent="  ")
        with open(os.path.join(voc_anno_dir, base_name + '.xml'), 'w') as f:
            f.write(xml_str)

if __name__ == "__main__":
    # 配置路径
    LABEL_DIRS = [
        'ExDark_Dataset/output/labels/train',
        'ExDark_Dataset/output/labels/val',
        'ExDark_Dataset/output/labels/test'
    ]
    IMG_DIRS = [
        'ExDark_Dataset/output/images/train',
        'ExDark_Dataset/output/images/val',
        'ExDark_Dataset/output/images/test'
    ]
    
    # 获取所有YOLO标签文件
    yolo_files = []
    for dir_path in LABEL_DIRS:
        yolo_files.extend(glob(os.path.join(dir_path, '*.txt')))
    
    # 执行转换
    yolo_to_voc(
        yolo_paths=yolo_files,
        voc_anno_dir='VOCdevkit/VOC2007/Annotations',
        img_search_dirs=IMG_DIRS
    )