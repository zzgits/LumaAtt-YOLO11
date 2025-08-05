import os
import random
import xml.etree.ElementTree as ET
from shutil import copyfile

# 设置路径
voc_root = 'RTTS'
yolo_root = 'RTTS_YOLO'

# 创建YOLO目录结构
os.makedirs(os.path.join(yolo_root, 'images', 'train'), exist_ok=True)
os.makedirs(os.path.join(yolo_root, 'images', 'val'), exist_ok=True)
os.makedirs(os.path.join(yolo_root, 'images', 'test'), exist_ok=True)
os.makedirs(os.path.join(yolo_root, 'labels', 'train'), exist_ok=True)
os.makedirs(os.path.join(yolo_root, 'labels', 'val'), exist_ok=True)
os.makedirs(os.path.join(yolo_root, 'labels', 'test'), exist_ok=True)

# 获取所有XML文件
xml_files = [f for f in os.listdir(os.path.join(voc_root, 'Annotations')) if f.endswith('.xml')]
random.shuffle(xml_files)

# 划分比例 (70%训练, 15%验证, 15%测试)
total = len(xml_files)
train_count = int(0.7 * total)
val_count = int(0.15 * total)
test_count = total - train_count - val_count

# 类别映射
class_mapping = {
    'person': 0,
    'car': 1,
    'bus': 2,
    'bicycle': 3,
    'motorbike': 4
}

def convert_annotation(xml_file, output_dir):
    try:
        tree = ET.parse(os.path.join(voc_root, 'Annotations', xml_file))
        root = tree.getroot()
        
        image_name = root.find('filename').text
        img_width = int(root.find('size/width').text)
        img_height = int(root.find('size/height').text)
        
        # 处理图片路径（适应不同扩展名）
        image_base = os.path.splitext(image_name)[0]
        img_found = False
        for ext in ['.jpg', '.jpeg', '.png']:
            src_img = os.path.join(voc_root, 'JPEGImages', image_base + ext)
            if os.path.exists(src_img):
                dst_img = os.path.join(yolo_root, 'images', output_dir, image_base + '.jpg')
                copyfile(src_img, dst_img)
                img_found = True
                break
        
        if not img_found:
            print(f"警告: 未找到图片 {image_name} 的对应文件")
            return
        
        # 创建YOLO格式的标签文件
        txt_file = os.path.splitext(xml_file)[0] + '.txt'
        with open(os.path.join(yolo_root, 'labels', output_dir, txt_file), 'w') as f:
            for obj in root.iter('object'):
                cls = obj.find('name').text
                if cls not in class_mapping:
                    continue  # 跳过未定义的类别
                cls_id = class_mapping[cls]
                
                xmlbox = obj.find('bndbox')
                x_min = float(xmlbox.find('xmin').text)
                y_min = float(xmlbox.find('ymin').text)
                x_max = float(xmlbox.find('xmax').text)
                y_max = float(xmlbox.find('ymax').text)
                
                # 边界检查
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(img_width, x_max)
                y_max = min(img_height, y_max)
                
                # 转换为YOLO格式
                x_center = ((x_min + x_max) / 2) / img_width
                y_center = ((y_min + y_max) / 2) / img_height
                width = (x_max - x_min) / img_width
                height = (y_max - y_min) / img_height
                
                # 验证归一化值
                if x_center > 1 or y_center > 1 or width > 1 or height > 1:
                    print(f"警告: {xml_file} 中有超出边界的标注")
                    continue
                
                f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    except Exception as e:
        print(f"处理文件 {xml_file} 时出错: {str(e)}")

# 处理数据集
print("开始转换数据集...")
for i, xml_file in enumerate(xml_files):
    if i < train_count:
        convert_annotation(xml_file, 'train')
    elif i < train_count + val_count:
        convert_annotation(xml_file, 'val')
    else:
        convert_annotation(xml_file, 'test')

# 创建data.yaml文件
with open(os.path.join(yolo_root, 'data.yaml'), 'w') as f:
    f.write(f"train: {os.path.join(yolo_root, 'images', 'train')}\n")
    f.write(f"val: {os.path.join(yolo_root, 'images', 'val')}\n")
    f.write(f"test: {os.path.join(yolo_root, 'images', 'test')}\n\n")
    f.write(f"nc: {len(class_mapping)}\n")
    f.write("names: ['person', 'car', 'bus', 'bicycle', 'motorbike']\n")

print("\n转换完成！统计信息:")
print(f"总样本数: {total}")
print(f"训练集: {train_count}个 ({train_count/total:.1%})")
print(f"验证集: {val_count}个 ({val_count/total:.1%})")
print(f"测试集: {test_count}个 ({test_count/total:.1%})")