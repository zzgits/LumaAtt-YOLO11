

# # 数据集路径
# image_dir = "/media/psdz/D1/zhangchi/media/yolo11-250301/ultralytics-yolo11-main/detect-exdark"  # 图片文件夹路径
# label_dir = "/media/psdz/D1/zhangchi/media/yolo11-250301/ultralytics-yolo11-main/detect-exdark/label"  # TXT 标注文件夹路径
# output_dir = "/media/psdz/D1/zhangchi/media/yolo11-250301/ultralytics-yolo11-main/detect-exdark/output"  # 输出带检测框图片的文件夹路径
import os
import cv2
import numpy as np

# 定义类别名称和颜色
CLASS_NAMES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", 
    "Cat", "Chair", "Cup", "Dog", "Motorbike", 
    "People", "Table"
]

# 为每个类别分配唯一的颜色
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (128, 0, 0), (0, 128, 0), (0, 0, 128),
    (128, 128, 0), (128, 0, 128), (0, 128, 128)
]

def parse_yolo_label(label_path, img_width, img_height):
    """解析 YOLO 格式的标注文件"""
    if not os.path.exists(label_path):
        print(f"警告: 标签文件 {label_path} 不存在")
        return []
    
    boxes = []
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    # 尝试自动检测标签格式
    is_yolo_format = True
    if lines:
        first_line = lines[0].strip()
        if first_line and not first_line[0].isdigit():
            is_yolo_format = False
    
    if is_yolo_format:
        # 处理 YOLO 格式 (class_id x_center y_center width height)
        print(f"检测到 YOLO 格式标签: {label_path}")
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            if not line[0].isdigit():
                print(f"警告: 跳过标签文件 {label_path} 中的无效行: '{line}'")
                continue
                
            parts = line.split()
            
            if len(parts) < 5:
                print(f"警告: 跳过标签文件 {label_path} 中的不完整行: '{line}'")
                continue
                
            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                if class_id < 0 or class_id >= len(CLASS_NAMES):
                    print(f"警告: 标签文件 {label_path} 中的类别ID {class_id} 超出范围")
                    continue
                    
                if x_center < 0 or x_center > 1 or y_center < 0 or y_center > 1:
                    print(f"警告: 标签文件 {label_path} 中的中心点坐标超出范围: ({x_center}, {y_center})")
                    continue
                    
                if width < 0 or width > 1 or height < 0 or height > 1:
                    print(f"警告: 标签文件 {label_path} 中的宽高超出范围: ({width}, {height})")
                    continue
                    
                x1 = int((x_center - width / 2) * img_width)
                y1 = int((y_center - height / 2) * img_height)
                x2 = int((x_center + width / 2) * img_width)
                y2 = int((y_center + height / 2) * img_height)
                
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_width - 1, x2)
                y2 = min(img_height - 1, y2)
                
                boxes.append((class_id, x1, y1, x2, y2))
            except ValueError as e:
                print(f"警告: 解析标签文件 {label_path} 时出错: {e}")
                continue
            except Exception as e:
                print(f"警告: 处理标签文件 {label_path} 时发生未知错误: {e}")
                continue
    else:
        # 处理 VOC 格式 (class_name xmin ymin xmax ymax ...)
        print(f"检测到 VOC 格式标签: {label_path}")
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split()
            
            if len(parts) < 5:
                print(f"警告: 跳过标签文件 {label_path} 中的不完整行: '{line}'")
                continue
                
            try:
                class_name = parts[0]
                if class_name not in CLASS_NAMES:
                    print(f"警告: 标签文件 {label_path} 中的未知类别: '{class_name}'")
                    continue
                    
                class_id = CLASS_NAMES.index(class_name)
                
                # 尝试提取边界框坐标
                # 格式可能是: class xmin ymin xmax ymax ...
                x1 = int(float(parts[1]))
                y1 = int(float(parts[2]))
                x2 = int(float(parts[3]))
                y2 = int(float(parts[4]))
                
                # 确保坐标有效
                x1 = max(0, min(x1, img_width - 1))
                y1 = max(0, min(y1, img_height - 1))
                x2 = max(0, min(x2, img_width - 1))
                y2 = max(0, min(y2, img_height - 1))
                
                # 确保 x1 < x2, y1 < y2
                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1
                    
                boxes.append((class_id, x1, y1, x2, y2))
            except ValueError as e:
                print(f"警告: 解析标签文件 {label_path} 时出错: {e}")
                continue
            except Exception as e:
                print(f"警告: 处理标签文件 {label_path} 时发生未知错误: {e}")
                continue
    
    return boxes

def draw_boxes_on_image(image, boxes, class_names, colors):
    """在图像上绘制边界框和标签"""
    for box in boxes:
        class_id, x1, y1, x2, y2 = box
        
        # 绘制边界框
        color = colors[class_id % len(colors)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # 准备标签文本
        label = f"{class_names[class_id]}"
        
        # 绘制标签背景
        label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        y_label = max(y1, label_size[1])
        cv2.rectangle(image, (x1, y_label - label_size[1]),
                     (x1 + label_size[0], y_label + base_line),
                     color, cv2.FILLED)
        
        # 绘制标签文本
        cv2.putText(image, label, (x1, y_label),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    return image

def process_image(image_path, label_path, output_path=None):
    """处理单个图像及其标注"""
    # 读取图像
    if not os.path.exists(image_path):
        print(f"错误: 图像文件 {image_path} 不存在")
        return
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误: 无法读取图像 {image_path}")
        return
    
    img_height, img_width = image.shape[:2]
    
    # 解析标签
    boxes = parse_yolo_label(label_path, img_width, img_height)
    
    if not boxes:
        print(f"警告: 在标签文件 {label_path} 中未找到有效标注")
    
    # 绘制边界框
    image_with_boxes = draw_boxes_on_image(image.copy(), boxes, CLASS_NAMES, COLORS)
    
    # 保存或显示结果
    if output_path:
        cv2.imwrite(output_path, image_with_boxes)
        print(f"已保存结果到 {output_path}")
    else:
        cv2.imshow("YOLO Annotations", image_with_boxes)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return image_with_boxes

def process_directory(image_dir, label_dir, output_dir=None):
    """处理目录中的所有图像及其标注"""
    # 确保输出目录存在
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取所有图像文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = [f for f in os.listdir(image_dir) 
                  if os.path.isfile(os.path.join(image_dir, f)) 
                  and os.path.splitext(f)[1].lower() in image_extensions]
    
    print(f"找到 {len(image_files)} 张图像")
    
    # 处理每张图像
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        
        # 构建对应的标签文件路径 - 保留完整的图像文件名，包括扩展名
        label_file = f"{image_file}.txt"
        label_path = os.path.join(label_dir, label_file)
        
        # 构建输出路径
        output_path = None
        if output_dir:
            # 从完整图像文件名中提取基础名称
            base_name = os.path.splitext(image_file)[0]
            output_path = os.path.join(output_dir, f"{base_name}_annotated.jpg")
        
        print(f"处理: {image_file}")
        process_image(image_path, label_path, output_path)

if __name__ == "__main__":
    # 修改下面的路径来处理你的数据
    # 示例1: 处理单个图像
    SINGLE_IMAGE_MODE = False  # 设置为 True 处理单张图像，False 处理目录
    
    if SINGLE_IMAGE_MODE:
        # 单张图像路径
        IMAGE_PATH = "path/to/your/image.jpg"
        LABEL_PATH = "path/to/your/image.jpg.txt"
        OUTPUT_PATH = "path/to/save/annotated_image.jpg"
        
        process_image(IMAGE_PATH, LABEL_PATH, OUTPUT_PATH)
    else:
         
        IMAGE_DIR = ""
        LABEL_DIR = ""
        OUTPUT_DIR = ""
        
        process_directory(IMAGE_DIR, LABEL_DIR, OUTPUT_DIR)    