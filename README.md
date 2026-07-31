使用深度学习框架目标检测__yolov8训练使用 密集人群人头计数检测数据集 识别密集状态下的头部检测
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5dff36d10a494da7a964d6edddfae35f.png)


密集人群人头计数检测数据集 3118张，yolo和voc两种标注方式![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/30dca9bc7f7848eabeac9a4717e73c11.png)

1类，标注数量：
Head: 95408
image num: 3118![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/391184c76d5e4610ac85c876d6b610d3.png)
1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3a7ce8dbb10b4c7d9c0ca82f14946797.png)
使用YOLOv8训练一个密集人群人头计数检测系统，并利用给定的数据集（包含3118张图像和95408个人头标注）tx同学完成数据集准备、模型训练以及优化评估的全过程。以下是详细的步骤和代码示例，帮助你从头开始构建这个系统。

@[toc]
文字及代码仅供参考。
### 1. 数据集准备

#### 数据集结构

确保你的数据集按照以下结构组织：

- `dataset/train/images/`: 训练图像
- `dataset/train/labels_yolo/`: 对应的YOLO格式标签文件
- `dataset/val/images/`: 验证图像
- `dataset/val/labels_yolo/`: 对应的YOLO格式标签文件

每个YOLO格式的标签文件中的每一行代表一个对象，格式如下：`<class_index> <x_center> <y_center> <width> <height>`，其中坐标和尺寸已经归一化到[0, 1]之间。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3b0b2b13f22c4f3e94c9c033561af991.png)


如果你的数据集是以VOC格式标注的，首先需要将其转换为YOLO格式。下面是一个简单的Python脚本用于转换：

```python
import os
import xml.etree.ElementTree as ET

def convert_voc_to_yolo(voc_dir, yolo_dir):
    if not os.path.exists(yolo_dir):
        os.makedirs(yolo_dir)

    for xml_file in os.listdir(voc_dir):
        if not xml_file.endswith('.xml'):
            continue

        tree = ET.parse(os.path.join(voc_dir, xml_file))
        root = tree.getroot()

        width = int(root.find('size/width').text)
        height = int(root.find('size/height').text)

        with open(os.path.join(yolo_dir, xml_file.replace('.xml', '.txt')), 'w') as f:
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                if class_name != 'Head':
                    continue
                
                xmin = int(obj.find('bndbox/xmin').text)
                ymin = int(obj.find('bndbox/ymin').text)
                xmax = int(obj.find('bndbox/xmax').text)
                ymax = int(obj.find('bndbox/ymax').text)

                x_center = (xmin + (xmax - xmin) / 2) / width
                y_center = (ymin + (ymax - ymin) / 2) / height
                bbox_width = (xmax - xmin) / width
                bbox_height = (ymax - ymin) / height

                f.write(f"0 {x_center} {y_center} {bbox_width} {bbox_height}\n")

# 使用方法
convert_voc_to_yolo('path/to/voc_labels/', 'path/to/yolo_labels/')
```

创建一个`data.yaml`文件来描述数据集路径和类别信息：

```yaml
train: ./dataset/train/images/
val: ./dataset/val/images/

nc: 1  # 类别数量
names: ['Head']  # 类别名称
```

### 2. 安装必要的依赖

确保安装了必要的库：

```bash
pip install ultralytics opencv-python
```

### 3. 模型训练

使用YOLOv8进行模型训练。以下是一个完整的Python脚本，用于加载预训练的YOLOv8模型并开始训练过程。

#### 训练脚本

```python
from ultralytics import YOLO
import os

def train_yolov8_model():
    # 加载预训练的YOLOv8模型
    model = YOLO('yolov8n.pt')  # 或者选择其他变体如'yolov8s.pt', 'yolov8m.pt'等
    
    # 开始训练
    results = model.train(
        data='path/to/data.yaml',  # 数据集配置文件路径
        epochs=100,  # 根据需要调整epoch数
        imgsz=640,  # 输入图像尺寸
        batch=16,  # 批次大小
        name='crowd_counting',  # 实验名称
        save=True,  # 自动保存最佳模型
        exist_ok=True,  # 如果目录存在则不报错
        patience=50,  # 当验证损失不再改善时提前停止训练的轮数
        lr0=0.01,  # 初始学习率
        lrf=0.1,  # 最终学习率（lr0 * lrf）
        optimizer='SGD',  # 优化器类型
        augment=True,  # 启用数据增强
        flipud=0.0,  # 上下翻转概率
        fliplr=0.5,  # 左右翻转概率
        mosaic=1.0,  # Mosaic数据增强的概率
        mixup=0.0,  # MixUp数据增强的概率
        degrees=0.0,  # 旋转角度范围
        translate=0.1,  # 平移比例范围
        scale=0.5,  # 缩放比例范围
        shear=0.0,  # 剪切变换角度范围
        perspective=0.0,  # 透视变换比例
        dropout=0.0,  # Dropout比例
        hsv_h=0.015,  # HSV色调变化比例
        hsv_s=0.7,  # HSV饱和度变化比例
        hsv_v=0.4,  # HSV亮度变化比例
        copy_paste=0.0,  # Copy-Paste数据增强的概率
        cache=True,  # 使用缓存加速训练
        device='',  # 使用GPU或CPU ('cuda' or 'cpu')
        workers=8,  # 数据加载的工作线程数
        project='runs/detect',  # 保存结果的项目目录
        entity=None,  # WandB实体名
        upload_dataset=False,  # 是否上传数据集到WandB
        bbox_interval=-1,  # Bbox日志间隔
        artifact_alias="latest",  # 版本控制别名
        multi_scale=False,  # 多尺度训练
        sync_bn=False,  # 同步BN
        cos_lr=False,  # 使用余弦退火学习率调度
        single_cls=False,  # 单类模式
        rect=False,  # 矩形训练
        resume=False,  # 恢复训练
        freeze=[0],  # 冻结层的数量
        verbose=True,  # 显示详细输出
        seed=0,  # 随机种子
        linear_lr=False,  # 线性学习率
        overlap_mask=True,  # 掩码重叠
        mask_ratio=4,  # 掩码比例
        v5_metric=False  # 使用YOLOv5的评估指标
    )

if __name__ == "__main__":
    train_yolov8_model()
```

### 4. 优化与评估

训练完成后，可以使用验证集评估模型性能：

```python
from ultralytics import YOLO

def validate_model():
    model = YOLO('runs/detect/crowd_counting/weights/best.pt')  # 加载最佳模型
    metrics = model.val()  # 进行验证
    print(metrics.box.map)  # 输出mAP值作为性能指标之一

if __name__ == "__main__":
    validate_model()
```

### 5. 构建人群计数系统（可选）

如果需要将模型集成到一个实际应用中，可以使用PyQt5构建用户界面，支持视频、图片文件选择及摄像头实时检测：

```python
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
import cv2
from ultralytics import YOLO

class CrowdCountingApp(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = YOLO('runs/detect/crowd_counting/weights/best.pt')  # 加载训练好的模型

    def initUI(self):
        self.setWindowTitle('Crowd Counting System')
        layout = QVBoxLayout()

        self.imageLabel = QLabel(self)
        layout.addWidget(self.imageLabel)

        btn_load_image = QPushButton('Load Image', self)
        btn_load_image.clicked.connect(self.loadImage)
        layout.addWidget(btn_load_image)

        btn_start_camera = QPushButton('Start Camera', self)
        btn_start_camera.clicked.connect(self.startCamera)
        layout.addWidget(btn_start_camera)

        self.setLayout(layout)

    def loadImage(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Open file', '', "Image files (*.jpg *.png)")
        if fname:
            pixmap = QPixmap(fname)
            self.imageLabel.setPixmap(pixmap.scaled(self.imageLabel.size(), aspectRatioMode=1))
            self.detectHeads(fname)  # 调用检测函数

    def detectHeads(self, image_path):
        results = self.model.predict(image_path, conf=0.5)
        count = 0
        for result in results:
            for box in result.boxes:
                cls, conf = box.cls.item(), box.conf.item()
                label = self.model.model.names[int(cls)]
                print(f"Detected {label} with confidence {conf:.2f}")
                count += 1
        print(f"Total heads detected: {count}")

    def startCamera(self):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model.predict(frame, conf=0.5)
            for result in results:
                for box in result.boxes:
                    cls, conf = box.cls.item(), box.conf.item()
                    label = self.model.model.names[int(cls)]
                    x1, y1, x2, y2 = map(int, box.xyxy)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            p = convert_to_Qt_format.scaled(640, 480, aspectRatioMode=1)
            self.imageLabel.setPixmap(QPixmap.fromImage(p))

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

app = QApplication(sys.argv)
ex = CrowdCountingApp()
ex.show()
sys.exit(app.exec_())
```


