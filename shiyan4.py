from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import os


def detect_shared_bikes(image_path, output_path='result_bike.jpg'):
    """
    使用 YOLOv8 检测校园共享单车
    """
    # 1. 检查图片是否存在
    if not os.path.exists(image_path):
        print(f"错误：找不到图片 {image_path}")
        return

    # 2. 加载模型
    # 'yolov8n.pt' 是一个轻量级预训练模型，首次运行时会自动从网络下载（约6MB）
    # 它是在 COCO 数据集上训练的，完全符合题目要求
    print("正在加载 YOLOv8 模型...")
    model = YOLO('yolov8n.pt')

    # 3. 读取图片
    # OpenCV 读取的是 BGR 格式
    original_img = cv2.imread(image_path)

    # 4. 进行预测
    # classes=[1] 指定只检测 'bicycle' (自行车) 这一类。
    # 在 COCO 数据集中，0: person, 1: bicycle, 2: car ...
    print("正在检测...")
    results = model.predict(source=original_img, save=False, conf=0.25, classes=[1])

    # 5. 绘制结果
    # results[0].plot() 会自动把检测框画在图上
    annotated_frame = results[0].plot()

    # 6. 显示结果 (使用 Matplotlib，因为 OpenCV 窗口有时候会卡)
    # 将 BGR 转回 RGB 用于显示
    rgb_img = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 8))
    plt.imshow(rgb_img)
    plt.title(f"Detected {len(results[0].boxes)} Bicycles")
    plt.axis('off')

    # 保存结果
    plt.savefig(output_path)
    print(f"检测完成！结果已保存至 {output_path}")
    plt.show()

    # 7. 打印详细信息（符合题目要求的“算法分析”部分数据）
    print("\n=== 检测详情 ===")
    for box in results[0].boxes:
        # 获取坐标
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        # 获取置信度
        conf = box.conf[0].item()
        print(f"发现单车 - 置信度: {conf:.2f}, 位置: [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")


if __name__ == "__main__":
    # 请将此处替换为你拍摄的共享单车图片路径
    my_image_path = r'F:\shijue\bike2.png'

    detect_shared_bikes(my_image_path)