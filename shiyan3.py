import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# 加载模型
model = load_model('results/cnn_mnist_model.h5')

#对多行进行处理
def sort_contours_by_lines(contours, method="left-to-right"):

    # 初始化 bounding boxes
    bounding_boxes = [cv2.boundingRect(c) for c in contours]

    # 如果没有轮廓，返回空
    if len(contours) == 0:
        return [], []

    # 将 contours 和 bounding_boxes 打包
    cnts_boxes = zip(contours, bounding_boxes)

    # 1. 先按 Y 坐标（从上到下）进行粗略排序
    # 这里的 key 是 y 坐标
    cnts_boxes = sorted(cnts_boxes, key=lambda b: b[1][1])

    # 2. 对行进行聚类
    # 我们需要判断两个数字是否在“同一行”。如果 Y 坐标差值小于某个阈值（例如高度的一半），算同一行。
    rows = []
    current_row = []

    # 取第一个作为基准
    current_row.append(cnts_boxes[0])
    last_y = cnts_boxes[0][1][1]
    last_h = cnts_boxes[0][1][3]

    for i in range(1, len(cnts_boxes)):
        c, box = cnts_boxes[i]
        x, y, w, h = box

        # 阈值判断：如果当前字符的 Y 与上一行基准 Y 的差距小于字符高度的一半，认为在同一行
        # 这里取平均高度作为参考会更稳健，但简单起见用上一字符高度
        if abs(y - last_y) < (last_h + h) / 2 * 0.5:  # 0.5 是容差系数
            current_row.append((c, box))
        else:
            # 换行了，先把上一行按 X 排序存入结果
            rows.append(sorted(current_row, key=lambda b: b[1][0]))
            current_row = [(c, box)]
            last_y = y
            last_h = h

    # 添加最后一行
    rows.append(sorted(current_row, key=lambda b: b[1][0]))

    # 展平列表
    final_sorted = []
    for row in rows:
        for item in row:
            final_sorted.append(item)

    # 解包
    final_contours = [item[0] for item in final_sorted]
    final_boxes = [item[1] for item in final_sorted]

    return final_contours, final_boxes


def recognize_single_digit(digit_img):
    # 归一化并预测
    digit_img = digit_img.astype('float32') / 255.0
    input_data = np.reshape(digit_img, (1, 28, 28, 1))
    prediction = model.predict(input_data, verbose=0)  # verbose=0 静默预测
    return np.argmax(prediction)


def recognize_full_id(image_path, result_image_path='results/recognized_full_id.png'):
    img = cv2.imread(image_path)
    if img is None: raise ValueError("图片未找到")

    # 1. 预处理
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 高斯模糊去除噪点
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 自适应阈值或 Otsu 二值化 (效果通常比固定阈值好)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # === 关键改进：笔画加粗 ===
    # 手写数字笔画通常比 MNIST 细，膨胀(Dilation)可以让笔画变粗
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.dilate(binary, kernel, iterations=1)

    # 2. 查找轮廓
    contours, _ = cv2.findContours(binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0: raise ValueError("未找到轮廓")

    # === 处理多行） ===
    contours, boxes = sort_contours_by_lines(contours)

    recognized_digits = []

    # 用于画图
    debug_img = img.copy()

    for i, (x, y, w, h) in enumerate(boxes):
        # 过滤过小的噪点
        if w < 10 or h < 10: continue

        # 提取 ROI
        roi = binary[y:y + h, x:x + w]

        # 保持比例缩放到 20x20 (留出边距)
        h_roi, w_roi = roi.shape
        scale = 20.0 / max(h_roi, w_roi)
        new_w = int(w_roi * scale)
        new_h = int(h_roi * scale)
        roi_resized = cv2.resize(roi, (new_w, new_h))

        # 创建 28x28 黑底画布
        padded = np.zeros((28, 28), dtype=np.uint8)

        # 计算居中坐标 (MNIST 是重心居中，这里用几何中心代替，通常够用)
        x_pad = (28 - new_w) // 2
        y_pad = (28 - new_h) // 2
        padded[y_pad:y_pad + new_h, x_pad:x_pad + new_w] = roi_resized

        # 识别
        digit = recognize_single_digit(padded)
        recognized_digits.append(str(digit))

        # 在原图上标记顺序，方便调试
        cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # 标出识别结果和序号
        cv2.putText(debug_img, f"{i}:{digit}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # 显示结果
    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(debug_img, cv2.COLOR_BGR2RGB))
    plt.title(f"Recognized: {''.join(recognized_digits)}")
    plt.axis('off')
    plt.show()

    return "".join(recognized_digits)


# 运行
if __name__ == "__main__":

    path = r'F:\shijue\2023217547.jpg'


    try:
        print(f"识别结果: {recognize_full_id(path)}")
    except Exception as e:
        print(f"出错: {e}")