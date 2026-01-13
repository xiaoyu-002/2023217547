import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def enhance_lane_contrast(image):
    """
    [关键步骤] 颜色提取 + 形态学膨胀
    """
    # 1. 转换到 HLS 颜色空间
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)

    # 2. 提取白色 (防止路面反光被误识别，范围稍微收紧)
    lower_white = np.array([0, 220, 0])
    upper_white = np.array([255, 255, 255])
    mask_white = cv2.inRange(hls, lower_white, upper_white)

    # 3. 提取黄色 (校园道路通常是黄线)
    lower_yellow = np.array([10, 0, 90])
    upper_yellow = np.array([40, 255, 255])
    mask_yellow = cv2.inRange(hls, lower_yellow, upper_yellow)

    # 4. 合并掩膜
    mask_combined = cv2.bitwise_or(mask_white, mask_yellow)

    # === 膨胀操作 (Dilation) ===
    # 将断断续续的细线变粗，连接起来。
    kernel = np.ones((3, 3), np.uint8)
    mask_combined = cv2.dilate(mask_combined, kernel, iterations=2)

    return mask_combined


def region_of_interest(image):
    height, width = image.shape
    # 定义梯形 ROI，覆盖主路面
    polygons = np.array([
        [
            (0, height),  # 左下
            (width, height),  # 右下
            (int(width * 0.65), int(height * 0.55)),  # 右上
            (int(width * 0.35), int(height * 0.55))  # 左上
        ]
    ])

    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def make_coordinates(image, line_parameters):
    """
    根据斜率和截距，计算用于绘图的线段端点坐标 (x1, y1, x2, y2)
    线段从图像底部一直延伸到 ROI 的上边界附近。
    """
    slope, intercept = line_parameters
    y1 = image.shape[0]  # 线段起点在图像最底部
    y2 = int(y1 * 0.6)  # 线段终点在图像中上部 (与 ROI 高度一致)
    # 根据 y = mx + b 推导出 x = (y - b) / m
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])


def average_slope_intercept(image, lines):
    """
    [新加入的核心优化]
    将所有杂乱的线段分为左右两组，并计算平均线。
    """
    left_fit = []
    right_fit = []

    if lines is None:
        return None

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        # 使用 np.polyfit 拟合一条直线，得到斜率和截距
        # deg=1 表示拟合一次函数 (直线) y = mx + b
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        # 根据斜率正负划分左右车道线
        # 图像坐标系中，y轴向下为正。
        # 左车道线向左上方倾斜，斜率 < 0
        # 右车道线向右上方倾斜，斜率 > 0
        # 增加一个阈值判断，排除过于水平的线（再次过滤）
        if slope < -0.5:
            left_fit.append((slope, intercept))
        elif slope > 0.5:
            right_fit.append((slope, intercept))

    averaged_lines = []
    # 如果检测到了左侧线段，计算平均值并生成坐标
    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        averaged_lines.append(make_coordinates(image, left_fit_average))

    # 如果检测到了右侧线段，计算平均值并生成坐标
    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        averaged_lines.append(make_coordinates(image, right_fit_average))

    return np.array(averaged_lines) if averaged_lines else None


def pipeline(image_path):
    if not os.path.exists(image_path):
        print(f"错误：找不到文件 {image_path}")
        return

    # 读取并调整大小
    original_image = cv2.imread(image_path)
    original_image = cv2.resize(original_image, (960, 540))

    # 1. 颜色增强 + 膨胀
    binary_mask = enhance_lane_contrast(original_image)

    # 2. 高斯模糊
    blur = cv2.GaussianBlur(binary_mask, (5, 5), 0)

    # 3. Canny 边缘检测
    canny_edges = cv2.Canny(blur, 50, 150)

    # 4. ROI 裁剪
    cropped_edges = region_of_interest(canny_edges)

    # 5. 霍夫变换 (保持高灵敏度，检测更多线段供后续平均)
    lines = cv2.HoughLinesP(
        cropped_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=10,
        minLineLength=10,
        maxLineGap=150
    )

    # 6. [优化] 计算平均车道线
    # 我们不再直接画出霍夫变换的结果，而是画出平均后的线
    averaged_lines = average_slope_intercept(original_image, lines)

    # 7. 绘图
    line_image = np.zeros_like(original_image)
    if averaged_lines is not None:
        for line in averaged_lines:
            x1, y1, x2, y2 = line
            # 画出平滑、粗壮的绿线
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 10)
    else:
        print("警告：未能计算出平均车道线。")

    # 叠加结果
    combo_image = cv2.addWeighted(original_image, 0.8, line_image, 1, 1)

    # 显示结果
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(binary_mask, cmap='gray')
    plt.title("1. Enhanced & Dilated Mask")

    plt.subplot(2, 2, 2)
    plt.imshow(cropped_edges, cmap='gray')
    plt.title("2. ROI Edges (Input for Hough)")

    plt.subplot(2, 1, 2)
    # 显示最终优化后的结果
    plt.imshow(cv2.cvtColor(combo_image, cv2.COLOR_BGR2RGB))
    plt.title("3. Final Result (Averaged Lines)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 请确保路径正确
    my_image_path = r'F:\shijue\shiyan2.png'
    pipeline(my_image_path)