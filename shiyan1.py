# 导入必要的库
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time  # 用于记录算法执行时间


# ===================================================
# 1. 核心优化函数：快速卷积实现
# ===================================================
def fast_convolution(image, kernel):
    """
    使用NumPy切片优化的卷积操作（避免逐像素循环）

    参数:
        image: 输入图像（灰度图，二维数组）
        kernel: 卷积核（二维数组，如Sobel核）

    返回:
        卷积结果（与输入图像同尺寸的二维数组）
    """
    h, w = image.shape  # 获取图像高度和宽度
    k_h, k_w = kernel.shape  # 获取卷积核高度和宽度

    # 1. 边界填充（使用NumPy的pad函数，高效实现）
    pad_h = k_h // 2  # 上下填充量
    pad_w = k_w // 2  # 左右填充量
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant').astype(np.float32)

    # 2. 初始化输出图像（与输入图像同尺寸）
    output = np.zeros((h, w), dtype=np.float32)

    # 3. 核心优化：只遍历卷积核大小（3x3核仅循环9次，而非图像像素数）
    for i in range(k_h):
        for j in range(k_w):
            # 提取与当前卷积核位置对应的图像区域
            region = padded_image[i:i + h, j:j + w]
            # 矩阵乘法：区域 * 卷积核对应权重
            output += region * kernel[i, j]

    return output.astype(np.float32)  # 转换为浮点类型返回


# ===================================================
# 2. Sobel边缘检测实现
# ===================================================
def manual_sobel_operator(gray_img):
    """
    使用优化后的卷积实现Sobel边缘检测

    参数:
        gray_img: 灰度图像（二维数组）

    返回:
        magnitude: 边缘强度图（归一化到0-255）
        gx: Sobel X方向卷积结果（用于后续可视化）
    """
    # 定义Sobel卷积核（X方向和Y方向）
    kernel_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
    kernel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])

    # 使用优化卷积函数计算X和Y方向梯度
    gx = fast_convolution(gray_img, kernel_x)
    gy = fast_convolution(gray_img, kernel_y)

    # 计算边缘幅值（√(gx² + gy²)）
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # 归一化到0-255范围（便于显示）
    if magnitude.max() > 0:
        magnitude = (magnitude / magnitude.max()) * 255

    return magnitude.astype(np.uint8), gx  # 返回归一化结果和X方向结果


# ===================================================
# 3. 颜色直方图优化计算
# ===================================================
def fast_color_histogram(image):
    """
    使用NumPy向量化操作计算RGB颜色直方图

    参数:
        image: 输入图像（BGR格式，三维数组）

    返回:
        hist_r: 红色通道直方图
        hist_g: 绿色通道直方图
        hist_b: 蓝色通道直方图
    """
    # 使用np.bincount高效统计每个像素值出现次数
    # ravel()将图像展平为一维数组
    hist_b = np.bincount(image[:, :, 0].ravel(), minlength=256)
    hist_g = np.bincount(image[:, :, 1].ravel(), minlength=256)
    hist_r = np.bincount(image[:, :, 2].ravel(), minlength=256)

    return hist_r, hist_g, hist_b  # 返回三个通道的直方图


# ===================================================
# 4. 纹理特征提取
# ===================================================
def fast_texture_features(gray_img):
    """
    提取图像的纹理特征（均值、方差、熵）

    参数:
        gray_img: 灰度图像（二维数组）

    返回:
        features: [均值, 方差, 熵] 的特征向量
    """
    # 1. 计算均值
    mean_val = np.mean(gray_img)

    # 2. 计算方差
    variance_val = np.var(gray_img)

    # 3. 计算熵（信息熵）
    # 获取像素值频数
    counts = np.bincount(gray_img.ravel(), minlength=256)
    # 计算概率分布
    probs = counts / (gray_img.shape[0] * gray_img.shape[1])
    # 过滤掉0概率（避免log(0)错误）
    probs = probs[probs > 0]
    # 计算熵：-Σ(p_i * log2(p_i))
    entropy_val = -np.sum(probs * np.log2(probs))

    # 返回特征向量
    features = np.array([mean_val, variance_val, entropy_val])
    return features


# ===================================================
# 5. 主程序：图像处理流程
# ===================================================
if __name__ == "__main__":
    # 1. 设置输入图像路径
    image_path = r"F:\shijue\shiyan1.jpg"

    # 2. 读取图像并检查
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("错误：无法读取图片，请检查路径。")
        exit()

    # 3. 转换为灰度图（用于边缘检测和纹理特征）
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 4. 记录开始时间
    print("开始处理 (优化版)...")
    start_time = time.time()

    # 5. 执行核心处理
    # 5.1 Sobel边缘检测
    sobel_full, filtered_given_kernel_raw = manual_sobel_operator(img_gray)

    # 5.2 处理给定卷积核结果（取绝对值并归一化）
    filtered_given_kernel = np.abs(filtered_given_kernel_raw)
    if filtered_given_kernel.max() > 0:
        filtered_given_kernel = (filtered_given_kernel / filtered_given_kernel.max()) * 255
    filtered_given_kernel = filtered_given_kernel.astype(np.uint8)

    # 5.3 计算颜色直方图
    hist_r, hist_g, hist_b = fast_color_histogram(img_bgr)

    # 5.4 提取纹理特征
    texture_features = fast_texture_features(img_gray)
    np.save('texture_features.npy', texture_features)  # 保存特征到文件

    # 6. 记录结束时间
    end_time = time.time()
    print(f"处理完成！耗时: {end_time - start_time:.4f} 秒")
    print(f"纹理特征: {texture_features}")

    # 7. 可视化结果
    plt.figure(figsize=(12, 8))

    # 7.1 原始图像
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis('off')

    # 7.2 Sobel边缘检测结果
    plt.subplot(2, 3, 2)
    plt.imshow(sobel_full, cmap='gray')
    plt.title("Full Sobel Operator (Fast)")
    plt.axis('off')

    # 7.3 给定卷积核滤波结果（Sobel X方向）
    plt.subplot(2, 3, 3)
    plt.imshow(filtered_given_kernel, cmap='gray')
    plt.title("Filtered by Given Kernel")
    plt.axis('off')

    # 7.4 颜色直方图
    plt.subplot(2, 1, 2)
    plt.plot(hist_r, color='r', label='Red')
    plt.plot(hist_g, color='g', label='Green')
    plt.plot(hist_b, color='b', label='Blue')
    plt.title("Color Histogram (Vectorized)")
    plt.xlim([0, 256])
    plt.legend()

    # 8. 调整布局并显示
    plt.tight_layout()
    plt.show()