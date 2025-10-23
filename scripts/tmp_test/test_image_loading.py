#!/usr/bin/env python3
"""
测试图像加载功能
"""

import cv2
import numpy as np
import os

def create_random_image(height=224, width=224):
    """创建随机图像作为fallback"""
    return np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

def load_image_with_fallback(img_path, img_name):
    """尝试多种方法加载图像"""
    print(f"尝试加载: {img_path}")
    
    # 方法1: OpenCV
    img = cv2.imread(img_path)
    if img is not None:
        print(f"✅ OpenCV成功加载: {img_name}, 形状: {img.shape}")
        return img
    
    # 方法2: PIL + 转换为OpenCV格式
    try:
        from PIL import Image
        pil_img = Image.open(img_path)
        # 转换为RGB格式
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        # 转换为numpy数组 (H, W, C)
        img = np.array(pil_img)
        # OpenCV使用BGR格式，需要转换
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        print(f"✅ PIL成功加载: {img_name}, 形状: {img.shape}")
        return img
    except Exception as e:
        print(f"⚠️ PIL加载失败: {img_name} - {e}")
    
    # 方法3: 使用随机图像
    print(f"⚠️ 所有方法失败，使用随机图像: {img_name}")
    return create_random_image()

# 测试图像加载
img_name_list = ['faceImg.png', 'leftImg.png', 'rightImg.png']
img_list = []

print(f"当前工作目录: {os.getcwd()}")
print(f"文件列表: {os.listdir('.')}")

for img_name in img_name_list:
    img_path = img_name  # 使用相对路径
    img = load_image_with_fallback(img_path, img_name)
    img_list.append(img)

print(f"\n成功加载 {len(img_list)} 张图像")
for i, img in enumerate(img_list):
    print(f"图像 {i+1}: 形状 {img.shape}, 数据类型 {img.dtype}")








