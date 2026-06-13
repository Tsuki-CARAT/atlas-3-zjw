from ultralytics import YOLO
import cv2
import os

# 加载训练好的 YOLOv5 模型
model = YOLO('D:\\Asent\\insulator_62\\train\\ElectricPower\\runs\\weights\\best.pt')

print("模型加载成功")

# 指定单张测试图片路径（直接替换为你想测试的图片）
test_image_path = 'D:\\Asent\\insulator_62\\train\\ElectricPower\\electric\\images\\val\\0097.jpg'

# 单次推理（跳过循环）
results = model(test_image_path)  # 返回的是一个列表

print(f"正在处理：{os.path.basename(test_image_path)}")


if len(results) == 0:
    print("未检测到任何目标！")
    exit()

# 获取第一个检测结果对象
result = results[0]  # 关键：通过索引 [0] 获取具体结果

# 打印检测信息
print("检测信息：")
print(f"检测到目标数量：{len(result.boxes)}")
print(f"类别标签映射：{result.names}")

# 打印前5个检测结果（如果存在）
for i, box in enumerate(result.boxes[:5]):  # 仅取前5个检测框
    label = result.names[int(box.cls)]  # 类别名称
    confidence = round(float(box.conf), 2)  # 置信度（保留两位小数）
    x1, y1, x2, y2 = map(int, box.xyxy[0])  # 提取坐标（xyxy格式）
    
    print(f"  {i+1}. 标签: {label}, 置信度: {confidence}, 坐标: ({x1}, {y1}, {x2}, {y2})")

# 显示带标注的图像（可选）
result.show()  # 显示图像（默认会在窗口中弹出）

