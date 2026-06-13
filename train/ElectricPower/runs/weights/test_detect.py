import onnxruntime as ort
import numpy as np
import cv2

sess = ort.InferenceSession('best.onnx')

img_path = 'D:/huawei_atlas/大作业/20221575-蔡琳-基于华为开发板的Yolov5电力绝缘子检测/1185897305-源代码_开发板第2组_基于开发板的电力绝缘子检测/源代码_开发板第2组_基于开发板的电力绝缘子检测/train/ElectricPower/electric/images/val/0051.jpg'

img_array = np.fromfile(img_path, dtype=np.uint8)
img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# letterbox: 保持宽高比，填充灰边
h, w = img_rgb.shape[:2]
scale = min(640/w, 640/h)
new_w, new_h = int(w * scale), int(h * scale)
img_resized = cv2.resize(img_rgb, (new_w, new_h))

# 填充到 640x640
canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
pad_x = (640 - new_w) // 2
pad_y = (640 - new_h) // 2
canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = img_resized

img_float = canvas.astype(np.float32) / 255.0
img_nchw = np.transpose(img_float, (2, 0, 1))[np.newaxis, :]

output = sess.run(None, {'images': img_nchw})[0]
data = output[0]
print('输出 shape:', output.shape)
print('conf 最大值:', data[4].max())
print('conf > 0.3 的数量:', (data[4] > 0.3).sum())
print('conf > 0.1 的数量:', (data[4] > 0.1).sum())

# 找最高置信度的检测结果
top5 = data[4].argsort()[-5:][::-1]
print('\n置信度最高的5个预测:')
for idx in top5:
    print(f'  idx={idx}: x={data[0,idx]:.1f} y={data[1,idx]:.1f} w={data[2,idx]:.1f} h={data[3,idx]:.1f} conf={data[4,idx]:.4f}')