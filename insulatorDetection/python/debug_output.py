import os, stat, time
import numpy as np
from PIL import Image
import MxpiDataType_pb2 as MxpiDataType
from StreamManagerApi import StreamManagerApi, MxDataInput, StringVector

streammanager_api = StreamManagerApi()
streammanager_api.InitManager()

MODES = stat.S_IWUSR | stat.S_IRUSR
with os.fdopen(os.open("../pipeline/detect.pipeline", os.O_RDONLY, MODES), 'rb') as f:
    pipeline_str = f.read()
streammanager_api.CreateMultipleStreams(pipeline_str)

dataInput = MxDataInput()
with os.fdopen(os.open("../data/0051.jpg", os.O_RDONLY, MODES), 'rb') as f:
    dataInput.data = f.read()

streammanager_api.SendData(b'detection', 0, dataInput)
keys = [b"mxpi_tensorinfer0"]
keyVec = StringVector()
keyVec.push_back(b"mxpi_tensorinfer0")
result = streammanager_api.GetProtobuf(b'detection', 0, keyVec)

tensor_list = MxpiDataType.MxpiTensorPackageList()
tensor_list.ParseFromString(result[0].messageBuf)
tensor = tensor_list.tensorPackageVec[0].tensorVec[0]
data = np.frombuffer(tensor.dataStr, dtype=np.float32)

print("原始数据 shape:", data.shape)
print("总元素数:", data.size)

# 尝试不同的reshape
output = data.reshape(1, 5, 8400)[0]  # [5, 8400]
print("\n按 [5, 8400] 解析:")
print("第0行(x_center)前10个值:", output[0, :10])
print("第1行(y_center)前10个值:", output[1, :10])
print("第2行(w)前10个值:", output[2, :10])
print("第3行(h)前10个值:", output[3, :10])
print("第4行(conf)前10个值:", output[4, :10])
print("conf 最大值:", output[4].max())
print("conf > 0.1 的数量:", (output[4] > 0.1).sum())
print("conf > 0.3 的数量:", (output[4] > 0.3).sum())

streammanager_api.DestroyAllStreams()
