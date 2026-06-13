import torch

try:
    # 尝试加载模型
    model = torch.load('D:\\Asent\\insulator_62\\train\\ElectricPower\\runs\\weights\\best.pt', weights_only=False)
    print("模型加载成功")
except Exception as e:
    print(f"加载模型时出错: {e}")



