import onnx

# 加载 ONNX 模型
model = onnx.load("insulator.onnx")

# 获取输入节点信息
print("=== 输入节点 ===")
for input in model.graph.input:
    print(f"名称: {input.name}")
    print(f"维度: {input.type.tensor_type.shape.dim}")
    print(f"数据类型: {onnx.helper.TensorProto.DataType.Name(input.type.tensor_type.elem_type)}")
    print("-" * 30)

# 获取输出节点信息
print("\n=== 输出节点 ===")
for output in model.graph.output:
    print(f"名称: {output.name}")
    print(f"维度: {output.type.tensor_type.shape.dim}")
    print(f"数据类型: {onnx.helper.TensorProto.DataType.Name(output.type.tensor_type.elem_type)}")
    print("-" * 30)