atc --output_type=FP32 \
    --input_format=NCHW \
    --framework=5 \
    --model=./insulator_opset11.onnx \
    --input_shape="images:1,3,640,640" \
    --output=./insulator \
    --soc_version=Ascend310B4 \
    --enable_small_channel=1
