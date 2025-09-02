##静态量化对 Conv 支持不佳，特别是在 Windows。动态量化对 Linear / LSTM 支持好
##动态量化完整示例（ResNet18）
import torch
import torchvision

# 强制用 CPU（动态量化一般也只对 CPU 生效）
device = torch.device("cpu")

# 载入预训练 ResNet18 (float32)
model_fp32 = torchvision.models.resnet18(pretrained=True)
model_fp32.eval()

# 输入样例
example = torch.rand(1, 3, 224, 224).to(device)

# 动态量化，只对 Linear 层生效
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32,  # 原始模型
    {torch.nn.Linear},  # 指定只量化 Linear 层
    dtype=torch.qint8   # 量化为 int8
)

# 测试运行
with torch.no_grad():
    out_fp32 = model_fp32(example)
    out_int8 = model_int8(example)

print("FP32 output shape:", out_fp32.shape)
print("INT8 output shape:", out_int8.shape)

# 对比大小
torch.save(model_fp32.state_dict(), "resnet18_fp32.pth")
torch.save(model_int8.state_dict(), "resnet18_int8.pth")

import os
print("FP32 size: %.2f MB" % (os.path.getsize("resnet18_fp32.pth") / 1e6))
print("INT8 size: %.2f MB" % (os.path.getsize("resnet18_int8.pth") / 1e6))
