import torch
import torch.quantization
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 设置 device
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

# 载入预训练 ResNet18 (float32)
model_fp32 = torchvision.models.resnet18(pretrained=True)
model_fp32.eval()

# 用随机输入测试一下

example = torch.rand(1, 3, 224, 224)
'''
with torch.no_grad():
    out = model_fp32(example)
print("FP32 output shape:", out.shape)
'''

# Step 1: 定义量化配置
model_fp32.qconfig = torch.quantization.get_default_qconfig("fbgemm")

# Step 2: 准备量化 (插入观察器)
model_prepared = torch.quantization.prepare(model_fp32)

# Step 3: 校准 (用少量数据跑几次)
# 这里简单用随机数据代替，你可以换成真实的图像数据
for _ in range(10):
    model_prepared(torch.rand(1, 3, 224, 224))

# Step 4: 转换为量化模型
# 保证模型和输入都在 CPU 上
#model_fp32 = model_fp32.to("cpu")
#example = example.to("cpu")
model_int8 = torch.quantization.convert(model_prepared)
model_int8.eval()
#model_int8.to("cpu")

# 测试量化后的模型
with torch.no_grad():
    out_int8 = model_int8(example)
print("INT8 output shape:", out_int8.shape)
