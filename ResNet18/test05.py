# FX 静态量化（Windows/CPU）示例：ResNet18 on CIFAR-10
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
import time, os

torch.backends.quantized.engine = "fbgemm"  # 关键：x86 CPU 上用 fbgemm

data_root = r"D:\home\bxs\data"
weights_path = "resnet18_cifar10_finetuned.pth"  # 你上一步保存的微调权重

# 1) 数据：用少量校准样本 + 完整测试集
transform = T.Compose([
    T.Resize(224),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
testset = torchvision.datasets.CIFAR10(data_root, train=False, download=False, transform=transform)
calib_subset = torch.utils.data.Subset(testset, list(range(512)))  # 512张做校准
calib_loader = torch.utils.data.DataLoader(calib_subset, batch_size=64, shuffle=False, num_workers=0)
test_loader  = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False, num_workers=0)

# 2) 构建 FP32 模型并加载微调权重
def build_model():
    m = torchvision.models.resnet18(weights=None)  # 注意：不要再带 ImageNet 预训练
    m.fc = nn.Linear(m.fc.in_features, 10)
    m.load_state_dict(torch.load(weights_path, map_location="cpu"))
    m.eval()
    return m

def evaluate(model, loader):
    model.eval()
    correct = total = 0
    t0 = time.time()
    with torch.inference_mode():
        for x, y in loader:
            out = model(x)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total, time.time() - t0

# 3) 先评估 FP32（CPU）
fp32_model = build_model()
acc_fp32, t_fp32 = evaluate(fp32_model, test_loader)
torch.save(fp32_model.state_dict(), "fp32_state.pth")
size_fp32 = os.path.getsize("fp32_state.pth")/1e6

print(f"[FP32] acc={acc_fp32:.2f}%, time={t_fp32:.2f}s, size={size_fp32:.2f}MB")

# 4) FX 准备与校准
qconfig_mapping = get_default_qconfig_mapping("fbgemm")  # 默认就会量化 Conv+Linear
example_inputs = torch.randn(1,3,224,224)  # 仅用于 FX 构图
prepared = prepare_fx(fp32_model, qconfig_mapping, example_inputs=example_inputs)

# 校准：跑几百张样本，让 observer 收集激活分布
with torch.inference_mode():
    for x, _ in calib_loader:
        prepared(x)

# 5) 转换为量化模型
quantized = convert_fx(prepared)

# 6) 评估 INT8（CPU）
acc_int8, t_int8 = evaluate(quantized, test_loader)
torch.save(quantized.state_dict(), "int8_state.pth")
size_int8 = os.path.getsize("int8_state.pth")/1e6

print(f"[INT8] acc={acc_int8:.2f}%, time={t_int8:.2f}s, size={size_int8:.2f}MB")

# 7) 导出 TorchScript（真正的量化模型，易部署）
scripted = torch.jit.script(quantized)
torch.jit.save(scripted, "resnet18_cifar10_int8_ts.pt")
print("Saved TorchScript INT8 to resnet18_cifar10_int8_ts.pt")
