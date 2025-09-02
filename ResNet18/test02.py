##用于ResNet18 在 CIFAR-10 上做 FP32 vs INT8 动态量化对比
## 用于 ResNet18 在 CIFAR-10 上做 FP32 vs INT8 动态量化对比（方案2：只跑1000张）
import torch
import torch.nn as nn
import torch.quantization
import torchvision
import torchvision.transforms as transforms
from torchvision import datasets
import time
import os

# 设置设备为 CPU
device = torch.device("cpu")

# =========================
# 1. 数据准备
# =========================
transform = transforms.Compose([
    transforms.Resize(256),        # 放大
    transforms.CenterCrop(224),    # 裁剪
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5)) # 归一化
])

testset = datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# 限制只取前1000张
subset_indices = list(range(1000))
test_subset = torch.utils.data.Subset(testset, subset_indices)

testloader = torch.utils.data.DataLoader(
    test_subset, batch_size=64, shuffle=False, num_workers=0  # Windows 推荐 num_workers=0
)

# =========================
# 2. 加载预训练模型 (FP32)
# =========================
model_fp32 = torchvision.models.resnet18(pretrained=True)
model_fp32.eval().to(device)

# =========================
# 3. 动态量化
# =========================
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32, {nn.Linear}, dtype=torch.qint8
).to(device)

# =========================
# 4. 定义评估函数（带日志）
# =========================
def evaluate(model, dataloader, device, name=""):
    model.eval()
    correct, total = 0, 0
    start_time = time.time()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # 每100张打印一次日志
            if total % 100 == 0:
                print(f"[{name}] 已处理 {total} 张图片...")

    elapsed = time.time() - start_time
    acc = 100.0 * correct / total
    return acc, elapsed

# =========================
# 5. 模型大小
# =========================
def get_size(model, path="temp.pth"):
    torch.save(model.state_dict(), path)
    size_mb = os.path.getsize(path) / 1e6
    os.remove(path)
    return size_mb

# =========================
# 6. 评估对比
# =========================
if __name__ == "__main__":
    print("开始评估 FP32 模型...")
    fp32_acc, fp32_time = evaluate(model_fp32, testloader, device, name="FP32")

    print("开始评估 INT8 模型...")
    int8_acc, int8_time = evaluate(model_int8, testloader, device, name="INT8")

    fp32_size = get_size(model_fp32)
    int8_size = get_size(model_int8)

    print("\n=== 对比结果 (CIFAR-10 Test Subset, 1000张) ===")
    print(f"FP32 模型大小: {fp32_size:.2f} MB")
    print(f"INT8 模型大小: {int8_size:.2f} MB")
    print(f"FP32 准确率: {fp32_acc:.2f}%")
    print(f"INT8 准确率: {int8_acc:.2f}%")
    print(f"FP32 推理时间: {fp32_time:.2f} 秒")
    print(f"INT8 推理时间: {int8_time:.2f} 秒")
