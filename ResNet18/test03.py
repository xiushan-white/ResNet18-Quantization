#微调ResNet18在CIFAR-10上的模型，使得测试准确率不再是0
import torch
import torch.nn as nn
import torch.optim as optim
import torch.quantization
import torchvision
import torchvision.transforms as transforms
import time
import os

# ===============================
# 1. 数据集加载
# ===============================
def get_dataloaders(data_root):
    transform_train = transforms.Compose([
        transforms.Resize(224),  # ResNet18 输入 224x224
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=False, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=False, transform=transform_test
    )

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=64, shuffle=True, num_workers=0
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=64, shuffle=False, num_workers=0
    )
    return trainloader, testloader


# ===============================
# 2. 工具函数
# ===============================
def evaluate(model, dataloader, device):
    model.eval()
    correct, total = 0, 0
    start_time = time.time()
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    elapsed = time.time() - start_time
    accuracy = 100.0 * correct / total
    return accuracy, elapsed


def get_size(model):
    torch.save(model.state_dict(), "temp.pth")
    size_mb = os.path.getsize("temp.pth") / 1e6
    os.remove("temp.pth")
    return size_mb


# ===============================
# 3. 主函数
# ===============================
def main():
    data_root = r"D:\home\bxs\data"
    trainloader, testloader = get_dataloaders(data_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 10)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    epochs = 5
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(trainloader, 0):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 100 == 99:
                print(f"[Epoch {epoch+1}, Batch {i+1}] loss: {running_loss/100:.3f}")
                running_loss = 0.0

    print("训练完成 ✅")

    # 评估 FP32
    acc_fp32, time_fp32 = evaluate(model, testloader, device)
    size_fp32 = get_size(model)
    print(f"\nFP32 -> 大小: {size_fp32:.2f} MB, 准确率: {acc_fp32:.2f}%, 推理时间: {time_fp32:.2f} 秒")

    # 动态量化 (CPU 上)
    model_cpu = model.to("cpu")
    model_int8 = torch.quantization.quantize_dynamic(model_cpu, {nn.Linear}, dtype=torch.qint8)

    acc_int8, time_int8 = evaluate(model_int8, testloader, "cpu")
    size_int8 = get_size(model_int8)
    print(f"INT8 -> 大小: {size_int8:.2f} MB, 准确率: {acc_int8:.2f}%, 推理时间: {time_int8:.2f} 秒")


if __name__ == "__main__":
    main()
