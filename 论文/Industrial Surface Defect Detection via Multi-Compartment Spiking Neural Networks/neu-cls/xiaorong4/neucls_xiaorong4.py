# ==========================================
# MC-DCSNN 消融实验 - XSDD 数据集版 (消融 3：完全体)
# 特性: 完整顶端树突与非线性门控调制 (带可学习 alpha 参数)
# 修复: 移除冗余入口BN，回归纯正ACs算力，修正能耗计算公式
# ==========================================
import os
import re
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support
import gc
from spikingjelly.activation_based import neuron, functional, surrogate, layer, base
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset, WeightedRandomSampler
from sklearn.metrics import accuracy_score

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
batch_size = 32
learning_rate = 0.001  
num_epochs = 70      
num_steps = 10         
ic, g, b = 16, 16, 5   
num_classes=6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_path = '/root/autodl-tmp/NEU-CLS'

# 训练集：带随机增强（数据扩充）
train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 测试集：仅做必要预处理，无任何随机操作
test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

class NEUFlatDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = sorted([f for f in os.listdir(root_dir) if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg'))])
        self.classes, self.samples = [], []
        for file in self.image_files:
            match = re.match(r"([a-zA-Z\-]+)", file)
            if match:
                label_str = match.group(1).lower()
                if label_str not in self.classes: self.classes.append(label_str)
                self.samples.append((file, label_str))
        self.classes.sort()
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_name, label_str = self.samples[idx]
        image = Image.open(os.path.join(self.root_dir, img_name)).convert('L')
        if self.transform: image = self.transform(image)
        return image, self.class_to_idx[label_str]

class MapDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# 1. 先用无 transform 的方式加载完整数据集
full_dataset_raw = NEUFlatDataset(root_dir=dataset_path, transform=None)

# 2. 划分出训练集和测试集的索引 (长度)
train_size = int(0.8 * len(full_dataset_raw))
set_seed(42) 
train_dataset_raw, test_dataset_raw = random_split(full_dataset_raw, [train_size, len(full_dataset_raw)-train_size]) 

# 3. 为训练集和测试集分别套上不同的外衣（Transform）
train_dataset = MapDataset(train_dataset_raw, train_transform)
test_dataset = MapDataset(test_dataset_raw, test_transform)

# 4. 生成 Loader
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


class TrueMultiCompartmentNode(base.MemoryModule):
    def __init__(self, surr_func):
        super().__init__()
        self.v_threshold = 1.5
        self.alpha = nn.Parameter(torch.tensor(1.0)) 
        self.surrogate_function = surr_func 
        self.v_basal = self.v_apical = self.v_soma = 0.0
        
        # 🌟 新增：定义三个独立的、可学习的原始泄漏参数
        # 初始化为 0.0，因为 sigmoid(0.0) = 0.5，与您原始的退化衰减率保持完美一致
        self.w_b = nn.Parameter(torch.tensor(0.0))
        self.w_a = nn.Parameter(torch.tensor(0.0))
        self.w_s = nn.Parameter(torch.tensor(0.0))
        
    def reset(self): 
        self.v_basal = self.v_apical = self.v_soma = 0.0
        
    def forward(self, x_b, x_a):
        T = x_b.shape[0]
        spike_seq = []
        if isinstance(self.v_basal, float):
            self.v_basal = torch.zeros_like(x_b[0])
            self.v_apical = torch.zeros_like(x_a[0])
            self.v_soma = torch.zeros_like(x_b[0])
            
        # 🌟 将原始参数通过 sigmoid 映射到 (0, 1) 区间，确保物理意义上的合法性
        decay_b = torch.sigmoid(self.w_b)
        decay_a = torch.sigmoid(self.w_a)
        decay_s = torch.sigmoid(self.w_s)
            
        for t in range(T):
            # 使用动态学习到的衰减因子
            self.v_basal = self.v_basal * decay_b + x_b[t]
            self.v_apical = self.v_apical * decay_a + x_a[t]
            # 门控非线性乘法不变
            self.v_soma = self.v_soma * decay_s + (self.v_basal * (2.0 * torch.sigmoid(self.alpha * self.v_apical)))
            
            spike = self.surrogate_function(self.v_soma - self.v_threshold)
            self.v_soma = self.v_soma * (1.0 - spike.detach())
            spike_seq.append(spike)
            
        return torch.stack(spike_seq, 0)


class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        # x: [T, B, C, H, W]
        T, B, C, H, W = x.shape
        # 假设 C 能被 groups 整除
        x = x.view(T, B, self.groups, C // self.groups, H, W)
        x = x.transpose(2, 3).contiguous()
        x = x.view(T, B, C, H, W)
        return x
    
class SpikeDenseLayer_GroupShuffle(nn.Module):
    def __init__(self, in_c, growth_rate, surr, groups=2):
        super().__init__()
        self.groups = groups
        out_c = growth_rate   # 固定为16
        assert in_c % self.groups == 0, f"in_c={in_c} not divisible by groups"
        assert out_c % self.groups == 0, f"out_c={out_c} not divisible by groups"
        
        self.conv_b = nn.Sequential(
            layer.Conv2d(in_c, out_c, kernel_size=3, padding=1, groups=self.groups, bias=False),
            layer.BatchNorm2d(out_c)
        )
        self.conv_a = nn.Sequential(
            layer.Conv2d(in_c, out_c, kernel_size=1, groups=self.groups, bias=False),
            layer.BatchNorm2d(out_c)
        )
        self.shuffle = ChannelShuffle(self.groups)
        self.mc_node = TrueMultiCompartmentNode(surr)
        

    def forward(self, x):
        
        basal = self.conv_b(x)
        apical = self.conv_a(x)
        apical = self.shuffle(apical)
        out_spikes = self.mc_node(basal, apical)
        return torch.cat([x, out_spikes], dim=2)

class Full_MC_DCSNN(nn.Module):
    def __init__(self, surr):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, ic, 3, padding=1, bias=False), nn.BatchNorm2d(ic),nn.MaxPool2d(2))
        self.spk_enc = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList([SpikeDenseLayer_GroupShuffle(ic + i*g, g, surr,groups=2) for i in range(b)])
        in_t = ic + b * g
        self.trans = nn.Sequential(layer.BatchNorm2d(in_t), neuron.IFNode(surrogate_function=surr),
                                  layer.Conv2d(in_t, in_t//2, 1, bias=False), layer.AvgPool2d(2))
        self.clf = nn.Sequential(layer.AdaptiveAvgPool2d((1, 1)), layer.Flatten(), layer.Dropout(0.5),
                                layer.Linear(in_t//2, 6), neuron.LIFNode(surrogate_function=surr, tau=2.0))
    def forward(self, x):
        x = self.spk_enc(self.enc(x).unsqueeze(0).repeat(num_steps, 1, 1, 1, 1))
        for layer_m in self.dense_layers: x = layer_m(x)
        return self.clf(self.trans(x))

# ------------------------------------------
# 4. 主程序
# ------------------------------------------
if __name__ == '__main__':
    torch.cuda.empty_cache()
    
    # 获取参数量
    temp_surr = surrogate.Sigmoid()
    temp_model = Full_MC_DCSNN(temp_surr).to(device)
    functional.set_step_mode(temp_model, 'm') 
    total_params_m = sum(p.numel() for p in temp_model.parameters()) / 1e6
    del temp_model
    gc.collect()
    
    surr_func = surrogate.Sigmoid() 
    model = Full_MC_DCSNN(surr_func).to(device)
    functional.set_step_mode(model, 'm')
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    # 余弦退火
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    print(f"\n开始 MC-DCSNN1 训练...")
    print(f"模型参数量: {total_params_m:.4f} M")
    
    best_acc = 0.0
    log_file = open('NEU_CLS_xiaorong4.csv', 'w')
    log_file.write('epoch,train_loss,test_acc\n')

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        train_correct, train_total = 0, 0
        for data, targets in tqdm(train_loader, desc=f"Epoch {epoch+1:02d}", leave=False):
            data, targets = data.to(device), targets.to(device)
            optimizer.zero_grad()
            out = model(data).sum(0)
            loss = loss_fn(out, targets)
            loss.backward()
            optimizer.step()
            functional.reset_net(model)
            
            total_loss += loss.item()
            _, pred = out.max(1)
            train_total += targets.size(0)
            train_correct += (pred == targets).sum().item()
        
        epoch_loss = total_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # 测试阶段
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(device), targets.to(device)
                out = model(data).sum(0)
                correct += (out.argmax(1) == targets).sum().item()
                total += targets.size(0)
                functional.reset_net(model)
        acc = correct / total * 100
        
        log_file.write(f"{epoch+1},{epoch_loss:.4f},{acc:.2f}\n")
        log_file.flush()
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'NEU_CLS_xiaorong4.pth')
        
        
        print(f"  Epoch {epoch+1:02d} | Loss: {epoch_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Acc: {acc:.2f}% | Best: {best_acc:.2f}%")
        scheduler.step()
    log_file.close()

    # ------------------------------------------
    # 5. 最终指标收集（发放率、宏指标）
    # ------------------------------------------
    model.load_state_dict(torch.load('NEU_CLS_xiaorong4.pth', map_location=device))
    model.eval()
    
    total_spikes = 0
    total_neurons_ts = 0
    
    def spike_monitor(module, input, output):
        global total_spikes, total_neurons_ts
        total_spikes += output.sum().item()
        total_neurons_ts += output.numel()
    
    hooks = [m.register_forward_hook(spike_monitor) for m in model.modules() 
             if isinstance(m, (neuron.IFNode, neuron.LIFNode, TrueMultiCompartmentNode))]
    
    all_preds, all_targets = [], []
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            out = model(data).sum(0)
            pred = out.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            functional.reset_net(model)
            
    for h in hooks:
        h.remove()
    final_acc = accuracy_score(all_targets, all_preds)
    p, r, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro', zero_division=0)
    fr = total_spikes / total_neurons_ts if total_neurons_ts > 0 else 0
    
    print("\n" + "="*60)
    print(f"{' MC-DCSNN1 测试结果 ':^60}")
    print("="*60)
    print(f"  模型参数量 (Params)    : {total_params_m:.4f} M")
    print(f"  总识别精度 (Accuracy)  : {final_acc*100:.2f} %")
    print("-" * 60)
    print(f"  宏精确率 (Macro-P)     : {p*100:.2f} %")
    print(f"  宏召回率 (Macro-R)     : {r*100:.2f} %")
    print(f"  宏F1分数 (Macro-F1)    : {f1*100:.2f} %")
    print("-" * 60)
    print(f"  平均脉冲发放率 (FR)    : {fr*100:.2f} %")
    print("="*60)
    print("✅ 训练日志已保存至 NEU_CLS_xiaorong4.csv，可用于绘图。")