import torch
import torch.nn as nn
import torchvision.models as models
from spikingjelly.activation_based import neuron, functional, surrogate, layer, base
from spikingjelly.activation_based.model import sew_resnet

# ==========================================
# 1. 模型结构定义
# ==========================================

# --- 1. MobileNet V2 ---
def build_mobilenet_v2(num_classes=7):
    model = models.mobilenet_v2(weights=None)
    original_conv = model.features[0][0]
    model.features[0][0] = nn.Conv2d(1, original_conv.out_channels,
                                     kernel_size=original_conv.kernel_size, stride=original_conv.stride,
                                     padding=original_conv.padding, bias=False)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model

# --- 2. SEW-ResNet18 ---
def build_sew_resnet18(num_classes=7):
    model = sew_resnet.sew_resnet18(pretrained=False, spiking_neuron=neuron.IFNode,
                                    surrogate_function=surrogate.ATan(), detach_reset=True, cnf='ADD')
    original_conv = model.conv1
    model.conv1 = nn.Conv2d(1, original_conv.out_channels, kernel_size=original_conv.kernel_size,
                            stride=original_conv.stride, padding=original_conv.padding, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# --- 3. DCSNN (原版) ---
class SpikeDenseLayer_Original(nn.Module):
    def __init__(self, in_channels, growth_rate, surrogate_fn):
        super().__init__()
        bottleneck_channels = 4 * growth_rate
        self.layer = nn.Sequential(
            layer.BatchNorm2d(in_channels), neuron.IFNode(surrogate_function=surrogate_fn),
            layer.Conv2d(in_channels, bottleneck_channels, kernel_size=1, bias=False),
            layer.BatchNorm2d(bottleneck_channels), neuron.IFNode(surrogate_function=surrogate_fn),
            layer.Conv2d(bottleneck_channels, growth_rate, kernel_size=3, padding=1, bias=False)
        )
    def forward(self, x): return torch.cat([x, self.layer(x)], dim=2)

class Original_DCSNN(nn.Module):
    def __init__(self, surrogate_fn, num_classes=7):
        super().__init__()
        init_channels = 128
        growth_rate = 8
        self.num_steps = 10
        self.static_encoder = nn.Sequential(
            layer.Conv2d(1, init_channels, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(init_channels), neuron.IFNode(surrogate_function=surrogate_fn), layer.MaxPool2d(2))
        self.dense1 = SpikeDenseLayer_Original(init_channels, growth_rate, surrogate_fn)
        self.dense2 = SpikeDenseLayer_Original(init_channels + growth_rate, growth_rate, surrogate_fn)
        self.dense3 = SpikeDenseLayer_Original(init_channels + growth_rate*2, growth_rate, surrogate_fn)
        self.dense4 = SpikeDenseLayer_Original(init_channels + growth_rate*3, growth_rate, surrogate_fn)
        self.dense5 = SpikeDenseLayer_Original(init_channels + growth_rate*4, growth_rate, surrogate_fn)
        in_trans = init_channels + growth_rate*5
        self.transition = nn.Sequential(
            layer.BatchNorm2d(in_trans), neuron.IFNode(surrogate_function=surrogate_fn),
            layer.Conv2d(in_trans, in_trans // 2, kernel_size=1, bias=False), layer.AvgPool2d(2))
        self.classifier = nn.Sequential(
            layer.AdaptiveAvgPool2d((1, 1)), layer.Flatten(), layer.Dropout(0.5),
            layer.Linear(in_trans // 2, num_classes), neuron.LIFNode(surrogate_function=surrogate_fn, tau=2.0))
    def forward(self, x):
        x = self.static_encoder(x.unsqueeze(0).repeat(self.num_steps, 1, 1, 1, 1))
        x = self.dense5(self.dense4(self.dense3(self.dense2(self.dense1(x)))))
        return self.classifier(self.transition(x))

# --- 4. MC-DCSNN (完全体, energy.py原版) ---
class TrueMultiCompartmentNode_V1(base.MemoryModule):
    def __init__(self, surr_func):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.surrogate_function = surr_func
        self.v_basal = self.v_apical = self.v_soma = 0.0
    def reset(self): self.v_basal = self.v_apical = self.v_soma = 0.0
    def forward(self, x_b, x_a):
        T = x_b.shape[0]; spike_seq = []
        if isinstance(self.v_basal, float):
            self.v_basal = torch.zeros_like(x_b[0])
            self.v_apical = torch.zeros_like(x_a[0])
            self.v_soma = torch.zeros_like(x_b[0])
        for t in range(T):
            self.v_basal = self.v_basal * 0.5 + x_b[t]
            self.v_apical = self.v_apical * 0.5 + x_a[t]
            self.v_soma = self.v_soma * 0.5 + (self.v_basal * (2.0 * torch.sigmoid(self.alpha * self.v_apical)))
            spike = self.surrogate_function(self.v_soma - 1.5)
            self.v_soma = self.v_soma * (1.0 - spike.detach()); spike_seq.append(spike)
        return torch.stack(spike_seq, 0)

class SpikeDenseLayer_Full(nn.Module):
    def __init__(self, in_c, gr, surr):
        super().__init__()
        self.conv_b = nn.Sequential(layer.Conv2d(in_c, gr, 3, padding=1, bias=False), layer.BatchNorm2d(gr))
        self.conv_a = nn.Sequential(layer.Conv2d(in_c, gr, 1, bias=False), layer.BatchNorm2d(gr))
        self.mc_node = TrueMultiCompartmentNode_V1(surr)
    def forward(self, x): return torch.cat([x, self.mc_node(self.conv_b(x), self.conv_a(x))], 2)

class Full_MC_DCSNN(nn.Module):
    def __init__(self, surr, num_classes=7):
        super().__init__()
        self.ic, self.g, self.b = 16, 16, 5
        self.num_steps = 10
        self.enc = nn.Sequential(nn.Conv2d(1, self.ic, 3, padding=1, bias=False), nn.BatchNorm2d(self.ic), nn.MaxPool2d(2))
        self.spk_enc = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList([SpikeDenseLayer_Full(self.ic + i*self.g, self.g, surr) for i in range(self.b)])
        in_t = self.ic + self.b * self.g
        self.trans = nn.Sequential(layer.BatchNorm2d(in_t), neuron.IFNode(surrogate_function=surr),
                                   layer.Conv2d(in_t, in_t//2, 1, bias=False), layer.AvgPool2d(2))
        self.clf = nn.Sequential(layer.AdaptiveAvgPool2d((1, 1)), layer.Flatten(), layer.Dropout(0.5),
                                 layer.Linear(in_t//2, num_classes), neuron.LIFNode(surrogate_function=surr, tau=2.0))
    def forward(self, x):
        x = self.spk_enc(self.enc(x).unsqueeze(0).repeat(self.num_steps, 1, 1, 1, 1))
        for layer_m in self.dense_layers: x = layer_m(x)
        return self.clf(self.trans(x))

# --- 5. MC-DCSNN1 (xiaorong4, 分组卷积+可学习衰减) ---
class TrueMultiCompartmentNode_V2(base.MemoryModule):
    """xiaorong4版：三个独立可学习衰减参数"""
    def __init__(self, surr_func):
        super().__init__()
        self.v_threshold = 1.5
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.surrogate_function = surr_func
        self.v_basal = self.v_apical = self.v_soma = 0.0
        # 可学习衰减参数，sigmoid映射到(0,1)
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
        decay_b = torch.sigmoid(self.w_b)
        decay_a = torch.sigmoid(self.w_a)
        decay_s = torch.sigmoid(self.w_s)
        for t in range(T):
            self.v_basal  = self.v_basal  * decay_b + x_b[t]
            self.v_apical = self.v_apical * decay_a + x_a[t]
            self.v_soma   = self.v_soma   * decay_s + (self.v_basal * (2.0 * torch.sigmoid(self.alpha * self.v_apical)))
            spike = self.surrogate_function(self.v_soma - self.v_threshold)
            self.v_soma = self.v_soma * (1.0 - spike.detach())
            spike_seq.append(spike)
        return torch.stack(spike_seq, 0)

class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
    def forward(self, x):
        T, B, C, H, W = x.shape
        x = x.view(T, B, self.groups, C // self.groups, H, W)
        x = x.transpose(2, 3).contiguous()
        return x.view(T, B, C, H, W)

class SpikeDenseLayer_GroupShuffle(nn.Module):
    def __init__(self, in_c, growth_rate, surr, groups=2):
        super().__init__()
        self.groups = groups
        out_c = growth_rate
        self.conv_b = nn.Sequential(
            layer.Conv2d(in_c, out_c, kernel_size=3, padding=1, groups=groups, bias=False),
            layer.BatchNorm2d(out_c)
        )
        self.conv_a = nn.Sequential(
            layer.Conv2d(in_c, out_c, kernel_size=1, groups=groups, bias=False),
            layer.BatchNorm2d(out_c)
        )
        self.shuffle = ChannelShuffle(groups)
        self.mc_node = TrueMultiCompartmentNode_V2(surr)

    def forward(self, x):
        basal  = self.conv_b(x)
        apical = self.shuffle(self.conv_a(x))
        return torch.cat([x, self.mc_node(basal, apical)], dim=2)

class MC_DCSNN1(nn.Module):
    """xiaorong4 完整模型（6分类，NEU-CLS数据集）"""
    ic, g, b = 16, 16, 5
    num_steps = 10

    def __init__(self, surr, num_classes=6):
        super().__init__()
        ic, g, b = self.ic, self.g, self.b
        self.enc     = nn.Sequential(nn.Conv2d(1, ic, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(ic), nn.MaxPool2d(2))
        self.spk_enc = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList(
            [SpikeDenseLayer_GroupShuffle(ic + i*g, g, surr, groups=2) for i in range(b)]
        )
        in_t = ic + b * g
        self.trans = nn.Sequential(layer.BatchNorm2d(in_t), neuron.IFNode(surrogate_function=surr),
                                   layer.Conv2d(in_t, in_t//2, 1, bias=False), layer.AvgPool2d(2))
        self.clf   = nn.Sequential(layer.AdaptiveAvgPool2d((1, 1)), layer.Flatten(), layer.Dropout(0.5),
                                   layer.Linear(in_t//2, num_classes),
                                   neuron.LIFNode(surrogate_function=surr, tau=2.0))

    def forward(self, x):
        x = self.spk_enc(self.enc(x).unsqueeze(0).repeat(self.num_steps, 1, 1, 1, 1))
        for layer_m in self.dense_layers: x = layer_m(x)
        return self.clf(self.trans(x))

# ==========================================
# 2. MAC/AC 钩子与通用评估引擎
# ==========================================
# 用有序列表保存，避免 dict 去重导致同名层被跳过
_macs_list = []

def hook_fn_ordered(module, input, output):
    """按执行顺序记录每一层的 MACs，不去重（同一层多次执行分别计入）。"""
    if output.dim() == 5:
        out_h, out_w = output.shape[3], output.shape[4]
        in_c = input[0].shape[2]
    elif output.dim() == 4:
        out_h, out_w = output.shape[2], output.shape[3]
        in_c = input[0].shape[1]
    elif output.dim() == 3:
        out_h, out_w, in_c = 1, 1, input[0].shape[2]
    else:
        out_h, out_w, in_c = 1, 1, input[0].shape[1]

    if isinstance(module, (nn.Conv2d, layer.Conv2d)):
        # groups 已在 hook_fn 里处理：in_c / groups 为每组输入通道数
        mac = (out_h * out_w
               * (in_c / module.groups)
               * module.out_channels
               * module.kernel_size[0] * module.kernel_size[1])
        _macs_list.append(('conv', int(mac), module))
    elif isinstance(module, (nn.Linear, layer.Linear)):
        mac = in_c * output.shape[-1]
        _macs_list.append(('linear', int(mac), module))


def _collect_macs(model):
    """运行一次前向，收集所有层的 MACs（有序，不去重）。
    
    注意：所有模型统一只跑1次前向。
    SEW-ResNet18 原代码跑 T 次是误操作（macs_dict 以 module 为 key 会去重，
    多跑没有效果），新代码改用有序列表，因此必须只跑1次，否则中间层会被
    重复累加 T 倍，导致 ACs 偏大。
    """
    global _macs_list
    _macs_list = []
    hooks = [m.register_forward_hook(hook_fn_ordered)
             for m in model.modules()
             if isinstance(m, (nn.Conv2d, layer.Conv2d, nn.Linear, layer.Linear))]
    dummy = torch.randn(1, 1, 64, 64)
    model.eval()
    with torch.no_grad():
        model(dummy)   # 所有模型统一跑1次
    for h in hooks: h.remove()
    if hasattr(functional, 'reset_net'): functional.reset_net(model)
    return list(_macs_list)   # [(type, mac, module), ...]


def evaluate_energy(model_name, model, is_snn=True, T=10, fr=0.2,
                    ann_entry_layers=1, sew_resnet=False):
    """
    通用能耗评估函数。

    参数
    ----
    ann_entry_layers : int
        SNN 模型中，属于 ANN 入口（static，浮点 MAC，只执行1次）的层数。
        - DCSNN / Full_MC_DCSNN / MC_DCSNN1：enc 的 nn.Conv2d，共1层 → 1
        - SEW-ResNet18：无 static 入口，此参数无效（由 sew_resnet=True 覆盖）
    sew_resnet : bool
        True 时启用 SEW-ResNet18 专用计算逻辑：
          · conv1 是浮点 Conv，但输入为原始图像重复 T 次 → MAC × T
          · 中间所有 Conv 夹在 IF 神经元之间，脉冲输入 → AC × T × fr
          · fc 对 T 步输出求平均后分类，只执行1次 → MAC × 1

    能耗常数 (45nm CMOS 工艺)
    -------------------------
    E_MAC = 4.6 pJ  浮点乘加（Multiply-Accumulate）
    E_AC  = 0.9 pJ  整数加法，即脉冲突触操作（Synaptic Operation）
    """
    E_MAC = 4.6  # pJ
    E_AC  = 0.9  # pJ

    macs_raw = _collect_macs(model)

    print("-" * 60)

    # ── 分支1：ANN 模型，全部 MAC ─────────────────────────────
    if not is_snn:
        total_macs = sum(m[1] for m in macs_raw)
        energy_uJ  = (total_macs * E_MAC) / 1e6
        print(f"✅ {model_name} (ANN)")
        print(f"  > 单图推理总算力 : {total_macs:,} MACs")
        print(f"  > 单图推理总能耗 : {energy_uJ:.2f} μJ")
        return

    # ── 分支2：SEW-ResNet18 专用逻辑 ─────────────────────────
    if sew_resnet:
        # conv1：nn.Conv2d，浮点 MAC，但每个时间步都执行 → ×T
        # 中间层：ResBlock 内 Conv，脉冲输入（IF激活后）→ ACs ×T×fr
        # fc：对T步脉冲求平均后执行一次分类 → MAC ×1
        #
        # 注：macs_raw[0] = conv1, macs_raw[-1] = fc
        # 中间层 = macs_raw[1:-1]（全部是 SNN 域 Conv）

        conv1_macs  = macs_raw[0][1]
        fc_macs     = macs_raw[-1][1]
        middle_macs = sum(m[1] for m in macs_raw[1:-1])
        acs         = middle_macs * T * fr

        total_pJ  = (conv1_macs * T + fc_macs) * E_MAC + acs * E_AC
        energy_uJ = total_pJ / 1e6

        print(f"✅ {model_name} (SNN | 时间步 T={T} | 发放率={fr*100:.0f}%)")
        print(f"  > conv1 MACs (浮点Conv, ×T)      : {conv1_macs * T:,}")
        print(f"  > fc MACs   (对T步均值分类, ×1)  : {fc_macs:,}")
        print(f"  > 中间层 ACs (×T×fr)             : {acs:,.0f}")
        print(f"  > 单图推理总能耗                 : {energy_uJ:.2f} μJ")
        return

    # ── 分支3：其余 SNN 模型（DCSNN / MC-DCSNN / MC-DCSNN1）───
    #
    # 三段分区：
    #   static  = 前 ann_entry_layers 层（ANN enc，nn.Conv2d，只跑1次）
    #   clf     = 最后一个 Linear（对T步脉冲求和后分类，只跑1次）
    #   middle  = 中间全部层（SNN 域 Conv，ACs）
    #
    # 注：这三个模型的 forward 内部已将输入 repeat T 次，
    # hook 捕获的是单次前向中 SNN 域每层实际运行1次的 MAC 数值；
    # 乘 T 和 fr 在此处显式完成。

    # 找最后一个 linear 层索引
    last_linear_idx = None
    for i in range(len(macs_raw) - 1, -1, -1):
        if macs_raw[i][0] == 'linear':
            last_linear_idx = i
            break
    if last_linear_idx is None:
        raise RuntimeError(f"{model_name}：未找到 Linear 层，请检查模型结构")

    static_macs  = sum(m[1] for m in macs_raw[:ann_entry_layers])
    clf_macs     = macs_raw[last_linear_idx][1]           # ×1，只跑一次
    middle_macs  = sum(m[1] for m in macs_raw[ann_entry_layers:last_linear_idx])
    acs          = middle_macs * T * fr

    total_pJ  = (static_macs + clf_macs) * E_MAC + acs * E_AC
    energy_uJ = total_pJ / 1e6

    print(f"✅ {model_name} (SNN | 时间步 T={T} | 发放率={fr*100:.0f}%)")
    print(f"  > 静态 MACs (ANN enc, ×1)       : {static_macs:,}")
    print(f"  > 分类器 MACs (对T步求和, ×1)   : {clf_macs:,}")
    print(f"  > 中间层 ACs  (×T×fr)           : {acs:,.0f}")
    print(f"  > 单图推理总能耗                : {energy_uJ:.2f} μJ")


# ==========================================
# 3. 主程序：一键运行五个模型
# ==========================================
if __name__ == '__main__':
    print("=" * 60)
    print("  深度模型理论能耗对比计算 (基于标准 SOPs 与 45nm 工艺)")
    print("=" * 60)

    # 1. MobileNet V2 (ANN)
    evaluate_energy('MobileNet V2', build_mobilenet_v2(), is_snn=False)

    # 2. SEW-ResNet18 (SNN)
    #    · conv1：浮点 Conv，每时间步执行 → MAC × T
    #    · 中间 ResBlock Conv：脉冲输入 → AC × T × fr
    #    · fc：对 T 步脉冲均值分类，执行1次 → MAC × 1
    sew = build_sew_resnet18()
    evaluate_energy('SEW-ResNet18', sew, is_snn=True, T=10, fr=0.20,
                    sew_resnet=True)

    # 3. DCSNN (Baseline)
    #    · static_encoder Conv：ANN enc，只执行1次 → MAC × 1
    #    · 中间 Dense 层 Conv：SNN 域 → AC × T × fr
    #    · classifier Linear：对 T 步脉冲求和后执行1次 → MAC × 1
    dcsnn = Original_DCSNN(surrogate.Sigmoid())
    functional.set_step_mode(dcsnn, 'm')
    evaluate_energy('DCSNN (Baseline)', dcsnn, is_snn=True, T=10, fr=0.20,
                    ann_entry_layers=1)

    # 4. MC-DCSNN (完全体)
    #    同上，enc 的 nn.Conv2d 为唯一 ANN 入口层
    mc_dcsnn = Full_MC_DCSNN(surrogate.Sigmoid())
    functional.set_step_mode(mc_dcsnn, 'm')
    evaluate_energy('MC-DCSNN (Ours)', mc_dcsnn, is_snn=True, T=10, fr=0.20,
                    ann_entry_layers=1)

    # 5. MC-DCSNN1 (xiaorong4，分组卷积 + 可学习衰减，6分类)
    #    同上，enc 的 nn.Conv2d 为唯一 ANN 入口层
    mc_dcsnn1 = MC_DCSNN1(surrogate.Sigmoid(), num_classes=6)
    functional.set_step_mode(mc_dcsnn1, 'm')
    evaluate_energy('MC-DCSNN1 (xiaorong4)', mc_dcsnn1, is_snn=True, T=10, fr=0.20,
                    ann_entry_layers=1)

    print("-" * 60)
    print("计算完成！您可以直接将以上数据用于论文制表。")