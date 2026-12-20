# 导入你的模型类（确保是正确文件）
from multicomp_cifar10.models import CIFAR10MultiCompartmentHostLIF  # 或新类名

config = type('', (), {})()  # 创建一个空对象
config.device = 'cpu'
config.feature_dim = 384
config.hidden_dim = 768
config.n_output = 10
config.T = 6
config.dt = 1.0
config.dropout = 0.1
config.encoder_rate_scale = 1.15
config.slow_alpha = 0.15
config.fast_bias = 1.5
config.slow_bias = 1.0
config.tau_out = 10.0
config.out_v_th = 0.12
config.hybrid_spike_weight = 0.0
config.readout_mode = 'hybrid'
config.use_lightweight_nmda = True  # 虽然单舱室不用，但代码会读取
config.nmda_tau = 120.0
config.nmda_alpha = 0.2
config.nmda_init_g = 0.35
config.nmda_ca_coupling = 3e-6
config.compartment_max_sub_dt = 1.0

model = CIFAR10MultiCompartmentHostLIF(config)
print("Neuron class:", type(model.neurons).__name__)
# 如果输出是 FullMultiCompartmentNeuron，说明改错地方了。
# 应该输出 SingleCompartmentNeuron（或你命名的 LIF 神经元类）