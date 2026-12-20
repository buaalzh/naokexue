import numpy as np
import matplotlib.pyplot as plt

# 支持中文和负号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']  
plt.rcParams['axes.unicode_minus'] = False  

# 1. 定义自变量范围（x = H[t] - V_thld）
x = np.linspace(-3, 3, 1000)

# 2. 原激活函数（Heaviside 阶跃函数）
def heaviside(x):
    return np.where(x >= 0, 1.0, 0.0)

# 3. 严格按照你论文公式定义的 4 种替代梯度函数（右子图）及其对应的积分原函数（左子图）
a = 1.0  # 统一设置缩放超参数 a

# (1) 矩形函数 (Rectangle)
def rect_grad(x, a=a):
    return np.where(np.abs(x) <= a, 1.0 / a, 0.0)
def rect_act(x, a=a):
    return np.clip((1.0 / a) * x + 0.5, 0.0, 1.0)

# (2) 多项式函数 (Polynomial / Triangle)
def tri_grad(x, a=a):
    return np.maximum(0, (1.0 / a) - (1.0 / (a**2)) * np.abs(x))
def tri_act(x, a=a):
    return np.where(x < -a, 0.0, 
                 np.where(x > a, 1.0, 
                          np.where(x <= 0, 0.5 * ((x/a) + 1)**2, 1.0 - 0.5 * (1 - (x/a))**2)))

# (3) Sigmoid型函数导数
def sigmoid_grad(x, a=a):
    ex = np.exp(-x / a)
    return (1.0 / a) * ex / ((1 + ex) ** 2)
def sigmoid_act(x, a=a):
    return 1.0 / (1.0 + np.exp(-x / a))

# (4) 高斯函数 (Gaussian)
def gaussian_grad(x, a=a):
    return (1.0 / (np.sqrt(2 * np.pi) * a)) * np.exp(-(x**2) / (2 * (a**2)))
from scipy.special import erf
def gaussian_act(x, a=a):
    return 0.5 * (1.0 + erf(x / (a * np.sqrt(2))))


# ==================== 开始绘制双子图 ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

# ---- 左子图：前向激活函数近似 ----
ax1.plot(x, heaviside(x), label='原阶跃函数 $\Theta(x)$', color='black', linewidth=2.5, zorder=5)
ax1.plot(x, rect_act(x), label='矩形型原函数近似', color='crimson', linestyle='--', linewidth=1.5)
ax1.plot(x, tri_act(x), label='多项式型原函数近似', color='darkorange', linestyle='-.', linewidth=1.5)
ax1.plot(x, sigmoid_act(x), label='Sigmoid型原函数近似', color='forestgreen', linestyle='-', linewidth=1.5)
ax1.plot(x, gaussian_act(x), label='高斯型原函数近似', color='royalblue', linestyle=':', linewidth=2)

ax1.set_title('(a) 前向传播：脉冲激活函数及近似形态', fontsize=12, pad=10)
ax1.set_xlabel('膜电位超额值 $x = H[t] - V_{\\mathrm{thld}}$', fontsize=10)
ax1.set_ylabel('输出脉冲状态 $S[t]$', fontsize=10)
ax1.set_xlim([-3, 3])
ax1.set_ylim([-0.1, 1.2])
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='lower right', fontsize=9)

# ---- 右子图：严格对应你论文里的 4 种称呼 ----
# 用垂直带箭头的黑线代表原函数的理想导数（狄拉克 $\delta(x)$ 函数）
ax2.annotate('', xy=(0, 1.35), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color='black', lw=2.5, ls='-'), zorder=5)
ax2.plot([0], [0], color='black', linewidth=2, label='原函数理想导数 $\delta(x)$') 

# 这里的 label 严格对应你的论文公式
ax2.plot(x, rect_grad(x), label='矩形函数: $\\frac{1}{a}\\Theta(a-|x|)$', color='crimson', linestyle='--', linewidth=1.5)
ax2.plot(x, tri_grad(x), label='多项式函数: $\\max(0, \\frac{1}{a}-\\frac{1}{a^2}|x|)$', color='darkorange', linestyle='-.', linewidth=1.5)
ax2.plot(x, sigmoid_grad(x), label='Sigmoid型函数导数: $\\frac{1}{a}\\frac{e^{-x/a}}{(1+e^{-x/a})^2}$', color='forestgreen', linestyle='-', linewidth=1.5)
ax2.plot(x, gaussian_grad(x), label='高斯函数: $\\frac{1}{\\sqrt{2\\pi}a}e^{-\\frac{x^2}{2a^2}}$', color='royalblue', linestyle=':', linewidth=2)

ax2.set_title('(b) 反向传播：对应的 4 种替代梯度', fontsize=12, pad=10)
ax2.set_xlabel('膜电位超额值 $x = H[t] - V_{\\mathrm{thld}}$', fontsize=10)
ax2.set_ylabel('梯度值 $\\partial S[t] / \\partial H[t]$', fontsize=10)
ax2.set_xlim([-3, 3])
ax2.set_ylim([-0.1, 1.5])
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='upper right', fontsize=8.5) # 稍微缩小字号确保公式能完全显示

plt.tight_layout()

# 自动保存为高清晰度的矢量 PDF 格式，插入 LaTeX 绝对不模糊
plt.savefig('snn_surrogate_functions.pdf', bbox_inches='tight')
#plt.show()