import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter, LogLocator

# ========== 中文字体设置 ==========
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 数据准备 ==========
labels = ['SEW-ResNet18', 'MobileNet V2', 'DCSNN', 'MC-DCSNN', 'MC-DCSNN1']
params_m = [11.174, 2.232, 0.053, 0.044, 0.025]   # 单位：M

# 颜色：前三个灰色（ResNet18, MobileNet V2, DCSNN），后两个红色
colors = ['#cccccc', '#cccccc', '#cccccc', '#d7191c', '#d7191c']
# 纹理：前三个不同纹理，后两个纯色（红色醒目）
hatches = ['//', '\\\\', 'xx', '', '']

# ========== 全局字体设置 ==========
plt.rcParams.update({'font.size': 24})
plt.rcParams['font.weight'] = 'bold'

fig, ax = plt.subplots(figsize=(10, 7), dpi=300)

# 绘制柱状图
bars = ax.bar(labels, params_m, color=colors, edgecolor='black', width=0.6, zorder=3)

# 应用纹理
for bar, hatch in zip(bars, hatches):
    bar.set_hatch(hatch)

# ========== 设置对数纵坐标并手动固定刻度 ==========
ax.set_yscale('log')
ax.set_ylim(0.01, 20)   # 范围略大于数据

# 手动指定纵坐标刻度值（避免科学计数法乱码）
yticks = [0.01, 0.1, 1, 10]
ax.set_yticks(yticks)
ax.set_yticklabels([f'{tick:.2f}' if tick < 1 else f'{tick:.0f}' for tick in yticks], fontsize=14, fontweight='bold')

# 可选：添加次要刻度（不显示标签，只显示小刻度线）
ax.yaxis.set_minor_locator(LogLocator(subs=np.arange(2,10)/10))
ax.tick_params(axis='y', which='minor', length=4, width=1)

# ========== 柱顶数值标签（对数坐标下按比例偏移） ==========
for bar in bars:
    yval = bar.get_height()
    # 偏移因子：最小值0.025时偏移1.5倍，最大值偏移1.1倍，这里统一用1.2
    ax.text(bar.get_x() + bar.get_width()/2, yval * 1.2, f'{yval:.3f} M',
            ha='center', va='bottom', fontsize=15, fontweight='bold')

# ========== 坐标轴标签 ==========
ax.set_ylabel('可学习参数量 (M)', fontsize=18, fontweight='bold')

# 横坐标设置（水平、加粗）
ax.tick_params(axis='x', labelsize=16, rotation=0, width=2)
for label in ax.get_xticklabels():
    label.set_fontweight('bold')

# 网格线
ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

plt.tight_layout()
plt.savefig('parameters_comparison.png', dpi=300, bbox_inches='tight')
# plt.show()