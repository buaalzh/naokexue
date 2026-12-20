import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

labels = ['SEW-ResNet18', 'MobileNet V2', 'DCSNN', 'MC-DCSNN', 'MC-DCSNN1']
energy_uj = [369.88, 109.79, 111.42, 81.99, 46.60]

colors = ['#cccccc', '#cccccc', '#cccccc', '#d7191c', '#d7191c']
hatches = ['//', '\\\\', 'xx', '', '']

plt.rcParams.update({'font.size': 40})
plt.rcParams['font.weight'] = 'bold'

fig, ax = plt.subplots(figsize=(10, 7), dpi=300)

bars = ax.bar(labels, energy_uj, color=colors, edgecolor='black', width=0.6, zorder=3)

for bar, hatch in zip(bars, hatches):
    bar.set_hatch(hatch)

# ========== 柱顶数值标签：字号加大到16，已加粗 ==========
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 8, f'{yval:.2f}',
            ha='center', va='bottom', fontsize=16, fontweight='bold')

ax.set_ylabel('能耗 ($\mu$J)', fontsize=18, fontweight='bold')

ax.tick_params(axis='x', labelsize=16, rotation=0, width=2)
ax.tick_params(axis='y', labelsize=16, width=2)

for label in ax.get_xticklabels():
    label.set_fontweight('bold')
for label in ax.get_yticklabels():
    label.set_fontweight('bold')

ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
ax.set_ylim(0, 420)

plt.tight_layout()
plt.savefig('energy_comparison.png', dpi=300, bbox_inches='tight')
# plt.show()