import json
import matplotlib.pyplot as plt
import numpy as np

with open(r'results\context_perception\summary.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 15,
})

compartments = ['single_compartment', 'two_compartment', 'three_compartment']
labels = ['Single\nCompartment', 'Two\nCompartment', 'Three\nCompartment']
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

fig = plt.figure(figsize=(16, 12))
fig.suptitle('Context Perception Model Performance Analysis', fontsize=18, fontweight='bold', y=0.98)

# 1. Grouped bar chart - all accuracy metrics
ax1 = fig.add_subplot(2, 2, 1)
x = np.arange(len(compartments))
width = 0.12
accuracy_metrics = ['best_val_acc', 'test_normal_acc', 'test_zero_acc', 'test_flipped_acc', 'test_ctx0_acc', 'test_ctx1_acc']
acc_labels = ['Best Val', 'Normal', 'Zero', 'Flipped', 'Ctx0', 'Ctx1']
acc_colors = ['#FF6B6B', '#FFA07A', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
for i, (metric, label) in enumerate(zip(accuracy_metrics, acc_labels)):
    means = [data[comp][metric]['mean'] for comp in compartments]
    stds = [data[comp][metric]['std'] for comp in compartments]
    offset = (i - 2.5) * width
    bars = ax1.bar(x + offset, means, width, label=label, color=acc_colors[i], alpha=0.85, edgecolor='black', linewidth=0.5)
    ax1.errorbar(x + offset, means, yerr=stds, fmt='none', color='black', capsize=3, linewidth=0.8)
    for j, (bar, mean) in enumerate(zip(bars, means)):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.008, f'{mean:.3f}', ha='center', va='bottom', fontsize=7)
ax1.set_xlabel('Compartment Type')
ax1.set_ylabel('Accuracy')
ax1.set_title('Accuracy Metrics Comparison')
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.legend(loc='lower right', fontsize=8, ncol=2)
ax1.set_ylim(0, 1.0)
ax1.grid(axis='y', alpha=0.3)

# 2. Normalized Context Dependence (NCD)
ax2 = fig.add_subplot(2, 2, 2)
ncd_means = []
ncd_stds = []
for comp in compartments:
    normal_mean = data[comp]['test_normal_acc']['mean']
    zero_mean = data[comp]['test_zero_acc']['mean']
    flipped_mean = data[comp]['test_flipped_acc']['mean']
    ncd_means.append((normal_mean - zero_mean) / (normal_mean - flipped_mean))

    normal_stds = data[comp]['test_normal_acc']['std']
    zero_stds = data[comp]['test_zero_acc']['std']
    flipped_stds = data[comp]['test_flipped_acc']['std']
    ncd_stds.append(abs(ncd_means[-1]) * np.sqrt(
        (normal_stds / (normal_mean - zero_mean)) ** 2 +
        (zero_stds / (normal_mean - zero_mean)) ** 2 +
        (normal_stds / (normal_mean - flipped_mean)) ** 2 +
        (flipped_stds / (normal_mean - flipped_mean)) ** 2
    ))

bars2 = ax2.bar(labels, ncd_means, color=colors, alpha=0.85, edgecolor='black', linewidth=1, width=0.5)
ax2.errorbar(labels, ncd_means, yerr=ncd_stds, fmt='none', color='black', capsize=8, linewidth=1.5)
for i, (bar, mean, std) in enumerate(zip(bars2, ncd_means, ncd_stds)):
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.01, f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax2.set_ylabel('NCD Score')
ax2.set_title('Normalized Context Dependence (NCD)')
ax2.set_ylim(0, max(ncd_means) * 1.3)
ax2.grid(axis='y', alpha=0.3)
ax2.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
ax2.text(len(labels) - 0.5, 1.02, 'NCD=1 (full dependence)', fontsize=8, color='red', alpha=0.7, ha='right')

# 3. Radar chart for performance profile
ax3 = fig.add_subplot(2, 2, 3, projection='polar')
radar_metrics = ['best_val_acc', 'test_normal_acc', 'test_zero_acc', 'test_flipped_acc', 'test_ctx0_acc', 'test_ctx1_acc']
radar_labels = ['Val Acc', 'Normal', 'Zero', 'Flipped', 'Ctx0', 'Ctx1']
angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
angles += angles[:1]
for comp, label, color in zip(compartments, labels, colors):
    values = [data[comp][m]['mean'] for m in radar_metrics]
    values += values[:1]
    ax3.plot(angles, values, 'o-', linewidth=2, label=label, color=color)
    ax3.fill(angles, values, alpha=0.15, color=color)
ax3.set_xticks(angles[:-1])
ax3.set_xticklabels(radar_labels, fontsize=10)
ax3.set_ylim(0, 1.0)
ax3.set_title('Performance Profile Radar', pad=20)
ax3.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)
ax3.grid(True)

# 4. Parameter count and training epochs
ax4 = fig.add_subplot(2, 2, 4)
x4 = np.arange(len(compartments))
width4 = 0.35
num_params = [data[comp]['num_params']['mean'] for comp in compartments]
best_epochs = [data[comp]['best_epoch']['mean'] for comp in compartments]
epoch_stds = [data[comp]['best_epoch']['std'] for comp in compartments]
bars4a = ax4.bar(x4 - width4/2, num_params, width4, label='Num Parameters', color='#95E1D3', alpha=0.85, edgecolor='black')
ax4_twin = ax4.twinx()
bars4b = ax4_twin.bar(x4 + width4/2, best_epochs, width4, label='Best Epoch', color='#F38181', alpha=0.85, edgecolor='black')
ax4_twin.errorbar(x4 + width4/2, best_epochs, yerr=epoch_stds, fmt='none', color='black', capsize=5, linewidth=1)
ax4.set_xlabel('Compartment Type')
ax4.set_ylabel('Number of Parameters', color='#95E1D3', fontweight='bold')
ax4_twin.set_ylabel('Best Epoch', color='#F38181', fontweight='bold')
ax4.set_title('Model Size & Training Convergence')
ax4.set_xticks(x4)
ax4.set_xticklabels(labels)
lines1, labels1 = ax4.get_legend_handles_labels()
lines2, labels2 = ax4_twin.get_legend_handles_labels()
ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
ax4.grid(axis='y', alpha=0.3)
for bar, val in zip(bars4a, num_params):
    ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 200, f'{int(val):,}', ha='center', va='bottom', fontsize=8)
for i, (bar, val, std) in enumerate(zip(bars4b, best_epochs, epoch_stds)):
    ax4_twin.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 1, f'{val:.1f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(r'results\context_perception\visualization.png', dpi=300, bbox_inches='tight', facecolor='white')
print('Visualization saved to results\\context_perception\\visualization.png')
