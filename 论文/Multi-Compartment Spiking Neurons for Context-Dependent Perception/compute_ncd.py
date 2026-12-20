import json

data = json.load(open("results/context_perception/summary.json"))

models = ["single_compartment", "two_compartment", "three_compartment"]

print(f"{'Model':<25} {'Acc_normal':>12} {'Acc_zero':>12} {'Acc_flipped':>12} {'NCD':>10}")
print("-" * 75)

for m in models:
    normal = data[m]["test_normal_acc"]["mean"]
    zero = data[m]["test_zero_acc"]["mean"]
    flipped = data[m]["test_flipped_acc"]["mean"]
    ncd = (normal - zero) / (normal - flipped)

    print(f"{m:<25} {normal:>12.4f} {zero:>12.4f} {flipped:>12.4f} {ncd:>10.4f}")
