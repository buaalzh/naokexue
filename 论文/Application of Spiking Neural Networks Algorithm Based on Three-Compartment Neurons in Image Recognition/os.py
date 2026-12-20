import os
import subprocess
import sys

# 获取当前脚本所在的根目录
root_dir = os.path.dirname(os.path.abspath(__file__))

print(f"📂 开始扫描根目录：{root_dir}\n")

# 遍历所有子文件夹，找到所有 .py 文件
for dirpath, dirnames, filenames in os.walk(root_dir):
    for filename in filenames:
        # 只运行 .py 文件
        if filename.endswith(".py"):
            # 跳过我们自己这个启动脚本，避免无限循环
            if filename == "run_all.py":
                continue
            
            file_path = os.path.join(dirpath, filename)
            
            print(f"🚀 正在运行：{file_path}")
            
            try:
                # 运行 Python 文件
                subprocess.run(
                    [sys.executable, file_path],
                    check=True,
                    encoding="utf-8"
                )
                print(f"✅ 运行完成：{filename}\n")
            except Exception as e:
                print(f"❌ 运行失败：{filename}，错误：{e}\n")

print("🎉 所有 Python 文件执行完毕！")