# Alpha Research Agent — Windows 桌面应用打包脚本

"""
打包 Alpha Research Agent 为 Windows 桌面应用。
使用前确保已安装 PyInstaller: pip install pyinstaller customtkinter
"""

import subprocess
import sys
import os
from pathlib import Path


def build_app():
    """打包为独立 exe 应用。"""
    project_dir = Path(__file__).parent

    cmd = (
        'pyinstaller --onefile --windowed '
        '--name "AlphaResearchAgent" '
        '--add-data ".env.example;." '
        '--hidden-import=customtkinter '
        '--hidden-import=uvicorn '
        '--hidden-import=httpx '
        '--hidden-import=numpy '
        '--hidden-import=polars '
        '--hidden-import=xgboost '
        '--hidden-import=loguru '
        'app.py'
    )

    print(f"执行打包命令:\n{cmd}\n")
    result = subprocess.run(cmd, cwd=str(project_dir), shell=True)

    if result.returncode == 0:
        dist = project_dir / "dist" / "AlphaResearchAgent.exe"
        if dist.exists():
            print(f"\n打包成功！可执行文件位置: {dist}")
            print("将此文件复制到任意 Windows 电脑即可运行。")
        else:
            print("打包完成但未找到输出文件。")
    else:
        print("打包失败，请检查错误信息。")


def build_server_only():
    """仅打包后端服务（轻量版）。"""
    cmd = (
        'pyinstaller --onefile '
        '--name "AlphaAPIServer" '
        '--hidden-import=uvicorn '
        '--hidden-import=httpx '
        '--hidden-import=numpy '
        '--hidden-import=polars '
        '--hidden-import=xgboost '
        '--hidden-import=loguru '
        'server.py'
    )
    print(f"打包后端服务:\n{cmd}")
    subprocess.run(cmd, shell=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "app"
    if mode == "server":
        build_server_only()
    else:
        build_app()
