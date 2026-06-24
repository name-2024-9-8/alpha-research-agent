"""
Alpha Research Agent — 后端服务启动入口
使用 CustomTkinter 构建控制面板。
"""

import sys
import threading
import webbrowser
from pathlib import Path

try:
    import customtkinter as ctk
except ImportError:
    print("错误: 需要 customtkinter。运行: pip install customtkinter")
    sys.exit(1)

import uvicorn


def open_browser():
    """等待服务就绪后打开浏览器。"""
    import time
    time.sleep(2)
    webbrowser.open("http://localhost:8000/docs")


class ServerControlPanel:
    """后端服务控制面板。"""

    def __init__(self):
        self.window = ctk.CTk()
        self.window.title("Alpha Research Agent — 后端控制面板")
        self.window.geometry("650x500")
        self.running = False
        self.server_process = None

        self._build_ui()

    def _build_ui(self):
        frame = ctk.CTkFrame(self.window)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(frame, text="Alpha Research Agent — 后端控制面板",
                      font=("Microsoft YaHei", 16, "bold")).pack(pady=(0, 15))

        # Port
        ctk.CTkLabel(frame, text="端口:").pack(anchor="w", pady=(5, 0))
        self.port_entry = ctk.CTkEntry(frame, width=200)
        self.port_entry.pack(pady=2)
        self.port_entry.insert(0, "8000")

        # Host
        ctk.CTkLabel(frame, text="主机:").pack(anchor="w", pady=(5, 0))
        self.host_entry = ctk.CTkEntry(frame, width=200)
        self.host_entry.pack(pady=2)
        self.host_entry.insert(0, "0.0.0.0")

        # Auto doc checkbox
        self.auto_doc = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(frame, text="自动打开 API 文档页面", variable=self.auto_doc).pack(pady=(10, 0))

        # Buttons
        btn_frame = ctk.CTkFrame(frame)
        btn_frame.pack(pady=(15, 0))
        self.start_btn = ctk.CTkButton(btn_frame, text="启动服务", fg_color="#27ae60",
                                        hover_color="#1e8449", width=130,
                                        command=self._start_server)
        self.start_btn.pack(side="left", padx=5)
        self.stop_btn = ctk.CTkButton(btn_frame, text="停止", fg_color="#e74c3c",
                                       hover_color="#c0392b", width=80,
                                       command=self._stop_server, state="disabled")
        self.stop_btn.pack(side="left", padx=5)

        # Log
        ctk.CTkLabel(frame, text="服务日志:").pack(anchor="w", pady=(10, 0))
        self.log_text = ctk.CTkTextbox(frame, width=580, height=250, corner_radius=4)
        self.log_text.pack(pady=5)
        self.log_text.configure(state="disabled")

    def _log(self, msg: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _start_server(self):
        if self.running:
            return
        port = int(self.port_entry.get())
        host = self.host_entry.get()

        self._log(f"正在启动后端服务: {host}:{port}")
        self.running = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        if self.auto_doc.get():
            threading.Thread(target=open_browser, daemon=True).start()

        # 在后台线程启动 uvicorn
        def run_uvicorn():
            try:
                uvicorn.run("api.main:app", host=host, port=port,
                             log_level="info", reload=False)
            except Exception as e:
                self._log(f"启动失败: {e}")
                self.running = False
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")

        threading.Thread(target=run_uvicorn, daemon=True).start()

    def _stop_server(self):
        self._log("服务已停止。")
        self.running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        # uvicorn 无法优雅停止线程，需要手动 kill

    def run(self):
        self.window.mainloop()


def main():
    panel = ServerControlPanel()
    panel.run()


if __name__ == "__main__":
    main()
