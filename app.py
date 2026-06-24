"""
Alpha Research Agent — 中文桌面客户端
使用 CustomTkinter 构建本地 GUI，连接 FastAPI 后端。
"""

from __future__ import annotations

import json
import sys
import threading
import webbrowser
from pathlib import Path

import customtkinter as ctk
import httpx

# ── 配置 ────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

API_BASE = "http://localhost:8000"
LOG_COLORS = {
    "INFO": "#22c55e",
    "WARN": "#f59e0b",
    "ERROR": "#ef4444",
}


# ── 工具函数 ────────────────────────────────────────────────────────

class LogWriter:
    """日志写入器，支持彩色行。"""

    def __init__(self, text_widget: ctk.CTkTextbox):
        self.text = text_widget
        self.lock = threading.Lock()

    def write(self, msg: str):
        with self.lock:
            self.text.configure(state="normal")
            self.text.insert("end", msg)
            self.text.see("end")
            self.text.configure(state="disabled")

    def flush(self):
        pass

    def colored_insert(self, tag: str, text: str):
        with self.lock:
            self.text.configure(state="normal")
            self.text.insert("end", text, (tag,))
            self.text.see("end")
            self.text.configure(state="disabled")


def log_print(msg: str):
    """打印到日志窗口。"""
    import datetime
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")


# ── API 调用 ────────────────────────────────────────────────────────

def generate_alphas(hypothesis: str, regime: str, max_count: int) -> list:
    regime_map = {"震荡": "sideways", "牛市": "bull", "熊市": "bear", "高波动": "high_vol", "转折": "transition"}
    try:
        resp = httpx.post(f"{API_BASE}/api/alpha/generate", json={
            "hypothesis": hypothesis,
            "market_regime": regime_map.get(regime, "sideways"),
            "max_count": max_count,
            "region": "USA",
            "universe": "USA_3000",
        }, timeout=30)
        data = resp.json()
        return data.get("alphas", [])
    except Exception as e:
        log_print(f"生成失败: {e}")
        return []


def backtest_alpha(alpha_id: str, expression: str, start: str, end: str, do_wf: bool, do_oos: bool) -> dict:
    try:
        resp = httpx.post(f"{API_BASE}/api/alpha/{alpha_id}/backtest", json={
            "expression": expression,
            "start_date": start,
            "end_date": end,
            "do_walk_forward": do_wf,
            "do_oos_test": do_oos,
        }, timeout=60)
        return resp.json()
    except Exception as e:
        log_print(f"回测失败: {e}")
        return {}


def score_alpha(alpha_id: str, expression: str, metrics: dict) -> dict:
    try:
        resp = httpx.post(f"{API_BASE}/api/alpha/{alpha_id}/score", json={
            "alpha_id": alpha_id,
            "expression": expression,
            "backtest_metrics": metrics,
        }, timeout=30)
        return resp.json()
    except Exception as e:
        log_print(f"评分失败: {e}")
        return {}


def diagnose_alpha(alpha_id: str, expression: str, metrics: dict) -> dict:
    try:
        resp = httpx.post(f"{API_BASE}/api/alpha/{alpha_id}/diagnose", json={
            "alpha_id": alpha_id,
            "expression": expression,
            "metrics": metrics,
        }, timeout=30)
        return resp.json()
    except Exception as e:
        log_print(f"诊断失败: {e}")
        return {}


def evolve_alphas(expressions: list, generations: int) -> dict:
    try:
        population = [{"expression": e} for e in expressions]
        resp = httpx.post(f"{API_BASE}/api/alpha/evolve", json={
            "population": population,
            "generations": generations,
        }, timeout=120)
        return resp.json()
    except Exception as e:
        log_print(f"进化失败: {e}")
        return {}


# ── Tab 页面 ────────────────────────────────────────────────────────

class GenerateTab(ctk.CTkFrame):
    """Alpha 生成页签。"""

    def __init__(self, parent, on_alphas_ready):
        super().__init__(parent)
        self.on_alphas_ready = on_alphas_ready

        grid = self.grid

        ctk.CTkLabel(self, text="Alpha 因子生成", font=("Microsoft YaHei", 14, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(10, 5))

        ctk.CTkLabel(self, text="研究假设：").grid(row=1, column=0, sticky="e", padx=(10, 5), pady=5)
        self.hypothesis = ctk.CTkEntry(self, width=350, placeholder_text="例如：均值回归策略在低波动市场中表现更好")
        self.hypothesis.grid(row=1, column=1, columnspan=2, padx=(0, 10), pady=5)

        ctk.CTkLabel(self, text="市场状态：").grid(row=2, column=0, sticky="e", padx=(10, 5), pady=5)
        self.regime = ctk.CTkComboBox(self, values=["震荡", "牛市", "熊市", "高波动", "转折"], width=150)
        self.regime.grid(row=2, column=1, padx=(0, 10), pady=5)
        self.regime.set("震荡")

        ctk.CTkLabel(self, text="最大数量：").grid(row=3, column=0, sticky="e", padx=(10, 5), pady=5)
        self.max_count = ctk.CTkEntry(self, width=60)
        self.max_count.grid(row=3, column=1, padx=(0, 10), pady=5)
        self.max_count.insert(0, "10")

        btn_frame = ctk.CTkFrame(self)
        btn_frame.grid(row=4, column=0, columnspan=3, pady=10)
        ctk.CTkButton(btn_frame, text="生成 Alpha", fg_color="#1a5fb4", hover_color="#154d8e",
                       command=self._on_generate, width=130).pack(side="left", padx=5)
        ctk.CTkButton(btn_frame, text="清空", fg_color="#e74c3c", hover_color="#c0392b",
                       command=self._on_clear, width=80).pack(side="left", padx=5)

    def _on_generate(self):
        self.on_alphas_ready(
            self.hypothesis.get(),
            self.regime.get(),
            int(self.max_count.get() or "10"),
        )

    def _on_clear(self):
        self.hypothesis.delete(0, "end")
        self.regime.set("震荡")
        self.max_count.delete(0, "end")
        self.max_count.insert(0, "10")


class BacktestTab(ctk.CTkFrame):
    """回测页签。"""

    def __init__(self, parent, on_backtest):
        super().__init__(parent)
        self.on_backtest = on_backtest

        ctk.CTkLabel(self, text="回测参数", font=("Microsoft YaHei", 14, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(10, 5))

        ctk.CTkLabel(self, text="起始日期：").grid(row=1, column=0, sticky="e", padx=(10, 5), pady=5)
        self.start = ctk.CTkEntry(self, width=130)
        self.start.grid(row=1, column=1, padx=(0, 10), pady=5)
        self.start.insert(0, "2019-01-01")

        ctk.CTkLabel(self, text="结束日期：").grid(row=2, column=0, sticky="e", padx=(10, 5), pady=5)
        self.end = ctk.CTkEntry(self, width=130)
        self.end.grid(row=2, column=1, padx=(0, 10), pady=5)
        self.end.insert(0, "2024-12-31")

        self.do_wf = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(self, text="Walk-Forward 验证", variable=self.do_wf).grid(row=3, column=0, columnspan=3, sticky="w", padx=(10, 10), pady=5)

        self.do_oos = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(self, text="样本外测试", variable=self.do_oos).grid(row=4, column=0, columnspan=3, sticky="w", padx=(10, 10), pady=5)

        ctk.CTkButton(self, text="回测选中", fg_color="#27ae60", hover_color="#1e8449",
                       command=self._on_backtest, width=130).grid(row=5, column=0, columnspan=3, pady=10)

    def _on_backtest(self):
        self.on_backtest(
            self.start.get(), self.end.get(),
            self.do_wf.get(), self.do_oos.get(),
        )


class ScoreTab(ctk.CTkFrame):
    """评分与诊断页签。"""

    def __init__(self, parent, on_score, on_diagnose):
        super().__init__(parent)
        self.on_score = on_score
        self.on_diagnose = on_diagnose

        ctk.CTkLabel(self, text="评分与诊断", font=("Microsoft YaHei", 14, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(10, 5))

        ctk.CTkButton(self, text="评分", fg_color="#f39c12", hover_color="#d68910",
                       command=self.on_score, width=120).grid(row=1, column=0, padx=10, pady=10)
        ctk.CTkButton(self, text="自动诊断", fg_color="#8e44ad", hover_color="#6c3483",
                       command=self.on_diagnose, width=120).grid(row=2, column=0, padx=10, pady=10)


class EvolutionTab(ctk.CTkFrame):
    """进化引擎页签。"""

    def __init__(self, parent, on_evolve):
        super().__init__(parent)
        self.on_evolve = on_evolve

        ctk.CTkLabel(self, text="进化引擎", font=("Microsoft YaHei", 14, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(10, 5))

        ctk.CTkLabel(self, text="代数：").grid(row=1, column=0, sticky="e", padx=(10, 5), pady=5)
        self.gens = ctk.CTkEntry(self, width=60)
        self.gens.grid(row=1, column=1, padx=(0, 10), pady=5)
        self.gens.insert(0, "10")

        ctk.CTkButton(self, text="开始进化", fg_color="#2c3e50", hover_color="#1a252f",
                       command=self._on_evolve, width=130).grid(row=2, column=0, columnspan=3, pady=10)

    def _on_evolve(self):
        self.on_evolve(int(self.gens.get() or "10"))


# ── 主窗口 ──────────────────────────────────────────────────────────

class MainWindow:
    """主应用窗口。"""

    def __init__(self):
        self.window = ctk.CTk()
        self.window.title("Alpha Research Agent — AI 因子研究平台 v0.2")
        self.window.geometry("1400x800")

        self.alpha_store = {}  # id -> alpha dict
        self.backend_ok = False

        self._setup_ui()
        self._check_backend()

    def _setup_ui(self):
        """搭建界面。"""
        main = self.window

        # ── 顶部状态栏 ──
        status_frame = ctk.CTkFrame(main)
        status_frame.pack(fill="x", padx=10, pady=5)
        self.status_label = ctk.CTkLabel(status_frame, text="● 未连接", text_color="#ef4444", font=("Microsoft YaHei", 10))
        self.status_label.pack(side="left", padx=10)
        self.status_btn = ctk.CTkButton(status_frame, text="重启后端", width=80,
                                         fg_color="#3b82f6", hover_color="#2563eb",
                                         command=self._restart_backend)
        self.status_btn.pack(side="right", padx=10)

        # ── 左右分栏 ──
        paned = ctk.CTkFrame(main)
        paned.pack(fill="both", expand=True, padx=10, pady=5)

        # 左侧：Tab 组
        left = ctk.CTkFrame(paned)
        left.pack(side="left", fill="both", expand=True, padx=(0, 5))

        self.tabview = ctk.CTkTabview(left, width=800, height=500)
        self.tabview.pack(fill="both", expand=True, padx=5, pady=5)

        self.tab_gen = self.tabview.add("生成")
        self.tab_bt = self.tabview.add("回测")
        self.tab_sc = self.tabview.add("评分")
        self.tab_ev = self.tabview.add("进化")

        # 填充各 Tab
        GenerateTab(self.tab_gen, self._on_generate).pack(fill="both", expand=True, padx=10, pady=10)
        BacktestTab(self.tab_bt, self._on_backtest).pack(fill="both", expand=True, padx=10, pady=10)
        ScoreTab(self.tab_sc, self._on_score, self._on_diagnose).pack(fill="both", expand=True, padx=10, pady=10)
        EvolutionTab(self.tab_ev, self._on_evolve).pack(fill="both", expand=True, padx=10, pady=10)

        # ── 右侧：Alpha 表格 + 日志 + 详情 ──
        right = ctk.CTkScrollableFrame(paned, width=500)
        right.pack(side="right", fill="both", expand=True, padx=(5, 0))

        # Alpha 表格
        ctk.CTkLabel(right, text="Alpha 列表", font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        # Alpha 表格 — 用 Treeview 替代 CTkTable (5.2+ 已移除 CTkTable)
        self._create_treeview(right)

        # 详情面板
        ctk.CTkLabel(right, text="详情", font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))
        self.detail_text = ctk.CTkTextbox(right, width=450, height=150, corner_radius=4)
        self.detail_text.pack(padx=10, pady=(0, 10), fill="x")
        self.detail_text.configure(state="disabled")

        # 日志
        ctk.CTkLabel(right, text="日志", font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(5, 5))
        self.log_text = ctk.CTkTextbox(right, width=450, height=200, corner_radius=4)
        self.log_text.pack(padx=10, pady=(0, 10), fill="x")
        self.log_text.configure(state="disabled")

        # 绑定日志重定向
        sys.stdout = LogWriter(self.log_text)
        sys.stderr = LogWriter(self.log_text)

    def _create_treeview(self, parent):
        """创建表格。"""
        self.tree_frame = ctk.CTkFrame(parent)
        self.tree_frame.pack(fill="x", padx=10, pady=5)

        self.tree = ctk.CTkTextbox(self.tree_frame, width=450, height=180, font=("Consolas", 9))
        self.tree.pack(fill="x", padx=2, pady=2)
        self.tree.configure(state="disabled")

        # 滚动条
        scrollbar = ctk.CTkScrollbar(self.tree_frame, command=self.tree.yview)
        scrollbar.pack(side="right", fill="y", padx=(0, 2))
        self.tree.configure(yscrollcommand=scrollbar.set)

    def _update_table(self, alphas: list):
        """更新 Alpha 表格。"""
        self.tree.configure(state="normal")
        self.tree.delete("1.0", "end")

        # Header
        self.tree.insert("end", "#\tID\t表达式\t\t\t假设\t\t\t\t\t标签\t状态\n", ("header",))
        for i, a in enumerate(alphas, 1):
            aid = a.get("id", f"a{i}")
            self.alpha_store[aid] = a
            expr = a.get("expression", "")[:40]
            hyp = a.get("hypothesis", "")[:25]
            tags = ",".join(a.get("tags", [])[:2])
            stage = a.get("stage", "idea")
            self.tree.insert("end", f"{i}\t{aid}\t{expr}\t{hyp}\t{tags}\t{stage}\n")

        self.tree.configure(state="disabled")

    def _check_backend(self):
        """检查后端服务。"""
        try:
            r = httpx.get(f"{API_BASE}/health", timeout=3)
            if r.status_code == 200:
                self.backend_ok = True
                self.status_label.configure(text="● 后端已连接", text_color="#22c55e")
                log_print("后端服务已连接 ✓")
            else:
                self._backend_error()
        except Exception:
            self._backend_error()

    def _backend_error(self):
        self.backend_ok = False
        self.status_label.configure(text="● 后端未连接", text_color="#ef4444")
        log_print("⚠ 后端未运行！请先启动: python api/main.py")

    def _restart_backend(self):
        log_print("正在启动后端服务...")
        try:
            import subprocess
            subprocess.Popen(
                [sys.executable, str(Path(__file__).parent / "api" / "main.py")],
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            log_print("后端已在后台启动，请稍候...")
            # 轮询检测
            for _ in range(10):
                import time
                time.sleep(1)
                try:
                    r = httpx.get(f"{API_BASE}/health", timeout=2)
                    if r.status_code == 200:
                        self.backend_ok = True
                        self.status_label.configure(text="● 后端已连接", text_color="#22c55e")
                        log_print("后端启动成功 ✓")
                        break
                except Exception:
                    pass
        except Exception as e:
            log_print(f"启动失败: {e}")

    # ── 事件处理 ──

    def _on_generate(self, hypothesis: str, regime: str, max_count: int):
        log_print(f"正在生成 Alpha... 假设={hypothesis}, 状态={regime}")
        alphas = generate_alphas(hypothesis, regime, max_count)
        log_print(f"生成完成: {len(alphas)} 个候选因子")
        self._update_table(alphas)

    def _on_backtest(self, start: str, end: str, do_wf: bool, do_oos: bool):
        sel = self._get_selected_row()
        if sel is None:
            log_print("请先选择要回测的 Alpha 行。")
            return
        row_idx = sel
        items = self._get_row_values(row_idx)
        if not items or len(items) < 3:
            log_print("无法获取选中行的数据。")
            return
        aid = items[1]
        expr = items[2]
        log_print(f"正在回测: {expr}...")
        result = backtest_alpha(aid, expr, start, end, do_wf, do_oos)
        if result:
            res_data = result.get("result", {})
            metrics = res_data.get("metrics", {})
            self.detail_text.configure(state="normal")
            self.detail_text.delete("1.0", "end")
            self.detail_text.insert("end", json.dumps(metrics, indent=2, ensure_ascii=True, default=str))
            self.detail_text.configure(state="disabled")
            warns = result.get("warnings", [])
            if warns:
                log_print(f"警告: {'; '.join(warns)}")
            log_print(f"回测完成: IC_IR={metrics.get('ic_ir', 0):.4f}, "
                      f"Sharpe={metrics.get('sharpe', 0):.4f}, "
                      f"Fitness={metrics.get('fitness', 0):.4f}")

    def _on_score(self):
        sel = self._get_selected_row()
        if sel is None:
            log_print("请先选择已回测的 Alpha。")
            return
        items = self._get_row_values(sel)
        if not items:
            return
        aid = items[1]
        expr = items[2]
        detail_text = self.detail_text.get("1.0", "end").strip()
        try:
            metrics = json.loads(detail_text)
        except Exception:
            metrics = {}
        log_print(f"正在评分: {expr[:40]}...")
        result = score_alpha(aid, expr, metrics)
        if result:
            score = result.get("score", {})
            log_print(f"评分: {score.get('overall', 0):.1f}/100, 等级={score.get('grade', '?')}")
            for fb in score.get("feedback", []):
                log_print(f"  [建议] {fb}")

    def _on_diagnose(self):
        sel = self._get_selected_row()
        if sel is None:
            log_print("请先选择已回测的 Alpha。")
            return
        items = self._get_row_values(sel)
        if not items:
            return
        aid = items[1]
        expr = items[2]
        detail_text = self.detail_text.get("1.0", "end").strip()
        try:
            metrics = json.loads(detail_text)
        except Exception:
            metrics = {}
        log_print(f"正在诊断: {expr[:40]}...")
        result = diagnose_alpha(aid, expr, metrics)
        if result:
            log_print(f"优先级: {result.get('priority', '').upper()}")
            for issue in result.get("issues", []):
                log_print(f"  [问题] {issue}")
            for sug in result.get("suggestions", []):
                log_print(f"  [建议] {sug}")
            if result.get("modified_expression"):
                log_print(f"  修改后: {result['modified_expression']}")

    def _on_evolve(self, generations: int):
        # 获取所有行的表达式
        self.tree.configure(state="normal")
        text = self.tree.get("1.0", "end")
        self.tree.configure(state="disabled")
        lines = [l.strip() for l in text.strip().split("\n")[1:] if l.strip()]  # skip header
        expressions = []
        for line in lines:
            parts = line.split("\t")
            if len(parts) >= 3:
                expressions.append(parts[2])
        if not expressions:
            log_print("没有可进化的 Alpha。")
            return
        log_print(f"正在进化: {len(expressions)} 个种群, {generations} 代...")
        result = evolve_alphas(expressions, generations)
        if result:
            best = result.get("best_alpha", {})
            log_print(f"最佳进化结果: {best.get('expression', '')[:60]}")
            history = result.get("generation_history", [])
            for h in history:
                log_print(f"  代 {h['generation']}: 适应度={h['best_fitness']:.1f}")

    def _get_selected_row(self) -> int | None:
        """获取选中的行号（从光标位置推算）。"""
        try:
            cursor = self.tree.index("insert").split(".")
            if len(cursor) >= 1:
                return int(cursor[0])
        except Exception:
            pass
        return None

    def _get_row_values(self, row_idx: int) -> list:
        """获取某行的值。"""
        self.tree.configure(state="normal")
        text = self.tree.get("1.0", "end")
        self.tree.configure(state="disabled")
        lines = text.strip().split("\n")
        if row_idx < 0 or row_idx >= len(lines):
            return []
        return lines[row_idx].split("\t")

    def run(self):
        self.window.mainloop()


# ── 主函数 ──────────────────────────────────────────────────────────

def main():
    log_print("=" * 60)
    log_print("  Alpha Research Agent 桌面客户端 v0.2 (CustomTkinter)")
    log_print("=" * 60)
    app = MainWindow()
    app.run()


if __name__ == "__main__":
    main()
