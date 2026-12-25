import tkinter as tk
from secrets import randbits
from tkinter import ttk

from .experiment import compare, validate
from .orders import MAX_SEED, generate_order, parse_seed
from .simulation import (
    CONTINUOUS_PLAN, FACTORY, OBSERVATION_TICKS, ORE_PER_ALLOY, PRIMARY, SCENARIOS, SIZE,
    TEAM_PLANS, WALLS, WAREHOUSE,
    WAREHOUSE_CAPACITY, Simulation,
)


CELL = 28
BOARD = SIZE * CELL
ROBOT_STYLE = {"gatherer": ("采", "#f4b860"), "carrier": ("运", "#76c8ff"),
               "processor": ("加", "#cbb2fd")}
TASKS = {
    "mine": "采矿", "unload": "送往仓库", "load": "去矿点装货", "process": "加工合金",
    "supply": "领取原料", "wait_ore": "等矿石", "wait_stock": "等仓库来料",
    "wait_batch": "等待凑批",
    "warehouse_queue": "仓库排队", "warehouse_full": "仓库已满", "mine_full": "矿点堆满",
}
PLAN_LABELS = {
    "specialists": "维持原分工", "swap": "采运临时互换", "rule": "一次派工 AI",
    CONTINUOUS_PLAN: "三机持续调度",
}
CHECK_LABELS = {
    "production_chain": "生产链守恒且达成订单",
    "replay_is_deterministic": "同配置逐 tick 重放一致",
    "dispatch_has_tradeoffs": "两图有不同的优势派工",
    "rule_reassigns": "规则 AI 根据现场派工",
    "learning_smoke": "采样学会两图派工",
    "headless_throughput": "无渲染仿真达到吞吐门槛",
}


class GameWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("MetaArena · 随机订单")
        root.configure(background="#eaf0f3")
        root.minsize(850, 600)
        self.running = False
        self.mode = "manual"
        self.scenario = SCENARIOS["east"]
        self.scenario_name = tk.StringVar(value=self.scenario.label)
        self.seed = tk.StringVar()
        self.seed_message = tk.StringVar()
        self.speed = tk.StringVar(value="4×")
        self.status = tk.StringVar()
        self.score = tk.StringVar()
        self.robots = tk.StringVar()
        self.briefing = tk.StringVar()
        self.review_briefing = tk.StringVar()
        self.comparison = tk.StringVar()

        shell = ttk.Frame(root, padding=16)
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="MetaArena", font=("Segoe UI", 20, "bold")).grid(row=0, sticky="w")
        ttk.Label(shell, text="矿区调度 · 随机订单", font=("Microsoft YaHei UI", 11)).grid(
            row=0, column=1, sticky="w"
        )
        shell.columnconfigure(1, weight=1)

        board = ttk.Frame(shell)
        board.grid(row=1, column=0, sticky="nw", padx=(0, 16), pady=(10, 0))
        self.canvas = tk.Canvas(board, width=BOARD, height=BOARD, borderwidth=0,
                                highlightthickness=0, background="#151f2a")
        self.canvas.pack()
        ttk.Label(board, text="采  采集机器人     运  运输机器人     加  加工机器人").pack(
            anchor="w", pady=(6, 0)
        )

        self.tabs = ttk.Notebook(shell)
        self.tabs.grid(row=1, column=1, sticky="nsew", pady=(10, 0))
        self.controls = controls = ttk.Frame(self.tabs, padding=12)
        self.review = review = ttk.Frame(self.tabs, padding=12)
        checks = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(controls, text="关卡")
        self.tabs.add(review, text="复盘")
        self.tabs.add(checks, text="预研验收")

        scenario = ttk.Combobox(controls, state="readonly", textvariable=self.scenario_name,
                                values=tuple(item.label for item in SCENARIOS.values()))
        scenario.pack(fill="x")
        scenario.bind("<<ComboboxSelected>>", self.select_preset)

        seed_row = ttk.Frame(controls)
        seed_row.pack(fill="x", pady=(8, 0))
        ttk.Button(seed_row, text="随机开局", command=lambda: self.load_order(randbits(32))).pack(
            side="left"
        )
        ttk.Label(seed_row, text="种子").pack(side="left", padx=(8, 3))
        seed_entry = ttk.Entry(seed_row, textvariable=self.seed, width=12)
        seed_entry.pack(side="left")
        seed_entry.bind("<Return>", self.load_seed)
        ttk.Button(seed_row, text="载入", command=self.load_seed).pack(side="left", padx=(4, 0))
        ttk.Label(controls, textvariable=self.seed_message, wraplength=320).pack(anchor="w")

        row = ttk.Frame(controls)
        row.pack(fill="x", pady=(8, 0))
        self.play = ttk.Button(row, text="播放", command=self.toggle)
        self.play.pack(side="left")
        self.step_button = ttk.Button(row, text="单步", command=self.advance)
        self.step_button.pack(side="left", padx=4)
        ttk.Button(row, text="重开", command=self.reset).pack(side="left")
        ttk.Combobox(row, state="readonly", width=4, textvariable=self.speed,
                     values=("1×", "4×", "8×")).pack(side="right")

        ttk.Label(controls, textvariable=self.score, font=("Microsoft YaHei UI", 10, "bold")).pack(
            anchor="w", pady=(10, 2)
        )
        status = ttk.Label(controls, textvariable=self.status, wraplength=295)
        status.pack(anchor="w", pady=(0, 6))
        ttk.Label(controls, textvariable=self.briefing, justify="left", wraplength=320).pack(
            anchor="w", pady=(0, 6)
        )
        self.choices = {}
        for mode in TEAM_PLANS:
            button = ttk.Button(controls, text=PLAN_LABELS[mode],
                                command=lambda plan=mode: self.advance(plan))
            button.pack(fill="x", pady=1)
            self.choices[mode] = button
        ttk.Label(controls, textvariable=self.robots).pack(anchor="w", pady=(6, 4))
        ttk.Label(review, textvariable=self.comparison, justify="left", wraplength=320).pack(
            anchor="w", pady=(0, 8)
        )
        ttk.Label(review, textvariable=self.review_briefing, justify="left", wraplength=320).pack(
            anchor="w", pady=(0, 10)
        )
        ttk.Separator(review).pack(fill="x", pady=5)
        ttk.Label(review, text="回放本订单", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        for mode in ("rule", CONTINUOUS_PLAN, "specialists", "swap"):
            ttk.Button(review, text=PLAN_LABELS[mode],
                       command=lambda mode=mode: self.replay(mode)).pack(fill="x", pady=1)

        ttk.Button(checks, text="运行自动验收", command=self.run_checks).pack(anchor="w")
        self.check_rows = {}
        for key, label in CHECK_LABELS.items():
            row = ttk.Label(checks, text=f"待测  {label}")
            row.pack(anchor="w", pady=(8, 0))
            self.check_rows[key] = row
        self.check_summary = ttk.Label(checks, wraplength=280)
        self.check_summary.pack(anchor="w", pady=(12, 0))

        self.reset()
        root.after(40, self.loop)

    def reset(self) -> None:
        self.running = False
        self.mode = "manual"
        self.sim = Simulation(self.scenario)
        self.comparison.set("本局结束后显示两种派工的产出和首批到货。")
        self.briefing.set("")
        self.review_briefing.set("")
        self.render()

    def select_preset(self, event=None) -> None:
        self.scenario = next(item for item in SCENARIOS.values()
                             if item.label == self.scenario_name.get())
        self.seed_message.set("")
        self.reset()

    def load_seed(self, event=None) -> None:
        try:
            seed = parse_seed(self.seed.get().strip())
        except ValueError:
            self.seed_message.set(f"请输入 0 到 {MAX_SEED} 之间的整数。")
            return
        self.load_order(seed)

    def load_order(self, seed: int) -> None:
        self.scenario = generate_order(seed)
        self.scenario_name.set(self.scenario.label)
        self.seed.set(str(seed))
        self.seed_message.set("")
        self.reset()
        self.running = True
        self.render()

    def replay(self, mode: str) -> None:
        self.reset()
        self.mode = mode
        self.running = True
        self.tabs.select(self.controls)
        self.render()

    def dispatch_briefing(self) -> str:
        sim = self.sim
        gatherer, carrier, processor = sim.robots
        return (
            f"直达备用矿约需　采 {sim.backup_eta(gatherer)} / 运 {sim.backup_eta(carrier)} tick\n"
            f"仓库余料可做 {sim.stock // ORE_PER_ALLOY} 合金，加工车另载 {processor.cargo} 矿"
        )

    def reveal_comparison(self) -> None:
        results = compare(self.scenario)["episodes"]
        left = results["specialists"]["result"]
        right = results["swap"]["result"]
        baseline = results["rule"]["result"]
        continuous = results[CONTINUOUS_PLAN]["result"]
        incident = self.scenario.incident_tick

        def delivery(result: dict) -> str:
            tick = result["first_backup_delivery_tick"]
            return str(tick - incident) if tick is not None else "未到货"

        plan = PLAN_LABELS[self.sim.plan]
        outcome = "订单已完成" if self.sim.alloy >= self.scenario.goal else "订单未完成"
        self.comparison.set(
            f"{self.scenario.label}\n"
            f"本局 · {plan} · {outcome}\n\n"
            f"原分工 / 临时换岗\n"
            f"首批备用矿入库（枯竭后 tick）　{delivery(left)} / {delivery(right)}\n"
            f"枯竭后 {OBSERVATION_TICKS} tick 产出　{left['recovery_alloy']} / {right['recovery_alloy']}\n"
            f"最终合金（目标 {self.scenario.goal}）　{left['alloy']} / {right['alloy']}\n\n"
            f"一次派工 AI / 三机持续调度\n"
            f"最终合金　{baseline['alloy']} / {continuous['alloy']}\n"
            f"加工缺料 tick　{baseline['processor_starved_ticks']} / "
            f"{continuous['processor_starved_ticks']}"
        )
        self.tabs.select(self.review)

    @property
    def needs_dispatch(self) -> bool:
        return self.sim.incident and self.sim.plan is None and self.mode == "manual"

    def toggle(self) -> None:
        if not self.sim.finished and not self.needs_dispatch:
            self.running = not self.running
        self.render()

    def advance(self, plan: str | None = None) -> None:
        if self.sim.finished or (self.needs_dispatch and plan is None):
            return
        if self.sim.incident and self.sim.plan is None and self.mode != "manual":
            plan = self.sim.rule_plan() if self.mode == "rule" else self.mode
        self.sim.step(plan)
        if plan is not None:
            self.briefing.set("")
        if self.sim.tick == self.scenario.incident_tick:
            self.briefing.set(self.dispatch_briefing())
            self.review_briefing.set(
                f"枯竭时的现场\n{self.briefing.get()}\n{self.robot_summary()}"
            )
            if self.needs_dispatch:
                self.tabs.select(self.controls)
        if self.sim.finished:
            self.running = False
            self.reveal_comparison()
        self.render()

    def loop(self) -> None:
        if self.running and not self.needs_dispatch:
            self.advance()
        self.root.after({"1×": 420, "4×": 105, "8×": 52}[self.speed.get()], self.loop)

    def run_checks(self) -> None:
        report = validate()
        for key, passed in report["checks"].items():
            self.check_rows[key].configure(text=f"{'通过' if passed else '失败'}  {CHECK_LABELS[key]}")
        rate = report["throughput"]["ticks_per_second"]
        threshold = report["throughput_target"]
        self.check_summary.configure(text=f"本次仿真 {rate:,.0f} tick/s · 门槛 {threshold:,} tick/s")

    def render(self) -> None:
        sim = self.sim
        self.render_board()
        self.score.set(
            f"合金  {sim.alloy}/{sim.scenario.goal}    仓库  {sim.stock}/{WAREHOUSE_CAPACITY}"
        )
        remaining = sim.scenario.duration - sim.tick
        if sim.finished:
            message = "订单已完成" if sim.alloy >= sim.scenario.goal else "订单未完成"
        elif self.needs_dispatch:
            next_step = "选好后自动续跑" if self.running else "选好后可继续单步或播放"
            message = f"主矿枯竭 · 已暂停，选择下方派工方案。{next_step}。"
        elif sim.plan:
            message = f"备用矿已启用 · {PLAN_LABELS[sim.plan]}"
        else:
            message = "主矿开采中"
        self.status.set(f"剩余 {remaining} tick · {message}")
        self.robots.set(self.robot_summary())
        playback_label = "等待派工" if self.needs_dispatch else "暂停" if self.running else "播放"
        self.play.configure(text=playback_label)
        for button in (self.play, self.step_button):
            button.configure(state="disabled" if self.needs_dispatch or sim.finished else "normal")
        for button in self.choices.values():
            button.configure(state="normal" if self.needs_dispatch else "disabled")

    def robot_summary(self) -> str:
        return "\n".join(
            f"{ROBOT_STYLE[robot.name][0]}　({robot.position[0] + 1}, {robot.position[1] + 1})　"
            f"{TASKS.get(robot.task, '就绪')}　载矿 {robot.cargo}"
            for robot in self.sim.robots
        )

    def render_board(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        for y in range(SIZE):
            for x in range(SIZE):
                color = "#344657" if (x, y) in WALLS else "#182531"
                canvas.create_rectangle(x * CELL, y * CELL, (x + 1) * CELL, (y + 1) * CELL,
                                        fill=color, outline="#263746")
        sim = self.sim
        tiles = (
            (PRIMARY, "枯" if sim.incident else "矿", "#69535b" if sim.incident else "#a96045"),
            (sim.scenario.backup, "备", "#367b70" if sim.incident else "#a96045"),
            (WAREHOUSE, "库", "#3e7969"),
            (FACTORY, "厂", "#675986"),
        )
        for (x, y), label, color in tiles:
            left, top = x * CELL, y * CELL
            canvas.create_rectangle(left + 2, top + 2, left + CELL - 2, top + CELL - 2,
                                    fill=color, outline="")
            canvas.create_text(left + CELL / 2, top + CELL / 2, text=label, fill="#fff8ee")
        for index, robot in enumerate(sim.robots):
            x, y = robot.position
            label, color = ROBOT_STYLE[robot.name]
            left, top = x * CELL + 1 + 8 * index, y * CELL + 14
            canvas.create_oval(left, top, left + 13, top + 13, fill=color, outline="#151f2a")
            canvas.create_text(left + 6.5, top + 6.5, text=label, fill="#132031",
                               font=("Microsoft YaHei UI", 7, "bold"))


def open_window() -> None:
    root = tk.Tk()
    GameWindow(root)
    root.mainloop()
