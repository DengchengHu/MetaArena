from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from .dispatch import (
    BATCH_LOAD,
    SMALL_LOAD,
    CarrierAction,
    CarrierObservation,
    DispatchActions,
    DispatchObservations,
    GathererAction,
    GathererObservation,
    Point,
    ProcessorAction,
    ProcessorObservation,
    SharedObservation,
    dispatch_rule,
)

SIZE = 16
WAREHOUSE = (8, 8)
FACTORY = (11, 8)
PRIMARY = (3, 5)
WAREHOUSE_CAPACITY = 16
MINE_CAPACITY = 16
ORE_PER_ALLOY = 2
WALLS = frozenset((6, y) for y in range(2, 14) if y not in (5, 9))
PLANS = ("specialists", "swap")
CONTINUOUS_PLAN = "continuous"
TEAM_PLANS = (*PLANS, CONTINUOUS_PLAN)
SWAP_TICKS = 16
OBSERVATION_TICKS = 32


@dataclass(frozen=True)
class Scenario:
    name: str
    label: str
    backup: Point
    initial_stock: int = 0
    incident_tick: int = 19
    duration: int = 105
    goal: int = 17


SCENARIOS = {
    "east": Scenario("east", "东侧备用矿", (10, 9)),
    "west": Scenario("west", "西侧备用矿", (3, 9), goal=18),
}


@lru_cache(maxsize=32)
def routes_to(target: Point) -> dict[Point, tuple[Point, int]]:
    """Build a shortest-path lookup for every reachable start on this board."""
    routes = {target: (target, 0)}
    queue = deque([target])
    while queue:
        x, y = cell = queue.popleft()
        distance = routes[cell][1] + 1
        for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            nx, ny = neighbor
            if 0 <= nx < SIZE and 0 <= ny < SIZE and neighbor not in WALLS and neighbor not in routes:
                routes[neighbor] = (cell, distance)
                queue.append(neighbor)
    return routes


@dataclass
class Robot:
    name: str
    position: Point
    capacity: int
    harvest_rate: int
    move_ticks: int
    cargo: int = 0
    cargo_from_backup: bool = False
    next_move: int = 0
    task: str = ""


class Simulation:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.tick = 0
        self.stock = scenario.initial_stock
        self.alloy = 0
        self.mined = 0
        self.waits = 0
        self.processor_starved_ticks = 0
        self.processor_batch_waits = 0
        self.first_backup_delivery_tick = None
        self.piles = {PRIMARY: 0, scenario.backup: 0}
        self.robots = (
            Robot("gatherer", PRIMARY, 4, 3, 2),
            Robot("carrier", WAREHOUSE, 8, 1, 1),
            Robot("processor", WAREHOUSE, 6, 0, 1),
        )
        self.plan = None
        self.warehouse_used = False
        self.processing = False

    @property
    def finished(self) -> bool:
        return self.tick == self.scenario.duration

    @property
    def incident(self) -> bool:
        return self.tick >= self.scenario.incident_tick

    @property
    def active_mine(self) -> Point:
        return self.scenario.backup if self.incident else PRIMARY

    def backup_eta(self, robot: Robot) -> int:
        return routes_to(self.scenario.backup)[robot.position][1] * robot.move_ticks

    def observe_dispatch(self) -> tuple[bool, bool]:
        gatherer, carrier, _ = self.robots
        carrier_near = self.backup_eta(carrier) + 3 < self.backup_eta(gatherer)
        return carrier_near, self.stock < ORE_PER_ALLOY * 2

    def rule_plan(self) -> str:
        carrier_near, stock_low = self.observe_dispatch()
        return "swap" if carrier_near and stock_low else "specialists"

    def dispatch_observations(self) -> DispatchObservations:
        """Capture what each role knows before any robot acts in this tick."""
        gatherer, carrier, processor = self.robots
        mine = self.active_mine
        warehouse_routes = routes_to(WAREHOUSE)
        shared = SharedObservation(
            mine=mine,
            mine_stock=self.piles[mine],
            warehouse_stock=self.stock,
            warehouse_capacity=WAREHOUSE_CAPACITY,
            supply_including_cargo=self.stock + sum(robot.cargo for robot in self.robots),
            mine_to_warehouse_steps=warehouse_routes[mine][1],
            ticks_left=self.scenario.duration - self.tick,
        )
        delivery_due = any(
            robot.cargo and warehouse_routes[robot.position][1] * robot.move_ticks <= 3
            for robot in (gatherer, carrier)
        )
        gatherer_eta = routes_to(mine)[gatherer.position][1] * gatherer.move_ticks
        return DispatchObservations(
            GathererObservation(
                shared, gatherer.position, gatherer.cargo, gatherer.move_ticks,
                carrier.capacity + gatherer.capacity,
            ),
            CarrierObservation(shared, carrier.position, carrier.cargo, gatherer_eta),
            ProcessorObservation(shared, processor.position, processor.cargo, delivery_due),
        )

    def step(self, plan: str | None = None, *, actions: DispatchActions | None = None) -> None:
        if self.finished:
            raise ValueError("Episode already finished")
        selected_plan = self.plan
        if self.incident and self.plan is None:
            if plan not in TEAM_PLANS:
                raise ValueError("Choose a dispatch plan before advancing the incident")
            selected_plan = plan
        elif plan is not None:
            raise ValueError("Dispatch can only be chosen once, at the incident")

        if selected_plan == CONTINUOUS_PLAN:
            if actions is None:
                actions = dispatch_rule(self.dispatch_observations())
            else:
                self._validate_dispatch_actions(actions)
        elif actions is not None:
            raise ValueError("Robot actions require continuous dispatch after the incident")
        self.plan = selected_plan

        swapping = self.plan == "swap" and self.tick < self.scenario.incident_tick + SWAP_TICKS
        self.warehouse_used = False
        start = self.tick % len(self.robots)
        for offset in range(len(self.robots)):
            index = (start + offset) % len(self.robots)
            robot = self.robots[index]
            if actions is not None:
                self._perform_logistics_action(index, robot, actions)
            elif index == 2:
                self._process(robot)
            elif (index == 0) != swapping:
                self._gather(robot)
            else:
                self._haul(robot)
        self.tick += 1

    def _validate_dispatch_actions(self, actions: DispatchActions) -> None:
        if not isinstance(actions, DispatchActions) or not (
            isinstance(actions.gatherer, GathererAction)
            and isinstance(actions.carrier, CarrierAction)
            and isinstance(actions.processor, ProcessorAction)
        ):
            raise ValueError("Provide one action from each robot's own action set")
        gatherer, carrier, processor = self.robots
        if (
            bool(gatherer.cargo) != (actions.gatherer is GathererAction.DELIVER)
            or bool(carrier.cargo) != (actions.carrier is CarrierAction.DELIVER)
            or bool(processor.cargo) != (actions.processor is ProcessorAction.PROCESS)
        ):
            raise ValueError("Robots carrying ore must finish delivering or processing it")

    def _perform_logistics_action(self, index: int, robot: Robot, actions: DispatchActions) -> None:
        if index == 2:
            min_load = BATCH_LOAD if actions.processor is ProcessorAction.PICK_UP_BATCH else ORE_PER_ALLOY
            self._process(robot, min_load=min_load)
        elif robot.cargo:
            self._unload(robot)
        elif index == 0:
            if actions.gatherer is GathererAction.PICK_UP_ORE:
                self._haul(robot)
            else:
                self._gather(robot)
        elif actions.carrier is CarrierAction.MINE:
            self._gather(robot)
        else:
            min_load = SMALL_LOAD if actions.carrier is CarrierAction.PICK_UP_SMALL_LOAD else BATCH_LOAD
            self._haul(robot, min_load=min_load)

    def _walk(self, robot: Robot, target: Point, task: str) -> bool:
        robot.task = task
        if robot.position == target:
            return True
        if self.tick >= robot.next_move:
            robot.position = routes_to(target)[robot.position][0]
            robot.next_move = self.tick + robot.move_ticks
        return False

    def _warehouse_slot(self, robot: Robot) -> bool:
        if self.warehouse_used:
            robot.task = "warehouse_queue"
            self.waits += 1
            return False
        self.warehouse_used = True
        return True

    def _unload(self, robot: Robot) -> None:
        if self._walk(robot, WAREHOUSE, "unload") and self._warehouse_slot(robot):
            amount = min(robot.cargo, WAREHOUSE_CAPACITY - self.stock)
            self.stock += amount
            robot.cargo -= amount
            if amount and robot.cargo_from_backup and self.first_backup_delivery_tick is None:
                self.first_backup_delivery_tick = self.tick + 1
            if not amount:
                robot.task = "warehouse_full"
                self.waits += 1

    def _gather(self, robot: Robot) -> None:
        if robot.cargo:
            self._unload(robot)
            return
        mine = self.active_mine
        if self._walk(robot, mine, "mine"):
            amount = min(robot.harvest_rate, MINE_CAPACITY - self.piles[mine])
            self.piles[mine] += amount
            self.mined += amount
            if not amount:
                robot.task = "mine_full"

    def _haul(self, robot: Robot, min_load: int = BATCH_LOAD) -> None:
        if robot.cargo:
            self._unload(robot)
            return
        mine = self.active_mine
        if self._walk(robot, mine, "load"):
            amount = min(robot.capacity, self.piles[mine])
            if amount >= min(robot.capacity, min_load):
                robot.cargo = amount
                robot.cargo_from_backup = self.incident
                self.piles[mine] -= amount
            else:
                robot.task = "wait_ore"

    def _process(self, robot: Robot, min_load: int = ORE_PER_ALLOY) -> None:
        if robot.cargo:
            if self._walk(robot, FACTORY, "process"):
                if self.processing:
                    robot.cargo -= ORE_PER_ALLOY
                    self.alloy += 1
                self.processing = not self.processing
            return
        if self._walk(robot, WAREHOUSE, "supply"):
            if self.stock < ORE_PER_ALLOY:
                robot.task = "wait_stock"
                self.waits += 1
                self.processor_starved_ticks += 1
            elif self.stock < min_load:
                robot.task = "wait_batch"
                self.processor_batch_waits += 1
            elif self._warehouse_slot(robot):
                amount = min(robot.capacity, self.stock)
                robot.cargo = amount - amount % ORE_PER_ALLOY
                self.stock -= robot.cargo

    def snapshot(self) -> dict:
        return {
            "tick": self.tick, "stock": self.stock, "alloy": self.alloy,
            "waits": self.waits, "plan": self.plan,
            "processor_starved_ticks": self.processor_starved_ticks,
            "processor_batch_waits": self.processor_batch_waits,
            "first_backup_delivery_tick": self.first_backup_delivery_tick,
            "piles": [self.piles[PRIMARY], self.piles[self.scenario.backup]],
            "robots": [
                {"name": robot.name, "position": list(robot.position),
                 "cargo": robot.cargo, "task": robot.task}
                for robot in self.robots
            ],
        }
