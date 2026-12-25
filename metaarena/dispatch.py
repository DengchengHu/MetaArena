"""Per-robot observations and commands for continuous dispatch."""

from dataclasses import dataclass
from enum import Enum


Point = tuple[int, int]
SMALL_LOAD = 2
BATCH_LOAD = 4


class GathererAction(str, Enum):
    MINE = "mine"
    PICK_UP_ORE = "pick_up_ore"
    DELIVER = "deliver"


class CarrierAction(str, Enum):
    MINE = "mine"
    PICK_UP_SMALL_LOAD = "pick_up_small_load"
    PICK_UP_BATCH = "pick_up_batch"
    DELIVER = "deliver"


class ProcessorAction(str, Enum):
    PICK_UP_ORE = "pick_up_ore"
    PICK_UP_BATCH = "pick_up_batch"
    PROCESS = "process"


@dataclass(frozen=True)
class SharedObservation:
    mine: Point
    mine_stock: int
    warehouse_stock: int
    warehouse_capacity: int
    supply_including_cargo: int
    mine_to_warehouse_steps: int
    ticks_left: int


@dataclass(frozen=True)
class GathererObservation:
    shared: SharedObservation
    position: Point
    cargo: int
    move_ticks: int
    assist_stock_threshold: int


@dataclass(frozen=True)
class CarrierObservation:
    shared: SharedObservation
    position: Point
    cargo: int
    gatherer_eta: int


@dataclass(frozen=True)
class ProcessorObservation:
    shared: SharedObservation
    position: Point
    cargo: int
    delivery_due: bool


@dataclass(frozen=True)
class DispatchObservations:
    gatherer: GathererObservation
    carrier: CarrierObservation
    processor: ProcessorObservation


@dataclass(frozen=True)
class DispatchActions:
    gatherer: GathererAction
    carrier: CarrierAction
    processor: ProcessorAction


def gatherer_rule(observation: GathererObservation) -> GathererAction:
    if observation.cargo:
        return GathererAction.DELIVER
    shared = observation.shared
    if (
        observation.position == shared.mine
        and shared.mine_stock >= observation.assist_stock_threshold
        and shared.supply_including_cargo <= shared.warehouse_capacity
        and shared.ticks_left > shared.mine_to_warehouse_steps * observation.move_ticks + 6
    ):
        return GathererAction.PICK_UP_ORE
    return GathererAction.MINE


def carrier_rule(observation: CarrierObservation) -> CarrierAction:
    if observation.cargo:
        return CarrierAction.DELIVER
    shared = observation.shared
    small_load = (
        shared.supply_including_cargo < 4
        or shared.ticks_left <= shared.mine_to_warehouse_steps + 14
    )
    min_load = SMALL_LOAD if small_load else BATCH_LOAD
    if (
        observation.position == shared.mine
        and shared.mine_stock < min_load
        and observation.gatherer_eta > 1
    ):
        return CarrierAction.MINE
    return CarrierAction.PICK_UP_SMALL_LOAD if small_load else CarrierAction.PICK_UP_BATCH


def processor_rule(observation: ProcessorObservation) -> ProcessorAction:
    if observation.cargo:
        return ProcessorAction.PROCESS
    if observation.delivery_due and observation.shared.ticks_left > 12:
        return ProcessorAction.PICK_UP_BATCH
    return ProcessorAction.PICK_UP_ORE


def dispatch_rule(observations: DispatchObservations) -> DispatchActions:
    return DispatchActions(
        gatherer_rule(observations.gatherer),
        carrier_rule(observations.carrier),
        processor_rule(observations.processor),
    )
