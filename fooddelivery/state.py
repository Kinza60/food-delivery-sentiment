from enum import Enum


class InvalidStateTransition(Exception):
    pass


class CancellationError(Exception):
    pass


class OrderState(str, Enum):
    CREATED = "CREATED"
    CONFIRMED = "CONFIRMED"
    DISPATCHED = "DISPATCHED"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"


def _move(order, expected: OrderState, new: OrderState) -> None:
    if order.state != expected:
        raise InvalidStateTransition(
            f"Can only move to {new.value} from {expected.value} (order is {order.state.value})"
        )
    order.state = new


def confirm(order) -> None:
    _move(order, OrderState.CREATED, OrderState.CONFIRMED)


def dispatch(order) -> None:
    _move(order, OrderState.CONFIRMED, OrderState.DISPATCHED)


def deliver(order) -> None:
    _move(order, OrderState.DISPATCHED, OrderState.DELIVERED)


def cancel(order) -> str:
    if order.state in {OrderState.DELIVERED, OrderState.CANCELLED}:
        raise InvalidStateTransition("Order already finalized")
    if order.provider_name == "3PD" and order.state == OrderState.DISPATCHED:
        raise CancellationError("3PD cannot cancel after dispatch")
    order.state = OrderState.CANCELLED
    return "Order cancelled"
