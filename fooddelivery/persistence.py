import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .entities import Customer, Restaurant
from .models import MenuItem, Order, OrderItem, Review
from .state import OrderState


def order_to_dict(order: Order) -> dict:
    return {
        "order_id": order.order_id,
        "created_at": order.created_at.isoformat(),
        "state": order.state.value,
        "provider_name": order.provider_name,
        "items": [
            {"name": i.menu_item.name, "price": i.menu_item.price, "quantity": i.quantity}
            for i in order.items
        ],
        "customer": vars(order.customer) if order.customer else None,
        "restaurant": vars(order.restaurant) if order.restaurant else None,
        "review": vars(order.review) if order.review else None,
        "total": round(order.total(), 2),
    }


def order_from_dict(data: dict) -> Order:
    return Order(
        order_id=data["order_id"],
        created_at=datetime.fromisoformat(data["created_at"]),
        state=OrderState(data["state"]),
        provider_name=data.get("provider_name"),
        items=[OrderItem(MenuItem(i["name"], i["price"]), i["quantity"]) for i in data["items"]],
        customer=Customer(**data["customer"]) if data.get("customer") else None,
        restaurant=Restaurant(**data["restaurant"]) if data.get("restaurant") else None,
        review=Review(**data["review"]) if data.get("review") else None,
    )


class OrderRepository:
    def __init__(self, base_path="data/orders"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _path(self, order_id: str) -> Path:
        return self.base_path / f"{order_id}.json"

    def save(self, order: Order) -> Path:
        path = self._path(order.order_id)
        path.write_text(json.dumps(order_to_dict(order), indent=2))
        return path

    def get(self, order_id: str) -> Order:
        return order_from_dict(json.loads(self._path(order_id).read_text()))


@contextmanager
def order_session(base_path="data/orders"):
    yield OrderRepository(base_path)
