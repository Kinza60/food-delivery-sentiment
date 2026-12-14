import pytest

from fooddelivery.delivery import DeliveryProviderFactory
from fooddelivery.entities import Customer, Restaurant
from fooddelivery.models import MenuItem, Order, OrderItem, Review
from fooddelivery.persistence import OrderRepository
from fooddelivery.pricing import FlatDiscount, PercentageDiscount
from fooddelivery.scheduler import OrderQueue
from fooddelivery.state import (
    CancellationError, InvalidStateTransition, OrderState, cancel, confirm, deliver,
)


def make_order():
    order = Order(customer=Customer("Kinza", "+92-300-0000000", "Gulberg, Lahore"),
                  restaurant=Restaurant("Pizza Hub", "Gulberg"))
    order.add_item(OrderItem(MenuItem("Cheese Pizza", 28.0), 3))
    order.add_item(OrderItem(MenuItem("Veggie Pizza", 16.0), 2))
    return order


def test_total():
    assert make_order().total() == 116.0


def test_validation():
    with pytest.raises(ValueError):
        MenuItem("x", -1)
    with pytest.raises(ValueError):
        OrderItem(MenuItem("x", 1), 0)
    with pytest.raises(ValueError):
        Customer(" ", "", "")


def test_discounts():
    assert PercentageDiscount(15).apply(100) == 85
    assert FlatDiscount(200).apply(100) == 0


def test_cancel_before_dispatch():
    # Used to crash with AttributeError because provider_name didn't exist yet.
    order = make_order()
    assert cancel(order) == "Order cancelled"
    assert order.state == OrderState.CANCELLED


def test_third_party_cannot_cancel_after_dispatch():
    order = make_order()
    confirm(order)
    DeliveryProviderFactory.from_order("3pd").dispatch(order)
    with pytest.raises(CancellationError):
        cancel(order)


def test_cannot_dispatch_unconfirmed():
    with pytest.raises(InvalidStateTransition):
        DeliveryProviderFactory.from_order("sauce").dispatch(make_order())


def test_review_only_after_delivery():
    order = make_order()
    with pytest.raises(InvalidStateTransition):
        order.add_review(Review("Great pizza"))
    confirm(order)
    DeliveryProviderFactory.from_order("sauce").dispatch(order)
    deliver(order)

    class Fake:
        def predict_one(self, text):
            return "positive"

    review = order.add_review(Review("Great pizza", rating=5), classifier=Fake())
    assert review.sentiment == "positive"


def test_save_and_load_round_trip(tmp_path):
    order = make_order()
    repo = OrderRepository(tmp_path)
    repo.save(order)
    loaded = repo.get(order.order_id)
    assert loaded.total() == order.total()
    assert loaded.customer == order.customer
    assert loaded.state == OrderState.CREATED


def test_queue_priority():
    q = OrderQueue()
    a, b, c = Order(), Order(), Order()
    q.enqueue(a, 30, 20)
    q.enqueue(b, 20, 40)
    q.enqueue(c, 20, 10)
    assert [q.pop(), q.pop(), q.pop()] == [c, b, a]
