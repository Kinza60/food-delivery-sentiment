"""End-to-end demo: place an order, deliver it, and classify the customer's review.

Train the model first:  python -m sentiment.train
"""
import random
from pathlib import Path

from fooddelivery.delivery import DeliveryProviderFactory
from fooddelivery.entities import Customer, Restaurant
from fooddelivery.models import MenuItem, Order, OrderItem, Review
from fooddelivery.persistence import order_session
from fooddelivery.pricing import PercentageDiscount
from fooddelivery.scheduler import OrderQueue
from fooddelivery.state import CancellationError, confirm, deliver
from sentiment import SentimentClassifier

MODEL_PATH = Path("models/sentiment.joblib")


def main():
    order = Order(customer=Customer("Kinza", "+92-300-0000000", "Gulberg, Lahore"),
                  restaurant=Restaurant("Pizza Hub", "Gulberg"))
    order.add_item(OrderItem(MenuItem("Cheese Pizza", 28.0), 3))
    order.add_item(OrderItem(MenuItem("Veggie Pizza", 16.0), 2))
    print("=== Order ===")
    print(order)
    print(f"After 15% discount: ${PercentageDiscount(15).apply(order.total()):.2f}")

    provider = DeliveryProviderFactory.from_order("sauce")
    print(f"\nProvider: {provider.name}, ETA: {provider.quote_eta(order)}")
    confirm(order)
    provider.dispatch(order)
    deliver(order)
    print(f"State: {order.state.value}")

    if MODEL_PATH.exists():
        clf = SentimentClassifier.load(MODEL_PATH)
        review = order.add_review(Review("Pizza arrived hot and the driver was super friendly!", rating=5), clf)
        print(f"\nReview: {review.text!r} -> {review.sentiment}")
        for text in ["Food was cold and an hour late, never again.",
                     "It was fine, nothing special."]:
            print(f"Review: {text!r} -> {clf.predict_one(text)}")
    else:
        print("\n(No model found. Run `python -m sentiment.train` to enable review classification.)")

    with order_session() as repo:
        path = repo.save(order)
        print(f"\nSaved to {path}; reloaded total ${repo.get(order.order_id).total():.2f}")

    q = OrderQueue()
    for name, price, qty, sla in [("Sushi", 18, 1, 30), ("Pad Thai", 12, 2, 25), ("Pasta", 9, 3, 20)]:
        o = Order()
        o.add_item(OrderItem(MenuItem(name, price), qty))
        q.enqueue(o, sla, random.randint(15, 45))
    print("\n=== Dispatch run sheet ===")
    while len(q):
        o = q.pop()
        print(f"{o.order_id[:8]}  {o.items[0].menu_item.name:<9} ${o.total():.2f}")


if __name__ == "__main__":
    main()
