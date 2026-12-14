from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .entities import Customer, Restaurant
from .state import InvalidStateTransition, OrderState


@dataclass
class MenuItem:
    name: str
    price: float

    def __post_init__(self):
        if self.price < 0:
            raise ValueError("Price cannot be negative")

    def __str__(self):
        return f"{self.name} (${self.price:.2f})"


@dataclass
class OrderItem:
    menu_item: MenuItem
    quantity: int

    def __post_init__(self):
        if self.quantity <= 0:
            raise ValueError("Quantity must be positive")

    def subtotal(self) -> float:
        return self.menu_item.price * self.quantity

    def __str__(self):
        return f"{self.quantity} x {self.menu_item.name} = ${self.subtotal():.2f}"


@dataclass
class Review:
    """A customer's free-text review, left after delivery."""

    text: str
    rating: Optional[int] = None
    sentiment: Optional[str] = None  # filled in by the sentiment classifier

    def __post_init__(self):
        if not self.text or not self.text.strip():
            raise ValueError("Review text is required")
        if self.rating is not None and not 1 <= self.rating <= 5:
            raise ValueError("Rating must be between 1 and 5")


@dataclass
class Order:
    items: list[OrderItem] = field(default_factory=list)
    customer: Optional[Customer] = None
    restaurant: Optional[Restaurant] = None
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    state: OrderState = OrderState.CREATED
    provider_name: Optional[str] = None
    review: Optional[Review] = None

    def add_item(self, order_item: OrderItem) -> None:
        self.items.append(order_item)

    def remove_item(self, index: int) -> None:
        if 0 <= index < len(self.items):
            self.items.pop(index)

    def total(self) -> float:
        return sum(item.subtotal() for item in self.items)

    def add_review(self, review: Review, classifier=None) -> Review:
        """Attach a review. Only delivered orders can be reviewed.

        If a classifier is given, its prediction is stored on the review.
        """
        if self.state != OrderState.DELIVERED:
            raise InvalidStateTransition("Only delivered orders can be reviewed")
        if classifier is not None:
            review.sentiment = classifier.predict_one(review.text)
        self.review = review
        return review

    def __str__(self):
        lines = [str(item) for item in self.items]
        lines.append(f"Total: ${self.total():.2f}")
        return "\n".join(lines)
