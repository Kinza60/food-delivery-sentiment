from abc import ABC, abstractmethod


class PricingStrategy(ABC):
    @abstractmethod
    def apply(self, subtotal: float) -> float: ...


class NoDiscount(PricingStrategy):
    def apply(self, subtotal: float) -> float:
        return subtotal


class FlatDiscount(PricingStrategy):
    def __init__(self, amount: float):
        if amount < 0:
            raise ValueError("Discount cannot be negative")
        self.amount = amount

    def apply(self, subtotal: float) -> float:
        return max(subtotal - self.amount, 0.0)


class PercentageDiscount(PricingStrategy):
    def __init__(self, percent: float):
        if not 0 <= percent <= 100:
            raise ValueError("Percent must be between 0 and 100")
        self.percent = percent

    def apply(self, subtotal: float) -> float:
        return subtotal * (1 - self.percent / 100)
