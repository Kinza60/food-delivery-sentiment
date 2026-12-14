import random
from abc import ABC, abstractmethod
from datetime import timedelta

from . import state


class DeliveryProvider(ABC):
    name: str
    eta_range: tuple[int, int]

    def quote_eta(self, order) -> timedelta:
        low, high = self.eta_range
        return timedelta(minutes=random.randint(low, high))

    def dispatch(self, order) -> None:
        # Goes through the state machine, so an unconfirmed order can't be dispatched.
        state.dispatch(order)
        order.provider_name = self.name


class SauceDelivery(DeliveryProvider):
    name = "Sauce"
    eta_range = (20, 35)


class ThirdPartyDelivery(DeliveryProvider):
    name = "3PD"
    eta_range = (25, 45)


class DeliveryProviderFactory:
    _providers = {
        "sauce": SauceDelivery,
        "byoc": SauceDelivery,
        "3pd": ThirdPartyDelivery,
        "thirdparty": ThirdPartyDelivery,
    }

    @classmethod
    def from_order(cls, source: str) -> DeliveryProvider:
        try:
            return cls._providers[source.lower()]()
        except KeyError:
            raise ValueError(f"Unknown provider: {source}") from None
