from dataclasses import dataclass


def _require(value: str, label: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{label} is required")


@dataclass
class Customer:
    name: str
    phone: str
    address: str

    def __post_init__(self):
        _require(self.name, "Customer name")


@dataclass
class Restaurant:
    name: str
    location: str

    def __post_init__(self):
        _require(self.name, "Restaurant name")


@dataclass
class Driver:
    name: str
    vehicle: str

    def __post_init__(self):
        _require(self.name, "Driver name")
