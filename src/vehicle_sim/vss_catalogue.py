"""The standard catalogue of vehicle signals: COVESA VSS 6.1.

A signal has a path, such as ``Vehicle.Chassis.Brake.PedalPosition``, and is a sensor (read
only), an actuator (can also be set) or an attribute (does not change).
"""

import gzip
import json
import math
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

FILE = Path(__file__).parent / "vss/catalogue.json.gz"
WHOLE = {f"{sign}int{bits}": (0 if sign else -(2 ** (bits - 1)), 2 ** (bits - (not sign)) - 1)
         for sign in ("", "u") for bits in (8, 16, 32)}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Leaf:
    path: str
    kind: str  # sensor, actuator or attribute
    datatype: str
    unit: str
    low: float
    high: float
    allowed: tuple[str, ...]
    default: object
    description: str

    def fit(self, value):
        """The value in the type of the signal and within its limits. None: not available."""
        if value is None or self.datatype in ("string", "boolean") or self.datatype[-1] == "]":
            return value
        value = min(max(value, self.low), self.high)
        return round(value) if self.datatype in WHOLE else round(value, 7)

    def parse(self, value: object):
        """What someone typed. Unlike :meth:`fit`, it refuses whatever is not right."""
        text = str(value).strip()
        if self.datatype[-1] == "]":
            given = json.loads(text) if isinstance(value, str) else value
            if not isinstance(given, list):
                raise ValueError("it must be a list, such as [1, 2]")
            one = Leaf(self.path, self.kind, self.datatype[:-2], self.unit, self.low, self.high,
                       self.allowed, None, "")  # fmt: skip
            return [one.parse(each) for each in given]
        if self.datatype == "boolean":
            words = {"true": True, "1": True, "on": True, "false": False, "0": False, "off": False}
            if text.lower() not in words:
                raise ValueError("it must be true or false")
            return words[text.lower()]
        if self.datatype == "string":
            if self.allowed and text.upper() not in self.allowed:
                raise ValueError(f"it must be one of {', '.join(self.allowed)}")
            return text.upper() if self.allowed else text
        try:
            number = float(text)
        except ValueError:
            raise ValueError("it must be a number") from None
        if not self.low <= number <= self.high:  # also refuses nan
            raise ValueError(f"it must be from {self.low:g} to {self.high:g}")
        if self.datatype in WHOLE and not number.is_integer():
            raise ValueError("it must be a whole number")
        return int(number) if self.datatype in WHOLE else number


@cache
def catalogue() -> dict[str, Leaf]:
    """Every signal by its path."""
    leaves = {}
    for path, about in json.loads(gzip.decompress(FILE.read_bytes())).items():
        datatype = about["datatype"]
        low, high = WHOLE.get(datatype.removesuffix("[]"), (-math.inf, math.inf))
        leaves[path] = Leaf(
            path=path,
            kind=about["type"],
            datatype=datatype,
            unit=about.get("unit", ""),
            low=max(low, about.get("min", low)),
            high=min(high, about.get("max", high)),
            allowed=tuple(about.get("allowed", ())),
            default=about.get("default"),
            description=about["description"],
        )
    return leaves


@cache
def matching(pattern: str) -> tuple[str, ...]:
    """The paths of a pattern without ``Vehicle.``

    ``*`` is a name, or part of one, and ``**`` any number of them.
    """
    parts = re.escape(pattern).replace(r"\*\*", ".+").replace(r"\*", "[^.]*")
    rule = re.compile(rf"Vehicle\.{parts}")
    found = tuple(path for path in catalogue() if rule.fullmatch(path))
    if not found:
        raise KeyError(f"no VSS signal is called {pattern}")
    return found


@cache
def _by_lower_case() -> dict[str, str]:
    return {path.lower(): path for path in catalogue()}


def find(name: object) -> str | None:
    """The path that someone means: in any case, with or without ``Vehicle.``"""
    name = str(name).strip().lower()
    return _by_lower_case().get(name) or _by_lower_case().get(f"vehicle.{name}")
