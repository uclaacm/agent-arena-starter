"""Match settings: the defaults here, overridden by config/match.toml. An unknown key or a value of the wrong type
raises an error naming the file, so a typo can't silently fall back to a default."""

import math
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "match.toml"


@dataclass(frozen=True)
class MatchSettings:
    poll_every_n_ticks: int = 5
    deadline_seconds: float = 0.1
    max_consecutive_misses: int = 5
    startup_grace_seconds: float = 2.0
    regulation_ticks: int = 1800
    max_ticks: int = 3000
    ticks_per_second: int = 10

    def energy_multiplier(self, tick):
        """Works with scalar ticks and traced JAX ticks alike."""
        minute = 60 * self.ticks_per_second
        overtime = self.max_ticks > self.regulation_ticks
        triple = overtime & (tick >= max(self.regulation_ticks, self.max_ticks - minute))
        return 1 + (tick >= self.regulation_ticks - minute) + triple


def load(path: Path = CONFIG_PATH) -> MatchSettings:
    defaults = MatchSettings()
    if not path.exists():
        return defaults
    values = tomllib.loads(path.read_text())
    known = {f.name for f in fields(MatchSettings)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"{path}: unknown setting(s) {unknown}; the settings are {sorted(known)}")
    checked = {}
    for name, value in values.items():
        default = getattr(defaults, name)
        ok = isinstance(value, type(default)) or (isinstance(default, float) and isinstance(value, int))
        if isinstance(value, bool) or not ok:
            raise ValueError(f"{path}: {name} should be a {type(default).__name__}, got {value!r}")
        if not math.isfinite(value) or value < 0 or (value == 0 and name != "startup_grace_seconds"):
            raise ValueError(f"{path}: invalid {name} {value!r}")
        checked[name] = float(value) if isinstance(default, float) else value
    if 'max_ticks' in checked and 'regulation_ticks' not in checked:
        # A short match may end at the regulation buzzer with no overtime.
        checked['regulation_ticks'] = min(defaults.regulation_ticks, checked['max_ticks'])
    settings = replace(defaults, **checked)
    if settings.regulation_ticks > settings.max_ticks:
        raise ValueError(f"{path}: invalid regulation_ticks, must not exceed max_ticks")
    return settings


SETTINGS = load()
