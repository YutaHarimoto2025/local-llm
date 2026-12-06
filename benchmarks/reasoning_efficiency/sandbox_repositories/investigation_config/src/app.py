import tomllib
from pathlib import Path


def load() -> dict:
    base = tomllib.loads(Path("configs/base.toml").read_text())
    over = tomllib.loads(Path("configs/overrides.toml").read_text())
    base["client"].update(over["client"])
    return base
