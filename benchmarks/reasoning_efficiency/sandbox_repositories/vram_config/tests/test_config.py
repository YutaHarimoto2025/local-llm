from pathlib import Path
import tomllib


def test_ratio() -> None:
    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "configs" / "model.toml").read_text())
    assert data["allocation"]["ratio"] == "0.40/0.60"
