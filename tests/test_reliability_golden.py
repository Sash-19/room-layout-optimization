import json
from pathlib import Path

import pytest

from src.geometry.pipeline import GeometryPipeline
from src.perception.pipeline import PerceptionResult
from src.utils import load_image, load_yaml

ROOT = Path(__file__).resolve().parents[1]
CACHED = ROOT / "results" / "actual" / "perception"


@pytest.mark.skipif(not CACHED.is_dir(), reason="cached perception results are not available")
def test_cached_rooms_keep_the_reliability_contract():
    config = load_yaml(ROOT / "configs" / "geometry.yaml")
    checked = 0
    for room_dir in sorted(CACHED.iterdir()):
        if not (room_dir / "result.json").is_file():
            continue
        perception = PerceptionResult.from_cache(room_dir)
        image = load_image(room_dir / "input.jpg")
        plan = GeometryPipeline.from_config(config).run(image, perception)
        reasons = plan.metadata["reliability_reasons"]
        assert plan.metadata["geometry_reliable"] == (not reasons)
        assert isinstance(reasons, list)
        assert plan.metadata["floor_mask"]["quality"] in {"full", "fallback", "all"}
        json.dumps(plan.to_dict())
        checked += 1
    assert checked > 0
