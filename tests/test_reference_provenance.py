from pathlib import Path

import pytest
from pydantic import ValidationError

from nyssa_bench.reference_benchmark import (
    BenchmarkSplit,
    ReferenceBenchmarkSpec,
    ReferenceTask,
)
from nyssa_bench.reference_benchmark.candidate import build_reference_candidate

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("field", ["license_id", "sha256", "renamed_asset", "renamed_env"])
def test_pending_provenance_cannot_be_verified_by_changing_a_flag(field):
    task = build_reference_candidate(ROOT).tasks[0].model_dump(mode="json")
    asset = task["contract"]["assets"][0]
    task["asset_provenance_status"] = "verified"
    if field == "license_id":
        asset["sha256"] = "1" * 64
        asset["license_id"] = " " + asset["license_id"].upper() + " "
    else:
        asset["license_id"] = "Apache-2.0"
    if field == "renamed_asset":
        asset["asset_id"] = "renamed-asset"
    if field == "renamed_env":
        task["contract"]["success_predicate"]["engine_env_id"] = "renamed-env"
    with pytest.raises(ValidationError, match="verified assets"):
        ReferenceTask.model_validate(task)


def test_verified_assets_allow_independent_lineage_review_before_release():
    candidate = build_reference_candidate(ROOT).model_dump(mode="json")
    for task in candidate["tasks"]:
        task["contract"]["assets"][0].update(sha256="1" * 64, license_id="Apache-2.0")
        task["asset_provenance_status"] = "verified"
    ReferenceBenchmarkSpec.model_validate(candidate)
    candidate["status"] = "release"
    with pytest.raises(ValidationError, match="lineage cannot use candidate placeholders"):
        ReferenceBenchmarkSpec.model_validate(candidate)


@pytest.mark.parametrize("partition", ["train", "validation", "public_test", "hidden_test"])
def test_committed_dimensions_reject_pending_content_even_with_matching_public_digest(partition):
    spec = build_reference_candidate(ROOT)
    split = next(row for row in spec.splits if row.partition == partition).model_dump(mode="json")
    for item in split["dimensions"]:
        item["status"] = "committed"
        if partition != "hidden_test":
            item["public_artifact"] = {"path": "fixture.json", "sha256": item["content_sha256"]}
        with pytest.raises(ValidationError, match="committed split dimensions"):
            BenchmarkSplit.model_validate(split)
        item.update(status="pending", public_artifact=None)


def test_padding_an_evaluator_name_does_not_make_it_independent():
    spec = build_reference_candidate(ROOT)
    split = next(row for row in spec.splits if row.partition == "hidden_test").model_dump(mode="json")
    split["evaluator_id"] = " " + split["producer_id"] + " "
    with pytest.raises(ValidationError, match="independent"):
        BenchmarkSplit.model_validate(split)
