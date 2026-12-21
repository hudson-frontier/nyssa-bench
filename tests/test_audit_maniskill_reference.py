from types import SimpleNamespace

from scripts.audit_maniskill_reference import missing_registered_assets


def test_preflight_reports_exact_missing_sources_in_stable_order():
    catalog = SimpleNamespace(
        DATA_GROUPS={"Task-v1": ["group"]},
        DATA_SOURCES={
            name: SimpleNamespace(url=f"https://example.com/{name}", checksum=name)
            for name in ("a", "b", "c")
        },
        expand_data_group_into_individual_data_source_ids=lambda _: ["c", "b", "a"],
        is_data_source_downloaded=lambda name: name == "b",
    )
    assert missing_registered_assets("Task-v1", catalog) == [
        {"id": "a", "url": "https://example.com/a", "sha256": "a"},
        {"id": "c", "url": "https://example.com/c", "sha256": "c"},
    ]
    assert missing_registered_assets("Unknown-v1", catalog) == []
