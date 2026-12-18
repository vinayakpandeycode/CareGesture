from src.storage import (
    acknowledge_request,
    add_request,
    delete_request,
    get_dashboard_stats,
    get_gesture_distribution,
    get_mappings,
    init_db,
    list_requests,
    save_mappings,
)
import pytest


def test_request_lifecycle(tmp_path):
    db_path = tmp_path / "caregesture.db"
    init_db(db_path)
    request_id = add_request(db_path, "water", "I need water", None, source="manual")
    acknowledge_request(db_path, request_id)
    init_db(db_path)
    requests = list_requests(db_path)
    assert len(requests) == 1
    assert requests[0]["request_text"] == "I need water"
    assert requests[0]["status"] == "Acknowledged"
    assert requests[0]["acknowledged_at"]
    assert requests[0]["confidence"] == 0
    assert get_dashboard_stats(db_path) == {
        "total": 1,
        "pending": 0,
        "acknowledged": 1,
        "today": 1,
    }


def test_neutral_requests_are_rejected_and_history_is_searchable(tmp_path):
    db_path = tmp_path / "caregesture.db"
    init_db(db_path)
    with pytest.raises(ValueError, match="Neutral"):
        add_request(db_path, "neutral", "No request", 1.0)

    add_request(db_path, "food", "I need food", None, source="manual")
    add_request(db_path, "water", "I need water", 0.85)
    matches = list_requests(db_path, limit=None, gesture="water", search="water")
    assert len(matches) == 1
    assert matches[0]["gesture"] == "water"


def test_mapping_storage_and_request_deletion(tmp_path):
    db_path = tmp_path / "caregesture.db"
    init_db(db_path)
    mappings = get_mappings(db_path)
    mappings["water"] = "Please bring water"
    save_mappings(db_path, mappings)
    assert get_mappings(db_path)["water"] == "Please bring water"

    request_id = add_request(db_path, "water", "Please bring water", 1.0)
    assert delete_request(db_path, request_id)
    assert list_requests(db_path) == []
