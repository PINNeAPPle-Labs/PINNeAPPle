from decimal import Decimal
from pinneapple_llm.agents.numeric import measured_numbers, unsupported_numbers

def test_invented_metric():
    values = measured_numbers("engineering_verify", '{"error": 0.8}')
    assert unsupported_numbers("Error: 0.9%", values) == ["0.9"]

def test_recorded_metric():
    assert unsupported_numbers("Error: 0,8%", {Decimal("0.8")}) == []

def test_pending_job():
    assert not measured_numbers("engineering_job", '{"status":"running","result":{"error":0.8}}')

def test_untrusted_file():
    assert not measured_numbers("read_file", '{"error":0.8}')

def test_threshold_not_measurement():
    assert not measured_numbers("engineering_verify", '{"threshold":0.8}')

def test_scientific_notation():
    assert unsupported_numbers("Residual: 1e-6", {Decimal("0.000001")}) == []
