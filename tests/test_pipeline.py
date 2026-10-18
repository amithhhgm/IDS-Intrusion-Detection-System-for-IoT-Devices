"""
XAI-IDS: Unit Tests
Run: pytest tests/ -v
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.schema import FEATURE_NAMES
from config import LABEL_COL, N_CLASSES, WINDOW_SIZE


# ── Schema Tests ─────────────────────────────────────────────────

def test_feature_count():
    """Verify exactly 78 unified features."""
    assert len(FEATURE_NAMES) == 78


def test_feature_names_unique():
    """No duplicate feature names."""
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


# ── Preprocessing Tests ────────────────────────────────────────────

def test_smote_enn_balances_classes():
    from data.preprocessing import apply_smote_enn
    # Severely imbalanced synthetic data WITH class separability
    # (pure random noise has no structure, so ENN correctly strips
    # nearly all synthetic points — this mimics real IoT feature space)
    rng = np.random.RandomState(0)
    X_majority = rng.normal(loc=0.0, scale=0.5, size=(950, 78)).astype(np.float32)
    X_minority = rng.normal(loc=3.0, scale=0.5, size=(50, 78)).astype(np.float32)
    X = np.vstack([X_majority, X_minority])
    y = np.array([0]*950 + [1]*50)

    X_res, y_res = apply_smote_enn(X, y)

    counts = np.bincount(y_res)
    ratio = counts.min() / counts.max()
    assert ratio > 0.3, f"SMOTE-ENN should improve balance, got ratio={ratio}"


def test_windowing_shape():
    from data.preprocessing import create_windows
    X = np.random.rand(100, 78).astype(np.float32)
    y = np.random.randint(0, 34, 100)

    X_win, y_win = create_windows(X, y, window_size=10)

    assert X_win.shape == (91, 10, 78)  # 100 - 10 + 1 = 91
    assert y_win.shape == (91,)


def test_windowing_min_size():
    from data.preprocessing import create_windows
    X = np.random.rand(5, 78).astype(np.float32)
    y = np.random.randint(0, 34, 5)

    with pytest.raises(ValueError):
        create_windows(X, y, window_size=10)


def test_scaler_range():
    from data.preprocessing import fit_scaler, scale
    X = np.random.rand(100, 78).astype(np.float32) * 1000

    scaler = fit_scaler(X)
    X_scaled = scale(X, scaler)

    assert X_scaled.min() >= 0.0
    assert X_scaled.max() <= 1.0


def test_preprocessing_handles_invalid_values_without_leakage():
    from data.preprocessing import fit_scaler, scale

    train = np.ones((4, 78), dtype=object)
    validation = np.ones((2, 78), dtype=object)
    train[:, 0] = [1.0, 2.0, np.nan, "not-a-number"]
    train[:, 1] = [10.0, np.inf, -np.inf, 10.0]
    validation[:, 0] = [100.0, np.nan]
    validation[:, 1] = [np.inf, -np.inf]

    preprocessor = fit_scaler(train)
    transformed_train = scale(train, preprocessor)
    transformed_validation = scale(validation, preprocessor)

    assert preprocessor.invalid_counts["positive_infinity"] == 1
    assert preprocessor.invalid_counts["negative_infinity"] == 1
    assert np.isfinite(transformed_train).all()
    assert np.isfinite(transformed_validation).all()
    assert preprocessor.imputer.statistics_[0] == 1.5


def test_ciciot_loader_assigns_labels_skips_unknown_and_caps_rows(tmp_path):
    import pandas as pd
    from data.loader import load_ciciot2023

    known = tmp_path / "CSV" / "Benign_Final"
    unknown = tmp_path / "CSV" / "NotARealClass"
    known.mkdir(parents=True)
    unknown.mkdir(parents=True)
    pd.DataFrame({"Rate": [1.0, 2.0, 3.0], "Protocol Type": [6, 6, 6]}).to_csv(
        known / "traffic.csv", index=False
    )
    pd.DataFrame({"Rate": [9.0]}).to_csv(unknown / "traffic.csv", index=False)

    frame = load_ciciot2023(tmp_path, max_rows_per_file=2)

    assert len(frame) == 2
    assert frame[LABEL_COL].tolist() == [0, 0]
    assert list(frame.columns) == FEATURE_NAMES + [LABEL_COL]


def test_ton_iot_loader_preserves_numeric_labels_and_status_encoding(tmp_path):
    import pandas as pd
    from data.loader import load_ton_iot

    pd.DataFrame({
        "motion_status": [0, 1], "light_status": ["off", "on"],
        "label": [0, 1],
    }).to_csv(tmp_path / "motion.csv", index=False)

    frame = load_ton_iot(tmp_path)

    assert frame[LABEL_COL].tolist() == [0, 1]
    assert frame["active_mean"].tolist() == [0, 1]
    assert frame["active_std"].tolist() == [0, 1]


def test_ton_iot_network_loader_maps_flow_features(tmp_path):
    import pandas as pd
    from data.loader import load_ton_iot

    pd.DataFrame({
        "src_port": [10, 20], "dst_port": [80, 443], "proto": ["tcp", "udp"],
        "service": ["http", "dns"], "conn_state": ["SF", "REJ"],
        "duration": [1.0, 2.0], "src_bytes": [100, 200], "dst_bytes": [50, 80],
        "src_pkts": [2, 3], "dst_pkts": [1, 2], "label": [0, 1],
    }).to_csv(tmp_path / "network.csv", index=False)

    frame = load_ton_iot(tmp_path)

    assert frame[LABEL_COL].tolist() == [0, 1]
    assert frame["total_length_fwd_packets"].tolist() == [100, 200]
    assert frame["protocol_type"].tolist() == [0, 1]
    assert frame["service_type"].nunique() == 2


def test_ton_iot_network_loader_supports_type_target(tmp_path):
    import pandas as pd
    from data.loader import load_ton_iot

    pd.DataFrame({
        "src_bytes": [100, 200], "dst_bytes": [50, 80], "proto": ["tcp", "udp"],
        "service": ["http", "dns"], "duration": [1.0, 2.0],
        "label": [0, 1], "type": ["normal", "ddos"],
    }).to_csv(tmp_path / "network.csv", index=False)

    frame = load_ton_iot(tmp_path, target_column="type", network_only=True)

    assert frame[LABEL_COL].tolist() == [0, 2]


def test_dirichlet_split_preserves_total():
    from data.preprocessing import dirichlet_split
    X = np.random.rand(300, 78).astype(np.float32)
    y = np.random.randint(0, 5, 300)

    clients = dirichlet_split(X, y, n_clients=3, alpha=0.5)

    assert len(clients) == 3
    total = sum(len(x) for x, _ in clients)
    assert total == 300


def test_dirichlet_split_nonIID():
    """Verify lower alpha produces more heterogeneous distributions."""
    from data.preprocessing import dirichlet_split
    X = np.random.rand(12000, 78).astype(np.float32)
    y = np.tile(np.arange(4), 3000)

    def skew(alpha):
        clients = dirichlet_split(X, y, n_clients=3, alpha=alpha, seed=42)
        distributions = []
        for _, y_client in clients:
            distributions.append(np.bincount(y_client, minlength=4) / len(y_client))
        distributions = np.asarray(distributions)
        return np.mean(np.max(np.abs(distributions - 0.25), axis=1))

    assert skew(0.1) > skew(1.0), "Lower alpha should produce more skew"


# ── Model Tests ────────────────────────────────────────────────────

def test_lightgbm_train_predict():
    from models.lightgbm_model import LightGBMDetector

    X_train = np.random.rand(500, 78).astype(np.float32)
    y_train = np.random.randint(0, 5, 500)
    X_val   = np.random.rand(100, 78).astype(np.float32)
    y_val   = np.random.randint(0, 5, 100)

    model = LightGBMDetector()
    model.params["num_class"] = 5
    model.train(X_train, y_train, X_val, y_val)

    preds = model.predict(X_val)
    assert preds.shape == (100,)
    assert set(preds).issubset(set(range(5)))


def test_lightgbm_preserves_dataset_specific_class_count():
    from models.lightgbm_model import LightGBMDetector

    model = LightGBMDetector({"num_class": 3, "n_estimators": 2})
    assert model.params["num_class"] == 3


def test_lightgbm_evaluate_uses_dataset_class_count():
    from models.lightgbm_model import LightGBMDetector

    rng = np.random.RandomState(14)
    X_train = rng.rand(60, 78).astype(np.float32)
    y_train = np.repeat([0, 1, 2], 20)
    model = LightGBMDetector({"num_class": 3, "n_estimators": 3}).train(X_train, y_train)
    metrics = model.evaluate(X_train, y_train, "three_class_test")

    class_entries = {
        name for name in metrics["per_class"]
        if name not in {"accuracy", "macro avg", "weighted avg"}
    }
    assert class_entries == {"Normal", "DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood"}


def test_standalone_evaluation_fpr_accepts_dynamic_labels():
    from evaluate import compute_fpr

    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 2, 2, 1])

    value = compute_fpr(y_true, y_pred, labels=[0, 1, 2])

    assert np.isfinite(value)
    assert 0.0 <= value <= 1.0


def test_federated_model_parameter_round_trip():
    import torch
    from experiments.federated_ton_iot import TabularNet, arrays_from_model, load_arrays

    model = TabularNet(n_classes=10)
    arrays = arrays_from_model(model)
    restored = TabularNet(n_classes=10)
    load_arrays(restored, arrays)
    output = restored(torch.zeros(2, 78))

    assert output.shape == (2, 10)
    assert len(arrays) == len(list(model.state_dict()))


def test_federated_fit_metrics_are_weighted():
    from experiments.federated_ton_iot import aggregate_fit_metrics

    metrics = aggregate_fit_metrics([(2, {"loss": 1.0}), (6, {"loss": 0.5})])

    assert metrics == {"loss": 0.625}


def test_federated_privacy_accounting_composes_rounds():
    from opacus.accountants import create_accountant
    from experiments.federated_ton_iot import _accountant_mechanism

    one_round = create_accountant(_accountant_mechanism())
    two_rounds = create_accountant(_accountant_mechanism())
    for accountant in (one_round, two_rounds):
        accountant.step(noise_multiplier=1.0, sample_rate=0.1)
    two_rounds.step(noise_multiplier=1.0, sample_rate=0.1)

    assert two_rounds.get_epsilon(1e-5) > one_round.get_epsilon(1e-5)


def test_dashboard_confidence_threshold_boundary():
    from dashboard.app import get_severity, is_low_confidence_alert

    assert get_severity(1, 0.776) != "Review"
    assert not is_low_confidence_alert({"label": 1, "confidence": 0.776, "severity": "Review"})
    assert not is_low_confidence_alert({"label": 1, "confidence": 0.70})
    assert is_low_confidence_alert({"label": 1, "confidence": 0.6999})
    assert get_severity(1, 0.6999) == "Review"


def test_live_capture_reconstructs_bidirectional_flow_features():
    from scapy.layers.inet import IP, TCP
    from scapy.packet import Raw
    from dashboard.live_capture import FlowAssembler, packet_to_record

    assembler = FlowAssembler(flow_timeout=60)
    packets = [
        IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=1234, dport=80, flags="S"),
        IP(src="10.0.0.2", dst="10.0.0.1") / TCP(sport=80, dport=1234, flags="SA") / Raw(b"ok"),
    ]
    for timestamp, packet in enumerate(packets):
        assert assembler.add_packet(packet_to_record(packet, timestamp)) == []

    flow = assembler.expire(now=61)[0]
    features = flow.to_features()

    assert features.shape == (78,)
    assert np.isfinite(features).all()
    assert flow.packet_count == 2
    assert features[1] == 1  # total_fwd_packets
    assert features[2] == 1  # total_bwd_packets


def test_source_ip_windows_group_packets_per_source_and_close_at_count():
    from dashboard.live_capture import PacketRecord, SourceIPWindowAssembler

    assembler = SourceIPWindowAssembler(max_packets=3, window_seconds=2.0)

    def packet(timestamp, source, destination):
        return PacketRecord(
            timestamp, 60, 0, source, destination, 40000, 0, 1, 20
        )

    assert assembler.add_packet(packet(1.0, "172.20.10.4", "172.20.10.2")) == []
    assert assembler.add_packet(packet(1.1, "172.20.10.5", "172.20.10.2")) == []
    assert assembler.add_packet(packet(1.2, "172.20.10.4", "172.20.10.3")) == []
    completed = assembler.add_packet(packet(1.3, "172.20.10.4", "172.20.10.2"))

    assert len(completed) == 1
    assert completed[0].direction_source_ip == "172.20.10.4"
    assert completed[0].packet_count == 3
    assert completed[0].to_features()[1] == 3
    assert "172.20.10.5" in assembler.windows


def test_source_ip_windows_close_at_time_limit():
    from dashboard.live_capture import PacketRecord, SourceIPWindowAssembler

    assembler = SourceIPWindowAssembler(max_packets=10, window_seconds=2.0)

    def packet(timestamp):
        return PacketRecord(
            timestamp, 60, 0, "172.20.10.4", "172.20.10.2", 40000, 0, 1, 20
        )

    assert assembler.add_packet(packet(1.0)) == []
    completed = assembler.add_packet(packet(3.01))

    assert len(completed) == 1
    assert completed[0].packet_count == 1
    assert completed[0].last_seen == 1.0
    expired = assembler.expire(now=5.01)
    assert len(expired) == 1
    assert expired[0].packet_count == 1


def test_source_ip_window_capture_is_opt_in():
    from dashboard.live_capture import FlowAssembler, LivePacketCapture

    capture = LivePacketCapture(interface="lo", source_ip_windows=False)

    assert isinstance(capture.assembler, FlowAssembler)


def test_live_sidebar_withheld_counter_label_and_filtering():
    from dashboard.app import (
        WITHHELD_FLOWS_METRIC_LABEL,
        get_visible_alerts,
        should_hide_noisy_alert,
    )

    assert WITHHELD_FLOWS_METRIC_LABEL == (
        "N flows withheld (out-of-distribution or low confidence)"
    )
    assert not should_hide_noisy_alert({"rule_alert": True, "label": -2})
    assert should_hide_noisy_alert({"label": -1, "class_name": "Unknown / Out-of-distribution"})
    assert should_hide_noisy_alert({"label": 1, "confidence": 0.40})
    assert should_hide_noisy_alert({"label": 1, "confidence": 0.96, "impossible_label": True})
    assert not should_hide_noisy_alert({"label": 1, "confidence": 0.96})
    alerts = [
        {"label": 0, "confidence": 0.99},
        {"label": 1, "confidence": 0.69},
        {"label": 2, "confidence": 0.70},
        {"label": -1, "confidence": 0.0},
        {"rule_alert": True, "label": -2},
    ]
    assert get_visible_alerts(alerts) == [alerts[2], alerts[4]]


def test_demo_and_live_mode_callbacks_are_mutually_exclusive(monkeypatch):
    import dashboard.app as app

    state = {"demo_mode": True, "live_mode": True}
    monkeypatch.setattr(app.st, "session_state", state)

    app.on_demo_mode_change()
    assert state == {"demo_mode": True, "live_mode": False}

    state.update({"demo_mode": True, "live_mode": True})
    app.on_live_mode_change()
    assert state == {"demo_mode": False, "live_mode": True}


def test_ml_alert_deduplication_is_per_source_class_for_30_seconds(monkeypatch):
    import dashboard.app as app

    recent = {}
    now = [100.0]
    monkeypatch.setattr(app.time, "time", lambda: now[0])
    alert = {"source_ip": "10.0.0.5", "label": 1, "confidence": 0.40, "needs_review": True}
    assert not app.dedupe_ml_alert(alert, recent)
    assert app.dedupe_ml_alert(alert, recent)
    assert not app.dedupe_ml_alert({**alert, "source_ip": "10.0.0.6"}, recent)
    assert not app.dedupe_ml_alert({**alert, "label": 2}, recent)
    assert not app.dedupe_ml_alert({**alert, "rule_alert": True}, recent)

    now[0] = 131.0
    assert not app.dedupe_ml_alert(alert, recent)


def test_fedprox_default_matches_sweep_selection():
    from config import FEDERATED

    assert FEDERATED["fedprox_mu"] == 0.001


def test_random_forest_predicts_valid_probabilities():
    from models.random_forest import RandomForestDetector

    rng = np.random.RandomState(11)
    X = rng.rand(40, 78)
    y = np.array([0, 1] * 20)
    model = RandomForestDetector(n_estimators=5).train(X, y)
    probabilities = model.predict_proba(X[:4])

    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_random_forest_saved_model_round_trip(tmp_path):
    from models.random_forest import RandomForestDetector

    rng = np.random.RandomState(12)
    X = rng.rand(20, 78)
    y = np.array([0, 1] * 10)
    model = RandomForestDetector(n_estimators=3).train(X, y)
    path = tmp_path / "rf.pkl"
    model.save(path)
    loaded = RandomForestDetector().load(path)

    assert np.array_equal(model.predict(X), loaded.predict(X))


def test_shap_overlap_js_divergence_is_bounded():
    from experiments.shap_overlap_ddos import js_divergence

    rng = np.random.RandomState(13)
    identical = rng.normal(size=100)
    different = rng.normal(loc=10.0, size=100)

    assert 0.0 <= js_divergence(identical, identical) <= 1.0
    assert 0.0 <= js_divergence(identical, different) <= 1.0
    assert js_divergence(identical, different) > js_divergence(identical, identical)


def test_ciciot_hierarchical_family_map_covers_all_classes():
    from experiments.hierarchical_ciciot import FAMILY_MAP, FAMILY_IDS

    assert set(FAMILY_MAP) == set(range(N_CLASSES))
    assert set(FAMILY_IDS) == {"ddos", "dos", "other"}
    assert all(FAMILY_MAP[class_id] in FAMILY_IDS for class_id in FAMILY_MAP)


def test_lightgbm_predict_single():
    from models.lightgbm_model import LightGBMDetector

    X_train = np.random.rand(200, 78).astype(np.float32)
    y_train = np.random.randint(0, 3, 200)

    model = LightGBMDetector()
    model.params["num_class"] = 3
    model.train(X_train, y_train)

    x = X_train[0]
    label, conf, proba = model.predict_single(x)

    assert isinstance(label, int)
    assert 0 <= conf <= 1
    assert len(proba) == 3


def test_shap_and_lime_explain_tiny_model():
    from models.lightgbm_model import LightGBMDetector
    from xai.lime_explainer import LIMEExplainer
    from xai.shap_explainer import TreeSHAPExplainer

    rng = np.random.RandomState(7)
    X = rng.rand(90, 78).astype(np.float32)
    y = np.repeat([0, 1, 2], 30)
    model = LightGBMDetector({"num_class": 3, "n_estimators": 10, "num_leaves": 7})
    model.train(X, y)

    label, _, _ = model.predict_single(X[0])
    shap_result = TreeSHAPExplainer(model).explain_local(X[0], label)
    lime_result = LIMEExplainer(X).explain_local(
        X[0], model.predict_proba, label, num_samples=20, num_features=3
    )

    assert len(shap_result["top_features"]) == 5
    assert lime_result["top_features"]


def test_cnn_lstm_forward_pass():
    import torch
    from models.cnn_lstm import CNNLSTM

    model = CNNLSTM(n_features=78, window_size=10, num_classes=5)
    x = torch.rand(4, 10, 78)  # batch=4

    out = model(x)
    assert out.shape == (4, 5)


def test_cnn_lstm_attention_weights():
    import torch
    from models.cnn_lstm import CNNLSTM

    model = CNNLSTM(n_features=78, window_size=10, num_classes=5)
    x = torch.rand(2, 10, 78)
    model(x)  # forward pass populates attention weights

    weights = model.get_attention_weights()
    assert weights is not None
    assert weights.shape[0] == 2  # batch size


# ── ADWIN Tests ────────────────────────────────────────────────────

def test_adwin_detects_drift():
    from drift.adwin import ADWINDriftDetector

    detector = ADWINDriftDetector(node_id=0)

    # Stable period: mostly correct predictions
    for _ in range(200):
        detector.update(y_true=0, y_pred=0)

    # Drift: sudden error spike
    drift_found = False
    for _ in range(200):
        d = detector.update(y_true=0, y_pred=1)  # all wrong now
        if d:
            drift_found = True

    assert drift_found, "ADWIN should detect a sustained error rate shift"


def test_adwin_no_false_positive_on_stable():
    from drift.adwin import ADWINDriftDetector

    detector = ADWINDriftDetector(node_id=0)
    drift_count = 0

    for _ in range(500):
        # Low, consistent error rate — no drift
        y_pred = 0 if np.random.rand() > 0.05 else 1
        if detector.update(y_true=0, y_pred=y_pred):
            drift_count += 1

    # Should have very few false alarms on stable stream
    assert drift_count <= 2


# ── XAI Tests ────────────────────────────────────────────────────

def test_shap_lime_agreement_calculation():
    from xai.lime_explainer import LIMEExplainer

    shap_features = ["packet_rate", "syn_count", "dst_port_entropy", "bytes_per_pkt", "ack_count"]
    lime_features_high_agreement = ["packet_rate", "syn_count", "dst_port_entropy", "flow_duration", "iat_mean"]
    lime_features_low_agreement  = ["idle_mean", "active_std", "burst_rate", "protocol_type", "service_type"]

    agr_high = LIMEExplainer.compute_agreement(shap_features, lime_features_high_agreement)
    agr_low  = LIMEExplainer.compute_agreement(shap_features, lime_features_low_agreement)

    assert agr_high == 0.6  # 3/5 match
    assert agr_low == 0.0   # 0/5 match


def test_cvss_score_range():
    from dashboard.siem import compute_cvss_score

    score_normal = compute_cvss_score(label=0, confidence=0.95)
    score_ddos   = compute_cvss_score(label=1, confidence=0.95)

    assert 0 <= score_normal <= 10
    assert 0 <= score_ddos <= 10
    assert score_ddos > score_normal  # DDoS should score higher


def test_cef_format_structure():
    from dashboard.siem import format_cef

    cef = format_cef(
        label=1, class_name="DDoS-SYN_Flood", confidence=0.97,
        source_ip="192.168.1.1", dest_ip="10.0.0.1",
        shap_top_features=[{"name": "packet_rate", "shap_value": 0.5}],
        severity=9,
    )
    assert cef.startswith("CEF:0|KSIT|XAI-IDS|")
    assert "src=192.168.1.1" in cef
    assert "dst=10.0.0.1" in cef


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
