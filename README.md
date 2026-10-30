# Explainable IoT Intrusion Detection

This project trains a multiclass LightGBM detector on the real CICIoT2023 folder taxonomy and explains predictions with TreeSHAP and LIME. The existing CNN-LSTM, federated, dashboard, API, drift, and ONNX modules remain available as optional components.

The repository is configured for three datasets with distinct roles:

- **CICIoT2023**: primary training dataset, present under `raw_data/ciciot2023/`.
- **NSL-KDD**: optional cross-dataset/test dataset, present under `raw_data/nsl_kdd/`.
- **ToN-IoT**: optional cross-dataset/test dataset, now present under `raw_data/ton_iot/`.

The core pipeline trains one selected dataset per run. It does not merge the three datasets because their native label taxonomies differ.

## Architecture

1. `data/loader.py` walks `raw_data/ciciot2023/CSV/<class>/*.csv`, assigns labels from the existing folder map, skips unknown folders with a warning, and enforces a configurable per-file row cap.
2. `data/validation.py` records schema, missing, NaN, infinity, duplicate, constant-feature, numeric-summary, and class-distribution information.
3. The data is stratified into train, validation, and test splits before fitting a numeric coercion, infinity replacement, median imputer, or scaler.
4. LightGBM trains with multiclass class weighting and early stopping.
5. Evaluation writes accuracy, macro/weighted F1, per-class metrics, ROC-AUC when defined, a confusion matrix, and a text report.
6. Bounded SHAP and LIME explanations are generated from held-out samples.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Git and VS Code change-count warning

VS Code's “too many active changes” warning appears when Git sees large local
datasets, environments, model artifacts, caches, and generated outputs as
untracked files. The repository `.gitignore` excludes those local/generated
files while keeping source, tests, small project configuration, and
`.env.example` eligible for version control. Dataset CSV/Parquet files are
ignored except under `tests/fixtures/`; `raw_data/`, runtime `.env` files, logs,
results/reports, caches, and trained model artifacts are not committed.

With those ignore rules in place, no `git.untrackedChanges` or `git.statusLimit`
VS Code setting change should be needed; those settings only hide symptoms and
do not prevent large local artifacts from being considered by Git.
The repository-local `.git/hooks/pre-commit` also blocks `.env` files, packet
captures, staged files larger than 5 MiB, and password-hash patterns. Git does
not version hooks, so reinstall this hook locally if the repository is cloned
or reinitialized.

Place the official dataset at `raw_data/ciciot2023/CSV/`, with one folder per attack class. The loader uses the real 34-class mapping in `data/schema.py`; it does not invent or rename labels.

## Commands

Run a fast development pipeline:

```bash
./venv/bin/python train.py --max-rows-per-file 100 --shap-sample-size 100
```

Run with the configured 5,000-row-per-file cap:

```bash
./venv/bin/python train.py
```

Train another available dataset explicitly:

```bash
./venv/bin/python train.py --dataset nsl_kdd --skip-xai
./venv/bin/python train.py --dataset ton_iot  # requires raw_data/ton_iot first
```

Read every row per CSV when sufficient RAM is available:

```bash
./venv/bin/python train.py --full
```

Optional flags include `--smote`, `--skip-xai`, and `--max-rows-per-file N`. SMOTE-ENN is applied only to the training split; LightGBM's configured class weighting is the default imbalance strategy.

Predict and explain one real CSV row or a JSON feature vector:

```bash
./venv/bin/python predict.py --sample raw_data/ciciot2023/CSV/Benign_Final/BenignTraffic.pcap.csv
```

Regenerate bounded SHAP/LIME reports from the saved full-data model:

```bash
./venv/bin/python explain.py --max-rows-per-file 5000 --shap-sample-size 1000
```

The interpretation summary is in `reports/xai_interpretation.md`.

The separate Random Forest test for the combined ToN-IoT network and Motion/Light files is documented in `reports/random_forest_ton_iot_interpretation.md` and runs with:

```bash
./venv/bin/python random_forest.py --shap-sample-size 500 --lime-samples 200
```

Run the true 10-class network-flow attack benchmark using the `type` target:

```bash
./venv/bin/python random_forest.py --target type --network-only --shap-sample-size 500 --lime-samples 200
```

Demonstrate one saved Random Forest prediction with SHAP/LIME:

```bash
./venv/bin/python predict_random_forest.py --target type --sample-index 0 --explain
```

Diagnose the most common directed class confusions:

```bash
./venv/bin/python diagnose.py --max-rows-per-file 5000
```

Export and benchmark the LightGBM edge model:

```bash
./venv/bin/python experiments/onnx_edge.py
```

See `reports/onnx_edge_feasibility.md` for parity, size, latency, and Raspberry Pi/Jetson limitations.

Run binary cross-dataset transfer evaluation:

```bash
./venv/bin/python experiments/cross_dataset_transfer.py
```

Results and interpretation are in `results/cross_dataset_transfer.json` and `reports/cross_dataset_transfer.md`.

Run evaluation against saved artifacts:

```bash
./venv/bin/python evaluate.py --dataset ciciot2023
```

Run tests:

```bash
./venv/bin/pytest -q tests/
```

### Federated DP-SGD status

The federated DP-SGD path uses Opacus with `secure_mode=True` by default. Opacus
1.6.0 requires the native `torchcsprng` extension for secure mode; it has no
Python `secrets` or CPU-only fallback. The available `torchcsprng` binaries target
older PyTorch releases (the documented CPU wheel is paired with PyTorch 1.8.0
and Python 3.7-3.9), while this project uses PyTorch 2.13 in Python 3.11.

Secure RNG is therefore currently blocked by environment dependency constraints.
The `--disable-dp-secure-mode` option is available only for tagged experiments and
must not be used for production privacy claims. Resolve the `torchcsprng` and
PyTorch compatibility constraint before deploying DP training with real privacy
guarantees; current DP results should be treated as experimental only.

After secure RNG is available, the recommended starting configuration is the
alpha=0.1 partition with `--dp-target-epsilon 1.5` for 10 rounds. In the current
insecure experiment, this composed to epsilon 4.34 and achieved 24.25% macro F1
with `max_grad_norm=5.0`; these figures must be revalidated with secure mode.

### Run the dashboard

From a visible VS Code terminal at the repository root, run:

```bash
./scripts/run_dashboard.sh
```

The dashboard has no login page or built-in authentication. The local launcher
uses Streamlit's localhost binding by default. If you change its bind address
or use Docker, restrict access with a trusted network boundary or an
authenticated reverse proxy; do not expose the unauthenticated dashboard to
untrusted networks. The API remains separately protected by its API key.

The dashboard launcher does not grant packet-capture capabilities. For live
capture, use the provided non-root systemd unit or the Docker option below;
avoid adding broad capabilities to the shared system Python interpreter. The
API is started separately:

```bash
./venv/bin/uvicorn dashboard.api:app --host 0.0.0.0 --port 8000
```

### Live capture safety

Live capture applies address filters before assembling flows. Multicast,
link-local, and limited-broadcast endpoints are always discarded. Configure
directed-broadcast networks explicitly because their address depends on the
local subnet mask. Comma-separated allow/deny settings accept individual IPs
or CIDRs; an allowlist keeps a flow when either endpoint matches, while a
denylist drops it when either endpoint matches.

| Environment setting | Default | Purpose |
| --- | --- | --- |
| `XAI_IDS_CAPTURE_BPF` | empty | Optional Scapy/libpcap BPF expression. |
| `XAI_IDS_MONITOR_IP` | detected interface address | Optional override for the monitor host address. Empty values are auto-detected and stale values are warned about and replaced for the current run. |
| `XAI_IDS_CAPTURE_PROMISCUOUS` | `false` | Request promiscuous capture; requires NET_ADMIN, so keep disabled in the NET_RAW-only Docker option. |
| `XAI_IDS_CAPTURE_ALLOWLIST` | detected interface subnet | Optional override for packet scope. Empty values use the current capture-interface subnet; stale values are warned about and replaced for the current run. With Demo hosts only enabled, selected exact demo host IPs are automatically added as `/32` entries. |
| `XAI_IDS_CAPTURE_DENYLIST` | empty | Drop flows matching either endpoint. |
| `XAI_IDS_CAPTURE_BROADCAST_CIDRS` | `255.255.255.255/32` | Broadcast IPs/networks to drop, including directed broadcasts. |
| `XAI_IDS_DROP_PUBLIC` | `true` | Also drop flows with public endpoints. |
| `XAI_IDS_SOURCE_IP_WINDOWS` | `false` | Aggregate live packets by source IP instead of five-tuple. |
| `XAI_IDS_SOURCE_WINDOW_PACKETS` | `10` | Maximum packets in a source-IP feature window. |
| `XAI_IDS_SOURCE_WINDOW_SECONDS` | `2.0` | Maximum elapsed seconds in a source-IP feature window. |
| `XAI_IDS_SCAN_DISTINCT_HOSTS` | `5` | Rule heuristic host-discovery threshold per source. |
| `XAI_IDS_SCAN_DISTINCT_PORTS` | `10` | Rule heuristic port threshold on one destination host. |
| `XAI_IDS_SCAN_WINDOW_SECONDS` | `2.0` | Sliding window for live scan heuristic counters. |
| `XAI_IDS_BRUTE_FORCE_THRESHOLD` | `5` | TCP SYN attempts to one destination port required for a repeated-connection alert. |
| `XAI_IDS_BRUTE_FORCE_WINDOW_SECONDS` | `10.0` | Sliding window for repeated connection attempts. |
| `XAI_IDS_FLOOD_THRESHOLD` | `100` | Packets in the flood window required for high-rate UDP/TCP/HTTP/ICMP and incomplete SYN-flood rules. SYN flood also requires at least 80% of matured attempts to remain incomplete after a 1-second handshake grace period. |
| `XAI_IDS_FLOOD_WINDOW_SECONDS` | `2.0` | Sliding window for high-rate flood rules. |
| `XAI_IDS_FLOOD_SOURCE_THRESHOLD` | `3` | Distinct sources required to label a flood as DDoS rather than DoS. |
| `XAI_IDS_SLOWLORIS_THRESHOLD` | `10` | Aged, established, incomplete HTTP connections required for the SlowLoris heuristic. |
| `XAI_IDS_SLOWLORIS_WINDOW_SECONDS` | `30.0` | Alert update window for incomplete slow HTTP connections; currently open qualifying connections remain counted even if their initial SYN is older. |
| `XAI_IDS_SLOWLORIS_MIN_OPEN_SECONDS` | `5.0` | Minimum time a connection must stay open after its handshake without FIN/RST or a complete HTTP header to count; filters quick half-open scan connections. |
| `XAI_IDS_ARP_SPOOF_THRESHOLD` | `3` | Repeated conflicting ARP replies for the same claimed IP and recipient required to alert; unsolicited replies corroborate a conflict but do not alert on their own. |
| `XAI_IDS_ARP_SPOOF_WINDOW_SECONDS` | `10.0` | Sliding window for repeated conflicting claims. Requiring three conflicts in ten seconds avoids alerting on a one-off legitimate binding change; replies that are also unsolicited strengthen the evidence. |
| `XAI_IDS_VULNERABILITY_SCAN_THRESHOLD` | `30` | Varied probe packets on one target used to identify a vulnerability-scan pattern. |
| `XAI_IDS_VULNERABILITY_SCAN_WINDOW_SECONDS` | `30.0` | Documented observation window for vulnerability scans; packet heuristics remain bounded by the live source window. |
| `XAI_IDS_OS_SCAN_THRESHOLD` | `5` | Maximum distinct ports for the conservative OS-fingerprint probe refinement. |
| `XAI_IDS_SOURCE_ALERT_RATE_LIMIT` | `20` | Maximum ML alerts per source in the configured rate window. |
| `XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS` | `60.0` | Per-source ML alert rate-limit window. |
| `XAI_IDS_CAPTURE_STALL_SECONDS` | `10` | Seconds without a packet before the capture is marked stalled and the sniffer socket is restarted. |
| `XAI_IDS_ALERT_HOLD_SECONDS` | `60` | Minimum seconds an alert card remains visible; the sidebar can override this and Clear alerts removes cards immediately. |
| `XAI_IDS_LIVE_MODEL_PATH` | empty | Optional path to `saved_models/live_lightgbm_model.pkl`; empty keeps the CICIoT2023 model. |
| `XAI_IDS_CAPTURE_MAX_RESTARTS` | `5` | Maximum consecutive watchdog restarts before capture remains stalled for operator attention. |
| `XAI_IDS_ATTACKER_IPS` | empty | Optional attacker laptop IP address(es), each a single IP. |
| `XAI_IDS_IOT_DEVICE_IPS` | empty | Protected IoT device IPs, comma-separated exact addresses; CIDRs are rejected. |
| `XAI_IDS_DEMO_HOSTS` | current monitor IP | Backward-compatible individual IP addresses admitted by the demo-host filter; CIDRs are rejected. |
| `XAI_IDS_DEMO_HOSTS_ONLY` | `true` | Drop flows unless source or destination matches a configured demo host. |
| `CAPTURE_INTERFACE` | auto-detected | Optional interface override. Leave unset for the existing auto-detection behavior; set to `tailscale0` for a Tailscale demo. |
| `XAI_IDS_OOD_THRESHOLD` | `0.10` | Fraction of features outside training p01-p99 that withholds classification. |

The live-safe defaults enable **Demo hosts only**, **Drop public endpoints**,
and the OOD guard. `XAI_IDS_IOT_DEVICE_IPS` is the preferred list of defended
devices and is used by port-scan rules, target visibility, alert cards, exports,
and audits. The sidebar's **Demo host IPs** defaults to this list when
configured. `XAI_IDS_DEMO_HOSTS` remains supported as a backward-compatible
filter; if no IoT IP or legacy demo host is configured, the current capture
interface address is used as the protected target. `XAI_IDS_MONITOR_IP` is an
optional exact-address override; leave it unset on a hotspot with dynamic
leases. The demo-host filter admits flows whose source or destination matches
the protected/demo host list. Attacker IPs are optional; packets involving a
protected target pass the endpoint filter because the target itself is
allowlisted. The separate `XAI_IDS_CAPTURE_ALLOWLIST` can remain broader, but
`XAI_IDS_DEMO_HOSTS` and `XAI_IDS_IOT_DEVICE_IPS` do not accept CIDRs.
**Drop public endpoints** keeps internet-address flows out;
it does not narrow traffic between local hosts. A monitor-origin sweep passes
because the monitor is the source endpoint of each outgoing probe.

`XAI_IDS_SKIP_CAPABILITY_CHECK=true` is a testing-only override for automated
tests that cannot exercise packet-capture capabilities. Do not put it in
`.env` or `.env.example`; the real preflight must run without it.
`XAI_IDS_CAPTURE_PROMISCUOUS` defaults to false; enabling it requires
`CAP_NET_ADMIN`, which is available only in the reviewed systemd option, not the
NET_RAW-only container.

The VS Code `python.terminal.useEnvFile` setting is not needed for this project
and should stay off. `scripts/run_dashboard.sh` reads selected non-secret
capture settings from `.env`; keep API keys and other credentials out of
terminal output and logs.

Source-IP windowing is optional in the live-mode sidebar and defaults off. A
window closes at the configured packet count or elapsed-time limit, whichever
comes first. It uses the same packet feature extractor as five-tuple mode; it
does not make those features equivalent to CICIoT aggregates or bypass the OOD
guard.

Live capture separately emits **Rule | Live** review alerts when a source
contacts at least five distinct destination IPs or ten distinct TCP/UDP ports
on one destination host within the configured sliding window. The IP host and
port rules count only private destination addresses inside
`XAI_IDS_CAPTURE_ALLOWLIST`; public, multicast, link-local, broadcast, and
out-of-allowlist destinations never contribute, even if public-endpoint
dropping is disabled. This local-network scope is part of the heuristic itself,
not a side effect of the packet filters. Explanations, stored alerts, and JSON
and CSV exports retain the counted targets (up to 20 addresses in the alert
target list). These are heuristics, not a trained detector, and do not
recommend blocking.

The rule layer also emits **repeated connection attempts** (`credential_access /
brute-force`) when one source sends at least five new TCP SYN attempts to the
same destination and port within the ten-second default window. The threshold
and window are configurable with `XAI_IDS_BRUTE_FORCE_THRESHOLD` and
`XAI_IDS_BRUTE_FORCE_WINDOW_SECONDS`. Responses and SYN-ACK packets are not
counted, and gateway or excluded addresses are ignored. These alerts map to
MITRE ATT&CK **T1110 Brute Force** and remain advisory; they do not recommend
automatic blocking.

Port-scan evidence counts UDP probes that do not match a recent outbound
monitor flow and TCP SYN packets without ACK. TCP ACK/RST/SYN-ACK responses and
UDP responses matching the reverse of an outbound flow are excluded. The
capture keeps only the protocol/local-port/remote-IP/remote-port tuple, in a
bounded least-recently-used table with a 60-second default TTL; callers can
configure the TTL and maximum entries on `LivePacketCapture`. This prevents
ordinary replies to the monitor's own requests from being presented as scans,
without changing the port threshold or its two-second window.

RST/FIN flood evidence excludes a TCP RST when a matching SYN on the reversed
TCP 4-tuple was observed in the preceding 60 seconds (the default live-flow
timeout), which avoids treating normal closed-port scan responses as a flood.
PSH+ACK flood evidence likewise excludes packets on a recently completed
three-way handshake. Unmatched RST/FIN and PSH+ACK traffic remains eligible
under the existing flood threshold and window.

SlowLoris evidence counts only established TCP connections that remain open
for at least five seconds after an HTTP request method has been observed, but
before the request headers complete, and without FIN/RST. The five-second
default filters fast SYN-scan half-open connections; configure it with
`XAI_IDS_SLOWLORIS_MIN_OPEN_SECONDS`. Encrypted HTTPS request headers are not
inspectable in passive capture, so only visible HTTP request data contributes.
Open, incomplete candidates remain tracked until they close or complete, so
slow header traffic can still qualify after a connection has been open for
longer than the alert update window. Reply-classified ACK and request packets
update the handshake state and SlowLoris evidence without entering unrelated
rule counters.

SYN-flood evidence is counted only after a one-second handshake grace period.
At least the configured flood packet threshold must remain incomplete, and
those incomplete attempts must make up at least 80% of matured attempts. This
avoids classifying a burst of normally completed connection handshakes as a
SYN flood.

The `MITM-ArpSpoofing` rule processes ARP `is-at` replies separately from ARP
`who-has` sweep detection. It compares each claimed IP/MAC pair to a previously
observed binding, retaining that baseline for up to one hour. Three conflicting
replies for the same claimed IP and recipient within the default 10-second
window are required; stable solicited replies and a one-off MAC change do not
alert. Three repeated unsolicited replies can also alert even if no prior
binding was seen, since unsolicited replies are independently suspicious. When
a reply is both conflicting and unsolicited, it contributes a second evidence
point, increasing the evidence-strength ratio without changing the displayed
reply count. Request/reply matching uses a two-second window. Recommendations
are advisory only; the IDS does not automatically block or alter ARP entries.

Within Streamlit, browser sessions share one capture and rule detector for the
selected interface. A non-blocking OS-level interface lock makes a second
process refuse capture on that interface with a clear status error.

Live capture records a process session ID and separate capture-start,
first-packet, threshold-crossing, queue, and alert-recorded timestamps on rule
alerts and exports. The rule queue is polled once per second so display latency
can be distinguished from packet-capture and rule-window timing.

The live stream shows only model attack predictions at or above the existing
70% confidence threshold that pass the live semantic checks, plus **Rule | Live**
heuristic alerts. Normal predictions are not alerts. Low-confidence, OOD/Unknown,
impossible-label, and review-only flows are withheld; the sidebar's read-only
**N flows withheld (out-of-distribution or low confidence)** counter reports
withheld findings. Repeated model alerts are deduplicated for 30 seconds per
source IP and predicted class; rule-based alerts remain separate. Demo mode and
Live capture mode are mutually exclusive, and Demo mode displays a
**DEMO DATA, NOT REAL TRAFFIC** warning.

The live OOD reference is fitted from the unresampled training split and saved
as `saved_models/live_ood_reference.pkl`. It is separate from the classifier
and scaler. If the reference is unavailable, live flows fail closed as
“Unknown / Out-of-distribution.” The existing 70% confidence review threshold
is unchanged. The API inference behavior and its security controls are also
unchanged.

On Wi‑Fi, a local host-discovery sweep is usually visible only when the probe
is directed at the monitor or when the attacker uses ARP requests on the LAN.
ARP is a link-layer protocol and is not an IP flow, so the normal IP-flow
heuristic ignores it. The new ARP-sweep rule treats ARP `who-has` requests as a
separate live rule: it counts distinct target IPs per sender (MAC + IP) over
the two-second default sliding window and raises a review alert at five distinct
targets (six triggers; three do not). ARP replies and gratuitous ARP are
ignored. The ARP rule uses the capture allowlist and deliberately ignores the
demo-host-only list, so an attacker sender can be observed when only the
monitor is in the demo-host list.
This is intentionally separate from the ML/OOD path and does not change the
trained model, OOD guard, confidence threshold, or auth logic.

The demo-ready gate uses two separate measurements. The production-settings
baseline proves capture is working with public-endpoint dropping and
demo-host-only filtering still enabled; it remains a valid capture check when
no complete flows are produced, but zero flows do not measure classifier false
positives. The stress baseline disables only those two endpoint filters for
that calibration process, preserving multicast/link-local filtering, the OOD
guard, semantic rules, confidence threshold, de-duplication, rate limit, and
rule heuristics. Stress is measurement-only and is never a production setting.
It is inconclusive below 50 flows, fails on any shown ML attack or rule alert,
and must be no more than 24 hours old for the gate to pass.

Capture a production-settings baseline:

```bash
./venv/bin/python calibrate_benign.py --minutes 5 --interface wlp8s0 \
  --output reports/benign_production_calibration.json
```

Capture the stress measurement with process-local overrides only:

```bash
XAI_IDS_DROP_PUBLIC=false XAI_IDS_DEMO_HOSTS_ONLY=false \
  ./venv/bin/python calibrate_benign.py --stress --minutes 5 \
  --minimum-flows 50 --interface wlp8s0 \
  --output reports/benign_stress_calibration_$(date +%Y%m%d_%H%M%S).json
```

The stress mode records the overrides in its report and does not mutate
`config.py`, `.env`, or `.env.example`. Use `--include-features` only when raw
vectors are specifically needed. Both measurements assume captured traffic
was benign; calibration never changes the model.

The readiness check requires a working production capture report and the most
recent passing stress report:

```bash
XAI_IDS_BENIGN_CALIBRATION_REPORT=reports/benign_calibration.json \
  ./scripts/demo_ready.sh
```

Set `XAI_IDS_BENIGN_STRESS_REPORT` to select a stress report explicitly; if it
is unset, the gate selects the newest `reports/benign_stress_calibration_*.json`.
The maximum age defaults to 24 hours and can be raised with
`XAI_IDS_BENIGN_STRESS_MAX_AGE_HOURS`. The production baseline requires packets
and no capture error, not a positive flow count. Its report distinguishes ARP
and accepted IP packets so a zero-flow result is visible. Stress requires at
least 50 flows and zero shown ML attack or rule alerts. Neither result proves
the laptop was idle; verify the capture conditions yourself.

Earlier five-minute reports did not include a complete per-reason packet
account, so the residual packets cannot be classified retrospectively. New
reports distinguish accepted packets from mutually exclusive drop reasons:
allowlist miss, denylist, broadcast, demo-hosts-only, public, multicast,
link-local, invalid address, non-IP, packet-processing error, and other filter
rejection. Their sum must equal callback-visible packets captured minus
accepted packets. BPF filtering happens before Scapy's callback, so the BPF
drop counter is shown as zero and cannot represent kernel/libpcap drops; it is
not included in the callback-visible denominator.

The prior Scapy warning text was
`Socket <L2ListenSocket ...> failed with 'proto'. It was closed.` A packet
callback exception could make Scapy close that socket. The callback now catches
and skips a bad frame, logs the exception type/message and payload-free
layer/address context once, and continues to later frames. A one-minute
diagnostic reproduced the callback exception as `AttributeError: proto` on an
IPv6 multicast UDP frame: IPv6's protocol field is `nh`, not IPv4's `proto`.
IPv6 protocol extraction now uses the correct field. The final one-minute check
had zero processing exceptions and zero socket-close warnings.

Scapy also emits one startup warning per capture:
`Unable to guess type (interface=... protocol=0x3 family=1)`. This is its
fallback to the configured default link layer for `ETH_P_ALL`, not evidence of
a truncated frame. In the one-minute check, the interface RX counter increased
by 4,218 while Scapy counted 11,729 callback packets (7,511 more than RX).
Those counters have different scopes—interface RX is ingress-only, while the
packet socket can observe traffic in both directions—so this difference is not
a packet-loss estimate. No Scapy package or socket-opening changes were needed.

The live sidebar's **Capture diagnostics** expander is read-only and reports
the same per-reason callback-visible packet counters, accepted packets, ARP
packets, IP flows built, flows withheld, and rule alerts. BPF drops are not
observable exactly after packets are discarded in the capture backend/kernel.
Alerts are retained in `logs/alerts.sqlite` up to the configured 10,000-row
limit; the dashboard provides JSON and CSV exports. Withheld-flow metadata is
written to a size-capped rotating JSONL audit file, without packet payloads.
Structured application logs are rotating JSONL and redact common secret
assignment patterns.

#### CICIoT2023 replay mode

The sidebar's **Replay CICIoT2023 test rows** mode streams deterministic held-out
rows from the selected CICIoT2023 class through the existing LightGBM, SHAP, and
alert-card pipeline. It supports `Backdoor_Malware`, `BrowserHijacking`,
`CommandInjection`, `DNS_Spoofing`, `SqlInjection`, `XSS`, `Uploading_Attack`,
the three Mirai flood folders, both CICIoT fragmentation folders, and
`Benign_Final` as a control. Replay rows come from the 20% held-out split;
SMOTE-ENN is never applied to them. Each card is labeled **Replay** and shows
the ground-truth class separately from the model's predicted class and
confidence. The model and its evaluation metrics are not changed.

#### Live demo checklist

1. Close background apps that create unrelated network traffic.
2. Set `XAI_IDS_IOT_DEVICE_IPS` to a separate protected device's exact address
   when applicable. For a monitor-laptop target, leave it empty; the current
   interface address and subnet are discovered dynamically.
3. Run `INTERFACE=wlp8s0 ./scripts/check_live_capture.sh` for interface,
   target-visibility, and topology preflight, then run `./scripts/demo_ready.sh`.
   The preflight does not initiate scans.

#### Live demo rehearsal

1. In an authorized lab, verify that an ARP host-discovery pattern from the
   attacker laptop produces a **Rule | Live** alert labeled
   **Possible host discovery (rule-based, ARP sweep)**, with sender IP/MAC and
   counted local targets.

2. In an authorized lab, verify that a TCP port-scan pattern directed at a
   configured protected IoT device produces a **Rule | Live** alert labeled
   **Possible port scan (rule-based)**, identifying the protected host and
   counted ports.

3. If testing IP-based host discovery, use an authorized lab-generated pattern
   from the monitor or a visible in-path source; expected label:
   **Possible host discovery (rule-based)**.

The rule layer also names distinguishable CICIoT2023 patterns: ICMP
`Recon-PingSweep`, conservative `Recon-OSScan` probe shapes, and
`VulnerabilityScan` high-volume varied probes. Ambiguous reconnaissance remains
`Possible port scan` rather than being guessed. High-rate traffic is classified
as DoS or DDoS based on the configured distinct-source threshold and includes
SYN, UDP, TCP, HTTP, ICMP, ACK/PSH-ACK/RST-FIN, and SlowLoris signatures.
All rule recommendations are advisory; the IDS does not block automatically.

3. Troubleshooting:

- Confirm the interface name is correct (`wlp8s0` when present).
- Use the reviewed non-root systemd service or NET_RAW-only Docker option if
  live capture lacks permission; do not grant capabilities to shared Python.
- Restart the dashboard manually after changing deployment permissions.
- Confirm the scanner and target are on the same subnet or the allowlist includes the target subnet.
- If the rule does not fire, check that the BPF filter and allowlist still admit the scan traffic. On Wi‑Fi, unicast probes to other hosts are usually invisible to the monitor; only traffic addressed to the monitor or broadcast/ARP traffic is seen. The ARP-sweep rule is intentionally applied to ARP `who-has` requests even when the monitor is not the target, while the demo-host filter is intentionally not applied to those ARP probes.
- Do not treat the rule alert as a trained-model detection; the rule is heuristic-only and the model/OOD guard remain untouched.

#### Protected-device visibility and supported topologies

A Wi-Fi client capture generally sees frames addressed to the monitor,
broadcast, or multicast. It does not normally see unicast traffic exchanged
between an attacker and a separate IoT device. The preflight and dashboard's
**Capture diagnostics** count frames to/from each configured protected IP. If
none are seen in ten seconds, they report **NOT VISIBLE** with likely causes.
The preflight also reports ARP requests observed from a configured attacker
IP. A neighbor-table entry shows Layer-2 adjacency only; it does not prove that
unicast traffic is visible.

Choose and configure one supported topology:

1. **IDS on the IoT device or a gateway it traffics through.** Configure the
   capture interface on that device/gateway, set `XAI_IDS_IOT_DEVICE_IPS`, and
   allow the protected host or its subnet.
2. **Monitor laptop as gateway/hotspot.** Connect the IoT device through a
   hotspot created by the monitor laptop, then configure the monitor interface,
   protected IP, and allowed subnet. This project does not change network
   settings.
3. **Switch/router port mirror or Wi-Fi monitor-mode capture.** Configure the
   mirror/monitor interface, protected IP, and allowed subnet. Hardware and
   permissions may differ; preflight observes but does not enable monitor mode.

The preflight can suggest whether the protected target is visible, but cannot
reliably distinguish these topologies. A visible frame proves only that some
traffic was observed during that window. The IP host-discovery rule remains
LAN-scoped; port-scan counts apply only to configured protected targets, and
ARP sweep detection continues to inspect broadcast ARP requests.

### Build a live-flow training set

The live recorder uses the dashboard's Scapy capture filters, `FlowAssembler`,
and the same 78-feature `Flow.to_features()` extractor. Capture permission
must already be available; the recorder does not run `sudo`.

Record one labelled attack at a time:

```bash
./venv/bin/python scripts/record_live_flows.py \
  --label PortScan --duration 60 --attacker-ip 192.168.1.42
```

Record ordinary traffic without an attacker source filter:

```bash
./venv/bin/python scripts/record_live_flows.py \
  --label Benign --duration 300 --benign
```

Each command appends completed flows, timestamps, source IP, and the class
name to `data/live_flows/<label>.parquet`. Repeat for every attack class you
want in the live model. At least two rows per class are required for the
stratified training split.

Train and inspect the per-class metrics and confusion matrix:

```bash
./venv/bin/python scripts/train_live_model.py
```

This writes `saved_models/live_lightgbm_model.pkl`, `live_scaler.pkl`,
`live_ood_reference.pkl`, and `live_label_mapping.json`. The OOD reference is
fitted from the raw live training split. To use these artifacts in live mode,
set `XAI_IDS_LIVE_MODEL_PATH=saved_models/live_lightgbm_model.pkl` and restart
the dashboard. Replay/default mode continues to use the CICIoT2023 artifacts
when this setting is empty.

### Service security configuration

The FastAPI prediction, explanation, model-info, and global-importance routes
require the `X-API-Key` header. Set `XAI_IDS_API_KEY` in the service environment;
the key is never written to logs. Prediction and explanation requests are capped
at 16 KiB and rate-limited to 30 requests per minute by default. Adjust these
values with `XAI_IDS_MAX_REQUEST_BYTES`, `XAI_IDS_RATE_LIMIT_REQUESTS`, and
`XAI_IDS_RATE_LIMIT_WINDOW_SECONDS` when deploying behind a production gateway.

The Streamlit dashboard has no built-in login. Restrict it to trusted users
through network controls or an authenticated reverse proxy before using a
non-local bind address. The API continues to require its own key:

```bash
export XAI_IDS_API_KEY='set-this-in-a-secret-manager'
```

Use TLS, a reverse proxy with authentication, secret-manager-backed
environment variables, and an external rate limiter for deployments reachable
outside a trusted local network. The built-in API limiter is process-local and
is defense in depth, not a replacement for gateway controls.

### API load testing

Load testing is kept out of the runtime image. Install the dev-only dependency
with `./venv/bin/pip install -r requirements-loadtest.txt`, then run staged
Locust tests using real ToN-IoT test rows:

```bash
XAI_IDS_API_KEY="$XAI_IDS_API_KEY" ./venv/bin/locust -f loadtest_locust.py \
	--headless --host https://localhost:8443/api --users 50 --spawn-rate 2 \
	--run-time 60s --tags predict --csv /tmp/xai_predict

XAI_IDS_API_KEY="$XAI_IDS_API_KEY" ./venv/bin/locust -f loadtest_locust.py \
	--headless --host https://localhost:8443/api --users 50 --spawn-rate 2 \
	--run-time 60s --tags explain --csv /tmp/xai_explain
```

For capacity measurements, temporarily raise the API limiter through Compose
environment substitution. Restore the default after testing; the default
30-request/minute limiter is intentionally expected to return HTTP 429 under
sustained load. Local Caddy certificates must be trusted by the load-test
process, or replaced with a real certificate for non-local testing.

### Container deployment

The API and unauthenticated dashboard can be built and started with Docker Compose:

```bash
cp .env.example .env
# Replace the values in .env with secret-manager-provided values.
docker compose up --build
```

The dashboard container is reachable through the HTTPS proxy without a
dashboard login. Configure network access controls or place an authenticated
gateway in front of it before exposing it beyond a trusted network. The API
still requires `XAI_IDS_API_KEY`.

The image does not contain trained artifacts. The `saved_models/` directory is
mounted read-only into the API and dashboard containers, and startup refuses to
load when required model, scaler, or OOD artifacts are absent or fail the
committed SHA-256 manifest in `artifacts/model_checksums.json`. A fresh clone
must either obtain the exact trusted artifacts separately and verify them with
`./venv/bin/python scripts/verify_artifacts.py`, or rebuild them from the
official CICIoT2023 dataset using
`./venv/bin/python train.py --dataset ciciot2023 --max-rows-per-file 5000`.
Training writes new checksums to the manifest; review and commit that manifest
only when the new artifacts are intentionally released. The current manifest
expects these hashes for the existing artifact set:

| Artifact | Expected SHA-256 |
| --- | --- |
| `lightgbm_model.pkl` | `a7863f43d219a4c103c71b893009f1b9f09dd09e6213f0f8f3f0528ef10d2564` |
| `scaler.pkl` | `8243547e315e1de4452472649ec86763f09a96b583e885e8013e23c9c56d133d` |
| `live_ood_reference.pkl` | `3eaf48c7d894e21ef4af5445e39f52ed4e8c2f0d3b330f039d7f962a14713156` |

The `requirements-lock.txt` file pins the Python environment used by CI and
constrains the service image install. The large raw datasets, training
checkpoints, test artifacts, and unrelated models are excluded by
`.dockerignore`. Caddy is the only host-exposed
service: use `https://localhost:8443`, with `/api/*` routed to FastAPI and all
other paths routed to Streamlit. The API and dashboard ports are internal
Compose-only ports.

The dashboard container receives `NET_RAW` only, drops all other capabilities,
uses a read-only root filesystem, and gets writable temporary runtime
directories via `tmpfs`. Dashboard alert history, audit files, and structured
logs are stored in the persistent `dashboard_data` volume. The API container
has no packet-capture capability.
The mounted model directory is read-only. The Docker option does not grant
`NET_ADMIN`.

For host-based capture, `deploy/xai-ids-dashboard.service` is a template, not
installed automatically. Create a dedicated non-root `xaiids` account, install
the project under `/opt/xai-ids`, prepare its writable runtime directories,
review `/etc/xai-ids/dashboard.env` permissions, then install and enable the
unit through your system administrator's normal change process. The service
uses `AmbientCapabilities=CAP_NET_RAW CAP_NET_ADMIN`, a bounded capability
set, `NoNewPrivileges`, and a strict filesystem policy. Do not grant capture
capabilities to shared `/usr/bin/python3` or the project virtualenv interpreter.
The legacy `scripts/revoke_capture.sh` helper remains available to remove
capabilities previously assigned to an interpreter; it only prints removal
commands and never changes capabilities itself. Inspect those commands with an
administrator before using them. Do not retain `CAP_NET_RAW` or
`CAP_NET_ADMIN` on shared system Python.

For local development, Caddy uses `tls internal` and creates a self-signed
certificate from its local CA. Use `curl -k` for a smoke test, or install Caddy's
generated root certificate into your development trust store:

```bash
curl -k https://localhost:8443/api/health
```

For a real deployment, set `XAI_IDS_DOMAIN` to a DNS name pointing to the host,
remove `tls internal` from `Caddyfile`, and expose ports 80 and 443 as needed.
Caddy will then obtain and renew a Let's Encrypt certificate automatically. Do
not use `tls internal` for public clients unless its root CA is distributed and
trusted by those clients.

Kafka and Elasticsearch are not included in the default Compose file because the
current API/dashboard deployment does not require either service to start. They
remain optional integrations and should be provisioned separately when needed.

`.env` is gitignored and secrets are passed to application containers only at
runtime; they are not copied into the image or Caddy configuration. This
single-machine approach is appropriate for the portfolio deployment. A future
cloud deployment should replace `.env` with the provider's secrets manager or
container secret facility.

## Outputs

- `saved_models/lightgbm_model.pkl` and `saved_models/scaler.pkl`
- `artifacts/feature_schema.json` and `artifacts/label_mapping.json`
- `results/dataset_validation.json`, `results/metrics.json`, and `results/training_results.json`
- `results/class_distribution.png`
- `reports/classification_report.txt` and `reports/confusion_matrix.png`
- `reports/shap/` and `reports/lime/`

The schema records feature order, class IDs, invalid training-value counts, imputation policy, scaling policy, and constant features. Inference uses this same order and fitted preprocessing object.

## Reproducibility and limitations

The random state is `42`. Configuration lives in `config.py`, including row caps, split ratios, LightGBM parameters, and XAI sample size. The current unified schema maps CICIoT2023's 39 source columns into the project's 78-feature interface; unmapped slots are explicitly zero-filled. The full CICIoT2023 source is about 8.3 GB and was not run automatically because it can require substantial RAM and time. Metrics in generated artifacts are from the actual run, never placeholders.

## RUNBOOK

### Start and stop

- For dashboard-only/demo use, run `./scripts/run_dashboard.sh`; it starts
  without a login and binds locally by default. The API can be started
  separately with `./venv/bin/uvicorn dashboard.api:app --host 127.0.0.1 --port 8000`.
- For live capture, use the reviewed systemd unit or Docker Compose deployment
  described above; do not add capabilities to the shared Python interpreter.
- Stop a foreground dashboard/API with `Ctrl+C`; stop the service using
  `systemctl stop xai-ids-dashboard.service`, or stop Compose with
  `docker compose down`.

### Demo-ready check

1. Confirm the monitor interface and demo-host IP list are correct. Live-mode
   defaults keep Demo hosts only, public-endpoint dropping, and the OOD guard
   enabled.
2. Capture a production-settings baseline with
   `./venv/bin/python calibrate_benign.py --minutes 5 --interface <interface>`.
   It must capture packets without a fatal error. Zero flows are reported
   explicitly and do not establish model false-positive behavior.
3. Capture a separate stress baseline with the `--stress` flag and at least
   50 flows. It disables public-endpoint dropping and demo-host-only filtering
   only for that process; it must produce zero shown ML attack and rule alerts.
4. Set `XAI_IDS_BENIGN_CALIBRATION_REPORT` to the production report and, if
   needed, `XAI_IDS_BENIGN_STRESS_REPORT` to a stress report. Run
   `./scripts/demo_ready.sh`; the stress report must be no older than 24 hours
   by default. The gate requires both reports and does not loosen live defaults.
5. Real attack detection validation needs an isolated second test laptop and a
   user-configured capture capability; do not run scans against public or
   third-party systems.

### Dashboard access

The dashboard has no built-in authentication. Keep the default local launcher
bound to localhost unless a trusted network boundary or authenticated reverse
proxy controls access. Docker's dashboard is reachable through its HTTPS proxy
without a login; do not publish it to an untrusted network. API authentication
is unchanged and still uses `XAI_IDS_API_KEY`.

### Capture permissions

Use the non-root systemd unit or the NET_RAW-only Docker setup. The systemd unit
is provided but not installed; inspect and adapt its account and paths before
installation. Docker runs with a read-only filesystem, drops all capabilities
except `NET_RAW` for the dashboard, and mounts model artifacts read-only.
Neither option is enabled automatically by the launcher.

### Troubleshooting

- **Missing or mismatched artifact:** restore the trusted model/scaler/OOD files
  or rebuild them from the official training data; verify checksums before
  starting.
- **Live mode refuses to start:** read the displayed configuration validation
  errors, correct the environment values/IPs/CIDRs/ranges, then restart
  manually when appropriate.
- **Capture permission denied:** use the reviewed systemd or Docker option;
  `scripts/revoke_capture.sh` is for removing a legacy interpreter capability.
- **Capture stalled warning:** confirm the selected interface and that packets
  are expected. Filtered or quiet traffic may legitimately leave the packet
  timer stale.
- **No ML alert:** check the withheld-flow and diagnostics counters. OOD,
  confidence, semantic, host, and address safeguards intentionally withhold
  flows rather than converting them into alerts.
- **No benign calibration report:** calibration needs capture permission and
  an idle monitor laptop; a report cannot be inferred from offline datasets.
  A production report with zero flows only confirms packets were captured. The
  separate 50-flow stress measurement assesses the ML/OOD/semantic path; its
  temporary filter overrides are measurement-only and must not be used for
  normal live capture.

## Known limitations and viva notes

- CICIoT2023 training traffic and real laptop traffic have a substantial
  lab-to-live domain shift. The OOD guard and semantic checks fail closed, but
  they cannot make an out-of-distribution classifier reliable.
- Rule alerts report **evidence strength**, not probability or model
  confidence: observed rule count divided by its unchanged threshold, with
  counts per second and the detection window. Bands are Weak below 2x,
  Moderate from 2x to below 5x, Strong from 5x through 20x, and Very strong
  above 20x. Rule-alert severity is Review for Weak/Moderate, High for Strong,
  and Critical for Very strong evidence only when a second rule from the same
  sender corroborates it within 60 seconds. A rule alert never recommends
  automatic blocking.
- ARP-sweep evidence names the scanned capture-allowlist range and the
  protected monitor separately. Port-scan evidence names the protected target
  and a sample of probed ports. Rule alerts include protocol and packet-time
  evidence, MITRE ATT&CK references (T1018 for remote system discovery and
  T1046 for network service discovery), and an advisory next step. These are
  contextual mappings, not proof of intent.
- Rule alerts from one sender IP (or the same ARP sender MAC) within five
  minutes share a correlation ID across browser sessions and are grouped into
  one live reconnaissance incident card; individual events remain separate in
  alert storage and exports. Repeated near-duplicate events are
  presented with first/last-seen times and a repeat count. Correlation and
  presentation do not change rule detection thresholds.
- Wi-Fi capture visibility depends on the adapter, access point, monitor mode,
  and whether traffic is addressed to the monitor. A normal client interface
  does not see every other station's unicast traffic.
- ML detections are intended to be reliable only on in-distribution data.
  Rule-based host-discovery/scan alerts are heuristics and require separate
  validation on the actual network.
- BPF drops occur in the capture backend/kernel before Scapy receives packets;
  the dashboard cannot report an exact kernel-level BPF drop count.
- The committed model checksum manifest identifies the expected binary
  artifacts, but those large artifacts are intentionally not tracked. Fresh
  clones need trusted artifact distribution or a local training run.
For a Tailscale demo between physically separate networks, set
`CAPTURE_INTERFACE=tailscale0` explicitly. Tailscale uses a point-to-point,
`/32` `NOARP` interface, so first-up-interface auto-detection can select the
wrong NIC. The equivalent `MONITOR_IP`, `ATTACKER_IPS`, `DEMO_HOSTS`, and
`CAPTURE_ALLOWLIST` aliases are supported for a profile; an empty allowlist is
auto-detected for the selected interface.

ARP is unavailable on `tailscale0` and other `NOARP` interfaces. The dashboard
logs this limitation at startup and skips ARP-based detections rather than
silently reporting no evidence. IP-layer demonstrations remain valid:
port scans, ICMP/TCP/UDP host discovery, flood/DDoS-style traffic, and
brute-force traffic against a real service port. ARP spoofing and ARP-based
sweeps are not valid over Tailscale.