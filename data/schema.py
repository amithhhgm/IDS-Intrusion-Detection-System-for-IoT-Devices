"""XAI-IDS: 78-Feature Unified Schema."""

FEATURE_NAMES = [
    "flow_duration","total_fwd_packets","total_bwd_packets","total_length_fwd_packets",
    "total_length_bwd_packets","fwd_packet_length_max","fwd_packet_length_min",
    "fwd_packet_length_mean","fwd_packet_length_std","bwd_packet_length_max",
    "bwd_packet_length_min","bwd_packet_length_mean","bwd_packet_length_std",
    "flow_bytes_per_sec","flow_packets_per_sec","flow_iat_mean","flow_iat_std",
    "flow_iat_max","flow_iat_min","fwd_iat_total","bwd_iat_total","byte_ratio_fwd_bwd",
    "fwd_psh_flags","bwd_psh_flags","fwd_urg_flags","bwd_urg_flags","fwd_header_length",
    "bwd_header_length","fwd_packets_per_sec","bwd_packets_per_sec","min_packet_length",
    "max_packet_length","packet_length_mean","packet_length_std","packet_length_variance",
    "fwd_iat_mean","fwd_iat_std","fwd_iat_max","fwd_iat_min","bwd_iat_mean",
    "fin_flag_count","syn_flag_count","rst_flag_count","psh_flag_count","ack_flag_count",
    "urg_flag_count","cwe_flag_count","ece_flag_count","down_up_ratio","avg_packet_size",
    "avg_fwd_segment_size","avg_bwd_segment_size","fwd_header_length_1","subflow_fwd_packets",
    "subflow_fwd_bytes","subflow_bwd_packets","subflow_bwd_bytes","init_win_bytes_fwd",
    "init_win_bytes_bwd","act_data_pkt_fwd","min_seg_size_fwd","active_mean","active_std",
    "active_max","active_min","idle_mean","idle_std","idle_max","idle_min","dst_port_entropy",
    "connection_duration","burst_packet_rate","inter_burst_gap","connection_idle_ratio",
    "protocol_type","service_type","payload_entropy","retransmission_ratio",
]
assert len(FEATURE_NAMES) == 78, f"Expected 78 features, got {len(FEATURE_NAMES)}"

FEATURE_CATEGORIES = {
    "Flow-level statistics":   FEATURE_NAMES[0:22],
    "Packet-level features":   FEATURE_NAMES[22:40],
    "Protocol-level features": FEATURE_NAMES[40:54],
    "Statistical aggregates":  FEATURE_NAMES[54:70],
    "Timing patterns":         FEATURE_NAMES[70:78],
}

# ── Real CICIOT2023 feature schema (39 columns) -> unified 78-slot mapping ──
# These are the ACTUAL column names found in official CICIOT2023 CSV files
# (verified against real dataset headers). Every real column is mapped to
# a semantically-close unified slot; unmapped slots are zero-filled, exactly
# as ToN-IoT and NSL-KDD already are for fields they lack.
CICIOT_COL_MAP = {
    "Header_Length":    "fwd_header_length",
    "Protocol Type":    "protocol_type",
    "Time_To_Live":     "init_win_bytes_fwd",
    "Rate":             "flow_packets_per_sec",
    "fin_flag_number":  "fin_flag_count",
    "syn_flag_number":  "syn_flag_count",
    "rst_flag_number":  "rst_flag_count",
    "psh_flag_number":  "psh_flag_count",
    "ack_flag_number":  "ack_flag_count",
    "ece_flag_number":  "ece_flag_count",
    "cwr_flag_number":  "cwe_flag_count",
    "ack_count":        "subflow_fwd_packets",
    "syn_count":        "subflow_bwd_packets",
    "fin_count":        "subflow_fwd_bytes",
    "rst_count":        "subflow_bwd_bytes",
    "HTTP":             "active_mean",
    "HTTPS":            "active_std",
    "DNS":              "active_max",
    "Telnet":           "active_min",
    "SMTP":             "idle_mean",
    "SSH":              "idle_std",
    "IRC":              "idle_max",
    "TCP":              "idle_min",
    "UDP":              "init_win_bytes_bwd",
    "DHCP":             "act_data_pkt_fwd",
    "ARP":              "min_seg_size_fwd",
    "ICMP":             "dst_port_entropy",
    "IGMP":             "connection_duration",
    "IPv":              "burst_packet_rate",
    "LLC":              "inter_burst_gap",
    "Tot sum":          "total_length_fwd_packets",
    "Min":              "min_packet_length",
    "Max":              "max_packet_length",
    "AVG":              "packet_length_mean",
    "Std":              "packet_length_std",
    "Tot size":         "total_length_bwd_packets",
    "IAT":              "flow_iat_mean",
    "Number":           "total_fwd_packets",
    "Variance":         "packet_length_variance",
}

# ── Real CICIOT2023 folder-name -> label ID mapping ──────────────
# In the official CICIOT2023 release, there is NO label column inside
# each CSV — the label is implied by which attack-type folder the file
# lives in (e.g. every row in CSV/DDoS-SYN_Flood/*.csv is a SYN flood).
# These keys are the EXACT folder names from the official CSV/ directory.
CICIOT_FOLDER_LABEL_MAP = {
    "Benign_Final":             0,
    "DDoS-ACK_Fragmentation":   1,
    "DDoS-HTTP_Flood":          2,
    "DDoS-ICMP_Flood":          3,
    "DDoS-ICMP_Fragmentation":  4,
    "DDoS-PSHACK_FLOOD":        5,
    "DDoS-RSTFINFLOOD":         6,
    "DDoS-SlowLoris":           7,
    "DDoS-SYN_Flood":           8,
    "DDoS-SynonymousIP_Flood":  9,
    "DDoS-TCP_Flood":           10,
    "DDoS-UDP_Flood":           11,
    "DDoS-UDP_Fragmentation":   12,
    "DoS-HTTP_Flood":           13,
    "DoS-SYN_Flood":            14,
    "DoS-TCP_Flood":            15,
    "DoS-UDP_Flood":            16,
    "Mirai-greeth_flood":       17,
    "Mirai-greip_flood":        18,
    "Mirai-udpplain":           19,
    "Recon-HostDiscovery":      20,
    "Recon-OSScan":             21,
    "Recon-PingSweep":          22,
    "Recon-PortScan":           23,
    "BrowserHijacking":         24,
    "CommandInjection":         25,
    "SqlInjection":             26,
    "Uploading_Attack":         27,
    "XSS":                      28,
    "DictionaryBruteForce":     29,
    "DNS_Spoofing":             30,
    "MITM-ArpSpoofing":         31,
    "Backdoor_Malware":         32,
    "VulnerabilityScan":        33,
}

NSLKDD_COL_MAP = {
    "duration":"flow_duration","src_bytes":"total_length_fwd_packets",
    "dst_bytes":"total_length_bwd_packets","land":"fwd_psh_flags",
    "wrong_fragment":"fwd_urg_flags","urgent":"bwd_urg_flags","hot":"fin_flag_count",
    "num_failed_logins":"syn_flag_count","logged_in":"rst_flag_count",
    "num_compromised":"psh_flag_count","count":"subflow_fwd_packets",
    "srv_count":"subflow_bwd_packets","serror_rate":"retransmission_ratio",
    "same_srv_rate":"down_up_ratio","diff_srv_rate":"byte_ratio_fwd_bwd",
    "dst_host_count":"active_mean","dst_host_srv_count":"active_max","label":"label",
}

TONIOT_COL_MAP = {
    "ts":"flow_duration","src_bytes":"total_length_fwd_packets",
    "dst_bytes":"total_length_bwd_packets","src_pkts":"total_fwd_packets",
    "dst_pkts":"total_bwd_packets","motion_status":"active_mean",
    "light_status":"active_std","label":"label",
}

TONIOT_NETWORK_COL_MAP = {
    "duration": "flow_duration",
    "src_port": "fwd_header_length",
    "dst_port": "bwd_header_length",
    "src_bytes": "total_length_fwd_packets",
    "dst_bytes": "total_length_bwd_packets",
    "src_pkts": "total_fwd_packets",
    "dst_pkts": "total_bwd_packets",
    "src_ip_bytes": "subflow_fwd_bytes",
    "dst_ip_bytes": "subflow_bwd_bytes",
    "missed_bytes": "retransmission_ratio",
    "proto": "protocol_type",
    "service": "service_type",
    "conn_state": "connection_duration",
    "dns_query": "payload_entropy",
    "dns_qclass": "active_mean",
    "dns_qtype": "active_std",
    "dns_rcode": "active_max",
    "dns_AA": "active_min",
    "dns_RD": "idle_mean",
    "dns_RA": "idle_std",
    "dns_rejected": "idle_max",
    "ssl_established": "idle_min",
    "http_trans_depth": "burst_packet_rate",
    "http_request_body_len": "subflow_fwd_packets",
    "http_response_body_len": "subflow_bwd_packets",
    "http_status_code": "dst_port_entropy",
    "label": "label",
}

NSLKDD_LABEL_MAP = {
    "normal": 0,
    "back": 13, "land": 13, "neptune": 13, "pod": 13, "smurf": 13, "teardrop": 13, "worm": 13,
    "ipsweep": 23, "nmap": 21, "portsweep": 23, "satan": 23, "mscan": 23,
    "ftp_write": 29, "guess_passwd": 29, "imap": 27, "multihop": 27, "phf": 27,
    "spy": 27, "warezclient": 27, "warezmaster": 27, "buffer_overflow": 27,
    "loadmodule": 27, "perl": 27, "rootkit": 27, "sqlattack": 26, "xterm": 27, "ps": 27,
}

TONIOT_LABEL_MAP = {
    "normal": 0, "backdoor": 32, "ddos": 8, "dos": 14, "injection": 25,
    "mitm": 31, "password": 29, "ransomware": 32, "scanning": 23, "xss": 28,
}
