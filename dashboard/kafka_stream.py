"""
XAI-IDS: Kafka Streaming Pipeline
Real-time IoT traffic ingestion via Kafka producer/consumer.
Simulates production packet stream for Layer 1 (Multi-Dataset Ingestion).
"""

import json
import time
import logging
import numpy as np
from collections import deque
from typing import Optional, Callable
from pathlib import Path

logger = logging.getLogger(__name__)

KAFKA_TOPIC = "iot-network-traffic"
KAFKA_BOOTSTRAP = "localhost:9092"


class TrafficProducer:
    """
    Kafka producer simulating IoT device traffic.
    In production, this runs on IoT gateways / network taps.
    """

    def __init__(
        self,
        bootstrap_servers: str = KAFKA_BOOTSTRAP,
        topic: str = KAFKA_TOPIC,
    ):
        self.topic = topic
        self.bootstrap_servers = bootstrap_servers
        self.producer = None
        self._connect()

    def _connect(self):
        try:
            from kafka import KafkaProducer
            self.producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                retries=3,
            )
            logger.info(f"Connected to Kafka at {self.bootstrap_servers}")
        except Exception as e:
            logger.warning(
                f"Kafka unavailable ({e}). Falling back to in-memory queue "
                "for local development."
            )
            self.producer = None

    def send_packet(self, features: np.ndarray, metadata: dict):
        """Send a single packet window to the Kafka topic."""
        message = {
            "timestamp": time.time(),
            "features": features.tolist(),
            "metadata": metadata,
        }

        if self.producer is not None:
            self.producer.send(self.topic, value=message)
        else:
            # Fallback: write to local queue file
            _local_queue.append(message)

    def close(self):
        if self.producer is not None:
            self.producer.flush()
            self.producer.close()


# In-memory fallback queue (for local dev without Kafka)
_local_queue: deque = deque(maxlen=10000)


class TrafficConsumer:
    """
    Kafka consumer — assembles sliding window buffer from packet stream.
    Feeds windowed sequences to the detection engine (Layer 1 → Layer 3).
    """

    def __init__(
        self,
        bootstrap_servers: str = KAFKA_BOOTSTRAP,
        topic: str = KAFKA_TOPIC,
        window_size: int = 10,
        on_window_ready: Optional[Callable] = None,
    ):
        self.topic = topic
        self.window_size = window_size
        self.on_window_ready = on_window_ready
        self.buffer: deque = deque(maxlen=window_size)
        self.consumer = None
        self._connect(bootstrap_servers)

    def _connect(self, bootstrap_servers: str):
        try:
            from kafka import KafkaConsumer
            self.consumer = KafkaConsumer(
                self.topic,
                bootstrap_servers=bootstrap_servers,
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                auto_offset_reset="latest",
                consumer_timeout_ms=1000,
            )
            logger.info(f"Kafka consumer connected: {self.topic}")
        except Exception as e:
            logger.warning(f"Kafka consumer unavailable ({e}). Using local queue.")
            self.consumer = None

    def poll_local_queue(self):
        """Poll the in-memory fallback queue (no Kafka broker)."""
        while _local_queue:
            message = _local_queue.popleft()
            self._process_message(message)

    def _process_message(self, message: dict):
        """Add packet to sliding window; trigger callback when full."""
        features = np.array(message["features"], dtype=np.float32)
        self.buffer.append(features)

        if len(self.buffer) == self.window_size:
            window = np.array(self.buffer)  # (W, 78)
            if self.on_window_ready:
                self.on_window_ready(window, message.get("metadata", {}))

    def run(self, max_messages: Optional[int] = None):
        """Main consumer loop."""
        count = 0
        if self.consumer is not None:
            for message in self.consumer:
                self._process_message(message.value)
                count += 1
                if max_messages and count >= max_messages:
                    break
        else:
            self.poll_local_queue()

        logger.info(f"Consumer processed {count} messages")
