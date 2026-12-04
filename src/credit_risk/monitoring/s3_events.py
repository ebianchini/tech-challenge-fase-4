"""Optional transport for the same sanitized JSONL events using the workload IAM role."""

import os
from collections.abc import Iterator

from credit_risk.monitoring.events import EVENT_ID, EVENT_LIMIT, decode_event


class S3Events:
    def __init__(self, client, bucket: str, prefix: str):
        self.client = client
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/"

    @classmethod
    def from_environment(cls):
        bucket = os.getenv("CREDIT_RISK_EVENTS_S3_BUCKET")
        if not bucket:
            return None
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "s3",
            config=Config(
                connect_timeout=3,
                read_timeout=10,
                retries={"mode": "standard", "total_max_attempts": 3},
            ),
        )
        return cls(client, bucket, os.getenv("CREDIT_RISK_EVENTS_S3_PREFIX", "credit-risk/batch"))

    def publish(self, event_id: str, payload: bytes) -> None:
        decode_event(payload, event_id)
        self.client.put_object(
            Bucket=self.bucket,
            Key=f"{self.prefix}{event_id}.jsonl",
            Body=payload,
            ContentType="application/x-ndjson",
        )

    def list_events(self) -> Iterator[str]:
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix
        )
        for page in pages:
            for obj in page.get("Contents", []):
                name = obj["Key"].removeprefix(self.prefix)
                if name.endswith(".jsonl") and EVENT_ID.fullmatch(name[:-6]):
                    yield name[:-6]

    def read(self, event_id: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket, Key=f"{self.prefix}{event_id}.jsonl")
        with response["Body"] as body:
            return body.read(EVENT_LIMIT + 1)
