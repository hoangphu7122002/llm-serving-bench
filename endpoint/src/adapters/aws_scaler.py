"""Scale pools running on AWS: one Auto Scaling Group of GPU instances (g6 / L4) per pool. Vendor: boto3.

`set_replicas` sets the group's desired capacity; `ready_replicas` counts instances that are InService and
Healthy (the launch + engine start-up is slower than that: the engine's /health stays the authority).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping


class AwsScaler:
    def __init__(self, groups: Mapping[str, str], client=None, **client_kwargs):
        """groups: pool -> Auto Scaling Group name."""
        if client is None:
            import boto3  # noqa: PLC0415

            client = boto3.client("autoscaling", **client_kwargs)
        self.groups, self.client = dict(groups), client

    async def set_replicas(self, pool: str, replicas: int) -> None:
        await asyncio.to_thread(
            self.client.set_desired_capacity,
            AutoScalingGroupName=self.groups[pool],
            DesiredCapacity=replicas,
            HonorCooldown=False,
        )

    async def ready_replicas(self, pool: str) -> int:
        r = await asyncio.to_thread(
            self.client.describe_auto_scaling_groups, AutoScalingGroupNames=[self.groups[pool]]
        )
        group = r["AutoScalingGroups"][0]
        return sum(
            1
            for i in group["Instances"]
            if i["LifecycleState"] == "InService" and i["HealthStatus"] == "Healthy"
        )
