import asyncio

import boto3
from moto import mock_aws

from serve.adapters.aws_scaler import AwsScaler


def test_set_replicas_changes_the_group_and_ready_counts_healthy_in_service_instances():
    with mock_aws():
        asg = boto3.client("autoscaling")
        asg.create_launch_configuration(
            LaunchConfigurationName="lc", ImageId="ami-12345678", InstanceType="g6.xlarge"
        )
        asg.create_auto_scaling_group(
            AutoScalingGroupName="llm-short", LaunchConfigurationName="lc",
            MinSize=0, MaxSize=4, DesiredCapacity=0, AvailabilityZones=["us-east-1a"],
        )  # fmt: skip
        scaler = AwsScaler({"llm-short": "llm-short"}, client=asg)

        async def go():
            before = await scaler.ready_replicas("llm-short")
            await scaler.set_replicas("llm-short", 2)
            return before, await scaler.ready_replicas("llm-short")

        assert asyncio.run(go()) == (0, 2)
