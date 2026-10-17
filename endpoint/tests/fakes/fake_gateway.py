class FakeGateway:
    """A gateway client that answers from a script: status per call, or 200 echoing the model."""

    def __init__(self, script=None):
        self.script = list(script or [])  # statuses used in order; then 200
        self.calls = []

    async def call(self, department, path, body):
        self.calls.append((department, path, dict(body)))
        status = self.script.pop(0) if self.script else 200
        if status == 200:
            return 200, b'{"choices": [{"message": {"content": "ok"}}]}'
        return status, b'{"error": {"message": "nope"}}'
