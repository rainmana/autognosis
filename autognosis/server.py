"""Single-process MCP. No shell, model-supplied paths, or durable mutation."""

from functools import wraps
from threading import Lock

from mcp.server.fastmcp import FastMCP

from .lab import compare


def build(brain, budget):
    server = FastMCP("AUTOGNOSIS")
    lock = Lock()

    def tool(fn):
        @wraps(fn)
        def call(*a, **kw):
            nonlocal budget
            with lock:
                if budget <= 0:
                    raise ValueError("Session budget exhausted")
                budget -= 1
                return fn(*a, **kw)

        return server.tool()(call)

    def checked(prompt):
        if (
            not prompt.strip()
            or len(prompt) > 512
            or len(brain.tok.encode(prompt)) > 128
        ):
            raise ValueError("Expected 1 to 128 tokens within 512 characters")
        return prompt

    @tool
    def describe_model() -> dict:
        """List architecture, checkpoint fingerprint and remaining tool calls."""
        return {
            "layers": len(brain.layers),
            "channels": brain.width,
            "checkpoint": brain.identity,
            "remaining": budget,
        }

    @tool
    def observe_activations(prompts: list[str], columns: int = 8) -> list[dict]:
        """Measure high-RMS channels in each MLP on 1-8 prompts."""
        if not 1 <= len(prompts) <= 8:
            raise ValueError("Expected 1 to 8 prompts")
        return brain.scan([checked(p) for p in prompts], columns)

    @tool
    def inspect_state(prompt: str, layer: int, target: str) -> dict:
        """Read attention, weights, activations and target-logit sensitivity at one layer."""
        return brain.inspect(checked(prompt), layer, target)

    @tool
    def inspect_weights(
        layer: int, column: int, start: int = 0, count: int = 16
    ) -> list[float]:
        """Read a slice of one MLP down-projection column."""
        w = brain.weight(layer)
        if not (
            0 <= column < brain.width
            and 1 <= count <= 128
            and 0 <= start <= len(w) - count
        ):
            raise ValueError("Out of bounds")
        return w[start : start + count, column].float().tolist()

    @tool
    def test_edit(
        prompts: list[str],
        targets: list[str],
        layer: int,
        columns: list[int],
        factor: float,
    ) -> dict:
        """Score matched single-token probes before and during an edit. Factors 0, 0.5, 1 or 1.25. Automatic rollback."""
        if not 1 <= len(prompts) == len(targets) <= 16:
            raise ValueError("Provide 1 to 16 matched probes")
        probes = [(checked(p), t) for p, t in zip(prompts, targets)]
        baseline = brain.score(probes)
        with brain.branch([{"layer": layer, "columns": columns, "factor": factor}]):
            trial = brain.score(probes)
        return {
            "baseline": baseline,
            "trial": trial,
            "result": compare(baseline, trial, 42),
        }

    return server
