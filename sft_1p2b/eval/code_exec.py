"""Minimal sandboxed code runner for HumanEval / MBPP grading.

Runs a candidate program (solution + test harness) in a fresh subprocess with a wall-clock timeout and
memory/CPU rlimits, no inherited state, in a scratch cwd. Returns (passed, detail). A program "passes"
iff it exits 0 (all asserts held). This is deliberately conservative: any exception, assertion failure,
timeout, or crash => fail. Not a hardened jail -- run only trusted-ish model output on an isolated node.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap

_PREAMBLE = textwrap.dedent(
    """
    import resource, sys
    # cap address space (1 GiB) and CPU seconds to contain runaway solutions
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    except Exception:
        pass
    sys.setrecursionlimit(10000)
    """
)


def run_program(program: str, timeout: float = 10.0):
    """Execute `program` (a complete python script) in a subprocess. Returns (passed: bool, detail)."""
    src = _PREAMBLE + "\n" + program
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cand.py")
        with open(path, "w") as f:
            f.write(src)
        try:
            p = subprocess.run([sys.executable, path], cwd=d, capture_output=True,
                               timeout=timeout, text=True,
                               env={"PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1",
                                    "OMP_NUM_THREADS": "1", "PATH": os.environ.get("PATH", "")})
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:                          # spawn failure etc.
            return False, f"spawn-error: {e}"
        if p.returncode == 0:
            return True, "ok"
        return False, (p.stderr or p.stdout or "nonzero-exit").strip().splitlines()[-1][:200] \
            if (p.stderr or p.stdout) else "nonzero-exit"


def extract_code(text: str, entry_point: str | None = None) -> str:
    """Pull python source out of a chat model's response.

    Preference: the first ```python ...``` (or ```...```) fenced block. If no fence, use the whole text.
    If `entry_point` is given and a `def entry_point(` line exists, keep from the last such def onward if
    no fence was found (drops any leading prose)."""
    import re
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    if entry_point:
        idx = text.rfind(f"def {entry_point}(")
        if idx != -1:
            return text[idx:]
    return text
