#!/usr/bin/env python3
"""Halo Environmental Async-GRPO launcher registering `guardian_cve` before starting Halo."""

import guardian.cve_env  # noqa: F401 — registers 'guardian_cve' environment factory
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
