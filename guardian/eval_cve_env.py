#!/usr/bin/env python3
"""Halo-native multi-seed CVE evaluation entrypoint registering `guardian_cve`."""

import guardian.cve_env  # noqa: F401 — registers 'guardian_cve' environment factory
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
