#!/usr/bin/env python3
"""Run YASAKANI's CLI with SO_REUSEADDR enabled on Linux.

YASAKANI sets `allow_reuse_address = False` for Windows safety.  On Linux the
same setting makes an immediate stop/start fail with EADDRINUSE while accepted
connections sit in TIME_WAIT.  This wrapper changes only the socket option; the
engine, model and arguments are untouched.
"""
from __future__ import annotations

import sys

from yasakani import server

server.SingleServer.allow_reuse_address = True

from yasakani.cli import main  # noqa: E402

raise SystemExit(main())
