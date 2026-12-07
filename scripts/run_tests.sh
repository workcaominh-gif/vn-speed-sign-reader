#!/usr/bin/env bash
# The temporal rule and labels use the standard library only: this needs just pytest.
cd "$(dirname "$0")/.." && python3 -m pytest -q tests
