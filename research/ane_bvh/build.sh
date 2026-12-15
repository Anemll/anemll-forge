#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
xcrun swiftc -O -swift-version 5 Runner.swift Scene.swift -framework CoreAI -o ane_bvh
