#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT
xcrun swiftc -O -swift-version 5 Scene.swift test_scene.swift -o "$tmpdir/test_scene"
"$tmpdir/test_scene"
