#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Build the image from the repository root:  build/build.sh [tag]      (default tag: inkling-2-mini-5090)
# The base image (~36 GB) is pulled by digest on first use. Needs think_nudge/ at the repository root.
set -euo pipefail
TAG=${1:-inkling-2-mini-5090}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$ROOT/build/Dockerfile" ] && [ -d "$ROOT/think_nudge" ] || { echo "run from a checkout with build/ and think_nudge/"; exit 2; }
docker build -f "$ROOT/build/Dockerfile" -t "$TAG" "$ROOT"
echo "built $TAG"
