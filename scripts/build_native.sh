#!/usr/bin/env bash
set -euo pipefail

mojo build mojo/mojoserve_pkg/public_api.mojo --emit shared-lib -o mojoserve_native.so

