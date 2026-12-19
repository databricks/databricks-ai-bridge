#!/usr/bin/env bash
# Build the connector wheel (from the package next to app/) and point requirements.txt's wheel line at it.
# To deploy the PyPI release instead, pin `databricks-anthropic[mcp]==<version>` in requirements.txt. deploy.sh
# still runs this script: the sed below then changes nothing and the wheel isn't used, but a failed build still
# stops the deploy.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
rm -rf "$here/wheels" && mkdir -p "$here/wheels"
uv build --quiet --wheel --out-dir "$here/wheels" "$here/.."
wheel="$(cd "$here/wheels" && ls databricks_anthropic-*.whl)"
sed -i.bak -E "s#^\./wheels/databricks_anthropic-.*\.whl\$#./wheels/${wheel}#" "$here/requirements.txt"
rm -f "$here/requirements.txt.bak"
echo "built wheels/${wheel}"
