#!/bin/bash
# setup.sh: makes the examiner's environment. Needs uv (https://docs.astral.sh/uv/).
# Some checks run as programs of their own and look for .venv-vitals, .venv-soft, .venv-scene or .venv-pad. All of them
# work in this one environment, so those names are links to it; replace a link by a folder to give a check its own.
set -e; cd "$(dirname "$0")"
[ -d .venv ] || uv venv -q --python 3.12 .venv
# without this, Linux gets a torch that wants Nvidia's libraries
torch=(); [ "$(uname)" = Linux ] && torch=(--torch-backend cpu)
uv pip install -q --python .venv --no-deps "${torch[@]}" -r requirements.txt
for v in vitals soft scene pad; do [ -e ".venv-$v" ] || ln -s .venv ".venv-$v"; done
echo "ready: ./test.sh runs the tests"
