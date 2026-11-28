#!/bin/zsh
cd -- "$(dirname -- "$0")" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    print 'ClipsFlow needs its Python 3.11 environment. Follow README.md to create .venv.'
    read '?Press Return to close.'
    exit 1
fi
./.venv/bin/python main.py
result=$?
if (( result != 0 )); then
    read '?Press Return to close.'
fi
exit "$result"
