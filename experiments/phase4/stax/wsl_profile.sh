set -e
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd ~/erprof
cp /mnt/c/Users/maxde/AppData/Local/Temp/claude/s/426765805619/scratchpad/prof_target.py .
test -x ~/erprof/.venv/bin/python || { uv venv -q --python 3.13 ~/erprof/.venv && uv pip install -q --python ~/erprof/.venv/bin/python pylance pyarrow numpy scipy; }
PY=~/erprof/.venv/bin/python
echo "python: $PY"
pkill -x stax-server 2>/dev/null || true
nohup stax-server > ~/erprof/server.log 2>&1 &
sleep 3
stax status || true
stax record -- "$PY" -X perf_jit prof_target.py
echo "=== threads"; stax threads -n 10
echo "=== top self"; stax top -n 30 --sort self
echo "=== top total"; stax top -n 30 --sort total
echo "=== flame"; stax flame -d 14 --threshold-pct 2
stax save ~/erprof/dblp-scholar.stax 2>&1 | tail -1 || true
pkill -x stax-server || true
