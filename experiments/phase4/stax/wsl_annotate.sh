export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
nohup stax-server > ~/erprof/server2.log 2>&1 &
sleep 3
stax open ~/erprof/dblp-scholar.stax >/dev/null 2>&1 || stax open ~/erprof/dblp-scholar.stax
stax annotate 'lance.abi3.so+0xe79e97c' 2>&1 | head -60
echo "=== flame python thread"; stax flame --tid 300 -d 12 --threshold-pct 3 2>&1 | head -40
grep -c . /proc/cpuinfo >/dev/null; grep -o -w -m1 'f16c\|avx512f\|avx2\|avx512fp16' /proc/cpuinfo | sort -u | tr '\n' ' '; echo
pkill -x stax-server
