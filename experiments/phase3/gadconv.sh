export PATH=$HOME/.local/bin:$PATH
cd /mnt/c/Users/maxde/lance-csr/experiments/phase3
python3 gad_convert.py amazon tfinance 2>&1 | tail -n 8
