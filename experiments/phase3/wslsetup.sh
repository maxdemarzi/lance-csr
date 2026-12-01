set -e
curl -sS https://bootstrap.pypa.io/pip/3.9/get-pip.py -o /tmp/get-pip.py
python3 /tmp/get-pip.py --user -q 2>&1 | tail -2
export PATH=$HOME/.local/bin:$PATH
python3 -m pip -q install --user torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip -q install --user "numpy<2" scipy dgl==2.2.1 -f https://data.dgl.ai/wheels/torch-2.2/repo.html
python3 -c "import dgl,torch;print('OK',dgl.__version__,torch.__version__)"