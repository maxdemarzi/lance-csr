export PATH=$HOME/.local/bin:$PATH
python3 -m pip -q install --user --retries 15 --default-timeout 90 "numpy<2" scipy networkx requests tqdm psutil pyyaml pandas dgl==2.1.0 2>&1 | tail -n 2
python3 -c "import torch;print('torch',torch.__version__)" 2>&1 | tail -n 1
python3 -c "import dgl;print('OK',dgl.__version__)" 2>&1 | tail -n 3