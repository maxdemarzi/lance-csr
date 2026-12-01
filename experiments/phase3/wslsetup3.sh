export PATH=$HOME/.local/bin:$PATH
for p in "numpy<2" scipy networkx requests tqdm psutil pyyaml pandas; do
  for i in 1 2 3 4; do python3 -m pip install --user --retries 10 --default-timeout 90 "$p" >/dev/null 2>&1 && break; done
done
python3 -c "import dgl,torch;print('OK',dgl.__version__,torch.__version__)" 2>&1 | tail -n 3