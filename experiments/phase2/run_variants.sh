for v in raw centered rotated; do AML_TRANS=data/medium/HI-Medium_Trans.csv PYTHONUTF8=1 uv run python -u real_index_recall.py 256 $v 2>&1 | grep -v -i warn | tail -8; done
