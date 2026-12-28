# Submodule structure

```text
scikitplot/levenshtein/
├── __init__.py
│   └── public facade; re-exports `_core.__all__` and `_dtw.__all__`
├── _core.py
│   ├── backend discovery and selection
│   ├── pure-Python Wagner-Fischer fallback
│   ├── distance/similarity metrics
│   ├── deterministic ranking
│   └── lazy Corpus scorer adapter
├── _dtw.py
│   └── distances for rows of numbers (dynamic time warping), with NumPy
├── meson.build
│   └── package install/build registration
└── tests/
    ├── test_levenshtein.py    focused runtime contract
    └── test__dtw.py           time warping against a slow recursion
```

Related but separately owned:

```text
scikitplot/cexternals/_editdistance/   bundled native implementation
scikitplot/corpus/                     optional retrieval consumer
```
