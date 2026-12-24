"""Divide the training and validation participants of each task into outer and inner groups, once, for every model.

scikit-learn breaks ties between equally sized groups differently on different processors, so the groups used in the
article are stored in study/dev_folds.json and this script is needed only for new tasks. Each task holds one string per
line of assignment, one character per window in the order of its evaluation bank: line 0 is the outer group that holds
the window out, and line 1+f is the inner group within outer training set f ("-" marks windows held out there).

usage: python scripts/make_folds.py CACHE BANKS OUT.json task [task ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_benchmarks import load_task

cache, banks, out = sys.argv[1:4]
result = {}
for task in sys.argv[4:]:
    d = load_task(task, cache, banks)
    keep = np.where(d["split"] != "test")[0]
    y, person = d["y"][keep], d["pid"][keep]
    n = len(np.unique(person)) if task == "bcic2a" else 5
    folds = np.full((1 + n, len(keep)), -1, np.int8)
    for f, (train, held) in enumerate(GroupKFold(n).split(keep, y, person)):
        folds[0, held] = f
        for j, (_, inner) in enumerate(GroupKFold(3).split(train, y[train], person[train])):
            folds[1 + f, train[inner]] = j
    assert all(len(np.unique(folds[0, person == p])) == 1 for p in np.unique(person))
    result[task] = ["".join("-" if v < 0 else str(v) for v in row) for row in folds]
    print(task, folds.shape)
Path(out).write_text(json.dumps(result, indent=0))
