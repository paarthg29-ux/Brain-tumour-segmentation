"""5-fold patient-level cross-validation split of all 369 patients -> cv_folds.json (list of 5 patient lists).

python cv_split.py
Stratified jointly by grade (HGG/LGG, archive name_mapping.csv) and ET presence (cache/index.json vol_cc ET > 0), seed 42.
"""
import json
import pandas as pd
from sklearn.model_selection import StratifiedKFold

nm = pd.read_csv('archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/name_mapping.csv').set_index('BraTS_2020_subject_ID')
idx = json.load(open('cache/index.json'))
ids = sorted(idx)
grade, et = [nm.Grade[p] for p in ids], [idx[p]['vol_cc'][2] > 0 for p in ids]
strata = [f'{g}_{"ET" if e else "noET"}' for g, e in zip(grade, et)]
print('strata:', pd.Series(strata).value_counts().to_dict())
folds = [[ids[i] for i in test] for _, test in StratifiedKFold(5, shuffle=True, random_state=42).split(ids, strata)]
assert sorted(sum(folds, [])) == ids and len(ids) == 369
json.dump(folds, open('cv_folds.json', 'w'), indent=1)
g, e = dict(zip(ids, grade)), dict(zip(ids, et))
for k, f in enumerate(folds):
    print(f'fold {k}: n {len(f)}, LGG {sum(g[p] == "LGG" for p in f)}, ET-absent {sum(not e[p] for p in f)}')
print('wrote cv_folds.json')
