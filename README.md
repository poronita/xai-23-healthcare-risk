# Risk factors for a synthetic patient cohort

**Question:** Does the explanation recover the risk factors the data was built from?

## Result

![result](figure.png)

| feature | built_in_effect | permutation_importance |
|---|---|---|
| age | 1.0 | 0.0439 |
| smoker | 0.9 | 0.0437 |
| systolic_bp | 0.7 | 0.0198 |
| bmi | 0.4 | 0.0078 |
| shoe_size | 0.0 | 0.0004 |
| birth_month | 0.0 | -0.0002 |

Permutation importance recovers the order of the real effects and gives the two junk columns nothing.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Invented data, not medical evidence. Never use it for any health decision.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
