import ast
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
import pytest
from auxiliary.predictions import create_model_pipeline, create_baseline_model, extract_route_features
from auxiliary.tables import paired_rmse_reduction
from auxiliary.plots import figure_paths

ROOT = Path(__file__).resolve().parents[1]

def test_notebook():
    nb = nbformat.read(ROOT / "project.ipynb", as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert not any(o.output_type == "error" for o in cell.outputs)

@pytest.mark.parametrize("algorithm", ["OLS", "Ridge", "Random Forest"])
def test_pipeline(algorithm):
    x = np.array([[1., 2.], [2., np.nan], [3., 4.], [4., 5.]])
    model = create_model_pipeline(algorithm).fit(x, [1., 2., 3., 4.])
    assert np.isfinite(model.predict(x)).all()

def test_baseline():
    model = create_baseline_model().fit([[0], [0]], [2, 4])
    assert model.predict([[0]])[0] == 3

def test_reduction():
    assert paired_rmse_reduction(pd.Series([2.]), pd.Series([1.])).iloc[0] == 50

def test_figures():
    assert len(figure_paths()) == 6
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in figure_paths())

def test_invalid_route():
    route = pd.DataFrame({"elapsed_time": [0., .1], "s": [0., 0.], "smoothed_turning_rate": [0., 0.]})
    assert extract_route_features(route) is None
