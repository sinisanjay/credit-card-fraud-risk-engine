#utils.py

"saving files, loading datasets, logging, common utilities"

import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# File handling
def save_file(df, file_dir, filename):
    Path(file_dir).mkdir(parents=True, exist_ok=True)
    filepath = Path(file_dir) / filename
    df.to_csv(filepath, index=False)

def load_file(filepath):
    """Load a saved model from disk."""
    return pd.load_csv(filepath)

def save_model(model, models_dir, filename):
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    filepath = Path(models_dir) / filename 
    joblib.dump(model, filepath)

def load_model(filepath):
    """Load a saved model from disk."""
    return joblib.load(filepath)

# Visualization
def save_plot(filename: str, visuals_dir: str = "visuals"):
    """
    Save the currently active matplotlib figure.

    Parameters
    ----------
    filename : str
        Name of output file.
    visuals_dir : str
        Directory where visualizations are stored.

    Example
    -------
    save_plot("roc_curve.png")
    """

    Path(visuals_dir).mkdir(parents=True, exist_ok=True)

    filepath = Path(visuals_dir) / filename

    plt.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved: {filepath}")