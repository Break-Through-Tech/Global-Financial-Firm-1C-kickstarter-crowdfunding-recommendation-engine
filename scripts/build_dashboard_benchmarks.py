"""Build public group medians from the conservative U.S. training membership."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.us_modeling import load_us_training_data
from utils.us_recommendation_research import MIN_GROUP_ROWS


def summarize(rows, keys):
    grouped = rows.groupby(keys).agg(n=('goal', 'size'), goal=('goal', 'median'),
                                     duration=('duration', 'median')).reset_index()
    return grouped[grouped.n >= MIN_GROUP_ROWS]


if __name__ == '__main__':
    import pandas as pd

    rows, _, _ = load_us_training_data(ROOT)
    groups = [summarize(rows, ['category']).assign(subcategory=''),
              summarize(rows, ['category', 'subcategory'])]
    pd.concat(groups).to_csv(ROOT / 'models/us_benchmarks_v1.csv', index=False)
