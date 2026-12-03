"""Real-data checks skip only when the required local artifacts are absent."""
import os
from pathlib import Path
import unittest

from utils.us_modeling import EXPECTED_TRAIN_ROWS, load_us_training_data

ROOT = Path(os.environ.get('US_MODELING_INTEGRATION_ROOT', Path(__file__).resolve().parents[1]))
REQUIRED = [ROOT / 'data/Processed-Data/us_only' / filename for filename in
            ['DSI_kickstarterscrape_dataset_cleaned.csv', 'train_project_ids.csv']]


class USModelingIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(all(path.is_file() for path in REQUIRED),
                         'official processed U.S. data unavailable; integration test skipped')
    def test_official_training_membership_and_binary_labels(self):
        X, y, project_ids = load_us_training_data(ROOT)
        self.assertEqual(len(X), EXPECTED_TRAIN_ROWS)
        self.assertEqual(project_ids.nunique(), EXPECTED_TRAIN_ROWS)
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertEqual(len(X), len(y))
        self.assertNotIn('status', X.columns)
        self.assertNotIn('target', X.columns)

    @unittest.skipUnless(all(path.is_file() for path in REQUIRED), 'official training data unavailable')
    def test_published_benchmark_groups(self):
        import pandas as pd
        from utils.us_recommendation_research import MIN_GROUP_ROWS
        rows, _, _ = load_us_training_data(ROOT)
        published = pd.read_csv(Path(__file__).resolve().parents[1] / 'models/us_benchmarks_v1.csv',
                                keep_default_na=False)
        for keys in [['category'], ['category', 'subcategory']]:
            baseline = published[published.subcategory.eq('') == (len(keys) == 1)]
            expected = rows.groupby(keys).agg(n=('goal', 'size'), goal=('goal', 'median'),
                                               duration=('duration', 'median'))
            pd.testing.assert_frame_equal(baseline.set_index(keys)[['n', 'goal', 'duration']].sort_index(),
                                          expected[expected.n >= MIN_GROUP_ROWS].sort_index())
