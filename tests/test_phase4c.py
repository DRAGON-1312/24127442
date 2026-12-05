"""Sections 4.8-4.10 contract tests.

No full experiment runs here and the real holdout features are never read.
Every write goes to a temporary directory.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ['OPENBLAS_CORETYPE'] = 'Cooperlake'
from src import tabular as t  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402


class Diagnostics(unittest.TestCase):
    def test_invalid_category_rate_full_and_partial_blocks(self):
        # Column 0 numeric; columns 1-3 a full one-hot block; columns 4-5 a block that lost columns.
        mapping = [None, ('a', 'E1'), ('a', 'E1'), ('a', 'E1'), ('b', 'E1'), ('b', 'E1')]
        real = np.array([[.1, 1, 0, 0, 1, 0], [.2, 0, 1, 0, 0, 1], [.3, 0, 0, 1, 1, 0]])
        synthetic = np.array([[.5, 1, 0, 0, 1, 0],       # valid
                              [.5, .5, .5, 0, 1, 0],     # fractional: single and block
                              [.5, 1, 1, 0, 0, 1],       # single valid, block 'a' impossible
                              [.5, 0, 1, 0, 0, 0]])      # all-zero partial block 'b' unseen
        table = t.invalid_category_rate(real, synthetic, mapping).set_index('attribute')
        self.assertEqual(table.loc['a', ['rate_single', 'rate_block', 'rate_any']].tolist(), [.25, .5, .5])
        self.assertEqual(table.loc['b', ['rate_single', 'rate_block']].tolist(), [0, .25])
        self.assertEqual(table.loc['all', ['rate_single', 'rate_block', 'rate_any']].tolist(), [.25, .75, .75])
        self.assertEqual(table.loc['b', 'n_cols_retained'], 2)
        # The same all-zero partial block is valid when a real row has it.
        with_zero = np.vstack([real, [.4, 0, 1, 0, 0, 0]])
        self.assertEqual(t.invalid_category_rate(with_zero, synthetic[3:], mapping).set_index('attribute')
                         .loc['b', 'rate_block'], 0)

    def test_not_applicable_without_categorical_columns(self):
        table = t.invalid_category_rate(np.ones((2, 1)), np.ones((2, 1)), [None])
        self.assertEqual(table.attribute.tolist(), ['not applicable'])


class Bootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.truth = rng.integers(0, 2, 300)
        proba = np.round(np.clip(self.truth * .3 + rng.random(300) * .7, 0, 1), 2)  # ties
        other = rng.random(300)
        self.models = {'primary': ((proba > .5).astype(int), proba), 'copy': ((proba > .5).astype(int), proba),
                       'other': ((other > .5).astype(int), other)}

    def test_point_estimates_determinism_and_pairing(self):
        first = t.bootstrap_holdout(self.truth, self.models, B=200)
        second = t.bootstrap_holdout(self.truth, self.models, B=200)
        pd.testing.assert_frame_equal(first, second)
        table = first.set_index(['target', 'metric'])
        for role, (prediction, probability) in self.models.items():
            self.assertAlmostEqual(table.loc[(role, 'f1_macro'), 'estimate'],
                                   f1_score(self.truth, prediction, average='macro'), places=12)
            self.assertAlmostEqual(table.loc[(role, 'roc_auc'), 'estimate'],
                                   roc_auc_score(self.truth, probability), places=12)
        paired = first.loc[first.target.eq('diff:copy-primary')]
        self.assertTrue((paired[['estimate', 'ci_low', 'ci_high']] == 0).all().all())
        self.assertTrue((first.n_undefined == 0).all())

    def test_resampled_interval_matches_direct_resampling(self):
        table = t.bootstrap_holdout(self.truth, self.models, B=50).set_index(['target', 'metric'])
        rng = np.random.default_rng(42)
        prediction, probability = self.models['primary']
        scores = []
        for _ in range(50):
            index = rng.integers(0, 300, 300)
            scores.append((f1_score(self.truth[index], prediction[index], average='macro', zero_division=0),
                           roc_auc_score(self.truth[index], probability[index])))
        low = np.percentile(scores, 2.5, axis=0)
        self.assertAlmostEqual(table.loc[('primary', 'f1_macro'), 'ci_low'], low[0], places=12)
        self.assertAlmostEqual(table.loc[('primary', 'roc_auc'), 'ci_low'], low[1], places=12)

    def test_undefined_resamples_are_counted(self):
        truth = np.array([0, 0, 0, 1])
        table = t.bootstrap_holdout(truth, {'primary': (truth, truth.astype(float))}, B=200)
        self.assertGreater(table.n_undefined.iloc[0], 0)
        self.assertTrue(np.isfinite(table[['estimate', 'ci_low', 'ci_high']]).all().all())


def cv_table(means, invalid=()):
    rows = []
    for variant, mean in zip(t.config.PHASE4C_VARIANTS, means):
        for fold in range(1, 6):
            bad = variant in invalid and fold == 3
            rows.append({'variant': variant, 'fold': fold, 'f1_macro': np.nan if bad else mean,
                         'status': 'invalid' if bad else 'valid', 'reason': 'ValueError: x' if bad else ''})
    return pd.DataFrame(rows)


class SelectionRule(unittest.TestCase):
    def test_simplest_within_tolerance(self):
        table, chosen = t.select_imbalance(cv_table([.796, .799, .800, .8009, .70]))
        self.assertEqual(chosen, 'None')
        self.assertEqual(table.query('selected').candidate.tolist(), ['None'])
        _, chosen = t.select_imbalance(cv_table([.79, .794, .796, .80, .70]))
        self.assertEqual(chosen, 'RUS')

    def test_invalid_candidate_excluded_and_default_failure_stops(self):
        table, chosen = t.select_imbalance(cv_table([.70, .90, .80, .80, .80], invalid=('class_weight',)))
        self.assertEqual(chosen, 'RUS')
        self.assertTrue(table.set_index('candidate').loc['class_weight', 'reason'])
        with self.assertRaises(t.SafetyContractViolation):
            t.select_imbalance(cv_table([.8] * 5, invalid=('None',)))

    def test_smoke_never_selects(self):
        table, _ = t.select_imbalance(cv_table([.8] * 5), fast=True)
        self.assertFalse(table.selected.any() or table.accepted.any())


class Pipelines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame, folds = t.load_development()
        ids = t.make_sample_ids(frame, folds)
        cls.frame, cls.folds = frame.loc[ids], folds.loc[ids]
        X = cls.frame.drop(columns=t.config.CREDIT_TARGET)
        _, cls.train, cls.validation = next(t.iter_manifest_folds(X, cls.folds))
        cls.labels = cls.frame.loc[cls.train.index, t.config.CREDIT_TARGET]

    def test_order_and_sampler_position(self):
        for variant in t.config.PHASE4C_VARIANTS:
            names = [n for n, _ in t.phase4c_pipeline(t.config.PHASE4C_FINAL_SPEC, variant).steps]
            self.assertEqual(names[:5], ['features', 'correlation', 'imputer', 'preprocess', 'reduction'])
            self.assertEqual(names[-1], 'classifier')
            self.assertEqual('sampler' in names, variant in ('RUS', 'SMOTE', 'ADASYN'))
            if 'sampler' in names:
                self.assertEqual(names[-2], 'sampler')
        weighted = t.phase4c_pipeline(t.config.PHASE4C_FINAL_SPEC, 'class_weight')
        self.assertEqual(weighted.named_steps['classifier'].class_weight, 'balanced')
        self.assertIsNone(weighted.named_steps['reduction'].get_params().get('class_weight'))

    def test_none_equals_section_4_7_pipeline(self):
        a = t.candidate_predictions(t.selection_pipeline('rfe', .5), self.train, self.labels, self.validation)
        b = t.candidate_predictions(t.phase4c_pipeline(t.config.PHASE4C_FINAL_SPEC), self.train, self.labels,
                                    self.validation)
        np.testing.assert_array_equal(a[1], b[1])

    def test_validation_rows_are_never_resampled(self):
        for variant in ('RUS', 'SMOTE'):
            unit = t.phase4c_cv_unit(self.frame, self.train, self.validation, t.config.PHASE4C_FINAL_SPEC, variant, 1)
            self.assertEqual(unit['predictions'].row_id.tolist(), self.validation.index.tolist())
            row = unit['cv'].iloc[0]
            self.assertEqual(row.n0_after_sampler, row.n1_after_sampler)
            self.assertEqual(len(unit['diagnostics']) > 0, variant == 'SMOTE')
            t.validate_phase4c_unit(unit, self.frame, self.validation, variant, 1)
        tampered = {k: v.copy() for k, v in unit.items()}
        tampered['predictions'] = tampered['predictions'].iloc[1:]
        with self.assertRaises(t.SafetyContractViolation):
            t.validate_phase4c_unit(tampered, self.frame, self.validation, 'SMOTE', 1)

    def test_configuration_file_round_trip_and_tampering(self):
        for winner, means in (('None', [.8] * 5), ('SMOTE', [.7, .7, .7, .8, .7])):
            cv = cv_table(means)
            imbalance = {'tabular_imbalance_cv.csv': cv, 'tabular_imbalance_selection.csv': t.select_imbalance(cv)[0]}
            table = t.final_config_table(imbalance, False)
            self.assertEqual(table.columns.tolist(), t.config.PHASE4C_SCHEMAS['tabular_final_config.csv'])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'tabular_final_config.csv'
                t.write_csv(path, table)
                saved = t.selection_read_csv(path)
            self.assertEqual(t.encoding_scientific_digest(saved), t.encoding_scientific_digest(table))
            self.assertEqual(t.pipeline_spec_from_config(saved), (t.config.PHASE4C_FINAL_SPEC, winner))
        changed = saved.copy()
        changed.loc[changed.step.eq('imputer'), 'option'] = 'median'
        with self.assertRaises(t.SafetyContractViolation):
            t.pipeline_spec_from_config(changed)

    def test_ablation_rows_marked_same_as_a0(self):
        same = {row[0] for row in t.ablation_rows(t.config.PHASE4C_FINAL_SPEC, 'None') if row[5]}
        self.assertEqual(same, {'A2', 'A3', 'A4', 'A7'})
        same = {row[0] for row in t.ablation_rows(t.config.PHASE4C_FINAL_SPEC, 'SMOTE') if row[5]}
        self.assertEqual(same, {'A2', 'A3', 'A4'})
        baseline = t.ablation_rows(t.config.PHASE4C_FINAL_SPEC, 'SMOTE')[-1]
        self.assertEqual((baseline[0], baseline[4], baseline[3]['feature_set'], baseline[3]['selector'],
                          baseline[3]['imputer']), ('AB', 'None', 'F0', 'none', 'median'))


class Gates(unittest.TestCase):
    def test_upstream_choice_gate(self):
        with mock.patch.dict(t.config.PHASE4C_UPSTREAM, {'selector': 'rfe-75'}):
            with self.assertRaises(t.SafetyContractViolation):
                t.phase4c_gate(True)

    def test_full_gate_requires_valid_upstream_evidence(self):
        with mock.patch.object(t, '_PHASE4C_GATE_PASSED', set()), \
                mock.patch.object(t, 'verify_selection', side_effect=FileNotFoundError('completion.json')):
            with self.assertRaisesRegex(t.SafetyContractViolation, 'Upstream gate'):
                t.phase4c_gate(False)

    def test_stages_run_in_order(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(t, 'phase4c_base', lambda fast, stage: Path(folder) / stage):
            for stage in ('final', 'ablation'):
                with self.assertRaisesRegex(t.SafetyContractViolation, 'Stage gate'):
                    t.phase4c_stage(stage, True)

    def test_smoke_never_reads_holdout_features(self):
        read = pd.read_csv
        seen = []
        def record(path, *args, **kwargs):
            seen.append(Path(str(path)).name)
            return read(path, *args, **kwargs)
        with mock.patch.object(t.pd, 'read_csv', record):
            train, _, test, _ = t.holdout_load(True)
        self.assertNotIn('credit_holdout.csv', seen)
        self.assertNotIn('credit_split.csv', seen)
        self.assertEqual(len(train) + len(test), 2000)


class FullModeLoading(unittest.TestCase):
    """The real-mode loading path on a synthetic stand-in file, never the holdout."""

    def test_load_and_predict(self):
        frame, _ = t.load_development()
        fake = frame.iloc[:300].copy()
        fake.index = pd.Index(fake.index + 1_000_000, name='row_id')
        columns = ['person_age', 'person_income', 'person_home_ownership', 'person_emp_length', 'loan_intent',
                   'loan_grade', 'loan_amnt', 'loan_int_rate', 'loan_status', 'loan_percent_income',
                   'cb_person_default_on_file', 'cb_person_cred_hist_length']
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'full').mkdir()
            fake[columns].to_csv(root / 'full/credit_holdout.csv')
            pd.DataFrame({'row_id': fake.index, 'split': 'holdout'}).to_csv(root / 'credit_split.csv', index=False)
            digest = t.canonical_text_sha256(root / 'full/credit_holdout.csv')
            with mock.patch.object(t.config, 'PROCESSED_DIR', root),                     mock.patch.dict(t.config.PHASE4_PHASE2_CANONICAL_HASHES,
                                    {'data/processed/full/credit_holdout.csv': digest}),                     mock.patch.object(t.config, 'PHASE4C_FOREST_TREES', 5):
                train, labels, test, truth = t.holdout_load(False)
                self.assertEqual(list(train), list(test))
                self.assertEqual((len(train), len(test)), (len(frame), 300))
                predictions, failures = t.holdout_predictions(train.iloc[:1500], labels.iloc[:1500], test, truth,
                                                              'class_weight')
                self.assertEqual(failures, {})
                self.assertEqual(predictions.role.drop_duplicates().tolist(), t.holdout_roles('class_weight'))
                self.assertEqual(len(predictions), 8 * 300)
                self.assertEqual(t.holdout_model('random_forest', 'class_weight')
                                 .named_steps['classifier'].class_weight, 'balanced')
            with mock.patch.object(t.config, 'PROCESSED_DIR', root):
                with self.assertRaisesRegex(t.SafetyContractViolation, 'Holdout integrity'):
                    t.holdout_integrity()


class HoldoutState(unittest.TestCase):
    """The one-evaluation contract, with models and data replaced by fixtures."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        self.base, self.results = root / 'holdout', root / 'results'
        self.results.mkdir()
        ids = list(range(100, 140))
        truth = pd.Series([0] * 30 + [1] * 10, index=pd.Index(ids, name='row_id'))
        self.loads = 0
        self.identity = {'v': 1}

        def load(fast):
            self.loads += 1
            return None, None, pd.DataFrame(index=truth.index), truth

        def predictions(train, labels, test, y, variant, log=None):
            rng = np.random.default_rng(0)
            parts = []
            for role in t.holdout_roles(variant):
                proba = np.zeros(len(y)) if role == 'dummy' else rng.random(len(y))
                parts.append(pd.DataFrame({'row_id': y.index, 'role': role, 'y_true': y.to_numpy(),
                                           'y_pred': (proba > .5).astype(int), 'proba': proba}))
            return pd.concat(parts, ignore_index=True), {}

        patches = [mock.patch.object(t, 'phase4c_gate', lambda fast: None),
                   mock.patch.object(t, 'holdout_frozen', lambda fast: (None, 'None')),
                   mock.patch.object(t, 'holdout_identity', lambda *a: dict(self.identity)),
                   mock.patch.object(t, 'phase4c_base', lambda fast, stage: self.base),
                   mock.patch.object(t, 'holdout_load', load),
                   mock.patch.object(t, 'holdout_integrity', lambda: None),
                   mock.patch.object(t, 'holdout_predictions', predictions),
                   mock.patch.object(t, 'holdout_expected_ids', lambda fast: ids),
                   mock.patch.object(t.config, 'RESULTS_DIR', self.results),
                   mock.patch.object(t.config, 'PHASE4C_HOLDOUT_COUNTS', (30, 10)),
                   mock.patch.object(t.config, 'PHASE4C_BOOTSTRAP_B', 50)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_evaluated_once_then_reused(self):
        first = t.run_holdout(False)
        self.assertTrue(first['completion']['evaluated_now'])
        dummy = first['tabular_holdout.csv'].set_index('role').loc['dummy']
        self.assertAlmostEqual(dummy.f1_macro, .75 / 1.75)
        second = t.run_holdout(False)
        self.assertFalse(second['completion']['evaluated_now'])
        self.assertEqual(self.loads, 1)
        t.verify_holdout(False)
        self.assertEqual(self.loads, 1)

    def test_lost_or_mismatched_predictions_stop(self):
        t.run_holdout(False)
        self.identity = {'v': 2}
        with self.assertRaisesRegex(t.SafetyContractViolation, 'explicit approval'):
            t.run_holdout(False)
        self.identity = {'v': 1}
        (self.base / 'predictions.csv').unlink()
        (self.base / 'predictions.meta.json').unlink()
        # Saved official results are only presented; without them the ledger forces a stop.
        self.assertEqual(t.run_holdout(False)['completion']['status'], 'presented_official_only')
        for path in self.results.glob('*.csv'):
            path.unlink()
        with self.assertRaisesRegex(t.SafetyContractViolation, 'explicit approval'):
            t.run_holdout(False)
        self.assertEqual(self.loads, 1)
        again = t.run_holdout(False, 'predictions deleted by accident')
        self.assertEqual((self.loads, again['completion']['ledger_entries']), (2, 2))

    def test_official_results_without_predictions_are_only_presented(self):
        t.run_holdout(False)
        import shutil
        shutil.rmtree(self.base)
        result = t.run_holdout(False)
        self.assertEqual(result['completion']['status'], 'presented_official_only')
        self.assertEqual(self.loads, 1)

    def test_no_first_evaluation_in_isolated_copy(self):
        with mock.patch.object(t.config, 'ROOT', Path('x/isolated_reproduction/1')):
            with self.assertRaisesRegex(t.SafetyContractViolation, 'isolated copy'):
                t.run_holdout(False)
        self.assertEqual(self.loads, 0)

    def test_notebook_entry_point_never_evaluates_first(self):
        with self.assertRaisesRegex(t.SafetyContractViolation, 'has not been evaluated'):
            t.ensure_holdout(False)
        self.assertEqual(self.loads, 0)

    def test_wrong_dummy_stops(self):
        predictions, _ = t.holdout_predictions(None, None, None, pd.Series([0, 0, 0, 1], index=[1, 2, 3, 4]), 'None')
        predictions.loc[predictions.role.eq('dummy'), 'y_pred'] = 1
        with self.assertRaisesRegex(t.SafetyContractViolation, 'Dummy'):
            t.holdout_tables(predictions, 'None')


if __name__ == '__main__':
    unittest.main()
