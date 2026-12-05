import os
os.environ['OPENBLAS_CORETYPE']='Cooperlake'
import unittest, tempfile, shutil, json
from pathlib import Path
from unittest import mock
from src import tabular as t

class ReviewCorrections(unittest.TestCase):
    def test_archive_with_active_lock(self):
        with tempfile.TemporaryDirectory(dir=t.config.PROCESSED_DIR/'fast') as folder:
            root=Path(folder); base=root/'encoding';base.mkdir()
            t.write_json(base/'completion.json',{'identity':{'historical':True}})
            (base/'original-payload').write_bytes(b'preserve')
            with mock.patch.object(t.config,'PROCESSED_DIR',root), t.selection_writer(base):
                t.preserve_outdated_section(base,{'current':True})
            archives=list((root/'evidence_archive').glob('*'))
            self.assertEqual(len(archives),1)
            self.assertEqual((archives[0]/'original-payload').read_bytes(),b'preserve')
            self.assertEqual((base/'original-payload').read_bytes(),b'preserve')

    def test_fingerprint_scope(self):
        source=Path(t.__file__).read_text(encoding='utf-8')
        for section in ('4.6','4.7'):
            initial=t.section_implementation(section)
            self.assertEqual(initial,t.section_implementation(section,source+'\ndef future_section48():\n    return 123\n'))
            self.assertNotEqual(initial,t.section_implementation(section,source.replace('def numeric_columns(X):','def numeric_columns(X):\n    unused_dependency_probe=1')))
            with mock.patch.object(t.config,'SEED',43): self.assertNotEqual(initial,t.section_implementation(section))
        self.assertEqual(t.section_implementation('4.6'),t.section_implementation('4.6',source.replace('def selection_figures(', 'def unrelated_selection_figures(')))

    def test_core_and_csv(self):
        with mock.patch.dict(os.environ,{},clear=False):
            os.environ.pop('OPENBLAS_CORETYPE',None); a=t.actual_numerical_profile()
            os.environ['OPENBLAS_CORETYPE']='Cooperlake';self.assertEqual(a,t.actual_numerical_profile())
        with mock.patch.object(t,'blas_runtime',return_value={'libraries':[{'core':'Haswell','threads':1}]}):
            with self.assertRaises(t.SafetyContractViolation): t.actual_numerical_profile()
        import io
        x=t.encoding_read_csv(t.config.RESULTS_DIR/'tabular_encoding_diagnostics.csv')
        y=t.pd.read_csv(io.StringIO(x.to_csv(index=False)),float_precision='round_trip')
        self.assertEqual(t.encoding_scientific_digest(x),t.encoding_scientific_digest(y))
        z=x.copy(); z.loc[0,'value']='tampered'
        self.assertNotEqual(t.encoding_scientific_digest(x),t.encoding_scientific_digest(z))
        self.assertNotEqual(t.encoding_scientific_digest(x),t.encoding_scientific_digest(x.drop(columns='value')))
        cv=t.encoding_read_csv(t.config.RESULTS_DIR/'tabular_encoding_cv.csv')
        self.assertEqual(t.encoding_scientific_digest(cv),t.encoding_scientific_digest(cv.assign(compute_seconds=123.)))
        self.assertNotEqual(t.encoding_scientific_digest(cv),t.encoding_scientific_digest(cv.assign(convergence_warnings=123)))
        bad=cv.copy();bad.loc[0,'f1_macro']='invalid'
        with self.assertRaises(ValueError): t.encoding_scientific_digest(bad)
        cv.loc[cv.candidate.eq('F1-E3'),['status','reason','f1_macro']]=['invalid','eligible failure',t.np.nan]
        result=t.select_encoding(cv,False)
        self.assertTrue(t.pd.isna(result.set_index('candidate').at['F1-E3','mean_f1']))
        with self.assertRaises(t.SafetyContractViolation): t.select_encoding(cv.iloc[:-1],False)


    def test_isolated_cold_warm_recovery(self):
        original=t.config.PROCESSED_DIR
        with tempfile.TemporaryDirectory(dir=original/'fast') as folder:
            target=Path(folder)
            (target/'full').mkdir()
            for name in ('credit_development.csv','credit_development.csv.meta.json'):
                shutil.copyfile(original/'full'/name,target/'full'/name)
            for name in ('credit_cv_folds.csv','credit_split.csv'): shutil.copyfile(original/name,target/name)
            shutil.copytree(original/'fast/phase4/scaling/population',target/'fast/phase4/scaling/population')
            protected={p:t.sha256_file(p) for p in t.config.RESULTS_DIR.glob('*.csv')}
            with mock.patch.object(t.config,'PROCESSED_DIR',target):
                cold=t.ensure_encoding(True)
                warm=t.run_encoding_review(True)
                self.assertEqual(sum(a['cache_hit'] for a in warm['completion']['attempts']),43)
                t.verify_encoding_results(True)
                result=t.ensure_selection(True)
                self.assertFalse(result['selection'].selected.any())
                self.assertTrue((target/'fast/phase4/selection/completion.json').is_file())
                t.verify_selection(True)
                item=t.encoding_unit_plan(*t.encoding_context(True)[:2],t.encoding_context(True)[3])[0][0]
                base=target/'fast/phase4/encoding'
                packet=base/'units'/t.fingerprint(item)/'predictions.csv'
                packet.write_bytes(packet.read_bytes()+b'corrupt')
                with self.assertRaises(t.SafetyContractViolation): t.verify_encoding_results(True)
                recovered=t.run_encoding_review(True)
                self.assertEqual(sum(a['cache_hit'] for a in recovered['completion']['attempts']),42)
                self.assertTrue(json.loads((base/'completion.json').read_text())['seconds']>0)
            self.assertTrue(all(t.sha256_file(p)==h for p,h in protected.items()))

if __name__=='__main__': unittest.main(verbosity=2)
