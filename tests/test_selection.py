"""Section 4.7 contract tests; full scientific execution is never invoked."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ['OPENBLAS_CORETYPE'] = 'Cooperlake'
from src import tabular as t


class SelectionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.folds = t.load_development()
        cls.small = cls.frame.iloc[:200]
        cls.X = cls.small.drop(columns=t.config.CREDIT_TARGET)
        cls.y = cls.small[t.config.CREDIT_TARGET]
        paths=list(t.config.RESULTS_DIR.glob('tabular_*.csv'))+list((t.config.PROCESSED_DIR/'full/phase4/encoding').rglob('*'))
        cls.protected={p:t.sha256_file(p) for p in paths if p.is_file()}
        import shutil
        original=t.config.PROCESSED_DIR
        cls.fixture=tempfile.TemporaryDirectory(dir=original/'fast')
        target=Path(cls.fixture.name); (target/'full').mkdir()
        for name in ('credit_development.csv','credit_development.csv.meta.json'):
            shutil.copyfile(original/'full'/name,target/'full'/name)
        for name in ('credit_cv_folds.csv','credit_split.csv'): shutil.copyfile(original/name,target/name)
        shutil.copytree(original/'fast/phase4/scaling/population',target/'fast/phase4/scaling/population')
        cls.patch=mock.patch.object(t.config,'PROCESSED_DIR',target);cls.patch.start()
        t.ensure_encoding(True)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop();cls.fixture.cleanup()


    def rejects(self, action, error=t.SafetyContractViolation):
        with self.assertRaises(error): action()

    def fixture_cv(self):
        return t.pd.DataFrame([dict(candidate=n,method=m,k=k,fold=f,f1_macro=.8,
            n_cols_classifier=20,role='comparison' if m=='pca' else 'candidate',status='valid',reason='')
            for n,m,k in t.SELECTION_GRID+t.PCA_GRID for f in range(1,6)])

    def test_grid_and_accounting(self):
        self.assertEqual(len(t.SELECTION_GRID),16)
        plan=t.selection_plan({})
        self.assertEqual(len(plan),122)
        self.assertEqual(sum(x['unit'].startswith('scores/') for x in plan),20)
        self.assertEqual(sum(x['unit'].startswith('cv/') for x in plan),100)
        self.assertEqual(sum(x['unit'].startswith('cv/pca-100/') for x in plan),5)
        self.assertTrue(all(k<1 for _,m,k in t.SELECTION_GRID if m!='none'))

    def test_exact_ties_and_ceil(self):
        X=t.EncodingFeatures('F1').fit_transform(self.X)
        columns=[c for c in (*t.config.CREDIT_NUMERIC,*t.config.CREDIT_CATEGORICAL,'intent_grade') if c in X]
        packet=tuple((c,1.) for c in columns)
        for k in (.25,.5,.75):
            model=t.AttributeSelector('mi',k,packet,tuple(X.index)).fit(X,self.y)
            self.assertEqual(model.selected_,columns[:int(t.np.ceil(k*len(columns)))])
        self.rejects(lambda:t.AttributeSelector('mi',.5,packet,tuple(reversed(X.index))).fit(X,self.y))

    def test_scoring_and_mapping(self):
        X=t.CorrelationFilter().fit_transform(t.EncodingFeatures('F1').fit_transform(self.X),self.y)
        for method in ('anova_chi2','mi','rf','gb'):
            model=t.AttributeSelector(method,.5).fit(X,self.y)
            self.assertEqual(model.scoring_preprocessing_.named_steps['imputer'].fit_ids_,X.index.tolist())
            self.assertEqual(len(model.scores_),len(X.columns))
            if method in ('rf','gb'): self.assertAlmostEqual(sum(model.scores_.values()),1.)
            if method=='anova_chi2':
                expected=t.chi2_contingency(t.pd.crosstab(X.loan_grade,self.y),correction=False)
                self.assertEqual(model.scores_['loan_grade'],expected[0]/len(X))
                self.assertEqual(model.expected_below_five_['loan_grade'],int((expected[3]<5).sum()))

    def test_dynamic_branches_and_interaction_without_parents(self):
        X=t.EncodingFeatures('F1').fit_transform(self.X)
        for cols in ([t.config.CREDIT_NUMERIC[0]],['loan_grade'],['intent_grade']):
            prep=t.scoring_preprocessing()
            values=prep.fit_transform(X[cols],self.y)
            names,parents=t.encoded_identity(prep.named_steps['preprocess'],X[cols])
            self.assertEqual(len(names),values.shape[1]); self.assertEqual(set(parents),set(cols))
        packet=tuple((c,100. if c=='intent_grade' else 0.) for c in X)
        # canonical order for the cached packet
        packet=tuple((c,dict(packet)[c]) for c in (*t.config.CREDIT_NUMERIC,*t.config.CREDIT_CATEGORICAL,'intent_grade'))
        model=t.AttributeSelector('rf',1/len(X.columns),packet,tuple(X.index)).fit(X,self.y)
        self.assertEqual(list(model.transform(X)),['intent_grade'])

    def test_rfe_pca_actual_dimensions(self):
        values=t.np.random.default_rng(42).normal(size=(80,7)); y=t.np.arange(80)%2
        for k in (.25,.5,.75,1.):
            count=int(t.np.ceil(k*7))
            r=t.CeilRFE(k).fit(values,y)
            self.assertEqual(r.transform(values).shape,(80,count)); self.assertEqual(r.support_.sum(),count)
            self.assertEqual(len(r.get_feature_names_out(list('abcdefg'))),count)
            self.assertEqual(t.CeilPCA(k).fit_transform(values).shape,(80,count))

    def test_unrounded_dynamic_simplicity_and_failures(self):
        cv=self.fixture_cv()
        boundary=cv.copy()
        boundary['f1_macro']=.005
        boundary.loc[boundary.candidate.eq('No Selection'),'f1_macro']=0.
        self.assertTrue(t.select_features(boundary).set_index('candidate').at['No Selection','accepted'])
        cv.loc[cv.candidate.eq('pca-25'),'f1_macro']=1.
        cv.loc[cv.candidate.eq('rf-75'),'n_cols_classifier']=3
        out=t.select_features(cv)
        self.assertEqual(out.loc[out.selected,'candidate'].tolist(),['rf-75'])
        cv.loc[cv.candidate.eq('rf-75'),'f1_macro']=.795
        # Direct difference is strictly > .005 for these float64 values.
        expected=['rf-75'] if (.8-.795)<=.005 else ['No Selection']
        self.assertEqual(t.select_features(cv).loc[lambda x:x.selected,'candidate'].tolist(),expected)
        cv.loc[cv.candidate.eq('rf-75'),'f1_macro']=t.np.nextafter(.795,1.)
        self.assertEqual(t.select_features(cv).loc[lambda x:x.selected,'candidate'].tolist(),['rf-75'])
        row=cv.index[cv.candidate.eq('rf-75')][0]
        cv.loc[row,['status','reason','f1_macro']]=['invalid','estimator fixture',t.np.nan]
        out=t.select_features(cv).set_index('candidate')
        self.assertTrue(t.pd.isna(out.at['rf-75','mean_f1']))
        self.assertFalse(t.select_features(cv,True).selected.any())
        self.assertFalse(t.select_features(cv,True).accepted.any())
        self.rejects(lambda:t.select_features(cv.iloc[:-1]))
        cv.loc[cv.candidate.eq('No Selection'),['status','reason','f1_macro']]=['invalid','default fixture',t.np.nan]
        self.rejects(lambda:t.select_features(cv))

    def test_fatal_failures_and_local_failure(self):
        train=self.X.iloc[:150]; validation=self.X.iloc[150:]
        for error in (MemoryError('OOM'),OSError('disk'),t.SafetyContractViolation('alignment')):
            with mock.patch.object(t.Pipeline,'fit',side_effect=error):
                self.rejects(lambda:t.selection_cv_unit(self.small,train,validation,'rfe',.5,'rfe-50',1),type(error))
        with mock.patch.object(t.Pipeline,'fit',side_effect=ValueError('local estimator')):
            result=t.selection_cv_unit(self.small,train,validation,'rfe',.5,'rfe-50',1)
            self.assertEqual(result['cv'].status.iloc[0],'invalid')
        with mock.patch.object(t.RandomForestClassifier,'fit',side_effect=ValueError('RF fixture')):
            result=t.selection_score_unit(train,self.y.loc[train.index],'rf',1)
            self.assertEqual(result['diagnostics'].kind.iloc[0],'candidate_failure')

    def test_no_selection_exact_pipeline_and_fold_local_fit(self):
        train=self.X.iloc[:150]; validation=self.X.iloc[150:]; y=self.y.loc[train.index]
        old=t.encoding_pipeline('F1-E1'); new=t.selection_pipeline('none',1.)
        a,ap=t.candidate_predictions(old,train,y,validation)
        b,bp=t.candidate_predictions(new,train,y,validation)
        self.assertTrue(t.np.array_equal(a,b)); self.assertTrue(t.np.array_equal(ap,bp))
        for pipeline in (old,new):
            for key in ('features','correlation','imputer'):
                self.assertEqual(pipeline.named_steps[key].fit_ids_,train.index.tolist())

    def test_writer_lock(self):
        with tempfile.TemporaryDirectory(dir=t.config.PROCESSED_DIR/'fast') as folder:
            with t.selection_writer(Path(folder)):
                self.rejects(lambda: t.selection_writer(Path(folder)).__enter__())
            with t.selection_writer(Path(folder)): pass

    def test_unit_dependency_corruption_and_missing_payload(self):
        with tempfile.TemporaryDirectory(dir=t.config.PROCESSED_DIR/'fast') as folder:
            base=Path(folder); item={'unit':'scores/mi/1','dependency':'fixed'}
            packet=t.selection_score_unit(self.X,self.y,'mi',1)
            t.encoding_unit_write(base,item,packet)
            self.assertIsNotNone(t.selection_unit_read(base,item))
            self.assertIsNone(t.selection_unit_read(base,dict(item,dependency='changed')))
            directory=base/'units'/t.fingerprint(item)
            meta=json.loads((directory/'meta.json').read_text())
            meta['identity']['dependency']='tampered'
            t.write_json(directory/'meta.json',meta)
            self.assertIsNone(t.selection_unit_read(base,item))
            t.encoding_unit_write(base,item,packet)
            (directory/'scores.csv').unlink()
            self.assertIsNone(t.selection_unit_read(base,item))

    def test_smoke_cache_recovery_and_read_only_verification(self):
        context=t.selection_context(True)
        with tempfile.TemporaryDirectory(dir=t.config.PROCESSED_DIR/'fast') as folder:
            with mock.patch.object(t,'selection_context',return_value=(*context[:2],Path(folder),*context[3:])):
                self.smoke_cache_recovery_and_read_only_verification(context)

    def smoke_cache_recovery_and_read_only_verification(self, context):
        frame,folds,_,_,_=context
        permitted={tuple(frame.index)} | {tuple(a.index) for _,a,_ in t.iter_manifest_folds(frame.drop(columns=t.config.CREDIT_TARGET),folds)}
        fit=t.NumericImputer.fit
        def guarded_fit(model,X,y=None):
            self.assertIn(tuple(X.index),permitted)
            return fit(model,X,y)
        read=t.pd.read_csv
        def guarded_read(path,*args,**kwargs):
            self.assertNotIn('holdout',str(path).lower())
            return read(path,*args,**kwargs)
        with mock.patch.object(t,'selection_score_unit',wraps=t.selection_score_unit) as scoring, \
             mock.patch.object(t.NumericImputer,'fit',guarded_fit), \
             mock.patch.object(t.pd,'read_csv',side_effect=guarded_read):
            first=t.run_selection(True)
        self.assertEqual(scoring.call_count,20)
        self.assertFalse(any(a['cache_hit'] for a in first['completion']['attempts']))
        self.assertEqual(first['completion']['population_rows'],2000)
        self.assertFalse(first['selection'].selected.any())
        warm=t.run_selection(True)
        self.assertTrue(all(a['cache_hit'] for a in warm['completion']['attempts']))
        base=t.selection_context(True)[2]
        attempt=next(a for a in warm['completion']['attempts'] if a['unit']=='cv/rfe-50/2')
        payload=base/'units'/attempt['key']/'predictions.csv'
        payload.write_bytes(payload.read_bytes()+b'corrupt')
        self.rejects(lambda:t.verify_selection(True))
        recovered=t.run_selection(True)
        self.assertEqual(sum(not a['cache_hit'] for a in recovered['completion']['attempts']),1)
        for name in t.SELECTION_SCHEMAS:
            self.assertEqual(t.encoding_scientific_digest(first[name]),t.encoding_scientific_digest(recovered[name]))
        # Any fit or write in the saved verifier is a test failure.
        with mock.patch.object(t.Pipeline,'fit',side_effect=AssertionError('refit')), \
             mock.patch.object(t.Pipeline,'fit_transform',side_effect=AssertionError('refit')), \
             mock.patch.object(t,'write_csv',side_effect=AssertionError('write')), \
             mock.patch.object(t,'write_json',side_effect=AssertionError('write')):
            t.verify_selection(True)
        self.assertTrue(all(t.sha256_file(p)==digest for p,digest in self.protected.items()))
        self.test_preservation()

    def test_preservation(self):
        self.assertTrue(all(t.sha256_file(p)==digest for p,digest in self.protected.items()))
        after=json.loads((t.config.ROOT/'book/02_preprocessing_tabular.ipynb').read_text(encoding='utf-8'))
        scientific_text=''.join(''.join(c['source']) for c in after['cells'] if c['cell_type']=='markdown')
        self.assertIn('0.7968645654436495', scientific_text)
        self.assertIn('0.8013495967976905', scientific_text)



if __name__=='__main__':
    unittest.main(verbosity=2)
