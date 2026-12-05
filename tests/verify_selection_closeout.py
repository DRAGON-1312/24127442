"""Read-only independent Section 4.7 closeout audit; writes only audit outputs."""
import os
os.environ['OPENBLAS_CORETYPE'] = 'Cooperlake'
from pathlib import Path
import hashlib
import json
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import tabular as t

ROOT = t.config.ROOT
BASE = ROOT/'data/processed/full/phase4/selection'
OUT = ROOT/'data/processed/fast/phase4/selection_closeout'
OUT.mkdir(parents=True, exist_ok=True)

def check(condition, message):
    if not condition: raise AssertionError(message)

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path): return t.pd.read_csv(path, float_precision='round_trip', keep_default_na=False, na_values=[''])
def save(name, frame): t.write_csv(OUT/name, frame)

protected = [p for p in (ROOT/'data/processed/full/phase4').rglob('*') if p.is_file()]
protected += list((ROOT/'results').glob('*.csv'))
inventory = {str(p.relative_to(ROOT)):digest(p) for p in protected}
before = OUT/'preservation_before.json'
if before.exists(): check(json.loads(before.read_text()) == inventory, 'Protected artifact changed since closeout started')
else: t.write_json(before, inventory)

# The existing verifier is an additional check; calculations below do not call
# its selection or assembly helpers.
t.verify_selection(False)
manifest=json.loads((BASE/'completion.json').read_text())
frame, folds=t.load_development()
units={}
for attempt in manifest['attempts']:
    directory=BASE/'units'/attempt['key']
    meta=json.loads((directory/'meta.json').read_text())
    check(meta['status']=='complete' and t.fingerprint(meta['identity'])==attempt['key'], 'Unit identity')
    packet={}
    for name,info in meta['files'].items():
        path=directory/(name+'.csv')
        check(digest(path)==info['sha256'],'Payload checksum')
        table=read(path)
        check(table.columns.tolist()==info['columns'] and len(table)==info['rows'],'Schema and count')
        packet[name]=table
    check(attempt['unit'] not in units,'Duplicate unit')
    units[attempt['unit']]=packet
check(len(units)==122 and all(not a['cache_hit'] for a in manifest['attempts']), 'Full unit count/cold run')
log=(BASE/'progress.log').read_text()
for name in units:
    check(log.count(' '+name+'\n')==1 and log.count(' '+name+' cache_hit=False\n')==1, 'Log START/DONE accounting')

official={name:read(ROOT/'results'/t.selection_filename(name)) for name in t.SELECTION_SCHEMAS}
for name,table in official.items():
    info=manifest['results'][name]
    check(digest(ROOT/'results'/t.selection_filename(name))==info['official_sha256'], 'Official checksum')
    check(digest(BASE/'results'/t.selection_filename(name))==info['sha256'], 'Cached export checksum')
    check(table.columns.tolist()==t.SELECTION_SCHEMAS[name], 'Official schema')
cv=official['cv']; scores=official['scores']
check(cv.status.eq('valid').all() and len(cv)==100 and len(scores)==240,'All valid outcomes / scoring count')
comparisons=[]
for name,method,k in t.SELECTION_GRID+t.PCA_GRID:
    rows=cv.loc[cv.candidate.eq(name)].sort_values('fold')
    check(rows.fold.tolist()==list(range(1,6)), 'All five required folds')
    values=rows.f1_macro.to_numpy(dtype=t.np.float64)
    comparisons.append(dict(candidate=name,method=method,k=k,mean_f1=float(t.np.sum(values,dtype=t.np.float64)/5),
        std_f1=float(t.np.sqrt(t.np.sum((values-values.mean())**2,dtype=t.np.float64)/4)),
        mean_n_cols=float(t.np.sum(rows.n_cols_classifier.to_numpy(dtype=t.np.float64))/5),
        dimensions=','.join(str(int(v)) for v in rows.n_cols_classifier),
        n_attributes=','.join(str(int(v)) for v in rows.n_attributes_selected),role=rows.role.iloc[0]))
summary=t.pd.DataFrame(comparisons)
candidates=summary.loc[summary.role.eq('candidate')].copy()
maximum=float(candidates.mean_f1.max()); cutoff=float(maximum-.005)
candidates['gap']=maximum-candidates.mean_f1
candidates['qualifies']=candidates.gap.le(.005)
order={'none':0,'anova_chi2':1,'mi':2,'rf':3,'gb':4,'rfe':5}
ordered=sorted(candidates.to_dict('records'),key=lambda r:(r['mean_n_cols'],order[r['method']],r['k']))
chosen=next(r['candidate'] for r in ordered if r['qualifies'])
ranks={r['candidate']:i+1 for i,r in enumerate(ordered)}
candidates['simplicity_rank']=candidates.candidate.map(ranks)
saved=official['selection'].set_index('candidate')
for row in candidates.itertuples():
    old=saved.loc[row.candidate]
    check(row.mean_f1==old.mean_f1 and row.mean_n_cols==old.mean_n_cols and row.qualifies==old.accepted and
          row.simplicity_rank==old.simplicity_rank and bool(old.selected)==(row.candidate==chosen),'Independent selection reconstruction')
    # Independent sample-SD formula may differ in the final arithmetic bit;
    # retain both values rather than introducing a numerical tolerance.
    check(float(cv.loc[cv.candidate.eq(row.candidate),'f1_macro'].std(ddof=1))==old.std_f1,'Saved sample SD')
save('candidate_comparison.csv',candidates)
save('pca_comparison.csv',summary.loc[summary.role.eq('comparison')])

identities={}; stability=[]; baseline=[]; diagnostic=[]; disagreements=[]; masks=[]; warning_rows=[]
encoding=json.loads((ROOT/'data/processed/full/phase4/encoding/completion.json').read_text())
for fold in range(1,6):
    validation=frame.index[folds.eq(fold)].tolist()
    for name,method,k in t.SELECTION_GRID+t.PCA_GRID:
        packet=units[f'cv/{name}/{fold}']; trace=packet['predictions']; features=packet['features']; row=packet['cv'].iloc[0]
        check(trace.row_id.tolist()==validation,'Manifest validation ordering')
        check(t.np.array_equal(trace.truth,frame.loc[validation,t.config.CREDIT_TARGET]),'Truth alignment')
        check(float(t.f1_score(trace.truth,trace.prediction,average='macro',zero_division=0))==row.f1_macro,'Independent prediction F1')
        check(len(features)==row.d and features.feature.is_unique,'Feature identities')
        training=frame.loc[~folds.eq(fold)].drop(columns=t.config.CREDIT_TARGET).copy()
        training['intent_grade']=training.loan_intent.astype(str)+'_'+training.loan_grade.astype(str)
        attributes=set(features.attribute)
        expected_names=['numeric__'+c for c in t.config.CREDIT_NUMERIC if c in attributes]
        expected_parents=[c for c in t.config.CREDIT_NUMERIC if c in attributes]
        for c in (*t.config.CREDIT_CATEGORICAL,'intent_grade'):
            if c not in attributes: continue
            counts=training[c].value_counts()
            categories=sorted(counts.index)
            if c=='intent_grade':
                categories=[v for v in categories if counts[v]>=.01*len(training)]
                if (counts<.01*len(training)).any(): categories.append('infrequent_sklearn')
            expected_names.extend('categorical__'+c+'_'+v for v in categories)
            expected_parents.extend([c]*len(categories))
        check(features.feature.tolist()==expected_names and features.attribute.tolist()==expected_parents,'Independent encoder names/parent mapping')
        if method=='rfe':
            check(features.selected.sum()==row.m==int(t.np.ceil(k*row.d)),'RFE support mask')
            check(features.loc[features.selected,'attribute'].nunique()==row.n_attributes_selected,'RFE represented attributes')
            if k==.5:
                f=features.copy(); f['fold']=fold; masks.append(f)
        if method=='pca': check(row.m==int(t.np.ceil(k*row.d)),'PCA dimensions')
        if method in order and method not in ('none','rfe'):
            scoring=units[f'scores/{method}/{fold}']['scores']
            ranked=scoring.sort_values('rank').attribute.tolist()
            selected=set(ranked[:int(t.np.ceil(k*row.p_prime))])
            check(set(features.attribute)==selected and len(selected)==row.n_attributes_selected,'Scoring reuse/attribute retention')
        if len(packet['warnings']):
            w=packet['warnings'].copy(); w.insert(0,'unit',f'cv/{name}/{fold}'); warning_rows.append(w)
        check(int(packet['warnings'].category.eq('ConvergenceWarning').sum())==row.convergence_warnings,'Warning count')
    no=units[f'cv/No Selection/{fold}']; pc=units[f'cv/pca-100/{fold}']
    original=next(a for a in encoding['attempts'] if a['unit']==f'cv/F1-E1/{fold}')
    directory=ROOT/'data/processed/full/phase4/encoding/units'/original['key']
    trace=read(directory/'predictions.csv'); old_cv=read(directory/'cv.csv')
    check(no['predictions'].equals(trace) and no['cv'].f1_macro.iloc[0]==old_cv.f1_macro.iloc[0], 'Exact accepted baseline traces and F1')
    baseline.append(dict(fold=fold,f1_macro=float(old_cv.f1_macro.iloc[0]),rows=len(trace),predictions_exact=True,probabilities_exact=True))
    a=no['predictions'].set_index('row_id'); b=pc['predictions'].set_index('row_id')
    difference=b.probability-a.probability
    changed=a.prediction.ne(b.prediction)
    near_a=(a.probability-.5).abs(); near_b=(b.probability-.5).abs()
    delta=float(pc['cv'].f1_macro.iloc[0]-no['cv'].f1_macro.iloc[0])
    observation=dict(fold=fold,no_selection_f1=float(no['cv'].f1_macro.iloc[0]),pca100_f1=float(pc['cv'].f1_macro.iloc[0]),
        f1_difference=delta,prediction_disagreements=int(changed.sum()),max_absolute_probability_difference=float(difference.abs().max()),
        no_min_boundary_distance=float(near_a.min()),pca_min_boundary_distance=float(near_b.min()),
        changed_no_min=float(near_a[changed].min()),changed_no_max=float(near_a[changed].max()),
        changed_pca_min=float(near_b[changed].min()),changed_pca_max=float(near_b[changed].max()),
        corrected=int((changed & a.prediction.ne(a.truth) & b.prediction.eq(a.truth)).sum()),
        newly_incorrect=int((changed & a.prediction.eq(a.truth) & b.prediction.ne(a.truth)).sum()),
        no_convergence_warnings=int(no['cv'].convergence_warnings.iloc[0]),pca_convergence_warnings=int(pc['cv'].convergence_warnings.iloc[0]))
    saved_diag=manifest['pca_100_diagnostics'][fold-1]
    check({k:observation[k] for k in saved_diag}==saved_diag,'PCA consistency diagnostic reconstruction')
    diagnostic.append(observation)
    for row_id in a.index[changed]:
        disagreements.append(dict(fold=fold,row_id=int(row_id),truth=int(a.at[row_id,'truth']),
            no_prediction=int(a.at[row_id,'prediction']),pca_prediction=int(b.at[row_id,'prediction']),
            no_probability=float(a.at[row_id,'probability']),pca_probability=float(b.at[row_id,'probability']),
            probability_difference=float(difference.loc[row_id]),no_boundary_distance=float(near_a.loc[row_id]),pca_boundary_distance=float(near_b.loc[row_id])))

for name,method,k in t.SELECTION_GRID:
    packets=[units[f'cv/{name}/{fold}']['features'] for fold in range(1,6)]
    field='feature' if method=='rfe' else 'attribute'
    universe=sorted(set(scores.attribute) if method in ('anova_chi2','mi','rf','gb') else set().union(*(set(p[field]) for p in packets)))
    for attribute in universe:
        stability.append(dict(method=method,k=k,attribute=attribute,n_folds_selected=sum(attribute in set(p.loc[p.selected,field]) for p in packets)))
reconstructed=t.pd.DataFrame(stability)
check(reconstructed.equals(official['stability']),'Independent stability reconstruction')

scoring_diagnostics=[]
for method in ('anova_chi2','mi','rf','gb'):
    for fold in range(1,6):
        packet=units[f'scores/{method}/{fold}']; s=packet['scores']
        canonical=[c for c in (*t.config.CREDIT_NUMERIC,*t.config.CREDIT_CATEGORICAL,'intent_grade') if c in s.attribute.tolist()]
        check(s.attribute.tolist()==canonical,'Canonical scoring attribute order')
        ranked=sorted(canonical,key=lambda c:-s.set_index('attribute').at[c,'score'])
        check(s['rank'].tolist()==[ranked.index(c)+1 for c in canonical],'Exact deterministic score ranking')
        check(s.fold.eq(fold).all() and s.method.eq(method).all(),'Score unit identity')
        if method=='anova_chi2':
            training=frame.loc[~folds.eq(fold)].copy()
            training['intent_grade']=training.loan_intent.astype(str)+'_'+training.loan_grade.astype(str)
            for c in (*t.config.CREDIT_CATEGORICAL,'intent_grade'):
                chi,_,_,expected=t.chi2_contingency(t.pd.crosstab(training[c],training[t.config.CREDIT_TARGET]),correction=False)
                check(float(chi/len(training))==s.set_index('attribute').at[c,'score'],'Independent categorical chi-square score')
                saved_count=packet['diagnostics'].set_index('item').at[c,'value']
                check(int(saved_count)==int((expected<5).sum()),'Expected-frequency diagnostic')
        if method in ('rf','gb'):
            # Report the actual summed MDI, without applying a post-hoc tolerance.
            pass
        d=packet['diagnostics'].copy(); d.insert(0,'fold',fold); d.insert(0,'method',method); scoring_diagnostics.append(d)
rank_summary=scores.groupby(['method','attribute'],sort=False).agg(mean_rank=('rank','mean'),minimum_rank=('rank','min'),maximum_rank=('rank','max'),mean_score=('score','mean')).reset_index()
save('attribute_rankings.csv',rank_summary)
save('scoring_diagnostics.csv',t.pd.concat(scoring_diagnostics,ignore_index=True))
save('pca100_diagnostics.csv',t.pd.DataFrame(diagnostic));save('pca100_disagreements.csv',t.pd.DataFrame(disagreements));save('baseline_correspondence.csv',t.pd.DataFrame(baseline))
support=t.pd.concat(masks,ignore_index=True)
save('rfe50_support_masks.csv',support)
support_summary=support.groupby(['feature','attribute'],sort=False).selected.sum().reset_index(name='n_folds_selected')
save('rfe50_feature_stability.csv',support_summary)
parent_summary=support.loc[support.selected].groupby(['attribute','fold']).size().unstack(fill_value=0).reindex(columns=range(1,6),fill_value=0)
save('rfe50_retained_by_attribute.csv',parent_summary.reset_index())
save('warnings.csv',t.pd.concat(warning_rows,ignore_index=True) if warning_rows else t.pd.DataFrame(columns=['unit','category','message']))

variance=official['variance']; values=variance.explained_variance_ratio.to_numpy()
check(t.np.array_equal(t.np.cumsum(values),variance.cumulative_ratio),'Cumulative explained variance exact')
thresholds={str(x):int(t.np.flatnonzero(variance.cumulative_ratio.to_numpy()>=x)[0]+1) for x in (.9,.95)}
check(thresholds==manifest['variance_components'],'Variance thresholds')
vis_ids,_=t.persisted_visual_ids(False,frame)
for name in ('descriptive/pca','descriptive/tsne'):
    check(units[name]['coordinates'].row_id.tolist()==vis_ids and len(vis_ids)==5000,'Exact persisted visualization row IDs')
    check(t.np.isfinite(units[name]['coordinates'].to_numpy()).all(),'Finite visualization coordinates')
check(units['descriptive/pca']['coordinates'].shape[1]-1==50,'t-SNE PCA input dimension')
for name,sha in manifest['figures'].items(): check(digest(BASE/'figures'/name)==sha,'Figure checksum')

timings=cv.groupby('method',sort=False).compute_seconds.sum().to_dict()
audit=dict(status='PASS',unit_count=len(units),candidate_count=len(candidates),maximum=maximum,cutoff=cutoff,selected=chosen,
    qualifying=[r['candidate'] for r in ordered if r['qualifies']],simplicity_order=[r['candidate'] for r in ordered],
    cv_compute_seconds=float(cv.compute_seconds.sum()),cv_compute_seconds_by_method=timings,total_wall_clock_seconds=None,
    runtime_limitation='No total wall-clock runtime was measured; CV sum excludes scoring, descriptive PCA/t-SNE, persistence, plots and other overhead.',
    profile=manifest['identity']['blas'],thread_controls=manifest['identity']['threads'],
    warnings=int(sum(len(u.get('warnings',[])) for u in units.values())),scoring_warning_count=int(sum(d.kind.eq('warning').sum() for d in scoring_diagnostics)),
    pca_diagnostics=diagnostic,baseline=baseline,variance_components=thresholds,
    variance_at_thresholds={str(x):float(variance.loc[variance.component.eq(n),'cumulative_ratio'].iloc[0]) for x,n in thresholds.items()},
    rfe50_intersection=int(support_summary.n_folds_selected.eq(5).sum()),rfe50_union=int(support_summary.n_folds_selected.gt(0).sum()),
    rfe50_never=int(support_summary.n_folds_selected.eq(0).sum()),
    official_sha256={t.selection_filename(n):digest(ROOT/'results'/t.selection_filename(n)) for n in official},
    protected_files=len(inventory),preserved=all(digest(ROOT/p)==sha for p,sha in inventory.items()),
    saved_evidence_limits=['No serialized fitted estimators, scoring preprocessing matrices, LR coefficients, objective values or iteration counts: learned fit internals cannot be independently replayed without refitting.',
      'Saved scores support rank/retention checks; ANOVA/MI/MDI score generation and fit locality additionally rely on frozen source and prior targeted tests.'])
check(audit['preserved'],'Protected scientific artifacts')
t.write_json(OUT/'audit.json',audit)
print(json.dumps(audit,indent=2))
