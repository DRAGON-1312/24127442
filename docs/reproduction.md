# Numerical reproduction reference

These commands document the implemented experiment workflow. They are **not final submission checks**. Executing notebooks or `run` commands may refit methods, rewrite saved CSVs, or reevaluate a holdout if deliberately overridden. Publication requires only the read-only validator and the static build in the [README](../README.md). Keep existing caches; never delete them to prepare publication.

Use the pinned environment, `PYTHONHASHSEED=0` and the documented numerical profile. Exact clean-machine and cross-hardware equivalence are not certified. Editing `src/config.py` to register final results changes a source fingerprint used by some Tabular caches; no numerical runner was invoked after that registry change. Text caches also omit some source/runtime identities, so cache reuse alone is not proof of fresh recomputation.

## Run the notebooks

Each command starts a fresh kernel. Prepared data and experiment caches are reused when their identities match; otherwise they are recomputed. Section 4.3–4.5 cache identities include the whole of `src/tabular.py`, so a change to that file recomputes those experiments.

```powershell
# Chapter 1 (in place)
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\01_EDA_tabular.ipynb --ExecutePreprocessor.timeout=1800

# Chapter 2: execute in an isolated copy, check the results, then copy the notebook back
& .\.venv\Scripts\python.exe -B -X utf8 scripts\phase4b_reproduce.py notebook-copy

# Verify the saved Section 4.6 and 4.7 results without refitting
& .\.venv\Scripts\python.exe -B -X utf8 scripts\phase4b_reproduce.py verify
```

Set `PHASE4_FAST=1` before starting a kernel for a 2,000-row smoke run of Chapter 2; smoke results are provisional and stored separately. Without existing caches, Chapter 2 refits all experiments.

## Sections 4.8–4.10

Run in this order, before executing Chapter 2 in full mode. Each stage requires the previous one; rerunning a command resumes from the saved units.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -u -X utf8 scripts\phase4c.py smoke      # 2,000-row check; never reads the holdout
& $py -B -u -X utf8 scripts\phase4c.py run        # 4.8, 4.9 and ablation on development folds
& $py -B -u -X utf8 scripts\phase4c.py holdout    # one preregistered holdout evaluation
& $py -B -u -X utf8 scripts\phase4c.py verify     # recheck saved results without refitting
```

The holdout is evaluated once. Later runs reuse the saved predictions. If they are lost or no longer match the evidence, the command stops; refitting requires `--reevaluate-holdout "REASON"`, which is recorded.

## Text EDA (Section 5.1)

The first run downloads the NLTK `punkt_tab` and `stopwords` data from a pinned `nltk_data` commit into `data/raw/nltk_data/` and checks their SHA-256 values. The checksums were recorded from the first download and are not independently confirmed.

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\03_EDA_text.ipynb --ExecutePreprocessor.timeout=1800
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_eda
```

Set `$env:DM_TEXT_MODE = 'smoke'` for a 2,000-review check, whose output goes to `data/processed/fast/phase5/`; remove the variable before a full run.

## Text preprocessing (Sections 5.2–5.3)

Chapter 4 normalises the reviews and compares word, sentence, character and BPE tokenisation. All vocabularies and the BPE model are fitted on the development set; the holdout is read once, without labels, to measure out-of-vocabulary rates. BPE uses Hugging Face `tokenizers` 0.21.0, as specified in the assignment. The normalization rules, including the rating pattern, are defined in `NORM_RULES`.

```powershell
Remove-Item Env:DM_TEXT_MODE -ErrorAction SilentlyContinue
$env:PYTHONHASHSEED = '0'
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\04_preprocessing_text.ipynb --ExecutePreprocessor.timeout=3600
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.2-5.3
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_pipeline
```

Executing the notebook saves `results/text_norm_steps.csv`, `results/text_norm_diagnostics.csv` and `results/text_tokenization.csv`. Verification recomputes the development results and does not open the holdout.

## Stop words and lexical processing (Sections 5.4–5.5)

These sections also need the NLTK `wordnet` and `averaged_perceptron_tagger_eng` data, downloaded on first use from the same pinned `nltk_data` commit and checked by SHA-256. The checksum-origin limitation above applies to these resources as well. The stop-word lists account for the contraction pieces produced by the tokenizer and distinguish variants that retain or remove negators.

The two sections are in Chapter 4, so the execution command above runs them too (with POS tagging and cross-validation it takes longer; use `--ExecutePreprocessor.timeout=7200`). Then run:

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.4-5.5
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_lexical
```

Results are saved as `results/text_stopwords_*.csv` and `results/text_lexical_*.csv`. This verification recomputes the stop-word vocabulary and mutual-information tables and checks the cross-validation tables and selections; it does not refit the classifiers or open the holdout.

## Vectorisation and sentence embeddings (Sections 5.6–5.7)

The implementation uses the following fixed resources and settings:

- **Library:** `sentence-transformers` 3.3.1 is explicitly authorized by the assignment.
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0). The files are stored in `data/raw/models/`, downloaded there on first use if absent, and checked by SHA-256. The weights hash equals the published value; the small files were first checked against the published Git SHA-1.
- **Word2Vec profile:** CPU only (the pinned PyTorch is the CPU build). Thread counts 1, 8 and 16 were benchmarked; the fastest profile with bit-identical repeat runs is frozen in `results/text_benchmark.csv`.
- **Word2Vec streams:** a separate seeded random stream per purpose and a 2^20-pair shuffle buffer. One model is trained, on the development set.

Run the saved stages first, then refresh the notebook, which reuses them:

```powershell
Remove-Item Env:DM_TEXT_MODE -ErrorAction SilentlyContinue
$env:PYTHONHASHSEED = '0'
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text run --section all
& .\.venv\Scripts\python.exe -B -X utf8 -m nbconvert --to notebook --execute --inplace book\04_preprocessing_text.ipynb --ExecutePreprocessor.timeout=7200
& .\.venv\Scripts\python.exe -B -X utf8 -m src.text verify --section 5.6-5.7
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_text_vectors
```

On the reference machine (CPU, 8 threads) the saved stages took 16 minutes and the notebook execution that reused them about 5 minutes.

To follow progress from a second terminal: `Get-Content data\processed\full\phase5\progress.log -Wait -Tail 20`. To resume after an interruption, run the same `run` command again: finished stages are reused, Word2Vec continues from the last completed epoch and sentence encoding from the last saved block of 1,024 reviews.

`python -m src.text bench` repeats the benchmark and rewrites the frozen profile; it is not needed for a normal run. Checkpoints and embeddings are kept in `data/processed/full/phase5/` and are not committed.

