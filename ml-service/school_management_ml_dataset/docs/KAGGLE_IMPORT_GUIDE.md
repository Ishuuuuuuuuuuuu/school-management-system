# Kaggle External Dataset Import Guide

**Do not treat these sources as a single joined cohort.** Download each source from its official Kaggle page, inspect its current files, license, collection context, target definition, and permitted use. Kaggle competition terms may differ from ordinary dataset licenses.

## Candidate sources

1. **Predict Students' Dropout and Academic Success (UCI-origin dataset mirrored/used in Kaggle competition)**
   - Kaggle competition data: https://www.kaggle.com/competitions/playground-series-s4e6/data
   - Original research dataset: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
   - Use: external benchmark for multiclass academic outcome/dropout-related classification.
   - Limitation: higher-education context, not a direct K–12 daily school attendance dataset; competition data may be transformed/synthetic.
2. **Student Performance (UCI)**
   - Original source: https://archive.ics.uci.edu/dataset/320/student+performance
   - Kaggle search: https://www.kaggle.com/datasets?search=UCI+student+performance
   - Use: academic grade prediction / exploratory analysis.
   - Limitation: small cohort, secondary-school context, no robust daily attendance panel or intervention outcome.
3. **Kaggle student performance datasets**
   - Search: https://www.kaggle.com/datasets?search=student+performance+attendance
   - Use: inspect candidates for attendance/performance fields.
   - Limitation: field definitions, provenance, licensing, and quality vary by uploader; validate individually.
4. **Enrollment time series**
   - Search: https://www.kaggle.com/datasets?search=school+enrollment+time+series
   - Use: possible external forecasting benchmark if the dataset has multiple years and consistent geography/school definitions.
   - Limitation: verify annual/monthly time coverage and whether counts represent unique students.
5. **Intervention outcomes**
   - Search: https://www.kaggle.com/datasets?search=education+intervention+student+outcomes
   - Use: exploratory research only after verifying design and outcome definitions.
   - Limitation: public observational data rarely supports causal claims about intervention effectiveness.

## Download with Kaggle API (optional)

1. Install: `pip install kaggle`
2. Configure Kaggle API credentials as described in Kaggle's official documentation.
3. Download only after accepting the dataset/competition rules and checking license:
   `kaggle competitions download -c playground-series-s4e6 -p data/external/dropout_competition`
4. Unzip into `data/external/` and preserve the original archive and a copy of its license/terms.
5. Record download date, Kaggle owner, dataset/competition slug, file names, checksums, license/terms, and any preprocessing.

Official Kaggle API documentation: https://github.com/Kaggle/kaggle-api

## Harmonization

Create source-specific adapters; never assume similarly named columns have identical meanings. Map into canonical columns only after inspecting the data dictionary and value distributions. Keep `source_dataset`, `source_row_id`, and `source_version` for traceability.
