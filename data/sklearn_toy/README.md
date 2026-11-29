# Bundled scikit-learn datasets

These files are copied unchanged from the installed scikit-learn 1.6.1
distribution. The existing BSD-3-Clause notice is retained in
`LICENSES/scikit-learn-COPYING`. The original dataset descriptions and citations
are retained in the accompanying `.rst` files. The native loader code is MIT;
this does not replace notices for the redistributed third-party assets.

The datasets acknowledge Fisher and the cited Iris sources; Forina et al.
(Wine); Wolberg, Street and Mangasarian (Wisconsin diagnostic breast cancer);
Efron, Hastie, Johnstone and Tibshirani (Diabetes/LARS); Tenenhaus (Linnerud);
and Alpaydin and Kaynak (Optical Recognition of Handwritten Digits, UCI/NIST).
Consult the complete descriptions for details and references.

`provenance.json` records SHA-256 hashes of the original data, descriptions and
loader source. `validation/generate_toy_data.py` generates the checked-in
`src/sklearn_toy_data.f90` from the pinned distribution. Neither Python nor these
asset paths are needed when building or running the fpm package: the numeric
tables and descriptive metadata are compiled into the library. No data values
are changed. Diabetes scaling and digits class filtering/image views are
implemented in `src/sklearn_toy_datasets.f90`.

The UCI repository identifies these four datasets as CC BY 4.0. That data license
and its attribution apply to their compiled table representations as well.
See `LICENSES/CC-BY-4.0.txt` and the
[CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/).

| Data | Attribution and original source |
| --- | --- |
| Iris | R. A. Fisher (1936), [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris), DOI 10.24432/C56C76 |
| Wine | S. Aeberhard and M. Forina (1992), [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine), DOI 10.24432/C5PC7J |
| Breast Cancer Wisconsin (Diagnostic) | W. Wolberg, O. Mangasarian, N. Street and W. Street (1993), [UCI diagnostic dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), DOI 10.24432/C5DW2B |
| Digits | E. Alpaydin and C. Kaynak (1998), [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), DOI 10.24432/C50P49 |

The bundled digits are scikit-learn's 1,797-row test-set subset. The Iris tables
use scikit-learn's corrected variant described in `iris.rst`. Class encodings and
all values follow the pinned scikit-learn files. Compilation changes the storage
format; class filtering, image reshaping and diabetes scaling are loader options.
No endorsement by dataset authors, UCI, NIST or scikit-learn is implied.
License-page verification date: 2026-11-29. The CC text was obtained from the
SPDX license-list-data CC-BY-4.0 record after the CC text endpoint denied download.
