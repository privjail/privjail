/-
Copyright 2026 TOYOTA MOTOR CORPORATION.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/

import PrivJail.Extractor.Python
import PrivJail.Extractor.ProgramPython
import PrivJail.Extractor.Template
import PrivJail.Raw
import PrivJail.Extractor.Python.Numeric
import PrivJail.Extractor.Python.Runtime
import PrivJail.Rules.Scalar
import PrivJail.Rules.NDArray
import PrivJail.Rules.Series
import PrivJail.Rules.DataFrame
import PrivJail.Rules.AggNDArray
import PrivJail.Rules.AggSeries
import PrivJail.Rules.Extra
import PrivJail.Extractor.PrimitiveTests.Profiles.All
import PrivJail.Extractor.PrimitiveTests.Registry

/-! Driver: materialize Lean-extracted privjail Python bindings.

    Run from `privjail-lean/`:

      lake env lean extract_privjail_python.lean
-/

open PrivJail Extractor.Python

#warn_python_primitive_test_registry

#extract_python_template
  "../src/privjail/scalar.py.template"
  "../src/privjail/scalar.py"

#extract_python_template
  "../src/privjail/numpy/aggregate.py.template"
  "../src/privjail/numpy/aggregate.py"

#extract_python_template
  "../src/privjail/numpy/array.py.template"
  "../src/privjail/numpy/array.py"

#extract_python_template
  "../src/privjail/pandas/aggregate.py.template"
  "../src/privjail/pandas/aggregate.py"

#extract_python_template
  "../src/privjail/pandas/groupby.py.template"
  "../src/privjail/pandas/groupby.py"

#extract_python_template
  "../src/privjail/pandas/series.py.template"
  "../src/privjail/pandas/series.py"

#extract_python_template
  "../src/privjail/pandas/dataframe.py.template"
  "../src/privjail/pandas/dataframe.py"

#extract_python_template
  "../src/privjail/pandas/functions.py.template"
  "../src/privjail/pandas/functions.py"

#extract_python_template
  "../src/privjail/extra.py.template"
  "../src/privjail/extra.py"
