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

import PrivJail.Extractor.PrimitiveTests.FixtureAll
import PrivJail.Extractor.PrimitiveTests.Registry

/-! Complete primitive registration import closure.

This module imports the fixture registration closure intentionally.  The
registration command evaluates the shared fixture list, derives terminal
coverage, and stores it in the persistent environment for extraction-time
auditing.
-/

namespace PrivJail.Extractor.PrimitiveTests.Profiles

register_python_primitive_fixtures PrivJail.Extractor.PrimitiveTests.allCases

end PrivJail.Extractor.PrimitiveTests.Profiles
