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

import PrivJail.RuleHelpers
import PrivJail.Rules.DataFrame.Impls.Metadata

noncomputable section

namespace PrivJail

def dataFrameColumnsRuleSound :
    RuleSoundness dataFrameColumnsImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    simpa [rawDataFrameColumnNames] using
      PrivDataFrame.ControlRel.columns_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def dataFrameDomainRuleSound :
    RuleSoundness dataFrameDomainImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivDataFrame.ControlRel.domain_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def dataFrameAlignRuleSound :
    RuleSoundness dataFrameAlignImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivDataFrame.ControlRel.align_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def dataFrameBoundRuleSound :
    RuleSoundness dataFrameBoundImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivDataFrame.ControlRel.bound_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def dataFrameUnitRuleSound :
    RuleSoundness dataFrameUnitImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivDataFrame.ControlRel.unit_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def dataFrameMaxRecordsRuleSound :
    RuleSoundness dataFrameMaxRecordsImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    exact PrivDataFrame.ControlRel.maxRecords_eq (ctx.control.lookup .here))
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono


end PrivJail
