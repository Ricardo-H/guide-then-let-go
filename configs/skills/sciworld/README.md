# ScienceWorld skill library

Structural counterpart to `configs/skills/{alfworld,webshop,search}`.

**When this content is actually read.** `verl/trainer/main_sod.py` constructs
`SkillProvider(skills_dir=...)` unconditionally, so `skill_mapping.json` must exist
and parse for any `main_sod` method (including `global-2`) to start. But the skill
*text* is only consumed in the SDAR self-distillation fallback path, i.e. when
`use_external_teacher` is false. Every ScienceWorld arm in the paper uses an external
teacher, so for those runs this directory is a structural requirement, not a source of
supervision — do not read a run's behaviour as depending on the prose here.

**Task families.** The `skill_files` groups below partition all 30 of ScienceWorld's
task names (`ScienceWorldEnv.get_task_names()`, scienceworld 1.2.3) by the apparatus
and procedure they share, which is the axis along which strategies transfer.

`task_to_skill` deliberately still covers all 30, including `use-thermometer`, even
though the training/eval split excludes that one task to match RLVMR (see
`agent_system/environments/env_package/SOURCE.md`). It is a lookup table, so the extra
key is inert — it just means the mapping stays complete if the task is ever re-enabled.

The strategies describe ScienceWorld's own mechanics (`focus on`, `activate`,
`teleport to`, `move X to Y`, room layout, the partial-credit score). They are written
from the environment's action semantics, not copied from a source repository.
