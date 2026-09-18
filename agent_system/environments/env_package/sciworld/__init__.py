# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
# Copyright 2026 the Guide-Then-Let-Go authors.
#
# The verl-agent notice above covers the env_package architecture this file
# follows. The ScienceWorld implementation itself is the work of this project;
# see ../SOURCE.md for a measured per-item provenance statement.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from .projection import sciworld_projection
from .envs import build_sciworld_envs
