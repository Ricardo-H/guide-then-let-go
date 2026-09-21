Vendored from a development checkout of OPID (github.com/jinyangwu/OPID),
subtree agent_system/environments/env_package, to remove any runtime dependence
on a checkout outside this repository.
Upstream package licensing remains in the copied subdirectories (see alfworld/LICENSE and webshop/webshop/LICENSE.md).

sciworld/
---------------------------
No RLVMR content is redistributed here. What we share with RLVMR is the
ScienceWorld experimental PROTOCOL, deliberately, so our baselines are comparable
to its Table 1. The implementation is ours.

Provenance of the reading: our wrapper reached us through that OPID checkout,
and we then fetched github.com/Tencent/DigitalHuman @ 84a8581 (RLVMR/code/agent_system/environments/
env_package/sciworld/) and found OPID's envs.py and all three
variations_idx/L{0,1,2}_idx.json **byte-identical** to RLVMR's -- i.e. OPID's
ScienceWorld package is a verbatim vendoring of RLVMR's, not original work. Cite
RLVMR for the protocol:

  Zhang et al., "RLVMR: Reinforcement Learning with Verifiable Meta-Reasoning
  Rewards for Robust Long-Horizon Agents", arXiv:2507.22844 (2025).
  Repository Tencent/DigitalHuman, LICENSE.txt (GitHub reports NOASSERTION).

Because that license is NOASSERTION, this release ships none of their files.
Measured position, per item (line counts exclude blanks and comments; "substantive"
means unique lines longer than 25 characters):

  envs.py           539 lines, ours. Ray actors (`SciWorldWorker` wrapped in
                    `ray.remote`); RLVMR's 191-line version uses
                    torch.multiprocessing `mp.Process` with pipe remotes and a
                    `_worker` function. 19 of our 207 substantive lines also
                    appear upstream, and all 19 are interface method names
                    required by verl-agent's env API
                    (`get_admissible_commands`, ...), loop headers
                    (`for i in range(self.num_processes):`), list initialisers,
                    and the gym return tuple. None is creative expression.
  projection.py     69 lines, following verl-agent's Apache-2.0
                    alfworld/projection.py, which RLVMR also builds on. Shares
                    17 lines with that Apache-2.0 file and only 7 with RLVMR --
                    and those 7 are a subset of the 17 (the `<think>` tag
                    extraction idiom, the CJK rejection regex, `valids` init).
                    The RLVMR overlap is therefore inherited from Apache-2.0
                    upstream, not taken from RLVMR.
  variations_idx/   L{0,1,2}_idx.json are generated locally from the installed
                    ScienceWorld jar by gen_variations_idx.py. Ours are sorted;
                    RLVMR's are shuffled. Set-equal, not order-equal.
  variations_idx/rlvmr_reference/
                    Empty in a fresh checkout and git-ignored. RLVMR's own index
                    is fetched on demand, under upstream's terms, by
                    scripts/gtl/download_rlvmr_index.py, which pins their commit
                    and verifies sha256. Only ordering='rlvmr' evaluation and
                    `gen_variations_idx.py --against-rlvmr` read it; training
                    never does, and the tests covering it skip when it is absent.
                    See that directory's README.md.

We tried to derive their ordering by rule so that even the optional fetch would be
unnecessary: it is a shuffle, the task groups themselves are permuted, and no
seeded `random.Random` / `numpy.RandomState` shuffle over 2000 seeds reproduces
more than one task group. Their file is the only way to reproduce their sample,
which is why reproducing it is opt-in rather than vendored.

RLVMR in turn builds on verl-agent's env_package architecture, which is what the
"Copyright 2025 NTU / verl-agent (GiGPO) team" header on these files attributes:
that boilerplate is byte-identical to verl-agent's own alfworld/projection.py. It is
correct attribution for the architecture and is NOT evidence that the verl-agent team
wrote the ScienceWorld wrapper -- verl-agent ships only alfworld, appworld, gym_cards,
search, sokoban and webshop, as does SkillRL, and a commits query for the path
agent_system/environments/env_package/sciworld in verl-agent returns empty.

Underlying benchmark: ScienceWorld (github.com/allenai/ScienceWorld, Apache-2.0,
"Copyright 2022 Cognitive AI Lab and Allen Institute for Artificial Intelligence");
Wang, Jansen, Cote, Ammanabrolu, "ScienceWorld: Is your Agent Smarter than a 5th
Grader?", EMNLP 2022, arXiv:2203.07540.

The ScienceWorld evaluation protocol -- splits, success criterion, sampling and the
logged metrics -- is described in the paper; the code is authoritative for the exact
predicates (see sciworld/envs.py).
