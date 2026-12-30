# Research

How the speed and the context sizes in the [README](../../README.md) came about: one note per piece of work, with what was measured, adopted and rejected.

## Where to look

| Question | File |
| --- | --- |
| What is being worked on, what comes next | the newest `R###` note in [experiments/](experiments/), its "Next" section, and [DEFERRED.md](../../DEFERRED.md) |
| What the measurements taught, traps of this machine and of the code | [docs/LESSONS.md](../LESSONS.md) |
| What the fork does differently and how to turn it off | [docs/HOW_IT_WORKS.md](../HOW_IT_WORKS.md) |
| Every environment switch | [ENV_VARS.md](ENV_VARS.md) |
| All results | [docs/RESULTS.md](../RESULTS.md) |
| Rules for this work | [AGENTS.md](../../AGENTS.md) |

## Notes

- A new note starts from [TEMPLATE.md](TEMPLATE.md). Its Status block (state, best result, open question, next step) stays at the top.
- The name begins with the letter of the backend: `R` for ROCm, `V` for Vulkan, `C` for the CPU. The number is one counter for all of them. Notes up to `D171` and the `E###` series are older and keep their names.
- An idea that was measured and then put off moves from the note to `DEFERRED.md`.

## How a piece of work goes

1. Find out where the time goes, with the shortest run that shows it.
2. Calculate what the idea can bring at most. Stop here if that is little.
3. Build the smallest test of the mechanism: one kernel alone, or a replay of real data.
4. Put it into the engine and compare with a fresh neighbouring run of the same plan, at most two runs each.
5. Check the answers: `test-backend-ops` for the operation, then once `python -I scripts/lab/lab.py gate rocm`.
6. Write down what was adopted, and what was rejected and why.

Benchmarks and checks: [scripts/lab/README.md](../../scripts/lab/README.md).

## Collections

| Folder or file | What it holds |
| --- | --- |
| [major-topology/](major-topology/) | large changes to attention and matrix routes, 2026-05 to 2026-12 |
| [decode-hotspots/](decode-hotspots/), [decode/](decode/) | writing speed, 2026-05 to 2026-08 |
| [rdna4-architecture/](rdna4-architecture/) | what RDNA4 does differently from the hardware that the CUDA code was written for |
| [rpc-vulkan/](rpc-vulkan/) | a model over two machines |
| [rocm72/](rocm72/), [cpu-perf/](cpu-perf/) | ROCm 7.2 (no longer used) and the CPU backend |
| [EXPERIMENTS_DIGEST.md](EXPERIMENTS_DIGEST.md), [RESULTS_LOG.md](RESULTS_LOG.md) | short lists of the older experiments |
| [archive/](archive/) | closed plans |

The other files of this folder belong to the work on Qwen3.6 and Qwen3.8 before December 2026.

## Calculators for drafts

Small scripts in `scripts/research/`, none of them starts a GPU program. Each explains its options with `--help`.

| Script | |
| --- | --- |
| `speedup_model.py` | what a draft length and an acceptance rate bring |
| `required_acceptance.py`, `required_spec_overhead.py` | the same question backwards |
| `spec_log_stats.py`, `spec_effective_acceptance.py` | drafts and hits out of a server log |
| `bench_pair_compare.py`, `formula_vs_observed.py` | two measured runs against each other and against the formula |
| `formula_sanity_checks.py` | tests of the formulas |
