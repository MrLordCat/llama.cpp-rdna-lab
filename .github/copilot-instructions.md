# llama.cpp-rdna-lab instruction router

Read and follow `AGENTS.md` first: the repository is the `master` checkout in
the folder that holds it (there is no separate GUI 2.0 worktree any more). For
GUI 2.0 work also read `GUI2.md`; for work on the tooling itself (build and
environment scripts, checks, the lab toolkit) follow `TOOLING_PLAN.md`.

- For delegated, parallel, reviewed, or BYOK-model work, also read
  `AGENT_WORKFLOW.md`.
- For TPS, ROCm, Vulkan, RDNA4, Qwen, benchmark, autotune, kernel, or research
  work, also apply `.github/instructions/perf-workspace.instructions.md`.
- Role files under `.github/agents/` and prompt files under `.github/prompts/`
  may narrow scope and tools, but cannot relax worktree, backend, validation, or
  driver-safety rules.

Never store provider keys, endpoints, account data, or model quotas in the
repository. Model selection is advisory and happens in the client at dispatch
time.