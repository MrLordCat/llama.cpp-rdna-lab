# Upstream watch

State of `python -I scripts/lab/lab.py upstream` (the same as `scripts/lab/upstream_watch.py`,
[TOOLING_PLAN.md](../../TOOLING_PLAN.md) 4.2). The tool reads the two lines below, and `--mark-reviewed`
rewrites them. The areas, the watched pull requests and the search terms are in
[configs/lab/upstream/watch.json](../../configs/lab/upstream/watch.json).

- upstream reviewed: `59b716523f1ba73be12a9f0f51eb4c072b7fa523` (2026-12-03)
- outside checked: 2026-12-21

## How a review goes

The fork does not merge upstream. Changes come over as selective ports (D144), each with its own note and
`lab gate` run.

1. Run `python -I scripts/lab/lab.py upstream`. It fetches `upstream/master` without tags and lists the commits
   since the reviewed one that touch Vulkan, CUDA/HIP, the Qwen models, speculative decoding, the server or
   the ggml core. It also lists the watched pull requests and the forks, issues and pull requests outside that
   mention this repository.
2. Read the list. Port what the fork needs, as its own commit with a note.
3. Write the decision in the log below: what was taken, what was skipped and why.
4. Run `lab upstream --no-fetch --mark-reviewed` to record the head that was read and today's outside check.

Without network: `--no-fetch --offline` uses the local `upstream/master` and makes no API calls. The GitHub API
is used without a token (60 requests per hour). GitHub Discussions need GraphQL and a token and are not
covered: check them by hand (V174 came through Discussion #2).

## Review log

- 2026-12-22: state created. The base is upstream `59b716523` (2026-12-03), the build that writes the KLD
  bases of `lab gate` and D171. The ports after it (D165, D169) were picked one by one. The outside date is the
  day the rdna-boosts pull requests 576/589 were reviewed (D169 section 17).
