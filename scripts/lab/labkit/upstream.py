"""Upstream and outside watch (TOOLING_PLAN 4.2). Read-only: nothing is fetched into a branch or imported.

- Upstream: the commits of `<git_remote>/<branch>` since the last reviewed SHA (local git, after an optional
  `git fetch --no-tags`), each sorted into the areas of `configs/lab/upstream/watch.json`.
- Outside (GitHub REST API, no token): the watched pull requests, forks of our repository pushed since the last
  check, issues and pull requests anywhere that mention our repository, and our own issues and pull requests.
  GitHub Discussions need GraphQL and a token, so they are not covered.

The state lives in docs/local/UPSTREAM_WATCH.md: two lines the tool reads and `--mark-reviewed` rewrites.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import paths

CONFIG = paths.ROOT / "configs" / "lab" / "upstream" / "watch.json"
STATE = paths.ROOT / "docs" / "local" / "UPSTREAM_WATCH.md"
API = "https://api.github.com"

RE_REVIEWED = re.compile(r"^- upstream reviewed: `([0-9a-f]{7,40})`(?: \((\d{4}-\d{2}-\d{2})\))?[ \t]*$", re.M)
RE_OUTSIDE = re.compile(r"^- outside checked: (\d{4}-\d{2}-\d{2})[ \t]*$", re.M)
RE_PR = re.compile(r"\(#(\d+)\)\s*$")

SEP_COMMIT = "\x1e"
SEP_FIELD = "\x1f"

RunGit = Callable[[list[str]], str]
ApiGet = Callable[[str], Any]


# --------------------------------------------------------------------------- state
@dataclass
class State:
    reviewed_sha: str
    reviewed_date: str | None
    outside_date: str


def read_state(text: str) -> State:
    m = RE_REVIEWED.search(text)
    o = RE_OUTSIDE.search(text)
    if m is None or o is None:
        raise ValueError("state file needs the lines '- upstream reviewed: `<sha>` (<date>)' and "
                         "'- outside checked: <date>'")
    return State(m.group(1), m.group(2), o.group(1))


def write_state(text: str, sha: str | None = None, sha_date: str | None = None,
                outside_date: str | None = None) -> str:
    read_state(text)  # both lines must exist
    if sha is not None:
        line = f"- upstream reviewed: `{sha}`" + (f" ({sha_date})" if sha_date else "")
        text = RE_REVIEWED.sub(lambda _m: line, text, count=1)
    if outside_date is not None:
        text = RE_OUTSIDE.sub(lambda _m: f"- outside checked: {outside_date}", text, count=1)
    return text


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("upstream", "git_remote", "branch", "ours", "areas"):
        if key not in cfg:
            raise ValueError(f"{path}: missing '{key}'")
    for name, spec in cfg["areas"].items():
        if not isinstance(spec.get("paths", []), list) or not isinstance(spec.get("title", []), list):
            raise ValueError(f"{path}: area '{name}' needs list 'paths' and 'title'")
    return cfg


# --------------------------------------------------------------------------- upstream (git)
def classify(files: list[str], subject: str, cfg: dict[str, Any]) -> list[str]:
    """Areas of a commit, in config order."""
    areas = []
    for name, spec in cfg["areas"].items():
        hit = any(f.startswith(p) for f in files for p in spec.get("paths", []))
        if not hit:
            hit = any(re.search(r"(?<![A-Za-z0-9])" + re.escape(w), subject, re.IGNORECASE)
                      for w in spec.get("title", []))
        if hit:
            areas.append(name)
    return areas


def parse_git_log(text: str) -> list[dict[str, Any]]:
    """Parse `git log --format=<SEP_COMMIT>%H<SEP_FIELD>%cs<SEP_FIELD>%an<SEP_FIELD>%s --name-only`."""
    commits = []
    for block in text.split(SEP_COMMIT):
        if not block.strip():
            continue
        head, _, rest = block.partition("\n")
        fields = head.split(SEP_FIELD)
        if len(fields) < 4:
            continue
        files = [ln.strip() for ln in rest.splitlines() if ln.strip()]
        subject = SEP_FIELD.join(fields[3:])
        pr = RE_PR.search(subject)
        commits.append({"sha": fields[0], "date": fields[1], "author": fields[2], "subject": subject,
                        "files": files, "pr": int(pr.group(1)) if pr else None})
    return commits


def run_git(args: list[str]) -> str:
    out = subprocess.run(["git", "-C", str(paths.ROOT), *args], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {out.stderr.strip() or out.returncode}")
    return out.stdout


def collect_upstream(cfg: dict[str, Any], base: str, git: RunGit = run_git, fetch: bool = True) -> dict[str, Any]:
    remote, branch = cfg["git_remote"], cfg["branch"]
    ref = f"{remote}/{branch}"
    if fetch:
        git(["fetch", "--no-tags", remote, branch])
    head = git(["rev-parse", ref]).strip()
    try:
        git(["cat-file", "-e", f"{base}^{{commit}}"])
    except RuntimeError as exc:
        raise RuntimeError(f"reviewed commit {base} is not in this clone; fetch {remote} first") from exc
    base_full = git(["rev-parse", base]).strip()
    dates = git(["log", "-1", "--format=%cs", base_full]).strip(), git(["log", "-1", "--format=%cs", head]).strip()
    log = git(["log", f"--format={SEP_COMMIT}%H{SEP_FIELD}%cs{SEP_FIELD}%an{SEP_FIELD}%s", "--name-only",
               f"{base_full}..{head}"])
    commits = parse_git_log(log)
    watched = []
    for c in commits:
        c["areas"] = classify(c["files"], c["subject"], cfg)
        if c["areas"]:
            watched.append(c)
    return {"repo": cfg["upstream"], "ref": ref, "base": base_full, "base_date": dates[0], "head": head,
            "head_date": dates[1], "total": len(commits), "commits": watched}


# --------------------------------------------------------------------------- outside (GitHub REST)
def api_get(url: str) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "X-GitHub-Api-Version": "2022-11-28",
                                               "User-Agent": "llama.cpp-rdna-lab-upstream-watch"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _day(stamp: str | None) -> str:
    return (stamp or "")[:10]


def collect_outside(cfg: dict[str, Any], since: str, get: ApiGet = api_get) -> dict[str, Any]:
    """Each section is fetched on its own; a failure (rate limit, network) lands in 'errors'."""
    ours = cfg["ours"]
    out: dict[str, Any] = {"since": since, "prs": [], "forks": [], "mentions": [], "ours": [], "errors": []}

    for w in cfg.get("watch_prs", []):
        try:
            d = get(f"{API}/repos/{w['repo']}/pulls/{int(w['number'])}")
            out["prs"].append({"repo": w["repo"], "number": int(w["number"]), "title": d.get("title", ""),
                               "state": "merged" if d.get("merged") else d.get("state", "?"),
                               "updated": _day(d.get("updated_at")), "url": d.get("html_url", ""),
                               "note": w.get("note", ""), "changed": _day(d.get("updated_at")) >= since})
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            out["errors"].append(f"PR {w.get('repo')}#{w.get('number')}: {exc}")

    try:
        for f in get(f"{API}/repos/{ours}/forks?sort=newest&per_page=100") or []:
            pushed, created = _day(f.get("pushed_at")), _day(f.get("created_at"))
            if pushed >= since or created >= since:
                out["forks"].append({"repo": f.get("full_name", ""), "created": created, "pushed": pushed,
                                     "url": f.get("html_url", "")})
    except (urllib.error.URLError, OSError, ValueError) as exc:
        out["errors"].append(f"forks: {exc}")

    for term in cfg.get("search_terms", []):
        q = f'"{term}" updated:>={since}'
        try:
            d = get(f"{API}/search/issues?per_page=50&q={urllib.parse.quote(q)}") or {}
            for it in d.get("items", []):
                repo = (it.get("repository_url") or "").split("/repos/")[-1]
                if repo.lower() == ours.lower():
                    continue
                out["mentions"].append({"repo": repo, "number": it.get("number"), "title": it.get("title", ""),
                                        "state": it.get("state", "?"), "pr": "pull_request" in it,
                                        "updated": _day(it.get("updated_at")), "url": it.get("html_url", "")})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            out["errors"].append(f"search '{term}': {exc}")

    try:
        for it in get(f"{API}/repos/{ours}/issues?state=all&per_page=100&since={since}T00:00:00Z") or []:
            out["ours"].append({"number": it.get("number"), "title": it.get("title", ""), "state": it.get("state", "?"),
                                "pr": "pull_request" in it, "updated": _day(it.get("updated_at")),
                                "comments": it.get("comments", 0), "url": it.get("html_url", "")})
    except (urllib.error.URLError, OSError, ValueError) as exc:
        out["errors"].append(f"our issues: {exc}")
    return out


# --------------------------------------------------------------------------- report
def render(up: dict[str, Any] | None, outside: dict[str, Any] | None, cfg: dict[str, Any]) -> str:
    lines: list[str] = []
    if up is not None:
        lines.append(f"## Upstream {up['repo']}: `{up['base'][:9]}` ({up['base_date']}) .. `{up['head'][:9]}` "
                     f"({up['head_date']}, {up['ref']})")
        lines.append(f"{up['total']} commits, {len(up['commits'])} in the watched areas.")
        for area in cfg["areas"]:
            group = [c for c in up["commits"] if c["areas"][0] == area]
            if not group:
                continue
            lines.append("")
            lines.append(f"### {area} ({len(group)})")
            for c in group:
                extra = [a for a in c["areas"][1:]]
                tag = f" [+{', '.join(extra)}]" if extra else ""
                lines.append(f"- {c['date']} `{c['sha'][:9]}` {c['subject']}{tag}")
    if outside is not None:
        if lines:
            lines.append("")
        lines.append(f"## Outside, since {outside['since']}")
        lines.append("")
        lines.append("### Watched pull requests")
        for p in outside["prs"]:
            mark = " **(updated)**" if p["changed"] else ""
            lines.append(f"- {p['repo']}#{p['number']} {p['state']}, updated {p['updated']}{mark}: {p['title']} "
                         f"({p['note']}) {p['url']}")
        if not outside["prs"]:
            lines.append("- none")
        lines.append("")
        lines.append(f"### Forks of {cfg['ours']} created or pushed since then")
        lines += [f"- {f['repo']} created {f['created']}, pushed {f['pushed']} {f['url']}" for f in outside["forks"]] \
            or ["- none"]
        lines.append("")
        lines.append("### Issues and pull requests elsewhere that mention us")
        lines += [f"- {m['repo']}#{m['number']} {'PR' if m['pr'] else 'issue'} {m['state']}, updated {m['updated']}: "
                  f"{m['title']} {m['url']}" for m in outside["mentions"]] or ["- none"]
        lines.append("")
        lines.append("### Our issues and pull requests updated since then (Discussions are not covered)")
        lines += [f"- #{o['number']} {'PR' if o['pr'] else 'issue'} {o['state']}, updated {o['updated']}, "
                  f"{o['comments']} comments: {o['title']} {o['url']}" for o in outside["ours"]] or ["- none"]
        if outside["errors"]:
            lines.append("")
            lines.append("### Errors")
            lines += [f"- {e}" for e in outside["errors"]]
    return "\n".join(lines) + "\n"


def today() -> str:
    return dt.date.today().isoformat()
