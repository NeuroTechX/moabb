"""Check MOABB merge prerequisites for the local HEAD without modifying GitHub."""

import json
import sys
from subprocess import check_output, run


QUERY = """
query($n: Int!, $head: GitObjectID!) {
  repository(owner: "NeuroTechX", name: "moabb") {
    pullRequest(number: $n) {
      state isDraft baseRefName headRefOid reviewDecision mergeStateStatus
      baseRef { target { oid } branchProtectionRule { requiredStatusCheckContexts } }
      latestOpinionatedReviews(last: 100, writersOnly: true) { nodes { state commit { oid } } }
      reviewThreads(first: 100) { nodes { isResolved } pageInfo { hasNextPage } }
    }
    object(oid: $head) { ... on Commit { statusCheckRollup { contexts(first: 100) {
      pageInfo { hasNextPage }
      nodes {
        ... on CheckRun { name conclusion isRequired(pullRequestNumber: $n) }
        ... on StatusContext { name: context state isRequired(pullRequestNumber: $n) }
      }
    } } } }
  }
}
"""


def check_failures(rule, checks):
    """Fork workflows awaiting permission may have no check run yet.

    >>> rule = {"requiredStatusCheckContexts": ["lint", "test"]}
    >>> lint = {"name": "lint", "state": "SUCCESS", "isRequired": True}
    >>> list(check_failures(rule, [lint]))
    ['Missing required check: test']
    """
    required = set(rule["requiredStatusCheckContexts"] or []) if rule else set()
    if not required:
        yield "No required checks found in branch protection"
    for check in checks:
        if check["isRequired"]:
            required.discard(check["name"])
            state = check.get("conclusion") or check.get("state")
            if state != "SUCCESS":
                yield f"{check['name']}: {state or 'pending'}"
    for name in sorted(required):
        yield f"Missing required check: {name}"


def blockers(pr, contexts):
    if pr["state"] != "OPEN" or pr["isDraft"] or pr["baseRefName"] != "develop":
        yield "Expected an open, non-draft PR targeting develop"
    threads = pr["reviewThreads"]
    if not all(t["isResolved"] for t in threads["nodes"]):
        yield "Inspect unresolved review threads"
    if any(page["pageInfo"]["hasNextPage"] for page in (threads, contexts)):
        yield "Incomplete results. Inspect all checks and review threads manually"
    rule = (pr["baseRef"] or {}).get("branchProtectionRule")
    yield from check_failures(rule, contexts["nodes"])
    reviews = pr["latestOpinionatedReviews"]["nodes"]
    if pr["reviewDecision"] != "APPROVED":
        yield f"Independent approval required ({pr['reviewDecision']})"
    elif not any(
        r["state"] == "APPROVED" and r["commit"] == {"oid": pr["headRefOid"]}
        for r in reviews
    ):
        yield "Approval predates HEAD or cannot be verified. Review the intervening diff"
    if pr["mergeStateStatus"] != "CLEAN":
        yield f"Inspect GitHub merge state: {pr['mergeStateStatus']}"


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdecimal():
        sys.exit("Usage: python scripts/check_pr.py NUMBER")
    number = sys.argv[1]
    head = check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    args = ["gh", "api", "graphql", "-f", f"query={QUERY}"]
    args += ["-F", f"n={number}", "-f", f"head={head}"]
    repo = json.loads(check_output(args))["data"]["repository"]
    pr = repo["pullRequest"]
    if not pr or pr["headRefOid"] != head:
        sys.exit("PR missing or checkout differs from the PR head")
    rollup = (repo["object"] or {}).get("statusCheckRollup")
    if not rollup:
        sys.exit("No CI results for this commit")
    errors = list(blockers(pr, rollup["contexts"]))
    # baseRefOid can still name the commit from before develop advanced.
    base = pr["baseRef"]
    tip = base and base["target"]["oid"]
    if not tip or run(["git", "merge-base", "--is-ancestor", tip, head]).returncode:
        errors.append("Fetch develop and update the branch before repeating validation")
    if check_output(["git", "status", "--porcelain", "--untracked-files=normal"]):
        errors.append("Review local changes outside the PR commit")
    if errors:
        sys.exit("\n".join(errors))
    print(f"GitHub prerequisites verified for #{number} at {head}")
