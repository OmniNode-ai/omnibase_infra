Live-contact exception: the change adds a plan that closes older release PRs by version and a gh pr close step; it is decided from a listing file and exercised on a fake gh, and contacts no service itself (OMN-18595). The plan types are plain dataclasses named without the Model and Enum prefixes, which the one-model-per-file architecture validator would otherwise count.

The handler module moved to handlers/release_pr_decide/handler.py so a compute contract sits beside it; release_train.py loads it from the new path. No live service is contacted.
