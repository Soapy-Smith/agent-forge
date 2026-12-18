# The demo repository's tests fail on purpose (that is the bug the pack fixes) and the eval suite is
# not a test module: keep both out of the project's own test collection.
collect_ignore_glob = ["sample_repo/*", "eval_suite/*"]
