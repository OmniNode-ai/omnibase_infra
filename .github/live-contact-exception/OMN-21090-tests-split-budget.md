Live-contact exception: the change raises one job's timeout-minutes in ci.yml from 20 to 30 and pins the budget with a file-reading test; it calls no external service and no recorded response applies (OMN-21090).

The test reads .github/workflows/ci.yml off disk and compares timeout-minutes to a measured shard duration. No live service is contacted.
