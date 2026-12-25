BusFailedDelivery: what the bus does with a delivery that failed (OMN-19260)
============================================================================

Files
-----
BusFailedDelivery.tla   the model; its header says what it models and what it leaves out
Model.cfg               the serial loop, a node that is safe to run again
concurrent.cfg          two records in flight, the same node
unsafe.cfg              the serial loop, a node that declares failed_delivery.redeliver: false
unsafe_concurrent.cfg   two records in flight, that node
mut_*.cfg               one mutant per design point; each must violate the property the header
                        names (mut_ack_cut is the code before OMN-19260)
wit_redelivered.cfg     witness: a record cut by a stop is delivered again and returns
results/                one TLC output per config (the last line is exit=<code>), model.sha256
                        (the sha256 of the spec then the cfg files in sorted order) and
                        design_review_verdict.txt

Run
---
TLA2TOOLS_JAR=/path/to/tla2tools.jar python tests/formal/test_bus_failed_delivery_model.py --regenerate

Where the code is
-----------------
Fail, Cut, DeadLetter, Refuse   ModelFailedDeliverySettler.settle
fails, cutNow, Safe             ModelFailedDeliverySettler, ModelFailedDeliveryPolicy
cuts, marked, StopEnd           ModelInFlightDeliveryCount, ModelResumedDeliveryCounts
Rewind, Commit                  _process_serial_batch, _consume_loop_concurrent
