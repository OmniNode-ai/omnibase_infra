-------------------------- MODULE BusFailedDelivery --------------------------
(* What the bus does with a record whose delivery ended without a result      *)
(* (OMN-19260). One partition of one consumer group, N records, one process   *)
(* at a time that dispatches up to K of them together (K = 1 is the serial     *)
(* loop, K > 1 a subscription that declares consume_concurrency).             *)
(*                                                                            *)
(* A delivery can end four ways: the handler returns; it raises (Fail); the   *)
(* process stops cleanly and cancels it after the shutdown drain (Cut); the   *)
(* process dies under it (Kill). The committed offset may pass a record only  *)
(* when the handler returned or a dead letter was confirmed.                  *)
(*                                                                            *)
(* Two counts bound the redelivery, against one limit L:                      *)
(*   fails[r]  raises of r in this process; lost with the process             *)
(*   cuts      stops that ended the handler of the record at the committed    *)
(*             offset, cancelled or raising, and deaths under it once it is   *)
(*             marked slow; stored beside that offset, so it outlives the     *)
(*             process                                                        *)
(*                                                                            *)
(* Safe is the node's declaration. FALSE means a second run of the handler    *)
(* repeats an outside write, so a raise or a cut dead-letters the record      *)
(* instead of delivering it again. A death still delivers it again: nothing   *)
(* ran to say otherwise. That window is not closed here, only in the node.    *)
(*                                                                            *)
(* Property           Config that must break it                               *)
(* NoLoss             mut_ack_cut (a cut record is acknowledged, the code     *)
(*                    before this change), mut_ack_fail (the same for a       *)
(*                    raise), mut_ack_unconfirmed (an unconfirmed dead letter *)
(*                    lets the offset pass)                                   *)
(* StopBound          mut_no_cut_count (a stop is not counted) and            *)
(*                    mut_no_dead_letter (at the limit the record is          *)
(*                    delivered again instead)                                *)
(* UnsafeNotRepeated  mut_redeliver_unsafe (the declaration is ignored)       *)
(* AllSettled         liveness, checked in the passing configs only           *)
(* NoCutReturned      wit_redelivered: its violation shows a cut record       *)
(*                    delivered again and returned                            *)
(*                                                                            *)
(* UnsafeNotRepeated leaves out the second run after a death on purpose: Kill *)
(* clears ended for the records it leaves uncommitted.                        *)
(*                                                                            *)
(* Not modelled: rebalances (another member resumes at the committed offset,  *)
(* which is a Kill here), several partitions (each has its own offset and     *)
(* counts), the time the drain takes, and a handler that ignores its          *)
(* cancellation (its record stays uncommitted, which is a Kill here).         *)
EXTENDS Naturals, FiniteSets

CONSTANTS N, K, L, Safe, MaxStop, MaxKill, MaxFail, MaxRefuse, MUT

VARIABLES comm,       \* records 1..comm are committed
          cuts,       \* the count stored beside the committed offset
          proc,       \* up, stopping, down
          ph,         \* ph[r]: idle, run, rew (asked for redelivery), dlq, fin
          wrote,      \* wrote[r]: this delivery made its outside write
          fails,      \* fails[r]: raises in this process
          marked,     \* the serial loop stored this delivery as in flight
          done, dead, lost,   \* returned; dead letter confirmed; given up
          ended,      \* ghost: a delivery of r in this process returned, raised
                      \* or was cut, so a second one repeats its outside write
          repeated,   \* ghost: r was dispatched again after ended[r]
          cutNow,     \* records whose handler this stop ended
          stopCuts,   \* ghost: stops that cut r while it was the next to commit
          stops, kills, raises, refusals

vars == <<comm, cuts, proc, ph, wrote, fails, marked, done, dead, lost, ended,
          repeated, cutNow, stopCuts, stops, kills, raises, refusals>>
budget == <<stops, kills, raises, refusals>>
Recs == 1..N
Head == comm + 1
Rew == {r \in Recs : ph[r] = "rew"}
Busy == {r \in Recs : ph[r] \in {"run", "dlq"}}
Low(S) == CHOOSE r \in S : \A s \in S : r <= s

Init == /\ comm = 0 /\ cuts = 0 /\ proc = "up" /\ marked = FALSE
        /\ ph = [r \in Recs |-> "idle"]
        /\ wrote = [r \in Recs |-> FALSE]
        /\ fails = [r \in Recs |-> 0]
        /\ done = {} /\ dead = {} /\ lost = {} /\ ended = {} /\ repeated = {}
        /\ stopCuts = [r \in Recs |-> 0] /\ cutNow = {}
        /\ stops = 0 /\ kills = 0 /\ raises = 0 /\ refusals = 0

Dispatch(r) ==
    /\ proc = "up" /\ Rew = {} /\ ph[r] = "idle"
    /\ r > comm /\ r <= comm + K
    /\ \A s \in Recs : (s > comm /\ s < r) => ph[s] # "idle"
    /\ IF r = Head /\ cuts >= L /\ MUT # "no_dead_letter"
       THEN /\ ph' = [ph EXCEPT ![r] = "dlq"] /\ UNCHANGED repeated
       ELSE /\ ph' = [ph EXCEPT ![r] = "run"]
            /\ repeated' = IF r \in ended THEN repeated \cup {r} ELSE repeated
    /\ UNCHANGED <<comm, cuts, proc, wrote, fails, marked, done, dead, lost,
                   ended, cutNow, stopCuts, budget>>

Write(r) == /\ proc # "down" /\ ph[r] = "run" /\ ~wrote[r]
            /\ wrote' = [wrote EXCEPT ![r] = TRUE]
            /\ UNCHANGED <<comm, cuts, proc, ph, fails, marked, done, dead,
                           lost, ended, repeated, cutNow, stopCuts, budget>>

Return(r) == /\ proc # "down" /\ ph[r] = "run" /\ wrote[r]
             /\ ph' = [ph EXCEPT ![r] = "fin"] /\ done' = done \cup {r}
             /\ ended' = ended \cup {r}
             /\ UNCHANGED <<comm, cuts, proc, wrote, fails, marked, dead, lost,
                            repeated, cutNow, stopCuts, budget>>

Fail(r) ==
    /\ proc # "down" /\ ph[r] = "run" /\ raises < MaxFail
    /\ raises' = raises + 1 /\ ended' = ended \cup {r}
    /\ cutNow' = IF proc = "stopping" THEN cutNow \cup {r} ELSE cutNow
    /\ fails' = [fails EXCEPT ![r] = @ + 1]
    /\ ph' = [ph EXCEPT ![r] =
                IF MUT = "ack_fail" THEN "fin"
                ELSE IF (Safe \/ MUT = "redeliver_unsafe") /\ fails[r] + 1 < L
                     THEN "rew" ELSE "dlq"]
    /\ UNCHANGED <<comm, cuts, proc, wrote, marked, done, dead, lost, repeated,
                   stopCuts, stops, kills, refusals>>

DeadLetter(r) == /\ proc # "down" /\ ph[r] = "dlq"
                 /\ dead' = dead \cup {r} /\ ph' = [ph EXCEPT ![r] = "fin"]
                 /\ UNCHANGED <<comm, cuts, proc, wrote, fails, marked, done,
                                lost, ended, repeated, cutNow, stopCuts, budget>>

(* An unsafe node's record is given up with an error line: the alternative is *)
(* a second outside write.                                                     *)
Refuse(r) == /\ proc # "down" /\ ph[r] = "dlq" /\ refusals < MaxRefuse
             /\ refusals' = refusals + 1
             /\ IF Safe \/ (r = Head /\ cuts >= L)
                THEN /\ ph' = [ph EXCEPT ![r] =
                                 IF MUT = "ack_unconfirmed" THEN "fin" ELSE "rew"]
                     /\ UNCHANGED lost
                ELSE /\ ph' = [ph EXCEPT ![r] = "fin"] /\ lost' = lost \cup {r}
             /\ UNCHANGED <<comm, cuts, proc, wrote, fails, marked, done, dead,
                            ended, repeated, cutNow, stopCuts, stops, kills, raises>>

(* The loop drains, then moves the fetch position to the lowest request.      *)
Rewind == /\ proc = "up" /\ Rew # {} /\ Busy = {}
          /\ LET low == Low(Rew) IN
             /\ ph' = [r \in Recs |-> IF r >= low THEN "idle" ELSE ph[r]]
             /\ wrote' = [r \in Recs |-> IF r >= low THEN FALSE ELSE wrote[r]]
          /\ marked' = FALSE
          /\ UNCHANGED <<comm, cuts, proc, fails, done, dead, lost, ended,
                         repeated, cutNow, stopCuts, budget>>

Commit == /\ proc # "down" /\ comm < N /\ ph[Head] = "fin"
          /\ comm' = Head /\ cuts' = 0 /\ marked' = FALSE
          /\ UNCHANGED <<proc, ph, wrote, fails, done, dead, lost, ended,
                         repeated, cutNow, stopCuts, budget>>

Mark == /\ K = 1 /\ proc = "up" /\ comm < N /\ ph[Head] = "run" /\ ~marked
        /\ marked' = TRUE
        /\ UNCHANGED <<comm, cuts, proc, ph, wrote, fails, done, dead, lost,
                       ended, repeated, cutNow, stopCuts, budget>>

StopBegin == /\ proc = "up" /\ stops < MaxStop
             /\ stops' = stops + 1 /\ proc' = "stopping" /\ marked' = FALSE
             /\ UNCHANGED <<comm, cuts, ph, wrote, fails, done, dead, lost,
                            ended, repeated, cutNow, stopCuts, kills, raises, refusals>>

Cut(r) == /\ proc = "stopping" /\ ph[r] = "run"
          /\ ended' = ended \cup {r} /\ cutNow' = cutNow \cup {r}
          /\ ph' = [ph EXCEPT ![r] =
                      IF MUT = "ack_cut" THEN "fin"
                      ELSE IF Safe \/ MUT = "redeliver_unsafe" THEN "rew" ELSE "dlq"]
          /\ UNCHANGED <<comm, cuts, proc, wrote, fails, marked, done, dead,
                         lost, repeated, stopCuts, budget>>

Reset == /\ ph' = [r \in Recs |-> IF r <= comm THEN "fin" ELSE "idle"]
         /\ wrote' = [r \in Recs |-> FALSE]
         /\ fails' = [r \in Recs |-> 0]
         /\ marked' = FALSE /\ proc' = "down"

StopEnd ==
    /\ proc = "stopping" /\ Busy = {}
    /\ (comm < N => ph[Head] # "fin")
    /\ IF Rew # {} /\ Low(Rew) = Head /\ Head \in cutNow
       THEN /\ stopCuts' = [stopCuts EXCEPT ![Head] = @ + 1]
            /\ cuts' = IF MUT = "no_cut_count" THEN cuts
                       ELSE IF cuts < L THEN cuts + 1 ELSE cuts
       ELSE UNCHANGED <<stopCuts, cuts>>
    /\ Reset /\ cutNow' = {}
    /\ UNCHANGED <<comm, done, dead, lost, ended, repeated, budget>>

Kill == /\ proc # "down" /\ kills < MaxKill /\ kills' = kills + 1
        /\ cuts' = IF marked /\ cuts < L THEN cuts + 1 ELSE cuts
        /\ ended' = {r \in ended : r <= comm}
        /\ Reset
        /\ UNCHANGED <<comm, done, dead, lost, repeated, cutNow, stopCuts, stops,
                       raises, refusals>>

Start == /\ proc = "down" /\ proc' = "up"
         /\ UNCHANGED <<comm, cuts, ph, wrote, fails, marked, done, dead, lost,
                        ended, repeated, cutNow, stopCuts, budget>>

Step(r) == Dispatch(r) \/ Write(r) \/ Return(r) \/ DeadLetter(r) \/ Cut(r)
Next == \/ \E r \in Recs : Step(r) \/ Fail(r) \/ Refuse(r)
        \/ Rewind \/ Commit \/ Mark \/ StopBegin \/ StopEnd \/ Kill \/ Start

Spec == /\ Init /\ [][Next]_vars
        /\ \A r \in Recs : WF_vars(Step(r))
        /\ WF_vars(Rewind) /\ WF_vars(Commit) /\ WF_vars(StopEnd) /\ WF_vars(Start)

TypeOK == /\ comm \in 0..N /\ cuts \in 0..L /\ proc \in {"up", "stopping", "down"}
          /\ ph \in [Recs -> {"idle", "run", "rew", "dlq", "fin"}]
NoLoss == \A r \in Recs : r <= comm => \/ r \in done \/ r \in dead
                                       \/ (r \in lost /\ ~Safe /\ refusals > 0)
StopBound == \A r \in Recs : stopCuts[r] <= L
UnsafeNotRepeated == ~Safe => repeated = {}
NoCutReturned == \A r \in Recs : ~(stopCuts[r] > 0 /\ r \in done)
AllSettled == <>(comm = N)
=============================================================================
