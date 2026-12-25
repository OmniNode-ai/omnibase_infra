---------------------------- MODULE ConsumeOnce ----------------------------
(* Once-only handling on the contract-node path (OMN-28286). One workflow of  *)
(* two steps. Three parties:                                                  *)
(*   the row owner: per step it saves the row with the message to publish,    *)
(*     publishes from the row, closes the row. An early input publishes the   *)
(*     saved message again and closes the row itself. A death before the      *)
(*     close publishes it again.                                              *)
(*   "conv": a node without state, safe to repeat, turns each state message   *)
(*     into one command. Both commands have the same class.                   *)
(*   "act": a node that is not safe to repeat, its handler makes one outside  *)
(*     write per command. "aud" is a second such group on the commands.       *)
(* A reading node takes a record, checks, runs, publishes, marks and commits, *)
(* one step at a time. A death loses what the process held; its partitions    *)
(* continue at the committed offset. A move gives a partition to the other    *)
(* member while the old one may still run; the old member's commit is then    *)
(* refused. The mark is keyed by consumer group and message id.               *)
(*                                                                            *)
(* DESIGN "A": read the mark, run, publish, write the mark, commit.           *)
(* DESIGN "B": in one atomic step write a started mark naming the record      *)
(*   (partition and offset) before the handler; run, publish, write the       *)
(*   finished mark, commit. A reader that finds finished skips. One that      *)
(*   finds started by another record holds a copy and skips. One that finds   *)
(*   started by its own record runs again when the node is safe to repeat and *)
(*   otherwise sends the record to the dead letters, outcome unknown.         *)
(*                                                                            *)
(* Property           Kind       Config that must break it                    *)
(* OnceNoFault        invariant  mut_no_mark (the code of today),             *)
(*                               mut_id_without_cause (the second step is     *)
(*                               dropped)                                     *)
(* NoLoss             invariant  mut_mark_first (the mark before the handler  *)
(*                               with nothing to tell started from finished), *)
(*                               mut_topic_key (keyed by topic, two groups)   *)
(* NoRunAfterCommit   invariant  mut_late_mark (the mark written after the    *)
(*                               commit)                                      *)
(* NoCopySkipped      witness    wit_copy_skipped (an early input publishes   *)
(*                               the saved message again; the copy is         *)
(*                               skipped)                                     *)
(*                                                                            *)
(* NoLoss: the offset never passes a record that is neither handled, nor a    *)
(* copy of a handled one, nor in the dead letters. NoDrop is weaker: it also  *)
(* admits a record whose message another uncommitted record still carries.    *)
(* NoSecondWrite: a node that is not safe to repeat never writes twice.       *)
(* NoRunAfterCommit: no handler runs for a message that is handled and whose  *)
(* record is committed. ActingOnce is OnceNoFault for the unsafe groups only. *)
(* AllSettled (liveness): every published message ends handled or in the dead *)
(* letters. The runs of each design under each way of reading are the cfgs    *)
(* named a_* and b_*; a name with _fails_ is an expected violation, and a     *)
(* name with _live checks AllSettled with one step.                           *)
(*                                                                            *)
(* Bounds: NSTEPS steps, one early input, one death, one move, two records at *)
(* a time, two members, two partitions. results/ holds the TLC output of      *)
(* every cfg and model.sha256 (this file then the cfgs in sorted order).      *)
(*                                                                            *)
(* Not modelled: a store that cannot be read, a handler that raises, a failed *)
(* publish, a commit that fails for any reason but a moved partition, expiry  *)
(* of a mark, and a failed write to the dead letters.                         *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS DESIGN,    \* "A" | "B"
          MUT,       \* "none" | "no_mark" | "mark_first" |
                     \* "id_without_cause" | "topic_key" | "late_mark"
          GROUPS,    \* subset of {"conv", "act", "aud"}
          CHECKS,    \* the groups whose node consults the mark
          NSTEPS, PARTS, MEMBERS, SLOTS, MAXKILL, MAXMOVE, MAXEARLY

Steps   == 1..NSTEPS
Parts   == 1..PARTS
Members == 1..MEMBERS
Workers == GROUPS \X Members \X (1..SLOTS)
Topics  == {"state", "cmd"}
Topic(g) == IF g = "conv" THEN "state" ELSE "cmd"
Safe(g)  == g = "conv"
Unsafe   == GROUPS \ {"conv"}

NoRec  == <<"none", 0, 0>>
NoMark == [st |-> "none", rec |-> NoRec]
Keys   == {"conv", "act", "aud", "state", "cmd"} \X (0..2)
Idle   == [pc |-> "idle", p |-> 1, off |-> 0, ep |-> 0]

VARIABLES rpc,      \* row owner, per step
          closed,   \* the early input closed the row of the step
          log,      \* log[t][p]: records [s |-> step, id |-> message id]
          owner,    \* owner[g][p]: the member that reads the partition
          ep,       \* ep[g][p]: bumped when the holder loses the partition
          nxt,      \* nxt[g][p]: records taken
          com,      \* com[g][p]: committed offset
          settled,  \* offsets finished in memory, awaiting a contiguous commit
          w,        \* the workers
          mark,     \* the store
          runs,     \* ghost: handler runs per group and step
          handled, dead,
          late,     \* ghost: a run after the handled record was committed
          copySkip, \* ghost: a copy was skipped after an early input
          kills, moves, early

vars == <<rpc, closed, log, owner, ep, nxt, com, settled, w, mark, runs,
          handled, dead, late, copySkip, kills, moves, early>>

Init ==
  /\ rpc = [s \in Steps |-> "idle"]
  /\ closed = [s \in Steps |-> FALSE]
  /\ log = [t \in Topics |-> [p \in Parts |-> <<>>]]
  /\ owner = [g \in GROUPS |-> [p \in Parts |-> IF PARTS = 1 THEN 1 ELSE p]]
  /\ ep = [g \in GROUPS |-> [p \in Parts |-> 0]]
  /\ nxt = [g \in GROUPS |-> [p \in Parts |-> 0]]
  /\ com = [g \in GROUPS |-> [p \in Parts |-> 0]]
  /\ settled = [g \in GROUPS |-> [p \in Parts |-> {}]]
  /\ w = [x \in Workers |-> Idle]
  /\ mark = [k \in Keys |-> NoMark]
  /\ runs = [g \in GROUPS |-> [s \in Steps |-> 0]]
  /\ handled = [g \in GROUPS |-> {}]
  /\ dead = [g \in GROUPS |-> {}]
  /\ late = FALSE /\ copySkip = FALSE
  /\ kills = 0 /\ moves = 0 /\ early = 0

\* A publish lands in any partition: one partition is a keyed message, two are
\* a message without a key. The partitions are interchangeable, so the first
\* record of a topic goes to the first one.
Append1(t, p, rec) ==
  /\ IF p = 1 THEN TRUE ELSE Len(log[t][p - 1]) > 0
  /\ log' = [log EXCEPT ![t][p] = Append(@, rec)]

----------------------------------------------------------------------------
(* The row owner. A state message's id comes from the row and names its       *)
(* cause, so both publishes of one step carry one id.                         *)
Save(s) ==
  /\ rpc[s] = "idle"
  /\ IF s = 1 THEN TRUE ELSE rpc[s - 1] = "done"
  /\ rpc' = [rpc EXCEPT ![s] = "saved"]
  /\ UNCHANGED <<closed, log, owner, ep, nxt, com, settled, w, mark, runs,
                 handled, dead, late, copySkip, kills, moves, early>>

RowPublish(s) ==
  /\ rpc[s] = "saved"
  /\ rpc' = [rpc EXCEPT ![s] = "published"]
  /\ \E p \in Parts : Append1("state", p, [s |-> s, id |-> s])
  /\ UNCHANGED <<closed, owner, ep, nxt, com, settled, w, mark, runs,
                 handled, dead, late, copySkip, kills, moves, early>>

Close(s) ==
  /\ rpc[s] = "published"
  /\ rpc' = [rpc EXCEPT ![s] = "done"]
  /\ UNCHANGED <<closed, log, owner, ep, nxt, com, settled, w, mark, runs,
                 handled, dead, late, copySkip, kills, moves, early>>

Early(s) ==
  /\ early < MAXEARLY /\ rpc[s] \in {"saved", "published"} /\ ~closed[s]
  /\ early' = early + 1
  /\ closed' = [closed EXCEPT ![s] = TRUE]
  /\ \E p \in Parts : Append1("state", p, [s |-> s, id |-> s])
  /\ UNCHANGED <<rpc, owner, ep, nxt, com, settled, w, mark, runs,
                 handled, dead, late, copySkip, kills, moves>>

\* The owner dies after the publish and before the close; the row is still
\* open, so recovery publishes from it again.
RowDie(s) ==
  /\ kills < MAXKILL /\ rpc[s] = "published" /\ ~closed[s]
  /\ kills' = kills + 1
  /\ rpc' = [rpc EXCEPT ![s] = "saved"]
  /\ UNCHANGED <<closed, log, owner, ep, nxt, com, settled, w, mark, runs,
                 handled, dead, late, copySkip, moves, early>>

----------------------------------------------------------------------------
(* The reading nodes. A worker x is <<group, member, slot>>.                  *)
Rec(x) == log[Topic(x[1])][w[x].p][w[x].off]
RecName(x) == <<Topic(x[1]), w[x].p, w[x].off>>
Key(x) == IF MUT = "topic_key" THEN <<Topic(x[1]), Rec(x).id>>
                               ELSE <<x[1], Rec(x).id>>
Marks(g) == g \in CHECKS /\ MUT # "no_mark"

Go(x, pc) == w' = [w EXCEPT ![x].pc = pc]

Take(x, p) ==
  LET g == x[1] IN
  /\ w[x].pc = "idle" /\ owner[g][p] = x[2]
  \* The slots of a member are interchangeable: the lowest idle one takes.
  /\ \A k \in 1..(x[3] - 1) : w[<<g, x[2], k>>].pc # "idle"
  /\ nxt[g][p] < Len(log[Topic(g)][p])
  /\ nxt' = [nxt EXCEPT ![g][p] = @ + 1]
  /\ w' = [w EXCEPT ![x] = [pc |-> "taken", p |-> p,
                            off |-> nxt[g][p] + 1, ep |-> ep[g][p]]]
  /\ UNCHANGED <<rpc, closed, log, owner, ep, com, settled, mark, runs,
                 handled, dead, late, copySkip, kills, moves, early>>

Skip(x) ==
  /\ Go(x, "settle")
  /\ copySkip' = (copySkip \/ (early > 0 /\ mark[Key(x)].rec # RecName(x)))
  /\ UNCHANGED mark

Proceed(x) == Go(x, "run") /\ UNCHANGED <<mark, copySkip>>

Claim(x, st) ==
  /\ mark' = [mark EXCEPT ![Key(x)] = [st |-> st, rec |-> RecName(x)]]
  /\ Go(x, "run") /\ UNCHANGED copySkip

Check(x) ==
  /\ w[x].pc = "taken"
  /\ IF ~Marks(x[1]) THEN Proceed(x)
     ELSE IF MUT = "mark_first"
       THEN IF mark[Key(x)].st = "none" THEN Claim(x, "finished") ELSE Skip(x)
     ELSE IF DESIGN = "A"
       THEN IF mark[Key(x)].st = "finished" THEN Skip(x) ELSE Proceed(x)
     ELSE IF mark[Key(x)].st = "none" THEN Claim(x, "started")
     ELSE IF mark[Key(x)].st = "finished" THEN Skip(x)
     ELSE IF mark[Key(x)].rec # RecName(x) THEN Skip(x)
     ELSE IF Safe(x[1]) THEN Proceed(x)
     ELSE Go(x, "todead") /\ UNCHANGED <<mark, copySkip>>
  /\ UNCHANGED <<rpc, closed, log, owner, ep, nxt, com, settled, runs,
                 handled, dead, late, kills, moves, early>>

CommittedStep(g, s) ==
  \E p \in Parts : \E i \in 1..com[g][p] : log[Topic(g)][p][i].s = s

Run(x) ==
  LET g == x[1]
      s == Rec(x).s IN
  /\ w[x].pc = "run"
  /\ runs' = [runs EXCEPT ![g][s] = IF @ < 3 THEN @ + 1 ELSE @]
  /\ late' = (late \/ (s \in handled[g] /\ CommittedStep(g, s)))
  /\ Go(x, "publish")
  /\ UNCHANGED <<rpc, closed, log, owner, ep, nxt, com, settled, mark,
                 handled, dead, copySkip, kills, moves, early>>

\* The id of a command names the state message that caused it. Without the
\* cause both steps publish one id (0).
CmdId(s) == IF MUT = "id_without_cause" THEN 0 ELSE s

AfterPublish(g) ==
  IF Marks(g) /\ MUT \notin {"mark_first", "late_mark"} THEN "mark" ELSE "settle"

Publish(x) ==
  LET g == x[1]
      s == Rec(x).s IN
  /\ w[x].pc = "publish"
  /\ IF g = "conv"
       THEN \E p \in Parts : Append1("cmd", p, [s |-> s, id |-> CmdId(s)])
       ELSE UNCHANGED log
  /\ handled' = [handled EXCEPT ![g] = @ \cup {s}]
  /\ Go(x, AfterPublish(g))
  /\ UNCHANGED <<rpc, closed, owner, ep, nxt, com, settled, mark, runs,
                 dead, late, copySkip, kills, moves, early>>

Finished(x) ==
  mark' = [mark EXCEPT ![Key(x)] = [st |-> "finished", rec |-> RecName(x)]]

WriteMark(x) ==
  /\ w[x].pc = "mark"
  /\ Finished(x) /\ Go(x, "settle")
  /\ UNCHANGED <<rpc, closed, log, owner, ep, nxt, com, settled, runs,
                 handled, dead, late, copySkip, kills, moves, early>>

ToDead(x) ==
  /\ w[x].pc = "todead"
  /\ dead' = [dead EXCEPT ![x[1]] = @ \cup {Rec(x).s}]
  /\ Go(x, "settle")
  /\ UNCHANGED <<rpc, closed, log, owner, ep, nxt, com, settled, mark, runs,
                 handled, late, copySkip, kills, moves, early>>

\* The offset moves over the contiguous finished records only.
Contiguous(from, done) ==
  CHOOSE n \in from..(from + Cardinality(done)) :
    /\ \A i \in (from + 1)..n : i \in done
    /\ (n + 1) \notin done

Commit(x) ==
  LET g == x[1]
      p == w[x].p
      held == w[x].ep = ep[g][p]
      done == settled[g][p] \cup {w[x].off}
      to == Contiguous(com[g][p], done) IN
  /\ w[x].pc = "settle"
  /\ IF held
       THEN /\ com' = [com EXCEPT ![g][p] = to]
            /\ settled' = [settled EXCEPT ![g][p] = {i \in done : i > to}]
       ELSE UNCHANGED <<com, settled>>
  /\ w' = [w EXCEPT ![x] =
             IF MUT = "late_mark" /\ Marks(g) THEN [@ EXCEPT !.pc = "latemark"]
             ELSE Idle]
  /\ UNCHANGED <<rpc, closed, log, owner, ep, nxt, mark, runs, handled, dead,
                 late, copySkip, kills, moves, early>>

LateMark(x) ==
  /\ w[x].pc = "latemark"
  /\ Finished(x)
  /\ w' = [w EXCEPT ![x] = Idle]
  /\ UNCHANGED <<rpc, closed, log, owner, ep, nxt, com, settled, runs,
                 handled, dead, late, copySkip, kills, moves, early>>

\* The process of one member dies. Nothing of it runs afterwards.
Die(g, m) ==
  /\ kills < MAXKILL
  /\ \E k \in 1..SLOTS : w[<<g, m, k>>].pc # "idle"
  /\ kills' = kills + 1
  /\ w' = [x \in Workers |-> IF x[1] = g /\ x[2] = m THEN Idle ELSE w[x]]
  /\ nxt' = [nxt EXCEPT ![g] =
              [p \in Parts |-> IF owner[g][p] = m THEN com[g][p] ELSE @[p]]]
  /\ settled' = [settled EXCEPT ![g] =
              [p \in Parts |-> IF owner[g][p] = m THEN {} ELSE @[p]]]
  /\ ep' = [ep EXCEPT ![g] =
              [p \in Parts |-> IF owner[g][p] = m THEN @[p] + 1 ELSE @[p]]]
  /\ UNCHANGED <<rpc, closed, log, owner, com, mark, runs, handled, dead,
                 late, copySkip, moves, early>>

\* The partition goes to another member, also while a handler runs.
Move(g, p, m) ==
  /\ moves < MAXMOVE /\ owner[g][p] # m
  /\ moves' = moves + 1
  /\ owner' = [owner EXCEPT ![g][p] = m]
  /\ ep' = [ep EXCEPT ![g][p] = @ + 1]
  /\ nxt' = [nxt EXCEPT ![g][p] = com[g][p]]
  /\ settled' = [settled EXCEPT ![g][p] = {}]
  /\ UNCHANGED <<rpc, closed, log, com, w, mark, runs, handled, dead, late,
                 copySkip, kills, early>>

Next ==
  \/ \E s \in Steps : Save(s) \/ RowPublish(s) \/ Close(s) \/ Early(s) \/ RowDie(s)
  \/ \E x \in Workers :
       \/ \E p \in Parts : Take(x, p)
       \/ Check(x) \/ Run(x) \/ Publish(x) \/ WriteMark(x) \/ ToDead(x)
       \/ Commit(x) \/ LateMark(x)
  \/ \E g \in GROUPS, m \in Members : Die(g, m)
  \/ \E g \in GROUPS, p \in Parts, m \in Members : Move(g, p, m)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

----------------------------------------------------------------------------
TypeOK ==
  /\ rpc \in [Steps -> {"idle", "saved", "published", "done"}]
  /\ \A x \in Workers : w[x].pc \in {"idle", "taken", "run", "publish", "mark",
                                     "todead", "settle", "latemark"}
  /\ \A k \in Keys : mark[k].st \in {"none", "started", "finished"}
  /\ \A g \in GROUPS, p \in Parts : com[g][p] <= Len(log[Topic(g)][p])
  /\ kills <= MAXKILL /\ moves <= MAXMOVE /\ early <= MAXEARLY

Quiescent ==
  /\ \A s \in Steps : rpc[s] = "done"
  /\ \A g \in GROUPS, p \in Parts : com[g][p] = Len(log[Topic(g)][p])
  /\ \A x \in Workers : w[x].pc = "idle"

NoFault == kills = 0 /\ moves = 0

Once(gs) ==
  NoFault =>
    /\ \A g \in gs, s \in Steps : runs[g][s] <= 1
    /\ Quiescent => \A g \in gs, s \in Steps : runs[g][s] = 1

OnceNoFault == Once(GROUPS)
ActingOnce  == Once(Unsafe)

Accounted(g, s) == s \in handled[g] \/ s \in dead[g]

NoLoss ==
  \A g \in GROUPS, p \in Parts :
    \A i \in 1..com[g][p] : Accounted(g, log[Topic(g)][p][i].s)

NoDrop ==
  \A g \in GROUPS, p \in Parts : \A i \in 1..com[g][p] :
    LET s == log[Topic(g)][p][i].s IN
    \/ Accounted(g, s)
    \/ \E q \in Parts : \E j \in (com[g][q] + 1)..Len(log[Topic(g)][q]) :
         log[Topic(g)][q][j].s = s

NoSecondWrite == \A g \in Unsafe, s \in Steps : runs[g][s] <= 1

NoRunAfterCommit == ~late

AllSettled ==
  <>[](Quiescent /\ \A g \in GROUPS, s \in Steps : Accounted(g, s))

\* Witness: an invariant that the model must violate.
NoCopySkipped == ~copySkip

=============================================================================
