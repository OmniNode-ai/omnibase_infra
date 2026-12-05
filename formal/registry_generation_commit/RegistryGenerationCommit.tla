------------------------ MODULE RegistryGenerationCommit ----------------------
(* Registry rows committed by announcer generation (OMN-26842, T5 of the    *)
(* partner MCP adapter plan). One announcer (a runtime) attaches nodes and  *)
(* announces each one; the registry holds one row per node. The registry   *)
(* keeps a durable per-announcer counter: a boot claims the next            *)
(* generation before it emits, every announcement and the closing           *)
(* roster_complete carry that number. Announcements of a generation wait    *)
(* in a pending set; the visible rows change only when a matching           *)
(* roster_complete promotes the generation in one step, which also          *)
(* withdraws the announcer's rows the roster omits.                         *)
(*                                                                            *)
(* Network: every message may be delayed any time and arrive after later   *)
(* boots (an older boot's announcement arriving late); a roster_complete   *)
(* may also be corrupt (its roster differs from what was announced), and    *)
(* may be lost. A restart or a same-content re-announce is another Boot.    *)
(*                                                                            *)
(* Property                  Kind       Mutation that must break it         *)
(* ListedFromCommitted       invariant  mut_no_digest (a commit whose       *)
(*                                      roster differs from the pending     *)
(*                                      rows is promoted)                   *)
(* SealedMatchesAnnounced    invariant  mut_outside_roster (an announcement *)
(*                                      for a node outside the sealed       *)
(*                                      roster is accepted)                 *)
(* CommittedMonotonic        action     mut_stale_commit (a roster_complete *)
(*                                      from an older generation promotes)  *)
(* RowsChangeOnlyAtCommit    action     mut_no_stage (an announcement       *)
(*                                      writes the visible row at once)     *)
(* RowGenerationMonotonic    action     held by Model; no mutation of its   *)
(*                                      own (mut_stale_commit stops at      *)
(*                                      CommittedMonotonic first)           *)
(*                                                                            *)
(* ListedFromCommitted is the plan's property: a tool is listed only from  *)
(* a row of the announcer's committed generation, ACTIVE and a member of   *)
(* the sealed roster. Bounds: 2 nodes, 2 boots (generations 1..2).          *)
(* results/ holds TLC output for Model.cfg and each mut_*.cfg and           *)
(* model.sha256, the sha256 of this file then the cfg files in sorted      *)
(* order.                                                                    *)
EXTENDS Naturals, FiniteSets

CONSTANTS Nodes, MaxGen,
          StageAnnouncements,   \* FALSE: announcements write visible rows at once
          CheckDigest,          \* FALSE: promote without comparing roster to pending
          CheckGeneration,      \* FALSE: promote a roster_complete of any generation
          CheckSealed           \* FALSE: accept announcements outside the sealed roster

VARIABLES claimed,    \* durable counter: highest generation claimed
          committed,  \* highest generation promoted (0 = none)
          sealed,     \* node ids of the committed roster
          accepted,   \* set of <<gen, node>> pending or committed announcements
          rowState,   \* node -> "none" | "ACTIVE" | "withdrawn"
          rowGen,     \* node -> generation stamp of its visible row (0 = none)
          net         \* messages in flight

vars == <<claimed, committed, sealed, accepted, rowState, rowGen, net>>

Gens == 1..MaxGen
Ann(g, n) == [kind |-> "announce", gen |-> g, node |-> n]
Comp(g, r) == [kind |-> "complete", gen |-> g, roster |-> r]
AnnouncedAt(g) == {n \in Nodes : <<g, n>> \in accepted}

TypeOK ==
    /\ claimed \in 0..MaxGen /\ committed \in 0..MaxGen
    /\ sealed \subseteq Nodes
    /\ accepted \subseteq (Gens \X Nodes)
    /\ rowState \in [Nodes -> {"none", "ACTIVE", "withdrawn"}]
    /\ rowGen \in [Nodes -> 0..MaxGen]

Init ==
    /\ claimed = 0 /\ committed = 0 /\ sealed = {}
    /\ accepted = {}
    /\ rowState = [n \in Nodes |-> "none"]
    /\ rowGen = [n \in Nodes |-> 0]
    /\ net = {}

\* A boot claims the next generation, then emits its roster R and the commit.
Boot(R) ==
    /\ claimed < MaxGen
    /\ claimed' = claimed + 1
    /\ net' = net \cup {Ann(claimed + 1, n) : n \in R} \cup {Comp(claimed + 1, R)}
    /\ UNCHANGED <<committed, sealed, accepted, rowState, rowGen>>

\* A corrupt commit for a claimed generation: its roster is arbitrary.
CorruptComplete(g, r) ==
    /\ g \in 1..claimed
    /\ net' = net \cup {Comp(g, r)}
    /\ UNCHANGED <<claimed, committed, sealed, accepted, rowState, rowGen>>

Stale(m) == m.gen < claimed
OutsideSealed(m) == m.gen = committed /\ m.node \notin sealed

DeliverAnnounce(m) ==
    /\ m \in net /\ m.kind = "announce"
    /\ net' = net \ {m}
    /\ IF (Stale(m)) \/ (CheckSealed /\ OutsideSealed(m))
          THEN UNCHANGED <<claimed, committed, sealed, accepted, rowState, rowGen>>
       ELSE
         /\ accepted' = accepted \cup {<<m.gen, m.node>>}
         /\ IF StageAnnouncements
               THEN UNCHANGED <<rowState, rowGen>>
               ELSE /\ rowState' = [rowState EXCEPT ![m.node] = "ACTIVE"]
                    /\ rowGen' = [rowGen EXCEPT ![m.node] = m.gen]
         /\ UNCHANGED <<claimed, committed, sealed>>

\* Promote: verify the roster against the pending rows, one step.
Promote(m) ==
    /\ m \in net /\ m.kind = "complete"
    /\ (~CheckGeneration \/ (m.gen = claimed /\ m.gen > committed))
    /\ (~CheckDigest \/ m.roster = AnnouncedAt(m.gen))
    /\ net' = net \ {m}
    /\ committed' = m.gen
    /\ sealed' = m.roster
    /\ rowState' = [n \in Nodes |->
         IF n \in m.roster THEN "ACTIVE"
         ELSE IF rowState[n] = "none" THEN "none" ELSE "withdrawn"]
    /\ rowGen' = [n \in Nodes |-> IF n \in m.roster THEN m.gen ELSE rowGen[n]]
    /\ UNCHANGED <<claimed, accepted>>

\* A commit is dropped when stale or after its timeout; nothing is withdrawn.
DropComplete(m) ==
    /\ m \in net /\ m.kind = "complete"
    /\ net' = net \ {m}
    /\ UNCHANGED <<claimed, committed, sealed, accepted, rowState, rowGen>>

Next ==
    \/ \E R \in (SUBSET Nodes) \ {{}} : Boot(R)
    \/ \E g \in Gens, r \in SUBSET Nodes : CorruptComplete(g, r)
    \/ \E m \in net : DeliverAnnounce(m) \/ Promote(m) \/ DropComplete(m)

Spec == Init /\ [][Next]_vars

Listed(n) ==
    /\ rowState[n] = "ACTIVE"
    /\ committed > 0
    /\ rowGen[n] = committed
    /\ n \in sealed

\* A tool is listed only from a row of the committed generation, announced at it.
ListedFromCommitted ==
    \A n \in Nodes : Listed(n) => (rowGen[n] = committed /\ <<committed, n>> \in accepted)

\* The sealed roster is exactly what was announced at the committed generation.
SealedMatchesAnnounced ==
    committed > 0 => sealed = AnnouncedAt(committed)

CommittedMonotonic == [][committed' >= committed]_vars
RowGenerationMonotonic == [][\A n \in Nodes : rowGen'[n] >= rowGen[n]]_vars
RowsChangeOnlyAtCommit ==
    [][committed' = committed => (rowState' = rowState /\ rowGen' = rowGen)]_vars
===============================================================================
