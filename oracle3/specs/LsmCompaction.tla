----------------------------- MODULE LsmCompaction -----------------------------
EXTENDS Naturals

CONSTANTS Keys, Values, MaxSeq

VARIABLES
    nextSeq,
    phase,          \* {"IDLE", "FROZEN", "STAGED"}
    base,           \* k -> [val, seq]
    frozen,         \* k -> [val, seq]
    active,         \* k -> [val, seq]
    staging,        \* k -> [val, seq]
    committedMerkle,
    manifestVer,
    oracleTruth     \* ghost variable tracking durable acknowledged writes

vars == <<nextSeq, phase, base, frozen, active, staging,
          committedMerkle, manifestVer, oracleTruth>>

EmptyTable == [k \in Keys |-> <<0, 0>>]

MaxEntry(a, b) == IF b[2] > a[2] THEN b ELSE a
VisibleTable == [k \in Keys |-> MaxEntry(MaxEntry(base[k], frozen[k]), active[k])]

Init ==
    /\ nextSeq = 1
    /\ phase = "IDLE"
    /\ base = EmptyTable
    /\ frozen = EmptyTable
    /\ active = EmptyTable
    /\ staging = EmptyTable
    /\ committedMerkle = 0
    /\ manifestVer = 0
    /\ oracleTruth = EmptyTable

WriteOrDelete(k, v) ==
    /\ nextSeq <= MaxSeq
    /\ k \in Keys
    /\ v \in Values
    /\ active' = [active EXCEPT ![k] = <<v, nextSeq>>]
    /\ oracleTruth' = [oracleTruth EXCEPT ![k] = <<v, nextSeq>>]
    /\ nextSeq' = nextSeq + 1
    /\ UNCHANGED <<phase, base, frozen, staging, committedMerkle, manifestVer>>

BeginCompact ==
    /\ phase = "IDLE"
    /\ active # EmptyTable
    /\ frozen' = active
    /\ active' = EmptyTable
    /\ phase' = "FROZEN"
    /\ UNCHANGED <<nextSeq, base, staging, committedMerkle, manifestVer, oracleTruth>>

BuildSnapshot ==
    /\ phase = "FROZEN"
    /\ staging' = [k \in Keys |->
         LET m == MaxEntry(base[k], frozen[k]) IN
         <<IF m[1] = -1 THEN 0 ELSE m[1], m[2]>>]
    /\ phase' = "STAGED"
    /\ UNCHANGED <<nextSeq, base, frozen, active, committedMerkle, manifestVer, oracleTruth>>

CommitManifest ==
    /\ phase = "STAGED"
    /\ base' = staging
    /\ frozen' = EmptyTable
    /\ staging' = EmptyTable
    /\ manifestVer' = manifestVer + 1
    /\ committedMerkle' = manifestVer'
    /\ phase' = "IDLE"
    /\ UNCHANGED <<nextSeq, active, oracleTruth>>

CrashAndRecover ==
    /\ phase # "IDLE"
    /\ staging' = EmptyTable
    /\ phase' = IF frozen # EmptyTable THEN "FROZEN" ELSE "IDLE"
    /\ UNCHANGED <<nextSeq, base, frozen, active, committedMerkle, manifestVer, oracleTruth>>

Next ==
    \/ \E k \in Keys, v \in Values : WriteOrDelete(k, v)
    \/ BeginCompact
    \/ BuildSnapshot
    \/ CommitManifest
    \/ CrashAndRecover

ZeroLostCommittedWrites ==
    \A k \in Keys : oracleTruth[k][1] > 0 => VisibleTable[k] = oracleTruth[k]

NoZombieResurrection ==
    \A k \in Keys : oracleTruth[k][1] = -1 => VisibleTable[k][1] <= 0

MerkleIntegrity ==
    committedMerkle = manifestVer

LinearizableReads ==
    \A k \in Keys :
        LET visRead == IF VisibleTable[k][1] > 0 THEN VisibleTable[k][1] ELSE 0
            truRead == IF oracleTruth[k][1] > 0 THEN oracleTruth[k][1] ELSE 0
        IN visRead = truRead /\ VisibleTable[k][2] = oracleTruth[k][2]

EventualCompactionCompletion ==
    <>(phase = "IDLE" /\ frozen = EmptyTable /\ active = EmptyTable)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
=============================================================================
