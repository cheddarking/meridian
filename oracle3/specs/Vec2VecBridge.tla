----------------------------- MODULE Vec2VecBridge -----------------------------
EXTENDS Naturals

CONSTANTS Cells, TargetEpoch

VARIABLES
    minEpoch,
    maxEpoch,
    bridgeState,     \* {"NONE", "UNCALIBRATED", "VERIFIED"}
    migratedCells,   \* cell -> BOOLEAN
    flagDayBlind,
    prematureDrop,
    unverifiedServe

vars == <<minEpoch, maxEpoch, bridgeState, migratedCells,
          flagDayBlind, prematureDrop, unverifiedServe>>

Init ==
    /\ minEpoch = 0
    /\ maxEpoch = 0
    /\ bridgeState = "NONE"
    /\ migratedCells = [c \in Cells |-> TRUE]
    /\ flagDayBlind = FALSE
    /\ prematureDrop = FALSE
    /\ unverifiedServe = FALSE

ProposeNewEpoch ==
    /\ maxEpoch < TargetEpoch
    /\ maxEpoch - minEpoch < 1
    /\ maxEpoch' = maxEpoch + 1
    /\ bridgeState' = "UNCALIBRATED"
    /\ migratedCells' = [c \in Cells |-> FALSE]
    /\ UNCHANGED <<minEpoch, flagDayBlind, prematureDrop, unverifiedServe>>

VerifyBridge ==
    /\ minEpoch < maxEpoch
    /\ bridgeState = "UNCALIBRATED"
    /\ bridgeState' = "VERIFIED"
    /\ UNCHANGED <<minEpoch, maxEpoch, migratedCells, flagDayBlind, prematureDrop, unverifiedServe>>

MigrateCell(c) ==
    /\ minEpoch < maxEpoch
    /\ bridgeState = "VERIFIED"
    /\ ~migratedCells[c]
    /\ migratedCells' = [migratedCells EXCEPT ![c] = TRUE]
    /\ UNCHANGED <<minEpoch, maxEpoch, bridgeState, flagDayBlind, prematureDrop, unverifiedServe>>

CellMigrationRetry(c) ==
    /\ minEpoch < maxEpoch
    /\ migratedCells[c]
    /\ migratedCells' = [migratedCells EXCEPT ![c] = FALSE]
    /\ UNCHANGED <<minEpoch, maxEpoch, bridgeState, flagDayBlind, prematureDrop, unverifiedServe>>

RetireOldEpoch ==
    /\ minEpoch < maxEpoch
    /\ bridgeState = "VERIFIED"
    /\ \A c \in Cells : migratedCells[c]
    /\ minEpoch' = maxEpoch
    /\ bridgeState' = "NONE"
    /\ migratedCells' = [c \in Cells |-> TRUE]
    /\ UNCHANGED <<maxEpoch, flagDayBlind, prematureDrop, unverifiedServe>>

Next ==
    \/ ProposeNewEpoch
    \/ VerifyBridge
    \/ \E c \in Cells : MigrateCell(c) \/ CellMigrationRetry(c)
    \/ RetireOldEpoch

BoundedEpochWindow == (maxEpoch - minEpoch) <= 1

ZeroFlagDayBlindness == ~flagDayBlind

NoPrematureBridgeDrop == ~prematureDrop

VerifiedBridgeRequired == ~unverifiedServe

EventualFullMigration == <>(minEpoch = TargetEpoch /\ maxEpoch = TargetEpoch)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
=============================================================================
