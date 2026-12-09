------------------------------ MODULE CrawlLease ------------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Peers, MaxK, LeaseTTL, CrawlDelay, MaxSkew, MaxTicks

VARIABLES
    tick,
    noindex,
    health,          \* peer -> {"healthy", "partitioned", "crashed"}
    realLeaseUntil,  \* peer -> integer expiry (-1 if none)
    coordLeases,     \* peer -> [exp, fence]
    fencedUntil,     \* peer -> safe tick after partition reclaim
    lastFence,
    nextOriginOk,
    completedCrawls

vars == <<tick, noindex, health, realLeaseUntil, coordLeases, fencedUntil,
          lastFence, nextOriginOk, completedCrawls>>

ActivePeers == {p \in Peers : realLeaseUntil[p] >= tick}
CoordPeers == DOMAIN coordLeases
FencedPeers == {p \in DOMAIN fencedUntil : fencedUntil[p] > tick}

Init ==
    /\ tick = 0
    /\ noindex = FALSE
    /\ health = [p \in Peers |-> "healthy"]
    /\ realLeaseUntil = [p \in Peers |-> -1]
    /\ coordLeases = [p \in {} |-> <<0, 0>>]
    /\ fencedUntil = [p \in {} |-> 0]
    /\ lastFence = 0
    /\ nextOriginOk = 0
    /\ completedCrawls = 0

AdvanceTick ==
    /\ tick < MaxTicks
    /\ tick' = tick + 1
    /\ coordLeases' = [p \in {q \in CoordPeers : coordLeases[q][1] >= tick'} |-> coordLeases[p]]
    /\ realLeaseUntil' = [p \in Peers |-> IF realLeaseUntil[p] >= tick' THEN realLeaseUntil[p] ELSE -1]
    /\ fencedUntil' =
         [p \in {q \in (DOMAIN fencedUntil \cup CoordPeers) :
                    (IF q \in CoordPeers /\ coordLeases[q][1] < tick'
                     THEN coordLeases[q][1] + (2 * MaxSkew)
                     ELSE fencedUntil[q]) > tick'} |->
            IF p \in CoordPeers /\ coordLeases[p][1] < tick'
            THEN coordLeases[p][1] + (2 * MaxSkew)
            ELSE fencedUntil[p]]
    /\ UNCHANGED <<noindex, health, lastFence, nextOriginOk, completedCrawls>>

GrantLease(p) ==
    /\ tick < MaxTicks
    /\ health[p] = "healthy"
    /\ p \notin CoordPeers
    /\ p \notin FencedPeers
    /\ Cardinality(CoordPeers \cup FencedPeers) < MaxK
    /\ lastFence' = lastFence + 1
    /\ coordLeases' = coordLeases @@ (p :> <<tick + LeaseTTL, lastFence'>>)
    /\ realLeaseUntil' = [realLeaseUntil EXCEPT ![p] = tick + LeaseTTL]
    /\ UNCHANGED <<tick, noindex, health, fencedUntil, nextOriginOk, completedCrawls>>

ReclaimLease(p) ==
    /\ p \in CoordPeers
    /\ health[p] # "healthy"
    /\ LET safeTick == coordLeases[p][1] + (2 * MaxSkew) IN
       /\ fencedUntil' = IF safeTick > tick THEN fencedUntil @@ (p :> safeTick) ELSE fencedUntil
       /\ coordLeases' = [q \in (CoordPeers \ {p}) |-> coordLeases[q]]
    /\ UNCHANGED <<tick, noindex, health, realLeaseUntil, lastFence, nextOriginOk, completedCrawls>>

ExecuteCrawl(p) ==
    /\ ~noindex
    /\ tick >= nextOriginOk
    /\ p \in CoordPeers
    /\ health[p] = "healthy"
    /\ realLeaseUntil[p] >= tick
    /\ nextOriginOk' = tick + CrawlDelay
    /\ completedCrawls' = completedCrawls + 1
    /\ UNCHANGED <<tick, noindex, health, realLeaseUntil, coordLeases, fencedUntil, lastFence>>

Next ==
    \/ AdvanceTick
    \/ \E p \in Peers : GrantLease(p) \/ ReclaimLease(p) \/ ExecuteCrawl(p)

BoundedLeaseHolders ==
    /\ Cardinality(ActivePeers) <= MaxK
    /\ Cardinality(CoordPeers) <= MaxK

ZeroDDoSOriginBound ==
    Cardinality(ActivePeers) <= MaxK

NoIndexRespect ==
    ~noindex \/ UNCHANGED completedCrawls

MonotonicFencing ==
    lastFence >= 0 /\ \A p \in CoordPeers : coordLeases[p][2] <= lastFence

EventualCrawlRecovery ==
    (~noindex /\ tick < MaxTicks /\ \E p \in Peers : health[p] = "healthy")
        ~> (completedCrawls > 0)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
=============================================================================
