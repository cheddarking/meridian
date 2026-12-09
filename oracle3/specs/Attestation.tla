------------------------------ MODULE Attestation ------------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS HonestSigners, ByzantineSigners, QuorumThreshold

Signers == HonestSigners \cup ByzantineSigners
Digests == {"NONE", "V1", "V2", "POISON"}

VARIABLES
    originEpoch,
    committedEpoch,
    committedDigest,
    votes,          \* subset of [epoch \X signer \X digest]
    bannedSigners,  \* subset of Signers caught equivocating
    validZkTls,     \* subset of {1, 2}
    forgedZkTls

vars == <<originEpoch, committedEpoch, committedDigest, votes, bannedSigners,
          validZkTls, forgedZkTls>>

AuthenticDigest(ep) == IF ep = 1 THEN "V1" ELSE "V2"

Init ==
    /\ originEpoch = 1
    /\ committedEpoch = 0
    /\ committedDigest = "NONE"
    /\ votes = {}
    /\ bannedSigners = {}
    /\ validZkTls = {}
    /\ forgedZkTls = {}

HonestVote(s) ==
    /\ s \in HonestSigners
    /\ LET v == <<originEpoch, s, AuthenticDigest(originEpoch)>> IN
       /\ v \notin votes
       /\ votes' = votes \cup {v}
    /\ UNCHANGED <<originEpoch, committedEpoch, committedDigest, bannedSigners,
                   validZkTls, forgedZkTls>>

ByzantineVote(ep, s, d) ==
    /\ s \in ByzantineSigners
    /\ ep \in {1, 2}
    /\ d \in {"V1", "V2", "POISON"}
    /\ LET v == <<ep, s, d>> IN
       /\ votes' = votes \cup {v}
       /\ bannedSigners' =
            IF \E otherD \in Digests : <<ep, s, otherD>> \in votes /\ otherD # d
            THEN bannedSigners \cup {s}
            ELSE bannedSigners
    /\ UNCHANGED <<originEpoch, committedEpoch, committedDigest, validZkTls, forgedZkTls>>

CommitQuorum(ep, d) ==
    /\ ep > committedEpoch
    /\ d \in {"V1", "V2", "POISON"}
    /\ LET validVoters == {s \in Signers : <<ep, s, d>> \in votes /\ s \notin bannedSigners} IN
       /\ Cardinality(validVoters) >= QuorumThreshold
       /\ committedEpoch' = ep
       /\ committedDigest' = d
    /\ UNCHANGED <<originEpoch, votes, bannedSigners, validZkTls, forgedZkTls>>

CommitZkTls(ep) ==
    /\ ep > committedEpoch
    /\ ep \in validZkTls
    /\ committedEpoch' = ep
    /\ committedDigest' = AuthenticDigest(ep)
    /\ UNCHANGED <<originEpoch, votes, bannedSigners, validZkTls, forgedZkTls>>

Next ==
    \/ (originEpoch = 1 /\ originEpoch' = 2
        /\ UNCHANGED <<committedEpoch, committedDigest, votes, bannedSigners, validZkTls, forgedZkTls>>)
    \/ \E s \in HonestSigners : HonestVote(s)
    \/ \E ep \in {1, 2}, s \in ByzantineSigners, d \in {"V1", "V2", "POISON"} :
          ByzantineVote(ep, s, d)
    \/ (originEpoch \notin validZkTls /\ validZkTls' = validZkTls \cup {originEpoch}
        /\ UNCHANGED <<originEpoch, committedEpoch, committedDigest, votes, bannedSigners, forgedZkTls>>)
    \/ \E ep \in {1, 2}, d \in {"V1", "V2", "POISON"} : CommitQuorum(ep, d)
    \/ \E ep \in {1, 2} : CommitZkTls(ep)

NoForgedCommit == committedDigest # "POISON"

NoEquivocationSplit ==
    committedEpoch > 0 =>
        \A s \in HonestSigners, d \in Digests :
            <<committedEpoch, s, d>> \in votes => d = committedDigest

MonotonicEpochCommit == committedEpoch' >= committedEpoch

ValidProvenance ==
    committedEpoch = 0 \/ committedDigest = AuthenticDigest(committedEpoch)

EventualHonestCommit == <>(committedEpoch = originEpoch /\ ValidProvenance)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
=============================================================================
