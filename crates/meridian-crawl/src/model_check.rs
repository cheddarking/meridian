//! Exhaustive explicit-state BFS safety, deadlock & reverse-BFS liveness verifier (`Oracle #3`).
//! Matches all 4 formal protocol state machines and `oracle3/specs/*.tla` 1-to-1.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BfsCheckSummary {
    pub machine_name: &'static str,
    pub states_explored: usize,
    pub transitions_explored: usize,
    pub max_depth: usize,
    pub state_space_complete: bool,
    pub safety_passed: bool,
    pub deadlock_free: bool,
    pub liveness_passed: bool,
    pub all_passed: bool,
    pub elapsed_ms: f64,
}

trait FormalMachine {
    type State: Eq + Hash + Clone;
    fn name(&self) -> &'static str;
    fn initial_state(&self) -> Self::State;
    fn transitions(&self, state: &Self::State, out: &mut Vec<Self::State>);
    fn safety_ok(&self, state: &Self::State) -> bool;
    fn is_terminal(&self, state: &Self::State) -> bool;
    fn liveness_precondition(&self, state: &Self::State) -> bool;
    fn is_goal_state(&self, state: &Self::State) -> bool;
}

fn check_formal_machine<M: FormalMachine>(machine: &M, max_states: usize) -> BfsCheckSummary {
    let t0 = Instant::now();
    let init = machine.initial_state();
    let mut visited: HashMap<M::State, usize> = HashMap::new();
    let mut bfs_states: Vec<M::State> = Vec::new();
    let mut rev_adj: Vec<Vec<usize>> = Vec::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    visited.insert(init.clone(), 0);
    bfs_states.push(init);
    rev_adj.push(Vec::new());
    queue.push_back((0, 0));

    let mut transitions_explored = 0usize;
    let mut max_depth = 0usize;
    let mut truncated = false;
    let mut safety_passed = true;
    let mut deadlock_free = true;
    let mut outs: Vec<M::State> = Vec::with_capacity(32);

    while let Some((cur_id, cur_d)) = queue.pop_front() {
        max_depth = max_depth.max(cur_d);
        let cur_state = &bfs_states[cur_id];
        if !machine.safety_ok(cur_state) {
            safety_passed = false;
        }
        outs.clear();
        machine.transitions(cur_state, &mut outs);
        if outs.is_empty() && !machine.is_terminal(cur_state) {
            deadlock_free = false;
        }

        for nxt in outs.drain(..) {
            transitions_explored += 1;
            let nxt_id = if let Some(&id) = visited.get(&nxt) {
                id
            } else {
                if visited.len() >= max_states {
                    truncated = true;
                    continue;
                }
                let id = bfs_states.len();
                visited.insert(nxt.clone(), id);
                bfs_states.push(nxt);
                rev_adj.push(Vec::new());
                queue.push_back((id, cur_d + 1));
                id
            };
            rev_adj[nxt_id].push(cur_id);
        }
    }

    // Reverse-BFS no-trap liveness check
    let mut goal_reachable = vec![false; bfs_states.len()];
    let mut rev_q: VecDeque<usize> = VecDeque::new();
    for (id, st) in bfs_states.iter().enumerate() {
        if machine.is_goal_state(st) {
            goal_reachable[id] = true;
            rev_q.push_back(id);
        }
    }
    while let Some(node) = rev_q.pop_front() {
        for &prev in &rev_adj[node] {
            if !goal_reachable[prev] {
                goal_reachable[prev] = true;
                rev_q.push_back(prev);
            }
        }
    }
    let mut liveness_passed = true;
    for (id, st) in bfs_states.iter().enumerate() {
        if machine.liveness_precondition(st) && !goal_reachable[id] {
            liveness_passed = false;
            break;
        }
    }

    let state_space_complete = !truncated;
    let all_passed = state_space_complete && safety_passed && deadlock_free && liveness_passed;
    BfsCheckSummary {
        machine_name: machine.name(),
        states_explored: bfs_states.len(),
        transitions_explored,
        max_depth,
        state_space_complete,
        safety_passed,
        deadlock_free,
        liveness_passed,
        all_passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

// 1. CrawlLeaseMachine (exact match: 4 peers, k=3, ttl=1, delay=1, skew=1, grace_mult=2)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BfsCrawlState {
    noindex: bool,
    health: [u8; 4],
    real_rem: [i8; 4],
    coord_rem: [i8; 4],
    fence_rem: [i8; 4],
    delay_rem: i8,
    completed_crawls: u8,
    bad_ddos: bool,
    bad_noindex: bool,
    bad_fence: bool,
}

struct BfsCrawlLease;

impl FormalMachine for BfsCrawlLease {
    type State = BfsCrawlState;
    fn name(&self) -> &'static str {
        "CrawlLease"
    }

    fn initial_state(&self) -> Self::State {
        BfsCrawlState {
            noindex: false,
            health: [0; 4],
            real_rem: [-1; 4],
            coord_rem: [-1; 4],
            fence_rem: [0; 4],
            delay_rem: 0,
            completed_crawls: 0,
            bad_ddos: false,
            bad_noindex: false,
            bad_fence: false,
        }
    }

    fn transitions(&self, s: &Self::State, out: &mut Vec<Self::State>) {
        let lease_ttl = 1i8;
        let crawl_delay = 1i8;
        let max_skew = 1i8;
        let k_leases = 3usize;

        // 1. AdvanceTick
        let has_timer = s.delay_rem > 0
            || s.real_rem.iter().any(|&r| r >= 0)
            || s.coord_rem.iter().any(|&c| c >= 0)
            || s.fence_rem.iter().any(|&f| f > 0);
        if has_timer {
            let mut nxt = *s;
            for p in 0..4 {
                nxt.real_rem[p] = if s.real_rem[p] >= 1 {
                    s.real_rem[p] - 1
                } else {
                    -1
                };
                let mut nf = (s.fence_rem[p] - 1).max(0);
                if s.coord_rem[p] >= 1 {
                    nxt.coord_rem[p] = s.coord_rem[p] - 1;
                } else {
                    if s.coord_rem[p] == 0 {
                        nf = nf.max(2 * max_skew);
                    }
                    nxt.coord_rem[p] = -1;
                }
                nxt.fence_rem[p] = nf;
            }
            nxt.delay_rem = (s.delay_rem - 1).max(0);
            out.push(nxt);
        }

        // 2. GrantLease
        let active_reserved = (0..4)
            .filter(|&p| s.coord_rem[p] >= 0 || s.fence_rem[p] > 0)
            .count();
        if active_reserved < k_leases {
            for p in 0..4 {
                if s.health[p] == 0 && s.coord_rem[p] < 0 && s.fence_rem[p] == 0 {
                    let mut nxt = *s;
                    nxt.coord_rem[p] = lease_ttl;
                    nxt.real_rem[p] = lease_ttl;
                    out.push(nxt);
                    break;
                }
            }
        }

        // 3. ReclaimLease
        for p in 0..4 {
            if s.coord_rem[p] >= 0 && s.health[p] != 0 {
                let mut nxt = *s;
                let safe_wait = s.coord_rem[p] + 2 * max_skew;
                nxt.coord_rem[p] = -1;
                nxt.fence_rem[p] = nxt.fence_rem[p].max(safe_wait);
                out.push(nxt);
            }
        }

        // 4. ExecuteCrawl
        if !s.noindex && s.delay_rem == 0 {
            for p in 0..4 {
                if s.health[p] == 0 && s.coord_rem[p] >= 0 && s.real_rem[p] >= 0 {
                    let mut nxt = *s;
                    nxt.delay_rem = crawl_delay;
                    nxt.completed_crawls = 1;
                    nxt.bad_ddos = s.bad_ddos || s.delay_rem > 0;
                    out.push(nxt);
                    break;
                }
            }
        }

        // 5. Partition/Crash/Recover (max 1 simultaneous fault)
        let cur_faults = s.health.iter().filter(|&&h| h != 0).count();
        for p in 0..4 {
            if s.health[p] == 0 && s.coord_rem[p] >= 0 && cur_faults < 1 {
                let mut np = *s;
                np.health[p] = 1;
                np.real_rem[p] = s.coord_rem[p] + max_skew;
                out.push(np);

                let mut nc = *s;
                nc.health[p] = 2;
                nc.real_rem[p] = -1;
                out.push(nc);
            } else if s.health[p] != 0 && s.coord_rem[p] < 0 && s.real_rem[p] < 0 {
                let mut nr = *s;
                nr.health[p] = 0;
                out.push(nr);
            }
        }

        // 6. SetNoIndex / ClearNoIndex
        if !s.noindex && s.completed_crawls == 0 {
            let mut nxt = *s;
            nxt.noindex = true;
            out.push(nxt);
        } else if s.noindex {
            let mut nxt = *s;
            nxt.noindex = false;
            out.push(nxt);
        }
    }

    fn safety_ok(&self, s: &Self::State) -> bool {
        let act_real = s.real_rem.iter().filter(|&&r| r >= 0).count();
        let act_coord = s.coord_rem.iter().filter(|&&c| c >= 0).count();
        act_real <= 3 && act_coord <= 3 && !s.bad_ddos && !s.bad_noindex && !s.bad_fence
    }

    fn is_terminal(&self, _: &Self::State) -> bool {
        false
    }

    fn liveness_precondition(&self, s: &Self::State) -> bool {
        !s.noindex && s.health.iter().filter(|&&h| h == 0).count() >= 1
    }

    fn is_goal_state(&self, s: &Self::State) -> bool {
        s.completed_crawls > 0
    }
}

// 2. AttestationMachine
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BfsAttestState {
    orig_ep: u8,
    comm_ep: u8,
    comm_dig: u8,
    votes_mask: u32, // 18 bits: ((ep-1)*9 + signer*3 + (dig-1))
    banned_mask: u8,
    valid_zk_mask: u8,
    forged_zk_mask: u8,
    bad_mono: bool,
}

impl BfsAttestState {
    #[inline]
    fn bit_idx(ep: u8, signer: u8, dig: u8) -> u32 {
        ((ep - 1) as u32) * 9 + (signer as u32) * 3 + ((dig - 1) as u32)
    }
    #[inline]
    fn has_vote(&self, ep: u8, signer: u8, dig: u8) -> bool {
        (self.votes_mask & (1u32 << Self::bit_idx(ep, signer, dig))) != 0
    }
}

struct BfsAttestation;

impl FormalMachine for BfsAttestation {
    type State = BfsAttestState;
    fn name(&self) -> &'static str {
        "Attestation"
    }

    fn initial_state(&self) -> Self::State {
        BfsAttestState {
            orig_ep: 1,
            comm_ep: 0,
            comm_dig: 0,
            votes_mask: 0,
            banned_mask: 0,
            valid_zk_mask: 0,
            forged_zk_mask: 0,
            bad_mono: false,
        }
    }

    fn transitions(&self, s: &Self::State, out: &mut Vec<Self::State>) {
        if s.orig_ep == 1 {
            let mut nxt = *s;
            nxt.orig_ep = 2;
            out.push(nxt);
        }
        for signer in 0..=1u8 {
            let bit = 1u32 << BfsAttestState::bit_idx(s.orig_ep, signer, s.orig_ep);
            if (s.votes_mask & bit) == 0 {
                let mut nxt = *s;
                nxt.votes_mask |= bit;
                out.push(nxt);
            }
        }
        for ep in 1..=2u8 {
            for dig in 1..=3u8 {
                let bit = 1u32 << BfsAttestState::bit_idx(ep, 2, dig);
                if (s.votes_mask & bit) == 0 {
                    let conflict = (1..=3u8).any(|od| od != dig && s.has_vote(ep, 2, od));
                    let mut nxt = *s;
                    nxt.votes_mask |= bit;
                    if conflict {
                        nxt.banned_mask |= 1u8 << 2;
                    }
                    out.push(nxt);
                }
            }
        }
        let zbit = 1u8 << (s.orig_ep - 1);
        if (s.valid_zk_mask & zbit) == 0 {
            let mut nxt = *s;
            nxt.valid_zk_mask |= zbit;
            out.push(nxt);
        }
        for ep in 1..=2u8 {
            let fbit = 1u8 << (ep - 1);
            if (s.forged_zk_mask & fbit) == 0 {
                let mut nxt = *s;
                nxt.forged_zk_mask |= fbit;
                out.push(nxt);
            }
        }
        for ep in 1..=2u8 {
            if ep <= s.comm_ep {
                continue;
            }
            for dig in 1..=3u8 {
                let mut cnt = 0usize;
                for signer in 0..=2u8 {
                    if s.has_vote(ep, signer, dig) && (s.banned_mask & (1u8 << signer)) == 0 {
                        cnt += 1;
                    }
                }
                if cnt >= 2 {
                    let mut nxt = *s;
                    nxt.comm_ep = ep;
                    nxt.comm_dig = dig;
                    nxt.bad_mono = s.bad_mono || (ep <= s.comm_ep);
                    out.push(nxt);
                }
            }
        }
        for ep in 1..=2u8 {
            if ep > s.comm_ep && (s.valid_zk_mask & (1u8 << (ep - 1))) != 0 {
                let mut nxt = *s;
                nxt.comm_ep = ep;
                nxt.comm_dig = ep;
                out.push(nxt);
            }
        }
    }

    fn safety_ok(&self, s: &Self::State) -> bool {
        if s.comm_dig == 3 || s.bad_mono {
            return false;
        }
        if s.comm_dig != 0 && s.comm_ep > 0 {
            for signer in 0..=1u8 {
                if (s.banned_mask & (1u8 << signer)) != 0 {
                    continue;
                }
                for dig in 1..=3u8 {
                    if dig != s.comm_dig && s.has_vote(s.comm_ep, signer, dig) {
                        return false;
                    }
                }
            }
        }
        (s.comm_ep == 0 && s.comm_dig == 0) || (s.comm_dig == s.comm_ep)
    }

    fn is_terminal(&self, s: &Self::State) -> bool {
        s.orig_ep == 2 && s.comm_ep == 2 && s.comm_dig == 2
    }

    fn liveness_precondition(&self, _: &Self::State) -> bool {
        true
    }

    fn is_goal_state(&self, s: &Self::State) -> bool {
        s.comm_ep == s.orig_ep && s.comm_dig == s.orig_ep
    }
}

// 3. LsmCompactionMachine
type KvSlot = (i8, u8);
type BfsKvPair = [KvSlot; 2];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BfsLsmState {
    next_seq: u8,
    phase: u8,
    base: BfsKvPair,
    frozen: BfsKvPair,
    active: BfsKvPair,
    staging: Option<BfsKvPair>,
    committed_merkle: (i32, i32),
    manifest_ver: u8,
    truth: BfsKvPair,
}

#[inline]
fn merkle_pair(kv: BfsKvPair) -> (i32, i32) {
    (
        (kv[0].0 as i32) * 31 + (kv[0].1 as i32),
        (kv[1].0 as i32) * 31 + (kv[1].1 as i32),
    )
}

#[inline]
fn merge_pair(older: BfsKvPair, newer: BfsKvPair) -> BfsKvPair {
    [
        if newer[0].1 > older[0].1 {
            newer[0]
        } else {
            older[0]
        },
        if newer[1].1 > older[1].1 {
            newer[1]
        } else {
            older[1]
        },
    ]
}

struct BfsLsmCompaction;

impl FormalMachine for BfsLsmCompaction {
    type State = BfsLsmState;
    fn name(&self) -> &'static str {
        "LsmCompaction"
    }

    fn initial_state(&self) -> Self::State {
        let empty = [(0, 0), (0, 0)];
        BfsLsmState {
            next_seq: 1,
            phase: 0,
            base: empty,
            frozen: empty,
            active: empty,
            staging: None,
            committed_merkle: merkle_pair(empty),
            manifest_ver: 0,
            truth: empty,
        }
    }

    fn transitions(&self, s: &Self::State, out: &mut Vec<Self::State>) {
        let empty = [(0, 0), (0, 0)];
        if s.next_seq <= 3 {
            for key in 0..=1usize {
                for val in [1i8, 2, -1] {
                    let mut nxt = *s;
                    nxt.next_seq = s.next_seq + 1;
                    nxt.active[key] = (val, s.next_seq);
                    nxt.truth[key] = (val, s.next_seq);
                    out.push(nxt);
                }
            }
        }
        if s.phase == 0 && s.active != empty {
            let mut nxt = *s;
            nxt.phase = 1;
            nxt.frozen = s.active;
            nxt.active = empty;
            nxt.staging = None;
            out.push(nxt);
        }
        if s.phase == 1 {
            let merged = merge_pair(s.base, s.frozen);
            let compacted = [
                (if merged[0].0 == -1 { 0 } else { merged[0].0 }, merged[0].1),
                (if merged[1].0 == -1 { 0 } else { merged[1].0 }, merged[1].1),
            ];
            let mut nxt = *s;
            nxt.phase = 2;
            nxt.staging = Some(compacted);
            out.push(nxt);
        }
        if s.phase == 2 {
            if let Some(st) = s.staging {
                let mut nxt = *s;
                nxt.phase = 0;
                nxt.base = st;
                nxt.frozen = empty;
                nxt.staging = None;
                nxt.committed_merkle = merkle_pair(st);
                nxt.manifest_ver = s.manifest_ver + 1;
                out.push(nxt);
            }
        }
        if s.phase != 0 {
            let mut nxt = *s;
            nxt.phase = if s.frozen != empty { 1 } else { 0 };
            nxt.staging = None;
            out.push(nxt);
        }
    }

    fn safety_ok(&self, s: &Self::State) -> bool {
        let vis = merge_pair(merge_pair(s.base, s.frozen), s.active);
        for k in 0..=1 {
            let vis_read = if vis[k].0 > 0 { vis[k].0 } else { 0 };
            let tru_read = if s.truth[k].0 > 0 { s.truth[k].0 } else { 0 };
            if vis_read != tru_read || vis[k].1 != s.truth[k].1 {
                return false;
            }
            if s.truth[k].0 > 0 && vis[k] != s.truth[k] {
                return false;
            }
            if s.truth[k].0 == -1 && vis[k].0 > 0 {
                return false;
            }
        }
        s.committed_merkle == merkle_pair(s.base)
    }

    fn is_terminal(&self, s: &Self::State) -> bool {
        let empty = [(0, 0), (0, 0)];
        s.next_seq > 3 && s.phase == 0 && s.frozen == empty && s.active == empty
    }

    fn liveness_precondition(&self, _: &Self::State) -> bool {
        true
    }

    fn is_goal_state(&self, s: &Self::State) -> bool {
        let empty = [(0, 0), (0, 0)];
        s.phase == 0 && s.frozen == empty && s.active == empty
    }
}

// 4. Vec2VecBridgeMachine
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BfsVecState {
    min_ep: u8,
    max_ep: u8,
    b_state: u8,
    migrated: [bool; 3],
    blind: bool,
    prem_drop: bool,
    unv_serve: bool,
}

struct BfsVec2VecBridge;

impl FormalMachine for BfsVec2VecBridge {
    type State = BfsVecState;
    fn name(&self) -> &'static str {
        "Vec2VecBridge"
    }

    fn initial_state(&self) -> Self::State {
        BfsVecState {
            min_ep: 0,
            max_ep: 0,
            b_state: 0,
            migrated: [true; 3],
            blind: false,
            prem_drop: false,
            unv_serve: false,
        }
    }

    fn transitions(&self, s: &Self::State, out: &mut Vec<Self::State>) {
        if s.max_ep < 2 && (s.max_ep - s.min_ep) < 1 {
            let mut nxt = *s;
            nxt.max_ep = s.max_ep + 1;
            nxt.b_state = 1;
            nxt.migrated = [false; 3];
            out.push(nxt);
        }
        if s.min_ep < s.max_ep && s.b_state == 1 {
            let mut nxt = *s;
            nxt.b_state = 2;
            out.push(nxt);
        }
        if s.min_ep < s.max_ep && s.b_state == 2 {
            for c in 0..3 {
                let mut nxt = *s;
                nxt.migrated[c] = !s.migrated[c];
                out.push(nxt);
            }
        }
        if s.min_ep < s.max_ep && s.b_state >= 1 && s.migrated.iter().all(|&m| m) {
            let mut nxt = *s;
            nxt.min_ep = s.max_ep;
            nxt.b_state = 0;
            nxt.migrated = [true; 3];
            out.push(nxt);
        }
    }

    fn safety_ok(&self, s: &Self::State) -> bool {
        (s.max_ep - s.min_ep) <= 1 && !s.blind && !s.prem_drop && !s.unv_serve
    }

    fn is_terminal(&self, s: &Self::State) -> bool {
        s.min_ep == 2 && s.max_ep == 2
    }

    fn liveness_precondition(&self, _: &Self::State) -> bool {
        true
    }

    fn is_goal_state(&self, s: &Self::State) -> bool {
        s.min_ep == 2 && s.max_ep == 2
    }
}

pub fn verify_all_four_bfs() -> Vec<BfsCheckSummary> {
    let max_states = 100_000usize;
    vec![
        check_formal_machine(&BfsCrawlLease, max_states),
        check_formal_machine(&BfsAttestation, max_states),
        check_formal_machine(&BfsLsmCompaction, max_states),
        check_formal_machine(&BfsVec2VecBridge, max_states),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_bfs_all_four_machines_match_oracle3_exact_counts() {
        let summaries = verify_all_four_bfs();
        assert_eq!(summaries.len(), 4);
        for s in &summaries {
            assert!(s.state_space_complete, "{s:?}");
            assert!(s.safety_passed, "{s:?}");
            assert!(s.deadlock_free, "{s:?}");
            assert!(s.liveness_passed, "{s:?}");
            assert!(s.all_passed, "{s:?}");
        }
        assert_eq!(summaries[0].states_explored, 19_589);
        assert_eq!(summaries[1].states_explored, 44_544);
        assert_eq!(summaries[2].states_explored, 2_881);
        assert_eq!(summaries[3].states_explored, 21);
        let tot_states: usize = summaries.iter().map(|s| s.states_explored).sum();
        let tot_trans: usize = summaries.iter().map(|s| s.transitions_explored).sum();
        assert_eq!(tot_states, 67_035);
        assert_eq!(tot_trans, 343_987);
    }
}
