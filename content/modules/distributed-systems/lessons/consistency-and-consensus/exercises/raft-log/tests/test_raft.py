from __future__ import annotations

import itertools
import random

import pytest
from raft import (
    Acquire,
    AppendReply,
    AppendRequest,
    Entry,
    Envelope,
    FencedStore,
    LeaseState,
    RaftNode,
    Renew,
    Role,
    VoteReply,
    VoteRequest,
    apply_lease,
    deliver,
    log_is_current,
    majority,
    replay,
)


def entries(*terms):
    """A log with one entry per term; the command names term and position, so equal (index, term) means equal entry."""
    return [Entry(term, f"t{term}i{index}") for index, term in enumerate(terms, start=1)]


def node(*terms, term=None, node_id=1, size=5, role=Role.FOLLOWER, max_entries=8):
    result = RaftNode(node_id, range(1, size + 1), max_entries)
    result.log = entries(*terms)
    result.term = max(terms, default=0) if term is None else term
    result.role = role
    return result


def leader(*terms, term=None, size=5, max_entries=8):
    """A node that has just won the election of `term`."""
    result = node(*terms, term=(max(terms, default=0) + 1 if term is None else term) - 1, size=size)
    result.max_entries = max_entries
    result.start_election()
    for voter in range(2, majority(size) + 1):
        result.receive(VoteReply(result.term, voter, True))
    assert result.role is Role.LEADER, "a candidate with a majority of votes must lead"
    return result


def only(envelopes):
    assert len(envelopes) == 1, f"expected exactly one envelope, got {envelopes}"
    return envelopes[0].message


def ask(voter, term, candidate, last_term, last_index):
    return only(voter.receive(VoteRequest(term, candidate, last_index, last_term)))


def append(follower, term, prev, sent=(), commit=0, leader_id=5):
    """prev is (index, term)."""
    return only(follower.receive(AppendRequest(term, leader_id, prev[0], prev[1], tuple(sent), commit)))


class TestMajority:
    @pytest.mark.parametrize(("size", "expected"), [(2, 2), (3, 2), (4, 3), (5, 3), (6, 4), (7, 4)])
    def test_size(self, size, expected):
        assert majority(size) == expected

    @pytest.mark.parametrize("size", range(2, 8))
    def test_smallest_size_whose_groups_always_meet(self, size):
        def always_meet(count):
            groups = [set(group) for group in itertools.combinations(range(size), count)]
            return all(a & b for a in groups for b in groups)

        assert always_meet(majority(size)) and not always_meet(majority(size) - 1)


class TestLogIsCurrent:
    def test_later_term_beats_longer_log(self):
        assert log_is_current(3, 1, 2, 9)
        assert not log_is_current(2, 9, 3, 1)

    def test_equal_terms_compare_length(self):
        assert log_is_current(2, 5, 2, 4)
        assert not log_is_current(2, 3, 2, 4)

    def test_equal_ends_are_current(self):
        assert log_is_current(2, 4, 2, 4)
        assert log_is_current(0, 0, 0, 0)


class TestTerm:
    def test_larger_term_makes_a_follower_without_a_vote(self):
        old_leader = leader(1)
        old_leader.observe_term(9)
        assert (old_leader.term, old_leader.role, old_leader.voted_for) == (9, Role.FOLLOWER, None)

    def test_a_candidate_gives_up_when_it_sees_a_larger_term(self):
        candidate = node(1)
        candidate.start_election()
        candidate.observe_term(3)
        assert (candidate.term, candidate.role, candidate.voted_for) == (3, Role.FOLLOWER, None)

    @pytest.mark.parametrize("seen", [1, 2])
    def test_equal_or_smaller_term_changes_nothing(self, seen):
        candidate = node(1, term=1)
        candidate.start_election()
        candidate.observe_term(seen)
        assert (candidate.term, candidate.role, candidate.voted_for) == (2, Role.CANDIDATE, 1)

    def test_log_and_commit_index_survive_a_new_term(self):
        follower = node(1, 1)
        follower.commit_index = 1
        follower.observe_term(5)
        assert follower.log == entries(1, 1) and follower.commit_index == 1


class TestElection:
    def test_candidate_votes_for_itself_and_asks_every_peer(self):
        candidate = node(1, 2, term=4, node_id=3)
        envelopes = candidate.start_election()
        assert (candidate.term, candidate.role, candidate.voted_for, candidate.votes) == (5, Role.CANDIDATE, 3, {3})
        assert sorted(envelope.to for envelope in envelopes) == [1, 2, 4, 5]
        assert {envelope.message for envelope in envelopes} == {VoteRequest(5, 3, last_index=2, last_term=2)}

    def test_empty_log_is_reported_as_zero(self):
        assert node().start_election()[0].message == VoteRequest(1, 1, 0, 0)

    def test_a_second_election_forgets_the_old_votes(self):
        candidate = node(size=5)
        candidate.start_election()
        candidate.receive(VoteReply(1, 2, True))
        candidate.start_election()
        assert candidate.votes == {1} and candidate.term == 2

    def test_a_leader_does_not_start_an_election(self):
        chief = leader(1)
        term = chief.term
        assert chief.start_election() == []
        assert (chief.role, chief.term) == (Role.LEADER, term)


class TestVoteRequest:
    def test_vote_is_granted_once_per_term(self):
        voter = node()
        assert ask(voter, 1, 2, 0, 0) == VoteReply(1, 1, True)
        assert ask(voter, 1, 3, 0, 0) == VoteReply(1, 1, False)
        assert voter.voted_for == 2

    def test_a_repeated_request_gets_the_same_answer(self):
        voter = node()
        assert ask(voter, 1, 2, 0, 0).granted and ask(voter, 1, 2, 0, 0).granted

    def test_the_vote_is_free_again_in_the_next_term(self):
        voter = node()
        assert ask(voter, 1, 2, 0, 0).granted and ask(voter, 2, 3, 0, 0).granted
        assert voter.voted_for == 3

    def test_an_old_term_gets_no_vote_and_learns_the_new_term(self):
        voter = node(term=7)
        assert ask(voter, 6, 2, 6, 99) == VoteReply(7, 1, False)
        assert voter.voted_for is None

    def test_a_shorter_or_older_log_gets_no_vote(self):
        voter = node(1, 3)
        assert not ask(voter, 4, 2, 3, 1).granted
        assert not ask(voter, 5, 2, 2, 9).granted
        assert voter.voted_for is None and voter.term == 5

    def test_a_refusal_leaves_the_vote_for_a_better_candidate(self):
        voter = node(1, 3)
        assert not ask(voter, 4, 2, 1, 1).granted
        assert ask(voter, 4, 3, 3, 2).granted

    def test_the_vote_survives_a_crash(self):
        voter = node()
        ask(voter, 1, 2, 0, 0)
        voter.restart()
        assert not ask(voter, 1, 3, 0, 0).granted

    def test_a_candidate_does_not_vote_for_a_rival_of_its_term(self):
        candidate = node()
        candidate.start_election()
        assert not ask(candidate, 1, 2, 0, 0).granted


class TestVoteReply:
    def test_majority_makes_a_leader_that_announces_itself(self):
        candidate = node(1, 1)
        candidate.start_election()
        assert candidate.receive(VoteReply(2, 2, True)) == []
        assert candidate.role is Role.CANDIDATE
        envelopes = candidate.receive(VoteReply(2, 3, True))
        assert candidate.role is Role.LEADER
        assert candidate.next_index == dict.fromkeys((2, 3, 4, 5), 3)
        assert candidate.match_index == dict.fromkeys((2, 3, 4, 5), 0)
        assert sorted(envelope.to for envelope in envelopes) == [2, 3, 4, 5]
        assert {envelope.message for envelope in envelopes} == {AppendRequest(2, 1, 2, 1, (), 0)}

    def test_a_vote_that_arrives_twice_counts_once(self):
        candidate = node()
        candidate.start_election()
        candidate.receive(VoteReply(1, 2, True))
        candidate.receive(VoteReply(1, 2, True))
        assert candidate.role is Role.CANDIDATE

    def test_refusals_and_votes_of_an_older_term_do_not_count(self):
        candidate = node()
        candidate.start_election()
        candidate.start_election()
        for voter in (2, 3, 4):
            candidate.receive(VoteReply(1, voter, True))
        candidate.receive(VoteReply(2, 2, False))
        candidate.receive(VoteReply(2, 3, False))
        assert candidate.role is Role.CANDIDATE and candidate.votes == {1}

    def test_half_of_an_even_cluster_does_not_elect(self):
        candidate = node(size=4)
        candidate.start_election()
        candidate.receive(VoteReply(1, 2, True))
        assert candidate.role is Role.CANDIDATE, "two of four nodes are no majority"

    def test_a_second_leadership_starts_without_matches(self):
        chief = leader(1)
        chief.receive(AppendReply(2, 2, True, 1))
        chief.receive(AppendReply(2, 3, False, 1))
        chief.observe_term(8)
        chief.start_election()
        for voter in (3, 4):
            chief.receive(VoteReply(9, voter, True))
        assert chief.role is Role.LEADER
        assert chief.next_index == dict.fromkeys((2, 3, 4, 5), 2)
        assert chief.match_index == dict.fromkeys((2, 3, 4, 5), 0), "a peer may have cut its log since"

    def test_a_late_vote_does_not_reset_the_leader(self):
        chief = leader(size=5)
        chief.propose("x")
        chief.receive(AppendReply(chief.term, 2, True, 1))
        assert chief.receive(VoteReply(chief.term, 4, True)) == []
        assert chief.match_index[2] == 1 and chief.next_index[2] == 2


class TestAppendRequest:
    def test_entries_are_stored_after_the_previous_one(self):
        follower = node(1)
        sent = entries(1, 2, 2)[1:]
        assert append(follower, 2, (1, 1), sent) == AppendReply(2, 1, True, 3)
        assert follower.log == entries(1, 2, 2)

    def test_the_first_entry_needs_no_previous_one(self):
        follower = node()
        assert append(follower, 1, (0, 0), entries(1)) == AppendReply(1, 1, True, 1)
        assert follower.log == entries(1)

    def test_a_gap_is_refused(self):
        follower = node(1)
        assert append(follower, 1, (3, 1), entries(1, 1, 1, 1)[3:]) == AppendReply(1, 1, False, 3)
        assert follower.log == entries(1)

    def test_another_term_at_the_previous_index_is_refused_and_nothing_is_removed(self):
        follower = node(1, 2)
        assert append(follower, 3, (2, 1), entries(1, 1, 3)[2:], commit=3) == AppendReply(3, 1, False, 2)
        assert follower.log == entries(1, 2) and follower.commit_index == 0

    def test_an_old_leader_is_refused_and_learns_the_new_term(self):
        follower = node(1, term=5)
        assert append(follower, 4, (1, 1), entries(1, 4)[1:], commit=2) == AppendReply(5, 1, False, 1)
        assert follower.log == entries(1) and follower.commit_index == 0

    def test_a_leader_is_not_deposed_by_an_older_one(self):
        chief = leader(1)
        assert append(chief, 1, (1, 1)) == AppendReply(2, 1, False, 1)
        assert chief.role is Role.LEADER

    def test_a_conflict_removes_the_entry_and_all_after_it(self):
        follower = node(1, 2, 2, 2)
        append(follower, 3, (1, 1), entries(1, 3)[1:])
        assert follower.log == entries(1, 3)

    def test_a_late_short_request_removes_nothing(self):
        follower = node(1, 1, 1)
        assert append(follower, 1, (0, 0), entries(1)) == AppendReply(1, 1, True, 1)
        assert follower.log == entries(1, 1, 1)

    def test_a_repeated_request_changes_nothing(self):
        follower = node(1)
        for _ in range(2):
            assert append(follower, 2, (1, 1), entries(1, 2)[1:], commit=2).success
        assert follower.log == entries(1, 2) and follower.commit_index == 2

    def test_a_candidate_follows_the_leader_of_its_term(self):
        candidate = node(1)
        candidate.start_election()
        append(candidate, 2, (1, 1))
        assert (candidate.role, candidate.term, candidate.voted_for) == (Role.FOLLOWER, 2, 1)

    def test_a_candidate_steps_down_even_when_it_refuses_the_entries(self):
        candidate = node(1)
        candidate.start_election()
        assert not append(candidate, 2, (4, 1)).success
        assert candidate.role is Role.FOLLOWER


class TestFollowerCommit:
    def test_commit_follows_the_leader(self):
        follower = node(1, 1, 1)
        append(follower, 1, (3, 1), commit=2)
        assert follower.commit_index == 2 and follower.committed == tuple(entries(1, 1))

    def test_unconfirmed_entries_are_not_committed(self):
        # positions 2 and 3 are left over from term 2; the leader of term 3 has other entries there
        follower = node(1, 2, 2)
        append(follower, 3, (1, 1), commit=3)
        assert follower.commit_index == 1, "a heartbeat confirms only the entries up to prev_index"

    def test_entries_confirm_only_up_to_their_own_end(self):
        follower = node(1, 1, 2, 2)
        append(follower, 3, (1, 1), entries(1, 1)[1:], commit=4)
        assert follower.commit_index == 2, "positions 3 and 4 may be left over from another leader"

    def test_commit_never_falls(self):
        follower = node(1, 1, 1)
        append(follower, 1, (3, 1), commit=3)
        append(follower, 1, (1, 1), commit=1)
        assert follower.commit_index == 3


class TestLeaderSends:
    def test_request_starts_at_next_index(self):
        chief = leader(1, 1, 2, 2)
        chief.next_index[3] = 3
        chief.commit_index = 1
        assert chief.append_for(3) == Envelope(3, AppendRequest(3, 1, 2, 1, tuple(entries(1, 1, 2, 2)[2:]), 1))

    def test_request_from_the_first_entry(self):
        chief = leader(1, 2)
        chief.next_index[2] = 1
        message = chief.append_for(2).message
        assert (message.prev_index, message.prev_term, message.entries) == (0, 0, tuple(entries(1, 2)))

    def test_at_most_max_entries(self):
        chief = leader(1, 1, 1, 1, max_entries=2)
        chief.next_index[2] = 2
        assert chief.append_for(2).message.entries == tuple(entries(1, 1, 1)[1:])


class TestAppendReply:
    def test_success_moves_both_indices(self):
        chief = leader(1)
        chief.propose("x")
        assert chief.receive(AppendReply(2, 3, True, 2)) == []
        assert chief.match_index[3] == 2 and chief.next_index[3] == 3

    def test_a_peer_that_is_behind_gets_the_next_entries(self):
        chief = leader(1, 1, 1, max_entries=1)
        chief.next_index[2] = 1
        message = only(chief.receive(AppendReply(2, 2, True, 1)))
        assert (message.prev_index, message.entries) == (1, (entries(1, 1)[1],))

    def test_an_older_success_moves_nothing_back(self):
        chief = leader(1, 1, 1)
        chief.receive(AppendReply(2, 2, True, 3))
        chief.receive(AppendReply(2, 2, True, 1))
        assert chief.match_index[2] == 3 and chief.next_index[2] == 4

    def test_a_refusal_steps_back_and_tries_again(self):
        chief = leader(1, 1, 1)
        envelopes = chief.receive(AppendReply(2, 4, False, 3))
        assert chief.next_index[4] == 3
        assert envelopes == [chief.append_for(4)] and envelopes[0].message.prev_index == 2

    def test_an_old_refusal_does_not_raise_next_index(self):
        chief = leader(1, 1, 1)
        chief.receive(AppendReply(2, 4, False, 3))
        chief.receive(AppendReply(2, 4, False, 2))
        chief.receive(AppendReply(2, 4, False, 3))
        assert chief.next_index[4] == 2

    def test_a_refusal_below_the_match_is_ignored(self):
        chief = leader(1, 1, 1)
        chief.receive(AppendReply(2, 2, True, 3))
        assert chief.receive(AppendReply(2, 2, False, 3)) == []
        assert chief.next_index[2] == 4

    def test_replies_of_an_older_term_are_ignored(self):
        chief = leader(1, 1)
        assert chief.receive(AppendReply(1, 2, True, 2)) == []
        assert chief.receive(AppendReply(1, 3, False, 2)) == []
        assert set(chief.match_index.values()) == {0} and set(chief.next_index.values()) == {3}

    def test_a_node_that_lost_the_lead_ignores_replies(self):
        former = leader(1)
        former.observe_term(9)
        assert former.receive(AppendReply(9, 2, True, 1)) == []
        assert former.commit_index == 0


class TestLeaderCommit:
    def test_needs_a_majority_that_includes_the_leader(self):
        chief = leader(size=5)
        chief.propose("x")
        chief.receive(AppendReply(1, 2, True, 1))
        assert chief.commit_index == 0
        chief.receive(AppendReply(1, 3, True, 1))
        assert chief.commit_index == 1

    def test_even_cluster(self):
        chief = leader(size=4)
        chief.propose("x")
        chief.receive(AppendReply(1, 2, True, 1))
        assert chief.commit_index == 0, "two of four nodes are no majority"

    def test_takes_the_largest_index_a_majority_has(self):
        chief = leader(size=5)
        for command in "xyz":
            chief.propose(command)
        chief.match_index.update({2: 3, 3: 2, 4: 1})
        chief.advance_commit()
        assert chief.commit_index == 2

    @pytest.mark.parametrize("term", [3, 4])
    def test_an_old_entry_is_not_committed_by_counting(self, term):
        chief = leader(1, 2, term=term)
        for peer in (2, 3, 4, 5):
            chief.receive(AppendReply(term, peer, True, 2))
        assert chief.commit_index == 0

    def test_an_own_entry_on_the_leader_alone_does_not_commit_an_old_one(self):
        chief = leader(1, 2, term=4)
        chief.propose("x")
        for peer in (2, 3, 4, 5):
            chief.receive(AppendReply(4, peer, True, 2))
        assert chief.commit_index == 0

    def test_an_own_entry_commits_everything_before_it(self):
        chief = leader(1, 2, term=4)
        chief.propose("x")
        chief.receive(AppendReply(4, 2, True, 3))
        chief.receive(AppendReply(4, 3, True, 3))
        assert chief.commit_index == 3

    def test_figure_8_of_the_paper(self):
        nodes = {node_id: node(1, node_id=node_id) for node_id in range(1, 6)}
        deliver(nodes, nodes[1].start_election(), cut_off=[5])  # (a) term 2: node 1 leads
        deliver(nodes, nodes[1].propose("old"), cut_off=[3, 4, 5])  # stored on 1 and 2 only
        nodes[1].restart()
        deliver(nodes, nodes[5].start_election(), cut_off=[1, 2])  # (b) node 5 is still in term 1: term 2 is taken
        deliver(nodes, nodes[5].start_election(), cut_off=[1, 2])
        assert nodes[5].role is Role.LEADER and nodes[5].term == 3
        nodes[5].propose("rival")  # stored on 5 only
        nodes[5].restart()
        deliver(nodes, nodes[1].start_election(), cut_off=[4, 5])  # (c) node 1 has to pass term 3
        deliver(nodes, nodes[1].start_election(), cut_off=[4, 5])
        deliver(nodes, nodes[1].heartbeat(), cut_off=[4, 5])
        assert nodes[1].role is Role.LEADER and nodes[1].term == 4
        nodes[1].propose("unfinished")  # stored on 1 only
        nodes[1].advance_commit()
        assert [nodes[i].log[1].command for i in (1, 2, 3)] == ["old"] * 3
        assert all(nodes[i].commit_index < 2 for i in (1, 2, 3)), "'old' is on a majority but not safe yet"
        nodes[1].restart()
        deliver(nodes, nodes[5].start_election(), cut_off=[1])  # (d) node 5 can still win and replace it
        deliver(nodes, nodes[5].start_election(), cut_off=[1])
        assert nodes[5].role is Role.LEADER
        deliver(nodes, nodes[5].propose("new"))
        deliver(nodes, nodes[5].heartbeat())
        assert all([entry.command for entry in nodes[i].committed[1:]] == ["rival", "new"] for i in nodes)


class World:
    """A cluster under a random schedule: in every round only a random group is reachable, messages come in any order,
    some late or twice, many never, and nodes crash. The invariants are checked after every message."""

    def __init__(self, seed, size=5, max_entries=1):
        self.rng = random.Random(seed)
        self.nodes = {i: RaftNode(i, range(1, size + 1), max_entries) for i in range(1, size + 1)}
        self.wire = []
        self.leaders = {}
        self.committed = []  # what any node ever committed, kept outside the nodes
        self.proposed = 0

    def send(self, source, envelopes):
        self.wire += [(source, envelope) for envelope in envelopes]

    def play_round(self):
        rng = self.rng
        group = set(rng.sample(sorted(self.nodes), rng.randint(2, len(self.nodes))))
        leaders = [i for i, member in self.nodes.items() if member.role is Role.LEADER]
        if not leaders or rng.random() < 0.5:
            active = rng.choice(sorted(self.nodes))
            self.send(active, self.nodes[active].start_election())
        else:
            active = rng.choice(leaders)
            self.proposed += 1
            self.send(active, self.nodes[active].propose(self.proposed))
        group.add(active)
        for _ in range(rng.randint(0, 40)):
            near = [k for k, (source, item) in enumerate(self.wire) if source in group and item.to in group]
            if not near:
                break
            chosen = rng.choice(near)
            _, envelope = self.wire[chosen]
            if rng.random() > 0.05:
                self.wire.pop(chosen)
            self.send(envelope.to, self.nodes[envelope.to].receive(envelope.message))
            self.check()
        self.wire = [item for item in self.wire if rng.random() < 0.5]
        if rng.random() < 0.2:
            self.nodes[rng.choice(sorted(self.nodes))].restart()

    def check(self):
        for i, member in self.nodes.items():
            if member.role is Role.LEADER and self.leaders.setdefault(member.term, i) != i:
                raise AssertionError(f"term {member.term} has two leaders: {self.leaders[member.term]} and {i}")
            for k, entry in enumerate(member.committed):
                if k == len(self.committed):
                    self.committed.append(entry)
                assert self.committed[k] == entry, f"position {k + 1} was committed twice, with different entries"

    def check_logs_match(self):
        for a, b in itertools.combinations(self.nodes.values(), 2):
            shared = [k for k, (x, y) in enumerate(zip(a.log, b.log, strict=False)) if x.term == y.term]
            if shared:
                assert a.log[: shared[-1] + 1] == b.log[: shared[-1] + 1], "same index and term, different history"

    def heal(self):
        """The network works again: one node wins and everybody catches up."""
        self.wire.clear()
        for _ in range(len(self.nodes) + 1):
            for member in self.nodes.values():
                deliver(self.nodes, member.start_election())
                newest = max(other.term for other in self.nodes.values())
                # a leader of an older term may still be around: it has not heard yet that it was replaced
                chief = next((m for m in self.nodes.values() if m.role is Role.LEADER and m.term == newest), None)
                if chief is not None:
                    deliver(self.nodes, chief.propose("last"))
                    deliver(self.nodes, chief.heartbeat())
                    self.check()
                    return


class TestRandomSchedules:
    @pytest.mark.parametrize("block", range(4))
    @pytest.mark.parametrize("size", [3, 5])
    def test_safety(self, size, block):
        for seed in range(60 * block, 60 * block + 60):
            world = World(seed, size)
            for _ in range(50):
                world.play_round()
                world.check_logs_match()

    def test_progress_once_the_network_heals(self):
        for seed in range(60):
            world = World(1000 + seed, max_entries=1 + seed % 3)
            for _ in range(40):
                world.play_round()
            world.heal()
            logs = {tuple(member.committed) for member in world.nodes.values()}
            assert len(logs) == 1, "after healing every node must have committed the same log"
            assert logs.pop()[-1].command == "last"


class TestLease:
    def test_token_is_the_log_index(self):
        state = apply_lease(LeaseState(), 7, Acquire("A", 100.0, 10.0))
        assert state == LeaseState(clock_s=100.0, holder="A", token=7, expires_s=110.0)

    def test_held_lease_is_refused_until_it_ends(self):
        held = apply_lease(LeaseState(), 1, Acquire("A", 0.0, 10.0))
        refused = apply_lease(held, 2, Acquire("B", 9.5, 10.0))
        assert refused == LeaseState(clock_s=9.5, holder="A", token=1, expires_s=10.0)
        assert apply_lease(refused, 3, Acquire("B", 10.0, 10.0)) == LeaseState(10.0, "B", 3, 20.0)

    def test_the_same_holder_must_renew_not_acquire(self):
        held = apply_lease(LeaseState(), 1, Acquire("A", 0.0, 10.0))
        assert apply_lease(held, 2, Acquire("A", 1.0, 10.0)).token == 1

    def test_a_slow_clock_does_not_turn_time_back(self):
        held = apply_lease(LeaseState(), 1, Acquire("A", 100.0, 10.0))
        later = apply_lease(held, 2, Acquire("B", 110.0, 10.0))
        assert later.holder == "B"
        assert apply_lease(later, 3, Acquire("C", 50.0, 1.0)) == later
        assert apply_lease(LeaseState(clock_s=30.0), 4, Acquire("D", 5.0, 10.0)).expires_s == 40.0

    def test_renew_by_the_present_token(self):
        held = apply_lease(LeaseState(), 1, Acquire("A", 0.0, 10.0))
        assert apply_lease(held, 2, Renew(1, 6.0, 10.0)) == LeaseState(6.0, "A", 1, 16.0)
        assert apply_lease(held, 2, Renew(1, 6.0, 1.0)).expires_s == 10.0, "a renewal never shortens the lease"

    def test_renew_is_refused_after_the_end_or_for_another_token(self):
        held = apply_lease(LeaseState(), 3, Acquire("A", 0.0, 10.0))
        assert apply_lease(held, 4, Renew(3, 10.0, 10.0)) == LeaseState(10.0, "A", 3, 10.0)
        assert apply_lease(held, 4, Renew(2, 5.0, 10.0)) == LeaseState(5.0, "A", 3, 10.0)
        assert apply_lease(LeaseState(), 1, Renew(0, 1.0, 10.0)) == LeaseState(clock_s=1.0)

    def test_other_commands_change_nothing(self):
        assert apply_lease(LeaseState(clock_s=4.0), 9, "deploy") == LeaseState(clock_s=4.0)


class TestFencedStore:
    def test_a_former_holder_is_refused(self):
        store = FencedStore()
        assert store.write(33, "old") is True
        assert store.write(34, "new") is True
        assert store.write(33, "late") is False
        assert (store.value, store.highest_token) == ("new", 34)

    def test_a_holder_may_write_many_times(self):
        store = FencedStore()
        assert store.write(5, "a") and store.write(5, "b")
        assert store.value == "b"

    def test_lease_from_the_log_protects_the_store_after_a_change_of_leader(self):
        nodes = {i: RaftNode(i, range(1, 4)) for i in range(1, 4)}
        store = FencedStore()
        deliver(nodes, nodes[1].start_election())
        deliver(nodes, nodes[1].propose(Acquire("A", 0.0, 10.0)))
        token_a = replay(nodes[1].committed).token
        deliver(nodes, nodes[2].start_election(), cut_off=[1])
        deliver(nodes, nodes[2].propose(Acquire("B", 12.0, 10.0)), cut_off=[1])
        granted = replay(nodes[2].committed)
        assert granted.holder == "B" and granted.token > token_a
        assert store.write(granted.token, "B") and not store.write(token_a, "A")
        assert store.value == "B"
