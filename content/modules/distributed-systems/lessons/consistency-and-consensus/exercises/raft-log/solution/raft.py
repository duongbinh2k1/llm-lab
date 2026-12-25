"""The core of Raft as a state machine without clock and network: messages go in, messages come out. On top of the log
it keeps, a lease whose fencing token is a log index, and a store that checks that token."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum


@dataclass(frozen=True)
class Entry:
    term: int  # term of the leader that created the entry; never changes
    command: object


@dataclass(frozen=True)
class VoteRequest:
    term: int
    candidate: int
    last_index: int  # index of the candidate's last entry, 0 for an empty log
    last_term: int  # term of that entry, 0 for an empty log


@dataclass(frozen=True)
class VoteReply:
    term: int
    voter: int
    granted: bool


@dataclass(frozen=True)
class AppendRequest:
    """Entries to store right after position prev_index; without entries it is a heartbeat."""

    term: int
    leader: int
    prev_index: int
    prev_term: int
    entries: tuple[Entry, ...]
    leader_commit: int


@dataclass(frozen=True)
class AppendReply:
    """index: on success the last position known to equal the leader's log, on failure the prev_index of the
    request."""

    term: int
    follower: int
    success: bool
    index: int


Message = VoteRequest | VoteReply | AppendRequest | AppendReply


@dataclass(frozen=True)
class Envelope:
    to: int
    message: Message


class Role(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


def majority(cluster_size: int) -> int:
    """The smallest number of nodes such that any two groups of that size share a node."""
    return cluster_size // 2 + 1


def log_is_current(last_term: int, last_index: int, own_last_term: int, own_last_index: int) -> bool:
    """Whether a log ending in (last_term, last_index) is at least as up-to-date as the voter's own: the later last
    term wins, and with equal last terms the longer log; two equal ends are both current."""
    return (last_term, last_index) >= (own_last_term, own_last_index)


class RaftNode:
    """One member of a fixed cluster. Indices start at 1: entry i is log[i - 1]. The caller owns timers and network:
    it calls start_election, heartbeat, propose or receive, and delivers the envelopes they return, or loses them.

    term, voted_for and log are on disk before a reply leaves; the other fields are lost in a crash."""

    def __init__(self, node_id: int, cluster: Iterable[int], max_entries: int = 8) -> None:
        """Provided. max_entries: how many entries one AppendRequest may carry."""
        self.node_id = node_id
        self.peers = tuple(sorted(set(cluster) - {node_id}))
        if not self.peers or max_entries < 1:
            raise ValueError("a cluster needs at least two nodes, and a request room for an entry")
        self.max_entries = max_entries
        self.term = 0
        self.voted_for: int | None = None
        self.log: list[Entry] = []
        self.restart()

    def restart(self) -> None:
        """Provided: come back after a crash with what was on disk."""
        self.role = Role.FOLLOWER
        self.commit_index = 0
        self.votes: set[int] = set()  # who voted for this candidate in the current term
        self.next_index: dict[int, int] = {}  # leader: first entry to send to each peer
        self.match_index: dict[int, int] = {}  # leader: last entry known to be stored on each peer

    @property
    def last_index(self) -> int:
        return len(self.log)

    @property
    def last_term(self) -> int:
        return self.log[-1].term if self.log else 0

    @property
    def committed(self) -> tuple[Entry, ...]:
        return tuple(self.log[: self.commit_index])

    def receive(self, message: Message) -> list[Envelope]:
        """Provided: the only entrance for messages."""
        self.observe_term(message.term)
        match message:
            case VoteRequest():
                return self.on_vote_request(message)
            case VoteReply():
                return self.on_vote_reply(message)
            case AppendRequest():
                return self.on_append_request(message)
            case AppendReply():
                return self.on_append_reply(message)

    def heartbeat(self) -> list[Envelope]:
        """Provided: what a leader sends now and then to every peer; other roles send nothing."""
        return [self.append_for(peer) for peer in self.peers] if self.role is Role.LEADER else []

    def propose(self, command: object) -> list[Envelope]:
        """Provided: the leader adds a command to its log and starts to replicate it."""
        if self.role is not Role.LEADER:
            raise RuntimeError(f"node {self.node_id} is not the leader")
        self.log.append(Entry(self.term, command))
        return self.heartbeat()

    def observe_term(self, term: int) -> None:
        """A larger term means that this node is behind: adopt it as a follower without a vote. Otherwise do
        nothing."""
        if term <= self.term:
            return
        self.term = term
        self.voted_for = None
        self.role = Role.FOLLOWER

    def start_election(self) -> list[Envelope]:
        """The election timer ran out: open the next term as its candidate, vote for yourself and ask every peer. A
        leader has no such timer and does nothing."""
        if self.role is Role.LEADER:
            return []
        self.term += 1
        self.role = Role.CANDIDATE
        self.voted_for = self.node_id
        self.votes = {self.node_id}
        request = VoteRequest(self.term, self.node_id, self.last_index, self.last_term)
        return [Envelope(peer, request) for peer in self.peers]

    def on_vote_request(self, request: VoteRequest) -> list[Envelope]:
        """One reply to the candidate, with the own term. Granted when the request is of the own term, no other
        candidate got the vote of this term, and the candidate's log is current. The vote is remembered."""
        granted = (
            request.term == self.term
            and self.voted_for in (None, request.candidate)
            and log_is_current(request.last_term, request.last_index, self.last_term, self.last_index)
        )
        if granted:
            self.voted_for = request.candidate
        return [Envelope(request.candidate, VoteReply(self.term, self.node_id, granted))]

    def on_vote_reply(self, reply: VoteReply) -> list[Envelope]:
        """Count a granted vote of the present candidacy; ignore every other reply. With a majority become leader:
        next_index right after the own log and match_index 0 for every peer, and send a heartbeat."""
        if self.role is not Role.CANDIDATE or reply.term != self.term or not reply.granted:
            return []
        self.votes.add(reply.voter)
        if len(self.votes) < majority(len(self.peers) + 1):
            return []
        self.role = Role.LEADER
        self.next_index = dict.fromkeys(self.peers, self.last_index + 1)
        self.match_index = dict.fromkeys(self.peers, 0)
        return self.heartbeat()

    def append_for(self, peer: int) -> Envelope:
        """The request that offers `peer` the entries from next_index[peer] on, at most max_entries of them."""
        prev_index = self.next_index[peer] - 1
        prev_term = self.log[prev_index - 1].term if prev_index else 0
        entries = tuple(self.log[prev_index : prev_index + self.max_entries])
        return Envelope(peer, AppendRequest(self.term, self.node_id, prev_index, prev_term, entries, self.commit_index))

    def on_append_request(self, request: AppendRequest) -> list[Envelope]:
        """One reply to the leader, with the own term. A request of an older term is refused and changes nothing. Any
        other comes from the leader of this term, so a candidate becomes its follower, whatever the answer. Refuse the
        entries when prev_index is not in the log with prev_term. Otherwise make the log agree with the request: an
        entry is removed, with all after it, only when it has another term than the one sent for its position.
        commit_index then rises to leader_commit, but not beyond the last position this request has confirmed, and
        never falls."""
        if request.term < self.term:
            return [Envelope(request.leader, AppendReply(self.term, self.node_id, False, request.prev_index))]
        self.role = Role.FOLLOWER
        if not self._holds(request.prev_index, request.prev_term):
            return [Envelope(request.leader, AppendReply(self.term, self.node_id, False, request.prev_index))]
        for index, entry in enumerate(request.entries, start=request.prev_index + 1):
            if not self._holds(index, entry.term):
                del self.log[index - 1 :]
                self.log.append(entry)
        confirmed = request.prev_index + len(request.entries)
        self.commit_index = max(self.commit_index, min(request.leader_commit, confirmed))
        return [Envelope(request.leader, AppendReply(self.term, self.node_id, True, confirmed))]

    def _holds(self, index: int, term: int) -> bool:
        """Provided: whether the log has an entry of `term` at `index`. Position 0, before the log, always matches."""
        return index == 0 or (index <= len(self.log) and self.log[index - 1].term == term)

    def on_append_reply(self, reply: AppendReply) -> list[Envelope]:
        """Only a leader listens, and only to replies of its own term. Success: match_index rises to reply.index,
        next_index to the position after it, neither ever falls, and commit_index may advance; a peer that still lacks
        entries gets the next request. Failure: a refusal at or below match_index is an old message and ignored;
        otherwise next_index falls to the refused index, if it is not lower already, and the peer gets a new
        request."""
        if self.role is not Role.LEADER or reply.term != self.term:
            return []
        peer = reply.follower
        if reply.success:
            self.match_index[peer] = max(self.match_index[peer], reply.index)
            self.next_index[peer] = max(self.next_index[peer], self.match_index[peer] + 1)
            self.advance_commit()
            return [self.append_for(peer)] if self.next_index[peer] <= self.last_index else []
        if reply.index <= self.match_index[peer]:
            return []
        self.next_index[peer] = min(self.next_index[peer], reply.index)
        return [self.append_for(peer)]

    def advance_commit(self) -> None:
        """Raise commit_index to the largest index that a majority stores, the leader included, and whose entry is of
        the leader's own term. Without such an index nothing changes; entries before it are committed with it."""
        for index in range(self.last_index, self.commit_index, -1):
            if self.log[index - 1].term != self.term:
                return
            stored = 1 + sum(match >= index for match in self.match_index.values())
            if stored >= majority(len(self.peers) + 1):
                self.commit_index = index
                return


@dataclass(frozen=True)
class Acquire:
    """now_s is the proposer's clock. It travels in the command, because replicas that read their own clocks while
    they apply the log would reach different states."""

    holder: str
    now_s: float
    ttl_s: float


@dataclass(frozen=True)
class Renew:
    token: int
    now_s: float
    ttl_s: float


@dataclass(frozen=True)
class LeaseState:
    clock_s: float = 0.0  # the largest now_s seen so far
    holder: str | None = None
    token: int = 0
    expires_s: float = 0.0


def apply_lease(state: LeaseState, index: int, command: object) -> LeaseState:
    """The state after the command at log position `index`. Any lease command first moves clock_s forward to now_s,
    never back. Acquire succeeds when nobody holds the lease or clock_s has reached expires_s: the token is `index`,
    and the lease ends ttl_s after clock_s. Renew succeeds for the present token before expires_s: the end moves to
    ttl_s after clock_s, never to an earlier time. A refused command changes only clock_s, any other command
    nothing."""
    if not isinstance(command, Acquire | Renew):
        return state
    state = replace(state, clock_s=max(state.clock_s, command.now_s))
    end_s = state.clock_s + command.ttl_s
    is_held = state.holder is not None and state.clock_s < state.expires_s
    if isinstance(command, Acquire):
        return state if is_held else replace(state, holder=command.holder, token=index, expires_s=end_s)
    if is_held and command.token == state.token:
        return replace(state, expires_s=max(state.expires_s, end_s))
    return state


def replay(entries: Sequence[Entry]) -> LeaseState:
    """Provided: the lease after a committed log."""
    state = LeaseState()
    for index, entry in enumerate(entries, start=1):
        state = apply_lease(state, index, entry.command)
    return state


class FencedStore:
    """A store with one value that several lease holders, present and former, may try to write."""

    def __init__(self) -> None:
        """Provided."""
        self.value: object = None
        self.highest_token = 0

    def write(self, token: int, value: object) -> bool:
        """Accept the write unless a larger token has been accepted before; return whether it was accepted. A refused
        write changes nothing."""
        if token < self.highest_token:
            return False
        self.highest_token = token
        self.value = value
        return True


MAX_DELIVERIES = 10_000  # far more than any exchange that ends


def deliver(nodes: dict[int, RaftNode], envelopes: Iterable[Envelope], cut_off: Iterable[int] = ()) -> None:
    """Provided: hand over messages, and the answers to them, until none is left. Nodes in cut_off get nothing, so they
    answer nothing. RuntimeError when the nodes never stop answering each other."""
    unreachable = set(cut_off)
    waiting = [envelope for envelope in envelopes if envelope.to not in unreachable]
    delivered = 0
    while waiting:
        if delivered == MAX_DELIVERIES:
            raise RuntimeError(f"the nodes still answer each other after {delivered} messages; next: {waiting[0]}")
        envelope = waiting.pop(0)
        answers = nodes[envelope.to].receive(envelope.message)
        waiting.extend(answer for answer in answers if answer.to not in unreachable)
        delivered += 1


def main() -> None:
    nodes = {node_id: RaftNode(node_id, range(1, 4)) for node_id in range(1, 4)}
    store = FencedStore()
    deliver(nodes, nodes[1].start_election())
    deliver(nodes, nodes[1].propose(Acquire("A", now_s=0.0, ttl_s=10.0)))
    token_a = replay(nodes[1].committed).token
    print(f"A holds token {token_a}, then pauses")
    deliver(nodes, nodes[2].start_election(), cut_off=[1])  # node 1 is gone, 2 and 3 are a majority
    deliver(nodes, nodes[2].propose(Acquire("B", now_s=12.0, ttl_s=10.0)), cut_off=[1])
    token_b = replay(nodes[2].committed).token
    print(f"B holds token {token_b}, its write is accepted: {store.write(token_b, 'B')}")
    print(f"A wakes up and writes with token {token_a}: {store.write(token_a, 'A')}; the store holds {store.value}")


if __name__ == "__main__":
    main()
