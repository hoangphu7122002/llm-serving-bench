from serve.core.admission.ledger import SlotLedger
from serve.core.admission.ticket import Priority, Ticket


def t(i, pool="p", pr=Priority.CHAT, at=0.0, deadline=30.0):
    return Ticket(str(i), pool, pr, "d", at, deadline)


def test_grants_up_to_capacity_then_queues():
    L = SlotLedger(capacity=2)
    assert L.acquire(t(1), 0) and L.acquire(t(2), 0)
    assert not L.acquire(t(3), 0)
    assert (L.in_flight, L.depth) == (2, 1)


def test_release_grants_the_next_in_priority_then_arrival_order():
    L = SlotLedger(capacity=1)
    L.acquire(t(1), 0)
    L.acquire(t("batch", pr=Priority.BATCH, at=1), 1)
    L.acquire(t("chat-late", at=3), 3)
    L.acquire(t("chat-early", at=2), 2)
    assert [x.id for x in L.release("1", 4)] == ["chat-early"]  # chat first, earliest first
    assert [x.id for x in L.release("chat-early", 5)] == ["chat-late"]
    assert [x.id for x in L.release("chat-late", 6)] == ["batch"]


def test_waiting_ticket_expires_at_its_deadline():
    L = SlotLedger(capacity=0)
    L.acquire(t(1, deadline=30), 0)
    assert L.expire(29).waiting_expired == [] and L.depth == 1
    assert [x.id for x in L.expire(30).waiting_expired] == ["1"] and L.depth == 0


def test_lease_of_a_dead_holder_is_taken_back_and_given_on():
    L = SlotLedger(capacity=1, lease_ttl_s=10)
    L.acquire(t(1), 0)
    L.acquire(t(2), 1)
    out = L.expire(11)
    assert [x.id for x in out.leases_lapsed] == ["1"] and [x.id for x in out.granted] == ["2"]


def test_renew_extends_the_lease():
    L = SlotLedger(capacity=1, lease_ttl_s=10)
    L.acquire(t(1), 0)
    L.renew("1", 8)
    assert L.expire(11).leases_lapsed == []


def test_cancel_removes_a_waiting_ticket_without_a_ghost_grant():
    L = SlotLedger(capacity=1)
    L.acquire(t(1), 0)
    L.acquire(t(2), 1)
    L.cancel("2", 2)
    assert L.release("1", 3) == [] and L.in_flight == 0


def test_capacity_increase_grants_waiting_tickets_and_decrease_never_evicts():
    L = SlotLedger(capacity=0)
    L.acquire(t(1), 0)
    L.acquire(t(2), 0)
    assert len(L.set_capacity(2, 1)) == 2
    L.set_capacity(1, 2)
    assert L.in_flight == 2  # leases are kept; no new grant until in_flight < capacity
    L.acquire(t(3), 2)
    assert L.release("1", 3) == []  # in_flight 1, capacity 1: still full
    assert [x.id for x in L.release("2", 4)] == ["3"]


def test_oldest_wait():
    L = SlotLedger(capacity=0)
    L.acquire(t(1, at=10), 10)
    L.acquire(t(2, at=14), 14)
    assert L.oldest_wait_s(20) == 10
