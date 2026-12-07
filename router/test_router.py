from router.router import TicketRouter

def test_roaming_ticket_goes_to_connectivity_queue():
    router = TicketRouter()

    result = router.route(
        intent="roaming",
        sub_intent="roaming_issues",
        sentiment="non_negative",
        urgency="high",
    )

    assert result.queue == "connectivity_and_roaming"
    assert result.priority == "P1"
    assert result.escalate is False


def test_negative_high_urgency_ticket_is_escalated():
    router = TicketRouter()

    result = router.route(
        intent="roaming",
        sub_intent="roaming_issues",
        sentiment="negative",
        urgency="high",
    )

    assert result.queue == "senior_support"
    assert result.base_queue == "connectivity_and_roaming"
    assert result.escalate is True
    assert result.priority == "P1"


def test_low_urgency_ticket_gets_p3_priority():
    router = TicketRouter()

    result = router.route(
        intent="plan_and_tariff",
        sub_intent="plan_information",
        sentiment="non_negative",
        urgency="low",
    )

    assert result.priority == "P3"
    assert result.queue == "plans_and_subscriptions"
    assert result.escalate is False


def test_unknown_sub_intent_goes_to_default_queue():
    router = TicketRouter()

    result = router.route(
        intent="unknown",
        sub_intent="unknown_category",
        sentiment="non_negative",
        urgency="medium",
    )

    assert result.queue == "general_and_triage"
    assert result.needs_review is True


def test_unknown_urgency_gets_default_priority():
    router = TicketRouter()

    result = router.route(
        intent="roaming",
        sub_intent="roaming_issues",
        sentiment="non_negative",
        urgency="unknown",
    )

    assert result.priority == "P3"
    assert result.needs_review is True


def test_security_and_privacy_gets_minimum_p1():
    router = TicketRouter()

    result = router.route(
        intent="security",
        sub_intent="security_and_privacy",
        sentiment="non_negative",
        urgency="low",
    )

    assert result.priority == "P1"
    assert result.queue == "security_queue"


def test_account_access_gets_minimum_p2():
    router = TicketRouter()

    result = router.route(
        intent="account",
        sub_intent="account_access",
        sentiment="non_negative",
        urgency="low",
    )

    assert result.priority == "P2"
    assert result.queue == "security_queue"
