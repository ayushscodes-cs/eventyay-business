from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from django.utils.timezone import is_aware, now
from eventyay.base.entitlements import check_entitlement, record_usage
from eventyay.base.models import Organizer

from eventyay_business.capabilities import (
    Capability,
    CapabilityValueType,
    register_capability,
)
from eventyay_business.models import (
    Subscription,
    Tier,
    TierEntitlement,
    TierVersion,
    UsageRecord,
)
from eventyay_business.services import record_usage as record_business_usage


@pytest.fixture
def dummy_organizer():
    return Organizer.objects.create(name="Test Organizer", slug="test-org")


@pytest.fixture
def business_setup(dummy_organizer):
    tier = Tier.objects.create(slug="pro", name="Pro", is_public=True)
    version = TierVersion.objects.create(tier=tier, version=1, published_at=now())
    sub = Subscription.objects.get(organizer=dummy_organizer)
    sub.tier_version = version
    sub.save(update_fields=["tier_version"])

    # Register a test capability
    cap = Capability(
        name="test.bool",
        label="Test Boolean",
        value_type=CapabilityValueType.BOOLEAN,
        default_value=False,
    )
    register_capability(cap, override=True)

    cap_int = Capability(
        name="test.int",
        label="Test Integer",
        value_type=CapabilityValueType.INTEGER,
        default_value=10,
    )
    register_capability(cap_int, override=True)

    return tier, version, sub


@pytest.mark.django_db
def test_receiver_boolean_default_deny(dummy_organizer, business_setup):
    """If no override exists, it should fall back to the False default and deny."""
    decision = check_entitlement(dummy_organizer, capability="test.bool")
    assert decision.allowed is False
    assert decision.reason_code == "tier_restriction"


@pytest.mark.django_db
def test_receiver_boolean_explicit_allow(dummy_organizer, business_setup):
    """If an explicit override exists, it should use it."""
    tier, version, sub = business_setup
    TierEntitlement.objects.create(
        tier_version=version, capability="test.bool", value="true"
    )

    decision = check_entitlement(dummy_organizer, capability="test.bool")
    assert decision.allowed is True


@pytest.mark.django_db
def test_receiver_integer_default_allow(dummy_organizer, business_setup):
    """If quantity <= default_value, it should allow."""
    decision = check_entitlement(dummy_organizer, capability="test.int", quantity=5)
    assert decision.allowed is True
    assert decision.limit == 10


@pytest.mark.django_db
def test_receiver_integer_default_deny(dummy_organizer, business_setup):
    """If quantity > default_value, it should deny."""
    decision = check_entitlement(dummy_organizer, capability="test.int", quantity=15)
    assert decision.allowed is False
    assert decision.reason_code == "tier_limit_exceeded"
    assert decision.limit == 10


@pytest.mark.django_db
def test_receiver_integer_explicit_override(dummy_organizer, business_setup):
    """Explicit override changes the limit."""
    tier, version, sub = business_setup
    TierEntitlement.objects.create(
        tier_version=version, capability="test.int", value="20"
    )

    decision = check_entitlement(dummy_organizer, capability="test.int", quantity=15)
    assert decision.allowed is True
    assert decision.limit == 20


@pytest.mark.django_db
def test_usage_recorded_signal_persists_explicit_occurred_at(dummy_organizer):
    """Signal receiver forwards occurred_at to UsageRecord instead of overwriting with now()."""
    dec_delivery = datetime(2026, 12, 31, 23, 55, tzinfo=timezone.utc)
    jan_reconcile = datetime(2027, 1, 1, 0, 5, tzinfo=timezone.utc)

    with patch("eventyay_business.services.now", return_value=jan_reconcile):
        record_usage(
            dummy_organizer,
            "email.bulk.monthly",
            quantity=1,
            unit="emails",
            source_type="bulk_email",
            source_id="batch-1",
            idempotency_key="bulk_mail_batch-1_2026-12",
            occurred_at=dec_delivery,
            metadata={"accounting_period": "2026-12"},
        )

    record = UsageRecord.objects.get(
        organizer=dummy_organizer, idempotency_key="bulk_mail_batch-1_2026-12"
    )
    assert record.occurred_at == dec_delivery
    assert record.quantity == 1
    assert record.metadata == {"accounting_period": "2026-12"}


@pytest.mark.django_db
def test_usage_recorded_signal_defaults_occurred_at_to_now(dummy_organizer):
    """Omitting occurred_at preserves default now() timestamping."""
    frozen_now = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc)

    with patch("eventyay_business.services.now", return_value=frozen_now):
        record_usage(
            dummy_organizer,
            "email.bulk.monthly",
            quantity=3,
            unit="emails",
            source_type="bulk_email",
            source_id="batch-default",
            idempotency_key="bulk_mail_batch-default",
        )

    record = UsageRecord.objects.get(
        organizer=dummy_organizer, idempotency_key="bulk_mail_batch-default"
    )
    assert record.occurred_at == frozen_now


@pytest.mark.django_db
def test_record_usage_service_makes_naive_occurred_at_aware(dummy_organizer):
    """Direct service calls with naive datetimes persist timezone-aware timestamps."""
    naive_ts = datetime(2026, 12, 31, 23, 30)
    record = record_business_usage(
        organizer=dummy_organizer,
        capability="email.bulk.monthly",
        quantity=1,
        unit="emails",
        source_type="bulk_email",
        source_id="batch-naive",
        idempotency_key="bulk_mail_batch-naive",
        occurred_at=naive_ts,
    )

    assert record is not None
    assert is_aware(record.occurred_at)
    assert record.occurred_at.year == 2026
    assert record.occurred_at.month == 12


@pytest.mark.django_db
def test_cross_month_usage_recorded_scopes_monthly_allowance(
    dummy_organizer, business_setup
):
    """Reconciling Dec 31 and Jan 1 deliveries on Jan 1 bills each delivery to its own month."""
    _tier, version, sub = business_setup
    sub.starts_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    sub.save(update_fields=["starts_at"])
    TierEntitlement.objects.create(
        tier_version=version, capability="email.bulk.monthly", value="2"
    )

    dec_delivery = datetime(2026, 12, 31, 23, 55, tzinfo=timezone.utc)
    jan_delivery = datetime(2027, 1, 1, 0, 1, tzinfo=timezone.utc)
    jan_reconcile = datetime(2027, 1, 1, 0, 10, tzinfo=timezone.utc)

    with patch("eventyay_business.services.now", return_value=jan_reconcile):
        record_usage(
            dummy_organizer,
            "email.bulk.monthly",
            quantity=1,
            unit="emails",
            source_type="bulk_email",
            source_id="batch-cross",
            idempotency_key="bulk_mail_batch-cross_2026-12",
            occurred_at=dec_delivery,
            metadata={"accounting_period": "2026-12"},
        )
        record_usage(
            dummy_organizer,
            "email.bulk.monthly",
            quantity=1,
            unit="emails",
            source_type="bulk_email",
            source_id="batch-cross",
            idempotency_key="bulk_mail_batch-cross_2027-01",
            occurred_at=jan_delivery,
            metadata={"accounting_period": "2027-01"},
        )
        # Duplicate delivery with a different timestamp must remain idempotent
        record_usage(
            dummy_organizer,
            "email.bulk.monthly",
            quantity=1,
            unit="emails",
            source_type="bulk_email",
            source_id="batch-cross",
            idempotency_key="bulk_mail_batch-cross_2026-12",
            occurred_at=jan_reconcile,
        )

    dec_record = UsageRecord.objects.get(
        organizer=dummy_organizer, idempotency_key="bulk_mail_batch-cross_2026-12"
    )
    jan_record = UsageRecord.objects.get(
        organizer=dummy_organizer, idempotency_key="bulk_mail_batch-cross_2027-01"
    )
    assert dec_record.occurred_at == dec_delivery
    assert jan_record.occurred_at == jan_delivery

    with patch("django.utils.timezone.now", return_value=jan_reconcile):
        jan_ok = check_entitlement(
            dummy_organizer, capability="email.bulk.monthly", quantity=1
        )
        jan_over = check_entitlement(
            dummy_organizer, capability="email.bulk.monthly", quantity=2
        )
    assert jan_ok.allowed is True
    assert jan_ok.limit == 2
    assert jan_over.allowed is False
    assert jan_over.used == 1
    assert jan_over.limit == 2

    dec_check_time = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)
    with patch("django.utils.timezone.now", return_value=dec_check_time):
        dec_ok = check_entitlement(
            dummy_organizer, capability="email.bulk.monthly", quantity=1
        )
        dec_over = check_entitlement(
            dummy_organizer, capability="email.bulk.monthly", quantity=2
        )
    assert dec_ok.allowed is True
    assert dec_ok.limit == 2
    assert dec_over.allowed is False
    assert dec_over.used == 1
    assert dec_over.limit == 2
