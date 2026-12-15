"""
Shared will_pay_7d label logic.

Single source of truth for "did this user make a true (non-trial) purchase in
the 7 days after some anchor date/timestamp" — used by both the offline
training-dataset builder (features/build_training_dataset.py, anchor =
snapshot_date) and the D0 dismiss-button pipeline (training/
build_d0_dismiss_dataset.py, dag_ios_weather10_purchase_daily.py's delayed-
label learner task, anchor = ob_done date). Extracted 2026-09-03 so both
consumers can never silently diverge on the label definition again (see
configs/settings.py's PURCHASE_EVENTS/TRIAL_EVENTS/PURCHASE_WINDOW comment
history for why that already happened once, 2026-08-04).

Label definition:
  will_pay_7d = 1 iff user has a TRUE purchase (no-trial) in
  (anchor_date+1, anchor_date+PURCHASE_WINDOW]:
    has_purchase_ev AND NOT has_trial_ev in that window

  TRUE purchase = GA4 `purchase` event AND NOT rc_trial_start in same window.
  2026-09-07: total_sub_verifyOK_notrial1stpurchased dropped from
  PURCHASE_EVENTS entirely (was `total_sub_verifyOK_notrial1stpurchased OR
  purchase`) — its name is misleading (fires for both trial and no-trial
  conversions), and spot-checking real will_pay_7d=1 users found several
  where it fired within days of an rc_trial_start, unreliable enough to
  never count.
"""
import bisect
import datetime
from collections import defaultdict
from typing import Iterable

from clickhouse_driver import Client

from configs.settings import (
    PURCHASE_EVENTS, TRIAL_EVENTS, PURCHASE_WINDOW, CHURN_WINDOW_DAYS,
    PURCHASE_ONLY_EVENTS, PURCHASE_REAL_WINDOW,
)

PURCHASE_EV_SQL = """
SELECT user_pseudo_id, event_date
FROM {source}
WHERE event_name IN ({events})
  AND event_date >= toDate('{min_date}')
  AND event_date <= toDate('{max_date}')
"""

TRIAL_EV_SQL = """
SELECT user_pseudo_id, event_date
FROM {source}
WHERE event_name IN ({events})
  AND event_date >= toDate('{min_date}')
  AND event_date <= toDate('{max_date}')
"""


def _sql_in_list(events: list[str]) -> str:
    return ", ".join(f"'{e}'" for e in events)


def build_date_index(rows: Iterable[tuple[str, datetime.date]]) -> dict:
    """user_pseudo_id -> sorted list of event_dates."""
    idx = defaultdict(list)
    for uid, d in rows:
        idx[uid].append(d)
    for uid in idx:
        idx[uid].sort()
    return idx


def in_window(date_idx: dict, uid: str, w0: datetime.date, w1: datetime.date) -> bool:
    """True if user has at least one event_date in [w0, w1] (O(log k))."""
    dates = date_idx.get(uid)
    if not dates:
        return False
    i = bisect.bisect_left(dates, w0)
    return i < len(dates) and dates[i] <= w1


def fetch_purchase_trial_events(client: Client, source_table: str,
                                 min_date: str, max_date: str):
    """Fetch raw (user_pseudo_id, event_date) rows for purchase and trial
    events in [min_date, max_date]. Caller builds date indexes / labels."""
    pu_rows = client.execute(
        PURCHASE_EV_SQL.format(
            source=source_table, events=_sql_in_list(PURCHASE_EVENTS),
            min_date=min_date, max_date=max_date,
        )
    )
    tr_rows = client.execute(
        TRIAL_EV_SQL.format(
            source=source_table, events=_sql_in_list(TRIAL_EVENTS),
            min_date=min_date, max_date=max_date,
        )
    )
    return pu_rows, tr_rows


def label_will_pay_7d(anchors: Iterable[tuple[str, datetime.date]],
                       pu_rows, tr_rows,
                       purchase_window: int = PURCHASE_WINDOW) -> list:
    """
    anchors: iterable of (user_pseudo_id, anchor_date) — e.g. snapshot_date
             for the daily feature mart, or ob_done date for the D0
             dismiss-button dataset.
    Returns a list of 0/1 labels, same order as `anchors`.
    """
    pu_idx = build_date_index(pu_rows)
    tr_idx = build_date_index(tr_rows)
    window  = datetime.timedelta(days=purchase_window)
    one_day = datetime.timedelta(days=1)

    labels = []
    for uid, anchor in anchors:
        anchor_d = anchor.date() if hasattr(anchor, "date") else anchor
        w0 = anchor_d + one_day
        w1 = anchor_d + window
        if in_window(pu_idx, uid, w0, w1) and not in_window(tr_idx, uid, w0, w1):
            labels.append(1)
        else:
            labels.append(0)
    return labels


# ── purchase_real_7d label (2026-09-05) ─────────────────────────────────────
# A THIRD, separate target — standalone, not wired into the dismiss-button
# decision. Uses ONLY the raw GA4 `purchase` event, explicitly excluding
# total_sub_verifyOK_notrial1stpurchased (per user's own instruction — that
# event's name is misleading, it fires for both trial and no-trial
# conversions, see configs/settings.py's PURCHASE_EVENTS comment) and
# rc_trial_start (a trial start is not itself paid revenue). Window swept
# 3/5/7/10/14/21 days on the real cohort — kept PURCHASE_REAL_WINDOW=7 for
# consistency with will_pay_7d; see configs/settings.py's comment for the
# full sweep numbers and why the AUC spread between windows wasn't
# statistically decisive (test-tail n_pos was only 18-22 across all windows).
def fetch_purchase_only_events(client: Client, source_table: str,
                                min_date: str, max_date: str):
    """Fetch raw (user_pseudo_id, event_date) rows for the `purchase` event
    only (PURCHASE_ONLY_EVENTS) in [min_date, max_date]."""
    return client.execute(
        PURCHASE_EV_SQL.format(
            source=source_table, events=_sql_in_list(PURCHASE_ONLY_EVENTS),
            min_date=min_date, max_date=max_date,
        )
    )


def label_purchase_real(anchors: Iterable[tuple[str, datetime.date]],
                         pu_rows,
                         window_days: int = PURCHASE_REAL_WINDOW) -> list:
    """
    anchors: iterable of (user_pseudo_id, anchor_date) — ob_done date for the
             D0 dismiss-button dataset.
    Returns a list of 0/1 labels, same order as `anchors`.
    """
    pu_idx = build_date_index(pu_rows)
    window  = datetime.timedelta(days=window_days)
    one_day = datetime.timedelta(days=1)

    labels = []
    for uid, anchor in anchors:
        anchor_d = anchor.date() if hasattr(anchor, "date") else anchor
        w0 = anchor_d + one_day
        w1 = anchor_d + window
        labels.append(1 if in_window(pu_idx, uid, w0, w1) else 0)
    return labels


# ── is_lost label (2026-09-03) ──────────────────────────────────────────────
# "Potential buyer at risk of loss" model — a DIFFERENT target from
# will_pay_7d above, used by training/train_d0_dismiss_river_model.py
# --label is_lost. Predicts churn/abandonment risk right after the D0 hard
# paywall, not purchase likelihood. Decision polarity is INVERTED vs. the
# will_pay_7d model: show_dismiss_button = score >= threshold (give an escape
# hatch to users at HIGH risk of being lost forever, betting they stay in the
# ecosystem and convert later — same pattern as the 1,746 "bounce → convert
# sau" users found in the Onboarding funnel analysis — rather than uninstall
# out of frustration with zero exit).
#
# iOS/Firebase has no reliable app-uninstall event (verified 2026-09-03:
# zero rows for event_name ILIKE '%uninstall%'/'%remove%'/'%delete%' in
# ga4_staging_flat), so "lost" is a proxy — but a precise one: "lost" means
# the user NEVER GETS PAST THE PAYWALL, not merely "never reopens the app".
# Reopening the app and landing on the SAME paywall again (without
# converting) is still "not passed it" — so `session_start` is deliberately
# NOT part of this signal.
#
# "Passed the paywall" = reaches SummaryVC (the app's main/home screen).
#
# NOT anchored to "after ob_done" — per direct instruction 2026-09-03,
# SummaryVC is a SHARED screen (reused across contexts, not exclusively
# behind the paywall in the event stream), so requiring the SummaryVC
# event_date to be strictly later than ob_done_date is not a meaningful
# filter here and materially undercounts genuine same-day passes (most
# paywall-passes happen the SAME calendar day as onboarding — a date-only
# "later than" comparison, as opposed to an exact timestamp comparison,
# wrongly excludes same-day events). is_lost is simply: does this user have
# NO SummaryVC event at all in the fetched activity_rows. Verified
# 2026-09-03 on real D0 cohort with 90+ days of headroom: ~50% of the D0
# cohort reaches SummaryVC at some point (matches the original Onboarding
# funnel report's "Dùng được app" figure), so is_lost base rate is ~50%,
# not the ~75% an anchor-restricted version produced.
RETURN_ACTIVITY_EV_SQL = """
SELECT user_pseudo_id, event_date
FROM {source}
WHERE event_name = 'screen_view_ev' AND ep_screen_name = 'SummaryVC'
  AND event_date >= toDate('{min_date}')
  AND event_date <= toDate('{max_date}')
"""


def fetch_return_activity_events(client: Client, source_table: str,
                                  min_date: str, max_date: str):
    """Fetch raw (user_pseudo_id, event_date) rows for the "got past the
    paywall" signal: SummaryVC view, any time in [min_date, max_date].
    Caller (label_is_lost) just checks presence — no ordering relative to
    ob_done. For BACKFILL (training/build_d0_dismiss_dataset.py), pass
    max_date as today (or later) to see the full picture."""
    return client.execute(
        RETURN_ACTIVITY_EV_SQL.format(source=source_table, min_date=min_date, max_date=max_date)
    )


def label_is_lost(anchors: Iterable[tuple[str, datetime.date]], activity_rows) -> list:
    """
    is_lost = 1 iff user has NO SummaryVC view at all in activity_rows —
    not anchored to ob_done (see module docstring above for why: SummaryVC
    is a shared screen, and event_date-only "after ob_done" comparisons
    wrongly exclude same-day passes, which are the majority).

    anchors: iterable of (user_pseudo_id, anchor_date) — kept for a stable
    call signature matching label_will_pay_7d, but anchor_date itself is
    unused here; only presence in activity_rows matters.
    Returns a list of 0/1 labels, same order as `anchors`.
    """
    idx = build_date_index(activity_rows)
    return [0 if uid in idx else 1 for uid, _ in anchors]
