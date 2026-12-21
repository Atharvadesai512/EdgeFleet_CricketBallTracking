"""First-contact prediction from detector measurements and the venue rule.

The alternative fits share evidence. Agreement measures sensitivity to
dropping a measurement, never the probability of a correct decision.
"""
from dataclasses import replace

import numpy as np

from .bounce import OUTCOME_LABELS, classify_contact
from .midline import projected_halfway


def _regressors():
    # Linear least squares on positions at offsets 1, 2, 3 from the pivot.
    # Fit all three and each pair. Mirror time for the incoming trajectory.
    times = np.column_stack(([1., 2., 3.], np.ones(3)))
    return np.stack([np.linalg.pinv(times[keep]) @ np.eye(3)[keep]
                     for keep in ([0, 1, 2], [0, 1], [0, 2], [1, 2])])


_WEIGHTS = _regressors()


def _intersections(points, diameter):
    before = _WEIGHTS @ points[2::-1]
    after = _WEIGHTS @ points[4:]
    incoming, start = -before[:, 0], before[:, 1]
    outgoing, end = after[:, 0], after[:, 1]
    if (incoming[:, 1] <= 0).any() or (outgoing[:, 1] >= 0).any():
        return None
    # Compare each approach fit to each rebound fit. Solve for the instant
    # of closest approach in the image, using both x and y displacement.
    velocity = incoming[:, None] - outgoing[None, :]
    delta = end[None, :] - start[:, None]
    t = (delta * velocity).sum(axis=2) / (velocity**2).sum(axis=2)
    a = start[:, None] + t[..., None] * incoming[:, None]
    b = end[None, :] + t[..., None] * outgoing[None, :]
    if np.max(np.abs(t)) > 1 or np.max(np.linalg.norm(a-b, axis=2)) > diameter:
        return None
    return ((a+b)/2).reshape(-1, 2)


def _consistent_estimate(cal, event, samples):
    """A review-only estimate for a well observed but close first contact."""
    if event.get("method") != "measured-descent-rebound" or len(samples) != 7:
        return None
    boxes = [samples[i] for i in range(-3, 4)]
    if len({o.get("id") for o in boxes}) != 1 or any(o["confidence"] < .2 for o in boxes):
        return None
    visible = event.get("point_method") == "visible-lower-edge"
    if visible:
        if event.get("trajectory_point") is None or any(o.get("visible_edge") is None for o in boxes):
            return None
        points = np.asarray([o["visible_edge"] for o in boxes], dtype=float)
    else:
        # Blur can prevent edge extraction for an entire flight. Test the
        # measured box bases together, never fill holes in an edge trajectory.
        if (event.get("point_method") or event.get("trajectory_point") is not None
                or any(o.get("visible_edge") is not None for o in boxes)):
            return None
        points = np.asarray([[(x1+x2)/2, y2] for x1, _, x2, y2 in (o["box"] for o in boxes)])
    if (points.shape != (7, 2) or not np.isfinite(points).all()
            or np.any(np.diff(points[:3, 1]) <= 0) or np.any(np.diff(points[4:, 1]) >= 0)
            or points[3, 1] < max(points[2, 1], points[4, 1])
            or np.min(np.linalg.norm(np.diff(points, axis=0), axis=1)) < 1.5):
        return None
    left, top, right, bottom = boxes[3]["box"]
    contacts = _intersections(points, min(right-left, bottom-top))
    if contacts is None:
        return None
    # The original fit, observed base and every refit must agree.
    hypotheses = np.vstack((contacts, event["point"], event["trajectory_point"] if visible else points[3]))
    matrix = cal.ground_transform()
    if matrix is None or not np.isfinite(hypotheses).all():
        return None
    projected = hypotheses @ matrix[:, :2].T + matrix[:, 2]
    if (abs(projected[:, 2]) < 1e-9).any():
        return None
    x, y = (projected[:, :2]/projected[:, 2:]).T
    if np.any((y <= 0) | (y >= 1)):
        return None
    distances = hypotheses @ cal.line[:2] + cal.line[2]
    if not cal.bowler_is_positive:
        distances = -distances
    if np.all((distances < -cal.band_px) & (x > 0) & (x < 1)):
        outcome = "LEGAL"
    elif np.all(distances > cal.band_px) or np.all(x < 0) or np.all(x > 1):
        outcome = "NO_BALL"
    else:
        return None
    return dict(outcome=outcome, outcome_label=OUTCOME_LABELS[outcome],
                basis="contact_refits" if visible else "box_refits",
                refits=len(contacts), review_required=True)


def _compare_lines(cal, contact):
    """Evaluate the two possible venue rules without changing the saved line."""
    corners = cal.ordered_pitch()
    if corners is None:
        return None
    try:
        a, b = projected_halfway(corners)
        marked = replace(cal, venue_line_confirmed=True)
        halfway = replace(cal, p1=a, p2=b, bowler_reference=corners[:2].mean(axis=0).tolist(),
                          venue_line_confirmed=False)
    except ValueError:
        return None
    results = {}
    for name, geometry in (("marked", marked), ("halfway", halfway)):
        call = classify_contact(geometry, contact)
        results[name] = dict(outcome=call.outcome, outcome_label=call.label,
                             evidence_level=call.evidence_level, reason=call.reason)
    return results


def estimate_first_contact(cal, event):
    """Apply the turf rule at the estimated point, retaining the review flag.

    Called only after checking delivery identity and first-contact selection.
    This answers which side the marker is on. The full uncertainty envelope
    still determines whether the call itself can be cleared.
    """
    if (event.get("status") != "candidate" or event.get("likely_false")
            or event.get("play_type") == "fielding" or not cal.verified
            or event.get("method") not in {
                "motion-supported-rebound", "short-rebound", "reacquired-rebound",
                "measured-descent-rebound", "spatial-reversal", "terminal-reversal",
                "edge-turn", "interrupted-rebound", "replay-turn", "perspective-turn",
                "visual-reversal", "visual-slowdown", "projected-slowdown"}):
        return None
    point = event.get("point")
    if not cal.image_size or not isinstance(point, list) or len(point) != 2:
        return None
    if not all(0 <= v < limit for v, limit in zip(point, cal.image_size)):
        return None
    ground = cal.normalized_ground_contact(point)
    if ground is None or not 0 < ground[1] < 1 or cal.image_midpoint_conflict(ground):
        return None
    across = ground[0]
    side = cal.side_of(point)
    if across < 0 or across > 1:
        outcome, location = "NO_BALL", "outside a pitch sideline"
    elif across in (0, 1):
        return None
    elif side == "on_line":
        if cal.tournament_rule:
            return None
        outcome = {"legal": "LEGAL", "no_ball": "NO_BALL"}.get(cal.line_convention)
        if not outcome:
            return None
        location = "on the middle line under the saved venue rule"
    else:
        outcome = "NO_BALL" if side == "bowler" else "LEGAL"
        end = "bowler" if side == "bowler" else "batter"
        location = f"{abs(cal.signed_bowler_px(point)):.0f} px on the {end}’s side of the middle line"
    return dict(outcome=outcome, outcome_label=OUTCOME_LABELS[outcome],
                basis="estimated_contact", review_required=True,
                reason=f"The estimated first bounce is {location}.")


def add_prediction(decision, cal, contact, event, samples):
    """Expose the model's estimate separately from the review disposition."""
    if decision["outcome"] in ("LEGAL", "NO_BALL"):
        decision["prediction"] = dict(outcome=decision["outcome"], outcome_label=decision["outcome_label"],
                                      basis="measured_contact",
                                      review_required=decision["evidence_level"] == "marginal")
    elif decision.get("decision_boundary") == "calibration":
        if cal.image_midpoint_conflict(decision.get("normalized_pitch_contact")):
            decision["line_comparison"] = _compare_lines(cal, contact)
    elif decision.get("pitch_status") in ("inside", "boundary_overlap"):
        estimate = _consistent_estimate(cal, event, samples)
        # If measured edge refits are missing or disagree, never fall back
        # to a single point on that same measured trajectory.
        if (not estimate and event.get("method") != "measured-descent-rebound"):
            estimate = estimate_first_contact(cal, event)
        if estimate:
            decision["prediction"] = estimate
