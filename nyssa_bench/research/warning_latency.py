"""Score a single ordered risk stream using the first sustained alarm."""

from math import isfinite


def score(samples, *, success, onset=None, threshold=0.5, consecutive=2, delay=0):
    """Samples are (environment step, risk or None). Unknown outcomes are excluded."""
    for n, low in [
        (delay, 0),
        (consecutive, 1),
        (onset if onset is not None else 0, 0),
    ]:
        if type(n) is not int or n < low:
            raise ValueError("invalid step count")

    def valid(x):
        return type(x) in (int, float) and 0 <= x <= 1 and isfinite(x)

    if not valid(threshold):
        raise ValueError("invalid threshold")
    if success is None or (success is False and onset is None):
        return "excluded", None, None
    if type(success) is not bool or (success and onset is not None):
        raise ValueError("inconsistent outcome")
    last = -1
    streak = 0
    seen = False
    for step, risk in samples:
        if type(step) is not int or step <= last:
            raise ValueError("unordered steps")
        if onset is not None and step >= onset:
            break
        if step != last + 1:
            streak = 0
        last = step
        if risk is None:
            streak = 0
            continue
        if not valid(risk):
            raise ValueError("invalid risk")
        seen = True
        streak = streak + 1 if risk >= threshold else 0
        if streak == consecutive:
            if success:
                return "false_alarm", step, None
            lead = onset - step - delay
            return ("actionable" if lead > 0 else "late"), step, lead
    if not seen:
        return "excluded", None, None
    return ("quiet" if success else "miss"), None, None
