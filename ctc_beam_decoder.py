import numpy as np


def beam_decode(log_probs, letters, beam_size=25):
    """CTC prefix beam search. Index 0 is blank."""
    log_probs = np.asarray(log_probs, dtype=np.float64)
    negative_infinity = float("-inf")

    # Each prefix has separate probabilities for paths ending
    # in blank and paths ending in a letter.
    beams = {(): (0.0, negative_infinity)}

    for frame in log_probs:
        next_beams = {}

        def add(prefix, blank=None, nonblank=None):
            old_blank, old_nonblank = next_beams.get(
                prefix, (negative_infinity, negative_infinity)
            )
            if blank is not None:
                old_blank = float(np.logaddexp(old_blank, blank))
            if nonblank is not None:
                old_nonblank = float(np.logaddexp(old_nonblank, nonblank))
            next_beams[prefix] = (old_blank, old_nonblank)

        for prefix, (p_blank, p_nonblank) in beams.items():
            total = float(np.logaddexp(p_blank, p_nonblank))

            # Blank preserves the existing spelling.
            add(prefix, blank=total + frame[0])

            for token in range(1, len(frame)):
                probability = frame[token]

                if prefix and token == prefix[-1]:
                    # Same letter without a blank: collapse the repeat.
                    add(prefix, nonblank=p_nonblank + probability)

                    # Same letter after a blank: a new repeated letter.
                    add(
                        prefix + (token,),
                        nonblank=p_blank + probability,
                    )
                else:
                    add(
                        prefix + (token,),
                        nonblank=total + probability,
                    )

        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: float(np.logaddexp(*item[1])),
                reverse=True,
            )[:beam_size]
        )

    best_prefix = max(
        beams,
        key=lambda prefix: float(np.logaddexp(*beams[prefix])),
    )
    return "".join(letters[token - 1] for token in best_prefix)