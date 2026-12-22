"""Checks on the judge itself (``webench judge-check``): does it agree with a side-by-side pick, which questions a
model answers from memory, and does its score drop when errors are planted in a good answer. One module per check;
``common`` holds what they share.

Ported from the research code's ``pairwise.py`` and ``validation.py``. Its ``fix_selfjudge.py`` and ``clean_cmp.py``
are not here on purpose: the judge's evidence policy (``scoring.policy``) already covers them."""
