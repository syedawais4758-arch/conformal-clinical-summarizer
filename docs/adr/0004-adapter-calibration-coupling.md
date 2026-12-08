# ADR-0004: Version adapter and calibration as one unit

**Status:** Accepted

A conformal threshold is valid only for the exact scoring function it was calibrated on. The
registry stores adapter weights with a SHA-256 over their files; calibration can only be attached
if the hash still matches, and a version cannot be promoted without calibration. `CURRENT` is
switched with an atomic rename. The API always loads adapter + calibration from the same version.
