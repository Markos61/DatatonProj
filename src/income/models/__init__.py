"""Model blocks — cascade (THE architecture), xgb (its arms), base harness;
moe + calibration hold the DSpark-paper mechanisms (SegmentMoE, correction
head, gate temperature / prior-shift) that generalize the cascade.

All plug into one OOT harness (income.models.base) and the WMAE scorer so
scores are directly comparable across configs.
"""
