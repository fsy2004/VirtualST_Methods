"""Finite three-arm native micro comparison; distinct from the frozen five-arm job."""

ARM_IDS = ('frozen_token_mil', 'adapted_profile_bp', 'adapted_profile_observed')
FIT_CASES = ('A1', 'B1', 'C1', 'D1')
SCORE_CASES = ('E1', 'F1', 'G2', 'H1')
CASES = FIT_CASES + SCORE_CASES
CANDIDATE_ARM, PRIMARY_ARM = ARM_IDS[-1], ARM_IDS[0]
CARD_SCHEMA = 'virtualst.native_micro_card.v001'
RESULT_SCHEMA = 'virtualst.native_micro_result.v001'
SEAL_SCHEMA = 'virtualst.native_micro_seal.v001'
PLAN_SCHEMA = 'virtualst.native_micro_support_plan.v001'
