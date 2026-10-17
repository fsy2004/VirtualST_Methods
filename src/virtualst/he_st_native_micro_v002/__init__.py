"""NEW micro v002: sealed cache sessions and verified block-scaled transactions."""
from virtualst.he_st_native_micro_v001 import ARM_IDS, FIT_CASES, SCORE_CASES, CASES, CANDIDATE_ARM, PRIMARY_ARM

METHOD_ID = 'native_micro_v002'
CARD_SCHEMA = 'virtualst.native_micro_card.v002'
RESULT_SCHEMA = 'virtualst.native_micro_result.v002'
SEAL_SCHEMA = 'virtualst.native_micro_seal.v002'
PROVENANCE_SCHEMA = 'virtualst.native_micro_training_provenance.v002'
AUDIT_RESERVE_SECONDS = 10.
POLICY_ID = 'sealed_bytes_global_commit_block_scaled_v002'
