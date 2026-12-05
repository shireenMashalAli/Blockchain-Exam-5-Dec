# Test results

**Latest real run, 2026-12-05, in `Imp_v2`: 90 passed in 124.86 s** (after adding `test_why_explains_prediction_from_symptoms_and_mimic`).

Earlier run of the same day, before that test was added:

```text
platform win32 -- Python 3.14.8, pytest-9.2.0
collected 89 items
======================== 89 passed in 98.71s (0:01:38) ========================
```

The raw output is in `pytest_output.txt`. To run it again (the MultiChain node of `Imp_v2` must be running):

```bat
cd "C:\Shireen\Uni\Exam Blockchain\Imp_v2"
.venv\Scripts\activate
python -m pytest -v -p no:cacheprovider
```

| File | Tests | What it covers |
|---|---|---|
| `tests/test_system.py` | 52 | the tests that already existed (BioBERT, 517 features, MIMIC mapping, ML, governance, knowledge bases, chat, allergies). One assertion was updated on purpose: the trace label is now "2. Biomedical NLP Agent". |
| `tests/test_agents_cia.py` | 38 | **new**: agent collaboration, CIA controls, API, symptom-to-diagnosis explanation |

`tests/conftest.py` (new) works on a temporary copy of the integrity manifest and of the collaboration log folder,
so tests never change the real files. Tamper tests edit temporary copies only.

## The 12 required areas

| # | Area | Test(s) | Result |
|---|---|---|---|
| 1 | Agent communication | `test_agents_communicate_with_sealed_messages` | passed |
| 2 | Orchestrator and dependencies, parallel work | `test_orchestrator_respects_dependencies_and_runs_in_parallel` | passed |
| 3 | BioBERT extraction | `test_nlp_agent_extracts_symptoms_with_biobert` | passed |
| 4 | 517 features | `test_nlp_agent_builds_517_features` | passed |
| 5 | MIMIC mapping | `test_mapping_agent_maps_to_mimic_and_reports_failures` | passed |
| 6 | ML per model (RF, SVM, GB) | `test_ml_agent_runs_each_model_and_matches_direct_call` | passed |
| 7 | Policy retrieval and verification on chain | `test_governance_policy_retrieved_and_verified_on_chain`, `test_blockchain_agent_verifies_and_reads_back` | passed |
| 8 | Audit and collaboration log on chain | `test_collaboration_log_hash_is_sealed_on_chain` | passed |
| 9 | Confidentiality | `test_consent_missing_blocks_before_clinical_agents`, `test_guard_refuses_health_data_on_chain`, `test_kb_agent_never_receives_text_or_prediction`, `test_api_role_based_access`, `test_api_uses_tls` | passed |
| 10 | Integrity | `test_modified_governance_json_is_detected`, `test_altered_message_is_rejected`, `test_modified_mapped_csv_is_detected`, `test_edited_user_csv_is_not_appended` | passed |
| 11 | Availability | `test_node_unavailable_uses_marked_fallback`, `test_temporary_node_failure_is_retried`, `test_slow_agent_times_out`, `test_readiness_report`, `test_api_health_needs_no_key` | passed |
| 12 | Complete collaborative execution | `test_complete_collaborative_execution`, `test_api_process_validates_and_answers` | passed |

## Negative cases

| Negative case | Test | Expected and observed |
|---|---|---|
| Modified governance JSON | `test_modified_governance_json_is_detected` | hash mismatch detected |
| Invalid governance JSON | `test_invalid_governance_json_fails_verification` | verification fails, no crash |
| Missing consent | `test_consent_missing_blocks_before_clinical_agents` | blocked; NLP, mapping, ML, KB skipped |
| Altered message | `test_altered_message_is_rejected` | `invalid_message` |
| Invalid agent response | `test_invalid_agent_response_is_reported` | `invalid_response`, status failed |
| Bad feature values | `test_mapping_rejects_bad_features`, `test_invalid_feature_values_stop_the_request` | `invalid_features` |
| Modified mapped CSV | `test_modified_mapped_csv_is_detected` | `integrity_violation` |
| Edited user CSV | `test_edited_user_csv_is_not_appended` | record not appended, failure reported |
| Node unavailable | `test_node_unavailable_uses_marked_fallback` | fallback marked NOT verified; blocked when fallback is off |
| BioBERT failure | `test_biobert_failure_is_reported` | `biobert_unavailable` |
| Missing MIMIC columns | `test_missing_mimic_columns_are_reported` | `missing_mimic_columns` |
| Timeout | `test_slow_agent_times_out` | `timeout` |
| Invalid user input | `test_invalid_input_is_rejected_by_the_user_agent` | `ValueError` / HTTP 400 |
| Health data sent to the chain | `test_guard_refuses_health_data_on_chain` | refused before publishing |
| Missing or wrong API key, wrong role | `test_api_role_based_access` | 401 / 403 |

## Not covered by automated tests

- Load or performance testing (not done).
- A real network attack on TLS; the test only checks that HTTPS works and plain HTTP is refused by the client.
- The web page (Streamlit) was checked by hand, not by an automated test.
