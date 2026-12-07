# DEV authorization request — PENDING

Review the implementation, test report, Kaggle transport, full protocol configuration and [consolidated decisions](A4_V4_REMAINING_DECISIONS.md). Run `run_a4_dev.py --subject` from the exact unpacked V4 source (the notebook emits and saves it) and have a human issue a JSON file with this structure:

```json
{
  "status": "APPROVED",
  "approver": "actual authorized person",
  "approved_at": "actual ISO 8601 date and time with timezone",
  "reference": "actual review or approval reference",
  "decisions_approved": true,
  "subject": {"copy": "the complete object printed by --subject, verbatim"}
}
```

The shown subject is a placeholder, not an approval. The actual complete subject binds the executed source files and protocol/support files, dataset and exact split digests, audited environment-lock digest and `DEV_TRAIN_VALIDATION_ONLY` scope. Any source or config change requires a new review and subject. The verifier checks equality and required fields; it cannot establish the identity or authority of the person who created the file. Store and transmit the actual record under the team's approval controls. No quick/demo flag is accepted by the DEV entry point. Separate FINAL release stays PENDING.
