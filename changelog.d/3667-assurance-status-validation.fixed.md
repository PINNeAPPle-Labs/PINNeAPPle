- **Behavior:** Pipeline assurance rejects unrecognized check status labels
  and types before aggregating coverage or verdicts, rather than silently
  dropping malformed records. Existing status enum members and exact wire
  strings retain their previous counts, coverage and verdict semantics.
