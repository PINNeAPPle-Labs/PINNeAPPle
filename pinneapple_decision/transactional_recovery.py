"""Recovery with caller-supplied transaction isolation and persistent audit."""
from .recovery_journal import append_event, checkpoint


def execute_attempt(transaction, propose, verify, *, journal, checkpoint_path):
    """Transaction must provide begin, commit and rollback; external atomicity is backend-specific."""
    transaction.begin()
    committed=False
    try:
        candidate=propose(transaction)
        verdict=verify(candidate)
        if verdict is not True:
            append_event(journal,{"event":"rejected"})
            return False
        transaction.commit()
        committed=True
        checkpoint(checkpoint_path,{"status":"committed"})
        append_event(journal,{"event":"committed"})
        return True
    finally:
        if not committed:
            transaction.rollback()
