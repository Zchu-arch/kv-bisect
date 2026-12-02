"""3-line quickstart: isolate the minimal culpable chunks inside a RAG prompt."""

from kv_bisect import bisect

chunks = [
    "Charter: Headquarters is permanently located in Linz.",
    "Interim Memo: Temporarily route mail to Graz.",  # spoils Doc 1 unless Doc 4 is present
    "Lunch Notice: Cafeteria closes at 2pm on Friday.",
    "Retraction: The Graz interim memo is cancelled; follow the Charter.",
]

result = bisect(
    chunks,
    check_fn=lambda ctx: ("Linz" in ctx) and ("Graz." not in ctx or "cancelled" in ctx),
)
print(result.summary())
print("\nMinimal reproducible context:\n" + result.format_minimal_context(chunks))
