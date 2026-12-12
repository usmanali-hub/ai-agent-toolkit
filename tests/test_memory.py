from agent_toolkit.memory import AgentMemory, Exchange


def test_empty_memory_has_no_context():
    assert AgentMemory().context() == ""


def test_recent_exchanges_are_recalled_verbatim():
    memory = AgentMemory(max_recent=3)
    memory.record("What is 2+2?", "4")
    memory.record("What is 3+3?", "6")

    assert memory.recent() == [Exchange("What is 2+2?", "4"), Exchange("What is 3+3?", "6")]
    context = memory.context()
    assert "What is 2+2?" in context and "4" in context
    assert "What is 3+3?" in context and "6" in context


def test_short_term_window_keeps_only_the_most_recent_max_recent_exchanges():
    memory = AgentMemory(max_recent=2)
    memory.record("q1", "a1")
    memory.record("q2", "a2")
    memory.record("q3", "a3")

    assert memory.recent() == [Exchange("q2", "a2"), Exchange("q3", "a3")]


def test_an_exchange_aging_out_of_short_term_is_folded_into_the_summary_not_lost():
    memory = AgentMemory(max_recent=1)
    memory.record("What is the capital of France?", "Paris. It's also the largest city in France.")
    memory.record("What is 2+2?", "4")

    assert "What is the capital of France?" in memory.summary()
    assert "Paris." in memory.summary()
    # only the first sentence of the aged-out answer is kept, not the rest
    assert "largest city" not in memory.summary()


def test_summary_accumulates_across_multiple_aged_out_exchanges():
    memory = AgentMemory(max_recent=1)
    memory.record("q1", "first answer.")
    memory.record("q2", "second answer.")
    memory.record("q3", "third answer.")

    summary = memory.summary()
    assert "q1" in summary and "first answer." in summary
    assert "q2" in summary and "second answer." in summary
    assert "q3" not in summary  # q3 is still in the short-term window, not yet summarized


def test_context_includes_both_summary_and_recent_sections_once_both_exist():
    memory = AgentMemory(max_recent=1)
    memory.record("q1", "a1.")
    memory.record("q2", "a2.")

    context = memory.context()
    assert "Summary of earlier conversation:" in context
    assert "Recent conversation:" in context
    assert context.index("Summary of earlier conversation:") < context.index("Recent conversation:")


def test_max_recent_zero_sends_everything_straight_to_summary():
    memory = AgentMemory(max_recent=0)
    memory.record("q1", "a1.")

    assert memory.recent() == []
    assert "q1" in memory.summary()
