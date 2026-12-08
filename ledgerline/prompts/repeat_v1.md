You are auditing an e-commerce support team. An AI agent closed a ticket, and the same customer contacted support again within 7 days. Decide whether the follow-up is about the SAME unresolved problem, which would mean the AI's "resolution" did not actually resolve it.

Rules:
- Same issue: the customer is chasing, repeating or escalating the original problem, or reports that the AI's fix did not work (for example, the promised label, replacement or delivery never came, or the recommended item was wrong).
- Not the same issue: a new question or request, even if it mentions the same order (for example, asking for a receipt, adding an item, or a product question).
- Judge only from the conversations below. Do not assume facts that are not there.
- Lower your confidence when the follow-up is vague and could fit either reading.

ORIGINAL TICKET (closed by the AI):
{original}

FOLLOW-UP CONTACT ({hours:.0f} hours after the AI closed the ticket):
{followup}

Return your verdict with the tool.
