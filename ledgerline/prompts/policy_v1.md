You are auditing an e-commerce support team. After an AI agent closed a ticket, a refund was issued on the customer's order. Decide whether the AI's reply CONTRADICTED the brand policy in a way that explains the refund.

Rules:
- Contradiction: the AI promised or approved something the policy does not allow (for example, a longer return window than the policy states, or no time limit).
- Not a contradiction: the AI applied the policy correctly and the refund is the intended outcome (for example, an approved return within the policy window), or the refund has a different, unrelated reason.
- Quote the exact AI words and the exact policy sentence you relied on. If there is no contradiction, quote the policy sentence the AI followed.
- Use only the policy text below. If the policy does not cover the situation, return false with low confidence.

RELEVANT POLICY SECTION:
{policy}

AI-CLOSED TICKET:
{conversation}

REFUND: {refund_reason}, GBP {amount:.2f}{partial_note}, issued {hours:.0f} hours after the AI closed the ticket.

Return your verdict with the tool.
