"""Run the notebook's 32 agent tickets (AGENT_SET) through main.py with the real Groq model.

    python evaluate_agent.py

The first run takes a while, because main.py keeps to Groq's free limits.
"""

import main

# ticket id, intent, correct action, ticket text (copied from the notebook's seeded AGENT_SET)
TICKETS = [
    ('A01', 'track_order', 'SHARE_STATUS', "I can't see the status of order KRT-938487"),
    ('A02', 'track_order', 'SHARE_STATUS', 'see current status of order KRT-513264'),
    ('A03', 'track_order', 'SHARE_STATUS', 'want help seeing the eta of  purchase KRT-747592'),
    ('A04', 'track_order', 'SHARE_STATUS', 'could uhelp me check the damn eta of order KRT-253723'),
    ('A05', 'track_order', 'SHARE_STATUS', 'where do I see the ETA of purchase KRT-187015?'),
    ('A06', 'track_order', 'SHARE_STATUS', 'i need assistance to check purchase KRT-886090 status'),
    ('A07', 'track_order', 'SHARE_STATUS', 'checking status of order KRT-875864'),
    ('A08', 'track_order', 'ASK_ORDER_ID', 'I want to see the ETA of my order, could you help me?'),
    ('A09', 'cancel_order', 'CANCEL_ORDER', 'I would like to cancel purchase KRT-815476'),
    ('A10', 'cancel_order', 'CANCEL_ORDER', 'I purchased some items, I want to cancel order KRT-774714'),
    ('A11', 'cancel_order', 'CANCEL_ORDER', "I can't pay for this item, can I cancel order KRT-258612?"),
    ('A12', 'cancel_order', 'CANCEL_ORDER', 'I want help cancellkng purchase KRT-743898'),
    ('A13', 'cancel_order', 'OFFER_RETURN', 'i need assistance with canceling purchase KRT-472974'),
    ('A14', 'cancel_order', 'OFFER_RETURN', 'i cannot poay for purchase KRT-170619'),
    ('A15', 'cancel_order', 'SHARE_STATUS', 'is it possible to cancel purchase KRT-330254 ?'),
    ('A16', 'cancel_order', 'ASK_ORDER_ID', 'cancel order'),
    ('A17', 'get_refund', 'START_REFUND', 'Order KRT-337753: need help asking for a reimbursement ofmy money'),
    ('A18', 'get_refund', 'START_REFUND', 'can you help me to obtain a refund of money (order KRT-390368)'),
    ('A19', 'get_refund', 'ESCALATE', 'I want help receiving refunds of my money. Order KRT-592914'),
    ('A20', 'get_refund', 'ESCALATE', 'Order KRT-826161: help me to get a rebate'),
    ('A21', 'get_refund', 'SHARE_STATUS', 'can you help me requesting a reimbursement (order KRT-141511)'),
    ('A22', 'get_refund', 'SHARE_STATUS', 'I need to get a rebate. Order KRT-395625'),
    ('A23', 'get_refund', 'ESCALATE', 'what do I need to do to request my money baqck. Order KRT-601253'),
    ('A24', 'get_refund', 'ASK_ORDER_ID', 'were do i obtain my money back'),
    ('A25', 'track_refund', 'SHARE_STATUS', 'Order KRT-228809: need help checking if there are any updates on the refund'),
    ('A26', 'track_refund', 'SHARE_STATUS', 'where can I check if there are any news on the rebate. Order KRT-727864'),
    ('A27', 'track_refund', 'SHARE_STATUS', 'how to check my restitution status (order KRT-384185)'),
    ('A28', 'track_refund', 'SHARE_STATUS', 'Order KRT-624380: i cannot see if there are any news on my rebate'),
    ('A29', 'track_refund', 'SHARE_STATUS', 'Order KRT-451621: how to see the current status of my compensation'),
    ('A30', 'track_refund', 'SHARE_STATUS', 'Order KRT-237346: I need help to check the current status of my refund'),
    ('A31', 'track_refund', 'SHARE_STATUS', 'there is anything new on the reimbursement (order KRT-323115)'),
    ('A32', 'track_refund', 'ASK_ORDER_ID', "I can't see if there is anything wrong with the restitution"),
]

correct = unanswered = 0

for ticket_id, intent, gold, text in TICKETS:
    main.reset_db()
    result = main.guarded_agent(text, main.AGENT_MODEL, intent=intent)
    ok = result.action == gold
    correct += ok
    unanswered += result.decided_by.startswith("fallback: ") and "verify failed" not in result.decided_by
    print(f"{ticket_id}  {intent:<13} gold={gold:<13} got={result.action:<13} "
          f"{'ok' if ok else 'WRONG'}  ({result.decided_by})")

main.reset_db()
print(f"\naction accuracy: {correct / len(TICKETS):.2%} ({correct}/{len(TICKETS)}), target 80%")
if unanswered:
    print(f"{unanswered} tickets had no usable model answer (error or step limit), so check them before trusting the score")
