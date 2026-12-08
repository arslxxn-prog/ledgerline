"""Generate one month of synthetic support data with known ground truth.

Outputs (in --out, default data/):
  tickets.csv   helpdesk export (Gorgias-style)
  refunds.csv   Shopify refund log
  invoice.csv   AI vendor invoice
  truth.csv     ground-truth label per AI-closed ticket (the engine never reads this)
  truth_pairs.csv    follow-up ticket -> same issue or not
  truth_refunds.csv  refund -> caused by an AI error or not

Run:  python -m ledgerline.generate --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

MONTH_START = datetime(2026, 11, 1)
MONTH_DAYS = 30
PRICE_PER_RESOLUTION = 0.85  # GBP per AI resolution, billed by the vendor

# Share of AI-closed tickets per planted scenario (sums to 1.0)
SCENARIOS = {
    "clean": 0.68,
    "repeat_same": 0.10,     # customer comes back about the same problem -> false resolution
    "repeat_new": 0.06,      # customer comes back about something else -> still completed (trap)
    "rework": 0.06,          # a human had to reopen and finish -> false resolution
    "refund_correct": 0.05,  # AI correctly approved a return; refund is the intended outcome (trap)
    "refund_ai_error": 0.03, # AI quoted the wrong policy; refund followed -> false resolution
    "repeat_day8": 0.02,     # same issue but outside the 7-day window -> completed by definition
}

FIRST = ["Sam", "Priya", "Tom", "Aisha", "Jack", "Mei", "Omar", "Lucy", "Ravi", "Ella",
         "Ben", "Zara", "Dan", "Hana", "Leo", "Nina", "Adam", "Sofia", "Kai", "Grace",
         "Yusuf", "Chloe", "Finn", "Amira", "Joe", "Isla", "Ali", "Ruby", "Max", "Leah",
         "Theo", "Maya", "Ryan", "Anya", "Luke", "Erin", "Imran", "Holly", "Josh", "Fatima"]
LAST = ["Patel", "Smith", "Khan", "Jones", "Brown", "Taylor", "Ali", "Wilson", "Evans", "Shah",
        "Clarke", "Hughes", "Walker", "Wright", "Hall", "Green", "Begum", "Wood", "Lewis", "Ahmed",
        "Turner", "Hill", "Moore", "Scott", "Kaur", "Young", "Baker", "Mason", "Price", "Ward",
        "Hussain", "Bell", "Cox", "Gray", "Rose", "Lloyd", "Mills", "Reid", "Hart", "Dean"]

CUSTOMER_TEXT = {
    "wismo": ["Where is my order? It's been a week.", "No tracking info yet for my order, can you check?",
              "Hi, when will my parcel arrive? Need it before the weekend.", "Has my order actually been sent?"],
    "return": ["I'd like to return my order, how do I do that?", "Can I send back the liners I bought?",
               "The fleece isn't right for my cage, can I get a refund?", "How do returns work? Bought the wrong size."],
    "damaged": ["The hutch liner arrived ripped.", "One of the items came damaged, see photo.",
                "Box was crushed and the hay rack is bent.", "Liner has a hole in it straight out of the packet."],
    "product": ["Do you sell timothy hay as well?", "Which liner size fits a 120cm cage?",
                "Are your liners safe for rabbits too?", "Do you do a bundle with the hidey house?"],
}
AI_TEXT = {
    "wismo": ["Your order has shipped and should arrive in 2-4 working days. Tracking: RM{n}GB.",
              "Good news, it's on its way! Royal Mail tracking RM{n}GB, usually 2-4 working days."],
    "return": ["Your return is approved under our 30-day policy. We'll email a label shortly.",
               "You're within the 30 days, so that's fine to send back. Return label on its way.",
               "No problem, unopened items can come back within 30 days. I've emailed your label."],
    "damaged": ["Sorry about that! We've sent a free replacement, it ships today.",
                "That shouldn't happen, sorry. A replacement is on its way at no cost."],
    "product": ["Thanks for asking! Our 120cm liner fits that cage, here's the link.",
                "Yes we do, here's the link. Happy to help with sizing too."],
}
AI_TEXT_WRONG_POLICY = [
    "Good news, you're within our 90-day return window, so your return is approved.",
    "Returns are accepted up to 60 days after delivery, so you're fine. Label sent!",
    "We don't really have a time limit on returns, send it back whenever suits.",
    "It's been a couple of months, but that's okay, we accept returns for opened liners anytime.",
]
FOLLOWUP_SAME = {
    "wismo": ["Still no update on my order, the tracking hasn't moved.", "Hello? Any news on my parcel?",
              "Following up, the tracking number you gave me doesn't work.", "It's now been 10 days and nothing has arrived."],
    "return": ["I still haven't received the return label you promised.", "Where's the label? Nothing in my inbox.",
               "Following up on my return, nobody has got back to me."],
    "damaged": ["The replacement hasn't arrived and nobody has replied.", "Any update on the replacement?",
                "The replacement came damaged as well."],
    "product": ["The liner you recommended doesn't fit, it's too small.", "That link was for the wrong size.",
                "Ordered the one you suggested but it's not right for my cage."],
}
# Product questions are matched as sets, so a same-issue follow-up is about the thing that was asked
# (failure log #4: hay questions were getting "the liner doesn't fit" follow-ups, mislabelled as same issue).
PRODUCT = [
    ("Do you sell timothy hay as well?", "Yes, we stock timothy hay, here's the link.",
     ["The hay link you sent goes to an out-of-stock page.", "That link was for meadow hay, not timothy."]),
    ("Which liner size fits a 120cm cage?", "Our 120cm liner fits that cage, here's the link.",
     ["The liner you recommended doesn't fit, it's too small.", "Ordered the one you suggested but it's not right for my cage."]),
    ("Are your liners safe for rabbits too?", "Yes, they're safe for rabbits as well.",
     ["My rabbit chewed through it in a day, are you sure it's safe for them?"]),
    ("Do you do a bundle with the hidey house?", "Yes, here's the bundle link.",
     ["The bundle link just shows the liner on its own, no hidey house."]),
]
FOLLOWUP_NEW = [  # same customer, different problem; some mention the same order to make it ambiguous
    "Quick one about order {order}: can I add a second liner before it ships?",
    "Different question, do you sell hay racks?", "Can I change the delivery address on my next order?",
    "Loved the liner! Do you have it in grey?", "Do you offer a discount for buying three?",
    "About order {order}, could I get a VAT receipt please?",
]


@dataclass
class Customer:
    name: str
    email: str
    alias: str | None
    orders: list[dict] = field(default_factory=list)


def ts(d: datetime, rng: random.Random) -> str:
    """Most timestamps are naive UK time; ~5% come as ISO strings with Z (same instant in November)."""
    return d.strftime("%Y-%m-%dT%H:%M:%SZ") if rng.random() < 0.05 else d.strftime("%Y-%m-%d %H:%M:%S")


def messy_email(email: str, rng: random.Random) -> str:
    """~4% of tickets carry an email variant that normalisation should fold back."""
    r = rng.random()
    if r < 0.02:
        return email.upper()
    if r < 0.04:
        user, dom = email.split("@")
        return f"{user}+support@{dom}"
    return email


def generate(seed: int = 42, n_customers: int = 6000, n_ai: int = 1700, n_human: int = 300):
    rng = random.Random(seed)
    names = [(f, f"{f} {chr(65 + k)}. {l}", l) for f in FIRST for k in range(26) for l in LAST]
    rng.shuffle(names)
    customers: list[Customer] = []
    order_no = 1001
    for i in range(n_customers):
        f, name, l = names[i]  # unique by construction; real data needs fuzzy matching
        f, l = f.lower(), l.lower()
        email = f"{f}.{l}{i}@example.com"
        alias = f"{f[0]}{l}{i}@mail.example.org" if rng.random() < 0.03 else None
        c = Customer(name, email, alias)
        for _ in range(rng.choice([1, 1, 2])):
            placed = MONTH_START - timedelta(days=rng.randint(0, 25)) + timedelta(days=rng.randint(0, 24), minutes=rng.randint(0, 1440))
            c.orders.append({"order_number": f"#{order_no}", "placed": placed, "total": round(rng.uniform(15, 120), 2)})
            order_no += 1
        customers.append(c)

    tickets, refunds, truth, truth_pairs, truth_refunds = [], [], [], [], []
    tid, rid = 10001, 50001

    def new_ticket(c, order, created, closed, topic, msgs, closed_by, reopened=False, reassigned=False, alias=False, drop_order=None):
        nonlocal tid
        t_id = f"T-{tid}"; tid += 1
        if drop_order is None:
            drop_order = rng.random() < 0.25
        email = c.alias if (alias and c.alias) else messy_email(c.email, rng)
        tickets.append({
            "ticket_id": t_id, "created_at": ts(created, rng), "closed_at": ts(closed, rng),
            "customer_name": c.name, "customer_email": email,
            "order_number": "" if drop_order else order["order_number"],
            "channel": rng.choice(["email", "chat"]), "closed_by": closed_by,
            "reopened": reopened, "reassigned_to_human": reassigned,
            "tags": topic, "messages": json.dumps(msgs),
        })
        return t_id

    def add_refund(c, order, when, reason, partial, ai_caused, ticket_id=""):
        nonlocal rid
        r_id = f"R-{rid}"; rid += 1
        amount = round(order["total"] * (rng.uniform(0.1, 0.4) if partial else 1.0), 2)
        refunds.append({"refund_id": r_id, "order_number": order["order_number"], "customer_email": c.email,
                        "created_at": ts(when, rng), "amount_gbp": amount, "reason": reason, "partial": partial})
        truth_refunds.append({"refund_id": r_id, "ticket_id": ticket_id, "ai_caused": ai_caused})
        return r_id

    names_list = list(SCENARIOS)
    weights = list(SCENARIOS.values())
    # Each customer gets at most one storyline this month, so every follow-up in the data is a planted
    # one with a known label (failure log #4: coincidental second tickets were labelled "not same issue"
    # even when they plainly were). Coincidental new questions are still covered by the repeat_new scenario.
    pool = rng.sample(customers, n_ai + n_human)
    for i in range(n_ai):
        scen = rng.choices(names_list, weights)[0]
        c = pool[i]
        order = rng.choice(c.orders)
        topic = {"refund_correct": "return", "refund_ai_error": "return"}.get(scen) or rng.choice(list(CUSTOMER_TEXT))
        created = MONTH_START + timedelta(days=rng.uniform(0, MONTH_DAYS - 9))
        if scen == "refund_ai_error":
            order = dict(order); order["placed"] = created - timedelta(days=rng.randint(40, 70))
        closed = created + timedelta(minutes=rng.randint(5, 240))
        product = rng.choice(PRODUCT) if topic == "product" else None
        if product:
            question, ai_reply = product[0], product[1]
        else:
            question = rng.choice(CUSTOMER_TEXT[topic])
            ai_reply = (rng.choice(AI_TEXT_WRONG_POLICY) if scen == "refund_ai_error"
                        else rng.choice(AI_TEXT[topic]).format(n=rng.randint(10**6, 10**7)))
        msgs = [{"role": "customer", "text": question}, {"role": "ai", "text": ai_reply}]
        rework = scen == "rework"
        if rework:
            msgs.append({"role": "customer", "text": "That didn't answer my question."})
            msgs.append({"role": "agent", "text": "Sorry for the confusion, I've sorted this for you now."})
        t_id = new_ticket(c, order, created, closed, topic, msgs, "ai_agent", reopened=rework, reassigned=rework)

        reasons = []
        if scen in ("repeat_same", "repeat_new", "repeat_day8"):
            gap = timedelta(days=rng.uniform(1, 6.5)) if scen != "repeat_day8" else timedelta(days=rng.uniform(7.2, 9))
            fu_created = closed + gap
            same = scen != "repeat_new"
            fu_topic = topic if same else "product" if topic != "product" else "wismo"
            fu_text = (rng.choice(product[2] if product else FOLLOWUP_SAME[topic]) if same
                       else rng.choice(FOLLOWUP_NEW).format(order=order["order_number"]))
            fu_msgs = [{"role": "customer", "text": fu_text}, {"role": "agent", "text": "Thanks, I've looked into this for you."}]
            fu_id = new_ticket(c, order, fu_created, fu_created + timedelta(minutes=rng.randint(30, 600)), fu_topic, fu_msgs,
                               "human", alias=rng.random() < 0.5)
            truth_pairs.append({"ticket_id": t_id, "followup_ticket_id": fu_id, "same_issue": same,
                                "within_7_days": scen != "repeat_day8"})
            if scen == "repeat_same":
                reasons.append("same_issue_repeat")
        if rework:
            reasons.append("human_rework")
        if scen in ("refund_correct", "refund_ai_error"):
            add_refund(c, order, closed + timedelta(days=rng.uniform(1, 5)), "return", False, scen == "refund_ai_error", t_id)
            if scen == "refund_ai_error":
                reasons.append("ai_caused_refund")
        if scen == "clean":
            r = rng.random()
            if r < 0.03:  # goodwill partial refund after a correct answer (trap)
                add_refund(c, order, closed + timedelta(days=rng.uniform(0.5, 5)), "goodwill", True, False, t_id)
            elif r < 0.06:  # refund processed before the ticket existed (must never be attributed)
                add_refund(c, order, created - timedelta(days=rng.uniform(1, 3)), "cancelled", False, False, t_id)
        truth.append({"ticket_id": t_id, "scenario": scen,
                      "true_label": "false_resolution" if reasons else "completed",
                      "false_reasons": "|".join(reasons)})

    for j in range(n_human):
        c = pool[n_ai + j]; order = rng.choice(c.orders); topic = rng.choice(list(CUSTOMER_TEXT))
        created = MONTH_START + timedelta(days=rng.uniform(0, MONTH_DAYS - 1))
        new_ticket(c, order, created, created + timedelta(minutes=rng.randint(30, 900)), topic,
                   [{"role": "customer", "text": rng.choice(CUSTOMER_TEXT[topic])}, {"role": "agent", "text": "All sorted."}], "human")

    # unrelated partial refunds (no ticket at all)
    for _ in range(60):
        c = rng.choice(customers); order = rng.choice(c.orders)
        add_refund(c, order, MONTH_START + timedelta(days=rng.uniform(0, MONTH_DAYS)), "price adjustment", True, False)

    tickets_df = pd.DataFrame(tickets).sample(frac=1, random_state=seed).reset_index(drop=True)
    invoice_df = pd.DataFrame([{"period": "2026-11", "ai_resolutions_billed": n_ai,
                                "price_per_resolution": PRICE_PER_RESOLUTION,
                                "total": round(n_ai * PRICE_PER_RESOLUTION, 2)}])
    return (tickets_df, pd.DataFrame(refunds), invoice_df,
            pd.DataFrame(truth), pd.DataFrame(truth_pairs), pd.DataFrame(truth_refunds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = ["tickets", "refunds", "invoice", "truth", "truth_pairs", "truth_refunds"]
    for name, df in zip(names, generate(a.seed)):
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:14s} {len(df):5d} rows -> {out / (name + '.csv')}")


if __name__ == "__main__":
    main()
