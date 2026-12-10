"""Ledgerline review queue: a person works through the calls Claude wasn't sure about.

    streamlit run app.py

Every button press is a new row in the audit log's `overrides` table. Nothing the model decided
is ever edited. The report at the bottom recalculates from the log on every page load.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from ledgerline import review
from ledgerline.judging import format_conversation

st.set_page_config(page_title="Ledgerline review queue", layout="wide")


# ---------- data ----------
@st.cache_resource
def get_db(path: str):
    return review.connect(path)


@st.cache_data
def load_tickets(data_dir: str) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "tickets.csv", dtype={"order_number": str}).set_index("ticket_id")


@st.cache_data
def load_refunds(data_dir: str) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "refunds.csv").set_index("refund_id")


def show_ticket(tickets: pd.DataFrame, ticket_id: str, title: str):
    st.markdown(f"**{title}** · `{ticket_id}`")
    if ticket_id not in tickets.index:
        st.caption("Ticket not found in tickets.csv")
        return
    t = tickets.loc[ticket_id]
    meta = [f"created {t.get('created_at', '')}"]
    if isinstance(t.get("order_number"), str):
        meta.append(f"order {t['order_number']}")
    st.caption(" · ".join(meta))
    for line in format_conversation(t["messages"]).splitlines():
        who, _, text = line.partition(": ")
        with st.chat_message("user" if who == "Customer" else "assistant"):
            st.markdown(f"**{who}:** {text}")


# ---------- sidebar ----------
st.sidebar.title("Ledgerline")
db_path = st.sidebar.text_input("Audit log", os.environ.get("LEDGERLINE_AUDIT", "runs/audit.sqlite"))
data_dir = st.sidebar.text_input("Data folder", os.environ.get("LEDGERLINE_DATA", "data"))
if not Path(db_path).exists():
    st.error(f"No audit log at `{db_path}`. Run `python -m ledgerline.eval --judge llm` first.")
    st.stop()
db = get_db(db_path)
runs = review.runs(db)
if runs.empty:
    st.warning("The audit log has no runs yet. Run the evaluation first.")
    st.stop()
labels = {r.run_id: f"{r.run_id} · {r.judge} · {int(r.review)} to review · {r.started[:16]}" for r in runs.itertuples()}
run_id = st.sidebar.selectbox("Run", list(labels), format_func=labels.get)
reviewer = st.sidebar.text_input("Your name (recorded with each decision)", "")

tickets, refunds = load_tickets(data_dir), load_refunds(data_dir)
resolved = review.resolved(db, run_id)
s = review.summary(resolved)

# ---------- header ----------
st.title("Review queue")
st.caption("These are the calls the model wasn't confident about. They don't count in the report "
           "until a person decides. Your decision is logged next to the model's; neither is ever deleted.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Waiting for review", s["pending"])
c2.metric("Reviewed", s["human"])
c3.metric("Decided automatically", s["auto"])
c4.metric("You disagreed with the model", s["human_disagreed_with_claude"])

# ---------- current item ----------
q = review.queue(db, run_id)
if "skip" not in st.session_state:
    st.session_state.skip = 0

if q.empty:
    st.success("Queue is empty. Every uncertain call has a human decision.")
else:
    i = st.session_state.skip % len(q)
    item = q.iloc[i]
    st.divider()
    st.subheader(f"Item {i + 1} of {len(q)} · {'Repeat contact' if item.stage == 'repeat' else 'Refund'}")
    st.markdown(f"#### {review.QUESTION[item.stage]}")

    left, right = st.columns([1.1, 2])
    with left:
        verdict = "Yes" if item.machine_value else "No"
        st.markdown(f"**Model's answer:** {verdict}  \n**Confidence:** {item.confidence:.0%}")
        st.info(item.reason or "No reason given")
        if item.stage == "policy":
            if item.ai_quote:
                st.markdown(f"**AI said:** “{item.ai_quote}”")
            if item.policy_quote:
                st.markdown(f"**Policy says:** “{item.policy_quote}”")

        note = st.text_input("Note (optional, saved with your decision)", key=f"note_{item.decision_id}")
        b1, b2 = st.columns(2)
        yes = b1.button("Yes, count it", type="primary", width="stretch")
        no = b2.button("No, don't count it", width="stretch")
        skip = st.button("Skip for now", width="stretch")
        if (yes or no) and not reviewer.strip():
            st.warning("Add your name in the sidebar first, so every decision has an owner.")
        elif yes or no:
            review.record(db, item.decision_id, reviewer, value=bool(yes), note=note)
            st.toast("Decision saved to the audit log")
            st.rerun()
        elif skip:
            st.session_state.skip += 1
            st.rerun()

    with right:
        if item.stage == "repeat":
            a, b = st.columns(2)
            with a:
                show_ticket(tickets, item.ticket_id, "Ticket the AI closed")
            with b:
                show_ticket(tickets, item.other_id, "Follow-up from the same customer")
        else:
            show_ticket(tickets, item.ticket_id, "Ticket the AI closed")
            if item.other_id in refunds.index:
                r = refunds.loc[item.other_id]
                st.markdown(f"**Refund** · `{item.other_id}` · £{r['amount_gbp']:.2f}"
                            f"{' (partial)' if bool(r.get('partial', False)) else ''} · reason: {r['reason']}")

# ---------- report ----------
st.divider()
st.subheader("What the report says")
reps = review.reports(db, run_id, data_dir)
rows = {
    "False resolution rate": lambda r: f"{r.false_resolution_rate:.1%}",
    "Refund exposure (£)": lambda r: f"{r.refund_exposure_gbp:,.0f}",
    "Cost per completed issue (£)": lambda r: f"{r.true_cost_per_completed_gbp:.2f}",
    "Vendor's cost per resolution (£)": lambda r: f"{r.vendor_cost_per_resolution_gbp:.2f}",
}
table = pd.DataFrame({name: [fmt(r) for fmt in rows.values()] for name, r in reps.items()}, index=list(rows))
st.dataframe(table, width="stretch")
st.caption("Before review: only confident model decisions count. After review: plus your decisions. "
           + ("Answer key: the synthetic data's ground truth, to show how close the review gets."
              if "Answer key" in reps else ""))

with st.expander("Your recent decisions"):
    done = resolved[resolved["source"] == "human"].sort_values("reviewed_at", ascending=False)
    if done.empty:
        st.caption("None yet.")
    else:
        done = done.assign(model=done["machine_value"].map({True: "Yes", False: "No"}),
                           you=done["human_value"].astype(bool).map({True: "Yes", False: "No"}))
        st.dataframe(done[["reviewed_at", "reviewer", "stage", "ticket_id", "other_id", "model", "you", "note"]],
                     width="stretch", hide_index=True)
