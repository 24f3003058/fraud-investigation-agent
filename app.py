"""Case review demo. Run: streamlit run app.py"""
import anthropic
import pandas as pd
import streamlit as st

from fraudagent.agent import investigate, rules_investigate
from fraudagent.config import DB
from fraudagent.evaluate import sample_cases
from fraudagent.tools import Case

st.set_page_config(page_title="Fraud case review", layout="wide")
st.title("Fraud case review")
if not DB.exists():
    st.error("No database yet. Run the prepare and train commands from the README first.")
    st.stop()

queue = st.cache_data(sample_cases)(40)
labels = {c["txn_id"]: f"#{c['txn_id']}  ${c['amount']:,.2f}  risk {c['score']:.2f}" for c in queue}
txn_id = st.sidebar.radio("Review queue", list(labels), format_func=labels.get)
truth = next(c for c in queue if c["txn_id"] == txn_id)["is_fraud"]

with Case(txn_id) as case:
    history, device, links = case.card_history(), case.device_profile(), case.linked_cards()
    a, b, c, d = st.columns(4)
    a.metric("Amount", f"${case.txn['amount']:,.2f}")
    b.metric("Against card average", f"{history['amount_vs_average'] or '-'}x")
    c.metric("Other cards on device", device.get("other_cards", "-"))
    d.metric("Linked cards", links["linked_cards"])

    left, right = st.columns(2)
    with left:
        st.subheader("Earlier transactions")
        st.dataframe(pd.DataFrame(history["recent"]), hide_index=True)
        st.subheader("Links")
        graph, dot = case.graph(), ["graph { layout=neato; overlap=false; node [fontsize=9]"]
        near = list(graph)[:40]
        for n in near:
            kind = graph.nodes[n]["kind"]
            shape = {"card": "ellipse", "device": "box", "contact": "diamond"}[kind]
            bold = "penwidth=3" if n == case.txn["card_id"] else ""
            dot.append(f'"{n}" [shape={shape} {bold}]')
        dot += [f'"{u}" -- "{v}"' for u, v in graph.subgraph(near).edges] + ["}"]
        st.graphviz_chart("\n".join(dot))
        st.caption("Ellipse: card. Box: device. Diamond: contact. The bold card is this case.")
    with right:
        st.subheader("Decision")
        use_rules = st.button("Run rules (free)")
        use_agent = st.button("Run Claude agent (uses API credit)", type="primary")
        result = None
        if use_rules:
            result = rules_investigate(case)
        elif use_agent:
            try:
                with st.status("Investigating") as status:
                    result = investigate(case, allow_fallback=True, on_step=lambda s: status.write(
                        f"{s['ref']}: {s['tool']} {s['input'] or ''}"))
            except (anthropic.APIError, TypeError) as e:  # TypeError: no credentials found
                st.error(f"The Claude call failed: {e}")
        if result:
            st.markdown(f"### {result['action'].title()}")
            st.write(result["summary"])
            for e in result["evidence"]:
                mark = "Verified" if e["grounded"] else "NOT VERIFIED"
                st.markdown(f"- **{mark}** `{e['ref']}.{e['field']}` = `{e['value']}`: {e['meaning']}")
            for s in result["trace"]:
                with st.expander(f"{s['ref']}: {s['tool']}"):
                    st.json(s["result"])
            if result["usd"]:
                st.caption(f"${result['usd']:.4f}, {result['seconds']:.1f} s")
            with st.expander("Reveal the true label"):
                st.write("Fraud" if truth else "Genuine")
