from __future__ import annotations

from time import perf_counter

import pandas as pd

from rag import RetrievedDocument, documents_to_context


def dataframe_to_context(df: pd.DataFrame | None) -> str:
    if df is None:
        return "No structured database results were used."
    if df.empty:
        return "No matching structured database rows were found."
    return df.to_markdown(index=False)


def _fallback_answer(query: str, docs: list[RetrievedDocument], tag_df: pd.DataFrame | None) -> str:
    lowered = query.lower()
    doc_text = " ".join(doc.text for doc in docs[:2])

    if tag_df is not None and not tag_df.empty and docs:
        row = tag_df.iloc[0]
        name = row.get("name", "The customer")
        product = row.get("product", "the product")
        warranty_status = row.get("warranty_status", "Unknown")
        complaint_summary = str(row.get("complaint_summary", "") or "")

        if "replacement" in lowered or "eligible" in lowered:
            if warranty_status == "Active":
                return (
                    f"{name} may be eligible for replacement because TAG shows the {product} warranty is active "
                    f"and the support issue is '{complaint_summary}'. RAG policy says warranty covers manufacturing defects, "
                    f"but exclusions like misuse, physical damage, or installation damage must be checked before approval."
                )
            return (
                f"{name} is not automatically eligible for replacement because TAG shows the warranty is {warranty_status}. "
                f"The RAG warranty policy requires the issue to be covered and not excluded."
            )

        if "refund" in lowered:
            return (
                f"{name}'s refund request needs policy review. TAG shows the {product} order date is {row.get('purchase_date')} "
                f"for Rs. {int(row.get('amount', 0)):,}. RAG refund policy says approval depends on order details, product condition, "
                f"and company refund eligibility rules."
            )

        return f"{name}'s structured CRM record was found for {product}. {doc_text}"

    if tag_df is not None and not tag_df.empty:
        if any(term in lowered for term in ["overall customer activity", "customer activity", "purchases, complaints"]):
            row = tag_df.iloc[0]
            return (
                f"{row['name']} purchased {row['product']} for Rs. {int(row['amount']):,}, currently has an "
                f"{row['warranty_status'].lower()} warranty valid till {row['warranty_valid_till']}, and has "
                f"{int(row['complaint_count'])} support complaint(s): {row['complaint_summary']}."
            )
        if any(term in lowered for term in ["follow-up", "follow up", "expiring warranties", "expiring warranty"]):
            names = tag_df["name"].drop_duplicates().tolist()
            details = []
            for _, row in tag_df.iterrows():
                details.append(
                    f"{row['name']} has {int(row['complaint_count'])} complaint(s), warranty status {row['warranty_status']}, "
                    f"and warranty valid till {row['warranty_valid_till']}"
                )
            return f"{' and '.join(names)} may require follow-up. " + "; ".join(details) + "."
        if "active warranty" in lowered or "warranty status" in lowered:
            active = tag_df[tag_df["warranty_status"] == "Active"]
            if active.empty:
                return "No customers currently have an active warranty."
            names = ", ".join(active["name"].drop_duplicates().tolist())
            return f"The customers with active warranty are: {names}."

        return "The structured CRM data matching the query is shown in the database result."

    if docs:
        return doc_text

    return "I could not find enough document or CRM table evidence to answer confidently."


def generate_final_answer(query: str, docs: list[RetrievedDocument], tag_df: pd.DataFrame | None) -> tuple[str, float, bool]:
    start = perf_counter()
    try:
        import os
        from openai import OpenAI

        if os.getenv("OPENAI_API_KEY"):
            client = OpenAI()
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a CRM product docs assistant. Answer only from supplied RAG policy documents "
                            "and TAG database results. Be concise and business-friendly."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {query}\n\n"
                            f"RAG documents:\n{documents_to_context(docs)}\n\n"
                            f"TAG database results:\n{dataframe_to_context(tag_df)}"
                        ),
                    },
                ],
            )
            return response.choices[0].message.content.strip(), (perf_counter() - start) * 1000, True
    except Exception:
        pass

    return _fallback_answer(query, docs, tag_df), (perf_counter() - start) * 1000, False
