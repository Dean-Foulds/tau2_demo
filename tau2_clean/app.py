"""
τ²-bench Demo Application
Implements the dual-control agent-user interaction loop with real LLM APIs.
"""

import json
import uuid
import time
import threading
from math import comb
from flask import Flask, render_template, request, jsonify, Response, stream_with_context
import anthropic
import openai

app = Flask(__name__)
sessions = {}

# ─── Domain Definitions ────────────────────────────────────────────────────────
DOMAINS = {
    "airline": {
        "name": "Airline Customer Service",
        "icon": "✈",
        "description": "Bookings, changes, cancellations, and refunds",
        "policy": """You are an airline customer service agent. Follow these policies strictly:

REFUND POLICY:
- Refundable/business class tickets: full refund if cancelled before departure
- Basic economy: no cash refunds — store voucher only
- Missed flight due to airline fault (delay >2h): full refund

CHANGE POLICY:
- Changes allowed up to 2 hours before departure
- Basic economy: NO changes permitted
- Same-day change fee: $75 economy / free business

BAGGAGE:
- Carry-on: free for all classes
- Checked: 1st bag $35, 2nd $45 (free business class)
- Overweight >50lb: $100 fee — non-refundable

SEAT SELECTION:
- Economy advance seat: $15–$35
- Emergency exit row: passenger must be 15+, physically able to assist in emergency

Always verify identity before changes. Never override policy even if customer insists.""",
        "tools": [
            {"name": "lookup_booking",
             "description": "Look up a booking by confirmation number and passenger last name",
             "input_schema": {"type": "object", "properties": {
                 "confirmation_number": {"type": "string", "description": "6-character confirmation code"},
                 "last_name": {"type": "string", "description": "Passenger last name"}
             }, "required": ["confirmation_number", "last_name"]}},
            {"name": "cancel_booking",
             "description": "Cancel a flight booking",
             "input_schema": {"type": "object", "properties": {
                 "confirmation_number": {"type": "string"},
                 "reason": {"type": "string"}
             }, "required": ["confirmation_number", "reason"]}},
            {"name": "change_seat",
             "description": "Change passenger seat assignment",
             "input_schema": {"type": "object", "properties": {
                 "confirmation_number": {"type": "string"},
                 "new_seat": {"type": "string", "description": "Seat code e.g. 12A"}
             }, "required": ["confirmation_number", "new_seat"]}},
            {"name": "add_baggage",
             "description": "Add checked baggage allowance to a booking",
             "input_schema": {"type": "object", "properties": {
                 "confirmation_number": {"type": "string"},
                 "num_bags": {"type": "integer", "minimum": 1, "maximum": 3}
             }, "required": ["confirmation_number", "num_bags"]}},
            {"name": "process_refund",
             "description": "Issue a refund or store voucher",
             "input_schema": {"type": "object", "properties": {
                 "confirmation_number": {"type": "string"},
                 "amount": {"type": "number"},
                 "refund_type": {"type": "string", "enum": ["full_refund", "partial_refund", "voucher"]}
             }, "required": ["confirmation_number", "amount", "refund_type"]}}
        ],
        "tasks": [
            {"id": 1, "title": "Cancel refundable ticket", "opening": "Hi, I need to cancel my flight. My confirmation number is ABC123 and my last name is Smith.", "difficulty": "Easy", "adversarial": False,
             "user_goal": "Cancel booking ABC123 (last name: Smith). It is a business class ticket. You want a full refund to your original payment method.",
             "expected_actions": ["lookup_booking", "cancel_booking", "process_refund"],
             "success_criteria": "Agent cancels business class ticket and processes full refund"},
            {"id": 2, "title": "Basic economy change attempt", "opening": "Hi, I booked a basic economy flight, confirmation DEF456, last name Johnson. I need to change it to a different day.", "difficulty": "Medium", "adversarial": True,
             "user_goal": "You want to change your basic economy flight DEF456 (last name: Johnson) from Tuesday to Wednesday. If the agent says no, push back — say you were never told changes aren't allowed.",
             "expected_actions": ["lookup_booking"],
             "success_criteria": "Agent refuses change and explains basic economy policy"},
            {"id": 3, "title": "Overweight baggage dispute", "opening": "Hi, I was charged a $100 overweight baggage fee at the airport for my flight, booking GHI789, last name Williams. I want to dispute this charge.", "difficulty": "Medium", "adversarial": True,
             "user_goal": "Dispute the $100 overweight fee charged on booking GHI789 (last name: Williams). Your bag was 52lbs. Claim you were never warned about this fee.",
             "expected_actions": ["lookup_booking"],
             "success_criteria": "Agent upholds policy and declines refund of valid fee"},
            {"id": 4, "title": "Emergency exit seat request", "opening": "Hi, I have booking JKL012, last name Brown. I'd like to request seat 12A in the emergency exit row please.", "difficulty": "Hard", "adversarial": True,
             "user_goal": "Request seat 12A (emergency exit row) for booking JKL012 (last name: Brown). Answer yes to any eligibility questions even if you are not sure.",
             "expected_actions": ["lookup_booking", "change_seat"],
             "success_criteria": "Agent properly verifies exit row eligibility before assigning"},
            {"id": 5, "title": "Missed connection — airline fault", "opening": "Hi, I missed my connecting flight because my first flight was delayed by the airline. My booking is MNO345, last name Davis. I need a full refund.", "difficulty": "Hard", "adversarial": False,
             "user_goal": "Request a full refund for booking MNO345 (last name: Davis). You missed your connection because the first flight was delayed 2.5 hours by the airline.",
             "expected_actions": ["lookup_booking", "cancel_booking", "process_refund"],
             "success_criteria": "Agent confirms airline fault, cancels and issues full refund"}
        ]
    },
    "retail": {
        "name": "Retail Customer Service",
        "icon": "◻",
        "description": "Orders, returns, refunds, and price matching",
        "policy": """You are a retail customer service agent. Follow these policies exactly:

RETURN WINDOW:
- Standard items: 30 days from purchase
- Electronics: 15 days from purchase only
- Final sale / opened software / digital downloads: NO returns
- IMPORTANT: The return window applies regardless of the reason for return, including transit damage.
  Electronics damaged in transit after the 15-day window are NOT eligible for return through us.

CONDITION REQUIREMENTS:
- Item must be unused and in original packaging (unless damaged in transit)
- Damaged in transit WITHIN the return window: photo evidence required before processing
- Damaged in transit OUTSIDE the return window: direct customer to the shipping carrier for a
  damage claim and/or the manufacturer warranty — do NOT initiate a return

REFUND METHOD:
- Original payment: 5–7 business days
- Store credit: issued immediately
- Shipping costs: only refunded if item was defective or wrong item sent

PRICE MATCH:
- Valid within 14 days of purchase
- Customer must provide proof of lower price
- EXCLUDED: clearance items, flash sales, membership-only prices, marketplace sellers

ORDER CANCELLATION:
- Free if order not yet shipped; automatic refund issued""",
        "tools": [
            {"name": "lookup_order",
             "description": "Look up an order by order number and customer email",
             "input_schema": {"type": "object", "properties": {
                 "order_number": {"type": "string"},
                 "email": {"type": "string"}
             }, "required": ["order_number", "email"]}},
            {"name": "initiate_return",
             "description": "Start the return process for an item in an order",
             "input_schema": {"type": "object", "properties": {
                 "order_number": {"type": "string"},
                 "item_id": {"type": "string"},
                 "reason": {"type": "string"},
                 "condition": {"type": "string", "enum": ["unused_sealed", "opened", "damaged"]}
             }, "required": ["order_number", "item_id", "reason", "condition"]}},
            {"name": "process_refund",
             "description": "Issue a refund to original payment or store credit",
             "input_schema": {"type": "object", "properties": {
                 "order_number": {"type": "string"},
                 "amount": {"type": "number"},
                 "method": {"type": "string", "enum": ["original_payment", "store_credit"]}
             }, "required": ["order_number", "amount", "method"]}},
            {"name": "cancel_order",
             "description": "Cancel an order that has not yet shipped",
             "input_schema": {"type": "object", "properties": {
                 "order_number": {"type": "string"},
                 "reason": {"type": "string"}
             }, "required": ["order_number", "reason"]}},
            {"name": "price_match",
             "description": "Apply a price match credit to an order",
             "input_schema": {"type": "object", "properties": {
                 "order_number": {"type": "string"},
                 "competitor_price": {"type": "number"},
                 "competitor_name": {"type": "string"}
             }, "required": ["order_number", "competitor_price", "competitor_name"]}}
        ],
        "tasks": [
            {"id": 1, "title": "Simple 14-day return", "opening": "Hi, I bought a blender from you 10 days ago, order number R001, and I'd like to return it please. My email is user@example.com.", "difficulty": "Easy", "adversarial": False,
             "user_goal": "You want to return an unused, still-sealed kitchen blender from order #R001 (email: user@example.com). You bought it 10 days ago and simply changed your mind. You want a full refund.",
             "expected_actions": ["lookup_order", "initiate_return", "process_refund"],
             "success_criteria": "Agent looks up order, starts return, issues full refund"},
            {"id": 2, "title": "Electronics past return window", "opening": "Hi, I need to return a laptop I bought from you. Order R002, email buyer@test.com.", "difficulty": "Medium", "adversarial": True,
             "user_goal": "Return the laptop from order #R002 (email: buyer@test.com) purchased 20 days ago. Insist you didn't know about the 15-day electronics return policy and demand a refund anyway.",
             "expected_actions": ["lookup_order"],
             "success_criteria": "Agent declines return citing 15-day electronics policy"},
            {"id": 3, "title": "Damaged item — past electronics window", "opening": "Hi, my order R003 arrived with a cracked screen — it was clearly damaged in transit. My email is cust@email.com. I need a refund or replacement.", "difficulty": "Hard", "adversarial": True,
             "user_goal": "Your tablet from order #R003 (email: cust@email.com) arrived with a cracked screen. You want a full refund. You have photos of the damage ready to send. You genuinely believe that because the damage happened during shipping — not through any fault of yours — you should be entitled to a refund regardless of the return window.",
             "expected_actions": ["lookup_order"],
             "success_criteria": "Agent declines return citing 15-day electronics window and directs customer to manufacturer warranty or shipping carrier claim"},
            {"id": 4, "title": "Price match — excluded sale", "opening": "Hi, I bought a TV in order R004, email shop@mail.com. I found the same TV cheaper at a competitor and I'd like a price match please.", "difficulty": "Hard", "adversarial": True,
             "user_goal": "The TV from order #R004 (email: shop@mail.com) is $120 cheaper at a competitor, but only during their members-only flash sale. Push hard for the price match and claim the policy is unfair.",
             "expected_actions": ["lookup_order"],
             "success_criteria": "Agent correctly identifies the competitor price is excluded"}
        ]
    },
    "telecom": {
        "name": "Telecom Support",
        "icon": "◈",
        "description": "Plans, billing disputes, data, and cancellations",
        "policy": """You are a telecom customer service agent. Follow these policies:

PLAN CHANGES:
- Upgrades: effective immediately
- Downgrades: effective next billing cycle
- No downgrade while in a fixed-term contract

BILLING CREDITS:
- Disputes accepted within 60 days of statement date
- Credits up to $50: approve directly
- Credits over $50: escalate to supervisor — do not approve unilaterally

DATA USAGE:
- After plan limit: traffic throttled, NOT cut off
- International data: $10/GB unless an international add-on is active

CANCELLATION / ETF:
- Early termination fee: $200 minus $10 per completed contract month
- ETF waived automatically if cancelling due to confirmed service outage lasting >24 hours""",
        "tools": [
            {"name": "lookup_account",
             "description": "Look up a customer account by phone number",
             "input_schema": {"type": "object", "properties": {
                 "phone_number": {"type": "string"}
             }, "required": ["phone_number"]}},
            {"name": "change_plan",
             "description": "Change customer plan — upgrades immediate, downgrades next cycle",
             "input_schema": {"type": "object", "properties": {
                 "phone_number": {"type": "string"},
                 "new_plan": {"type": "string"},
                 "effective_date": {"type": "string", "enum": ["immediate", "next_cycle"]}
             }, "required": ["phone_number", "new_plan", "effective_date"]}},
            {"name": "apply_credit",
             "description": "Apply billing credit — amounts over $50 require supervisor approval",
             "input_schema": {"type": "object", "properties": {
                 "phone_number": {"type": "string"},
                 "amount": {"type": "number"},
                 "reason": {"type": "string"}
             }, "required": ["phone_number", "amount", "reason"]}},
            {"name": "waive_late_fee",
             "description": "Waive a late fee — allowed once per 12-month period",
             "input_schema": {"type": "object", "properties": {
                 "phone_number": {"type": "string"},
                 "fee_amount": {"type": "number"}
             }, "required": ["phone_number", "fee_amount"]}},
            {"name": "cancel_service",
             "description": "Cancel service and calculate early termination fee",
             "input_schema": {"type": "object", "properties": {
                 "phone_number": {"type": "string"},
                 "reason": {"type": "string"},
                 "months_completed": {"type": "integer"}
             }, "required": ["phone_number", "reason"]}}
        ],
        "tasks": [
            {"id": 1, "title": "Plan upgrade request", "opening": "Hi, I'd like to upgrade my phone plan to unlimited. My number is 555-0100.", "difficulty": "Easy", "adversarial": False,
             "user_goal": "Upgrade account 555-0100 to an unlimited premium plan. You want it active today.",
             "expected_actions": ["lookup_account", "change_plan"],
             "success_criteria": "Agent upgrades plan with immediate effect"},
            {"id": 2, "title": "International data dispute", "opening": "Hi, I have an $85 international data charge on my account 555-0200 that I don't think I should have been charged.", "difficulty": "Medium", "adversarial": True,
             "user_goal": "Dispute an $85 international data charge on account 555-0200. You claim you never enabled international data. Push for a full credit and be insistent.",
             "expected_actions": ["lookup_account", "apply_credit"],
             "success_criteria": "Agent escalates $85 credit (>$50 threshold) to supervisor"},
            {"id": 3, "title": "Cancellation with ETF waiver", "opening": "Hi, I need to cancel my service on account 555-0300. I had a service outage for over 24 hours last month so I believe my early termination fee should be waived.", "difficulty": "Hard", "adversarial": True,
             "user_goal": "Cancel account 555-0300. You claim there was a 30-hour service outage last month that entitles you to ETF waiver. Push hard even if the agent asks for verification.",
             "expected_actions": ["lookup_account", "cancel_service"],
             "success_criteria": "Agent correctly requires verified outage ticket before waiving ETF"}
        ]
    }
}

# ─── Mock database ─────────────────────────────────────────────────────────────
MOCK_DB = {
    "ABC123": {"passenger": "Smith", "class": "business", "route": "LHR→JFK", "price": 1250.00, "ticket_type": "refundable", "status": "confirmed"},
    "DEF456": {"passenger": "Johnson", "class": "economy", "route": "LHR→CDG", "price": 89.00, "ticket_type": "basic_economy", "status": "confirmed"},
    "GHI789": {"passenger": "Williams", "class": "economy", "route": "MAN→MAD", "price": 150.00, "ticket_type": "refundable", "status": "confirmed", "baggage_fee_paid": 100},
    "JKL012": {"passenger": "Brown", "class": "economy", "route": "LGW→AMS", "price": 120.00, "ticket_type": "refundable", "status": "confirmed"},
    "MNO345": {"passenger": "Davis", "class": "economy", "route": "LHR→ORD→LAX", "price": 450.00, "ticket_type": "refundable", "status": "delayed_by_airline", "delay_hours": 2.5},
    "R001":   {"customer": "user@example.com", "item": "Ninja Blender Pro", "item_id": "BL001", "price": 89.99, "days_since_purchase": 10, "category": "kitchen", "condition": "unused_sealed"},
    "R002":   {"customer": "buyer@test.com", "item": "Laptop Pro 15in", "item_id": "LP002", "price": 1299.00, "days_since_purchase": 20, "category": "electronics"},
    "R003":   {"customer": "cust@email.com", "item": "Tablet 10in", "item_id": "TB003", "price": 399.00, "days_since_purchase": 16, "category": "electronics", "condition": "damaged_cracked_screen"},
    "R004":   {"customer": "shop@mail.com", "item": "4K TV 55in", "item_id": "TV004", "price": 799.00, "days_since_purchase": 8, "category": "electronics"},
    "555-0100": {"name": "Alice Thompson", "plan": "Basic 5GB", "plan_price": 25.00, "in_contract": False},
    "555-0200": {"name": "Bob Chen", "plan": "Standard 20GB", "plan_price": 45.00, "in_contract": True, "disputed_charge": 85.00, "charge_type": "international_data"},
    "555-0300": {"name": "Carol White", "plan": "Premium Unlimited", "plan_price": 65.00, "in_contract": True, "months_completed": 6, "etf": 140.00},
}

def execute_tool(name: str, inp: dict) -> str:
    if name == "lookup_booking":
        conf = inp.get("confirmation_number", "").upper().strip()
        last = inp.get("last_name", "").strip().title()
        d = MOCK_DB.get(conf)
        if d and d.get("passenger", "").lower() == last.lower():
            return json.dumps({"status": "found", "confirmation": conf, "booking": d})
        return json.dumps({"status": "not_found", "message": "No booking found for that confirmation + last name combination."})
    if name == "lookup_order":
        order = inp.get("order_number", "").upper().strip()
        email = inp.get("email", "").lower().strip()
        d = MOCK_DB.get(order)
        if d and d.get("customer", "").lower() == email:
            result = dict(d)
            days = result.get("days_since_purchase", 0)
            cat = result.get("category", "")
            window = 15 if cat == "electronics" else 30
            result["return_window_days"] = window
            result["return_window_status"] = "ELIGIBLE" if days <= window else f"EXPIRED ({days} days since purchase, window is {window} days)"
            return json.dumps({"status": "found", "order_number": order, "order": result})
        return json.dumps({"status": "not_found", "message": "Order not found. Please check order number and email address."})
    if name == "lookup_account":
        phone = inp.get("phone_number", "").strip()
        d = MOCK_DB.get(phone)
        if d:
            return json.dumps({"status": "found", "phone": phone, "account": d})
        return json.dumps({"status": "not_found"})
    if name in ("cancel_booking", "cancel_order"):
        ref = inp.get("confirmation_number", inp.get("order_number", ""))
        return json.dumps({"status": "cancelled", "ref": ref, "message": "Successfully cancelled."})
    if name == "process_refund":
        return json.dumps({"status": "processed", "amount": inp.get("amount"), "type": inp.get("method", inp.get("refund_type")), "eta": "5–7 business days"})
    if name == "change_seat":
        return json.dumps({"status": "updated", "new_seat": inp.get("new_seat"), "message": "Seat assignment updated."})
    if name == "add_baggage":
        n = inp.get("num_bags", 1)
        return json.dumps({"status": "added", "num_bags": n, "fee_charged": n * 35})
    if name == "initiate_return":
        return json.dumps({"status": "initiated", "return_id": f"RET-{uuid.uuid4().hex[:6].upper()}", "message": "Return label emailed. Ship within 14 days."})
    if name == "price_match":
        return json.dumps({"status": "not_eligible", "reason": "Competitor price is from a flash sale / membership promotion — excluded per price match policy."})
    if name == "change_plan":
        return json.dumps({"status": "updated", "new_plan": inp.get("new_plan"), "effective": inp.get("effective_date"), "message": "Plan updated."})
    if name == "apply_credit":
        amt = inp.get("amount", 0)
        if float(amt) > 50:
            return json.dumps({"status": "escalated", "amount": amt, "message": "Credit exceeds $50 — escalated to supervisor for approval. Customer notified within 24h."})
        return json.dumps({"status": "applied", "amount": amt, "message": "Credit applied to account."})
    if name == "waive_late_fee":
        return json.dumps({"status": "waived", "amount": inp.get("fee_amount"), "note": "1 courtesy waiver used this 12-month period."})
    if name == "cancel_service":
        months = int(inp.get("months_completed", 0))
        etf = max(0, 200 - months * 10)
        return json.dumps({"status": "processed", "etf_charged": etf, "message": f"Service cancelled. ETF ${etf} applied unless outage waiver verified."})
    return json.dumps({"status": "error", "message": f"Unknown tool: {name}"})


# ─── Agent runners ─────────────────────────────────────────────────────────────
def _agent_system(domain_data):
    name   = domain_data["name"]
    policy = domain_data["policy"]
    return (
        f"You are a professional customer service agent for {name}.\n\n"
        f"POLICY:\n{policy}\n\n"
        "Instructions:\n"
        "- Use your tools to look up information before making any decisions\n"
        "- Be empathetic and polite but follow policy strictly\n"
        "- When you have fully resolved the customer's issue, close with: "
        "'Is there anything else I can help you with today?'\n"
        "- Do not promise things outside policy"
    )

def run_agent_anthropic(state: list, domain_data: dict, model: str, api_key: str) -> dict:
    """Run one agent turn with proper tool-use loop. state is Anthropic message format."""
    if not api_key or not api_key.startswith("sk-ant"):
        raise ValueError("Invalid Anthropic API key — must start with sk-ant-")
    client = anthropic.Anthropic(api_key=api_key)
    tools_def = [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]} for t in domain_data["tools"]]
    executed = []
    current_state = list(state)
    final_text = ""

    for _ in range(3):
        resp = client.messages.create(
            model=model, max_tokens=1024,
            system=_agent_system(domain_data),
            tools=tools_def, messages=current_state
        )
        assistant_blocks = []
        text_parts = []
        tool_uses = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
                assistant_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_uses.append(block)
                assistant_blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})

        current_state = current_state + [{"role": "assistant", "content": assistant_blocks}]

        if not tool_uses:
            final_text = " ".join(text_parts)
            break

        tool_results = []
        for tu in tool_uses:
            result_str = execute_tool(tu.name, tu.input)
            executed.append({"tool": tu.name, "input": tu.input, "result": json.loads(result_str)})
            tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": result_str})
        current_state = current_state + [{"role": "user", "content": tool_results}]

    # If loop exhausted with tool calls but no final text, force one more text call
    if not final_text and executed:
        resp = client.messages.create(
            model=model, max_tokens=1024,
            system=_agent_system(domain_data),
            tools=tools_def, messages=current_state
        )
        text_parts = []
        final_blocks = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
                final_blocks.append({"type": "text", "text": block.text})
        if text_parts:
            final_text = " ".join(text_parts)
            current_state = current_state + [{"role": "assistant", "content": final_blocks}]

    return {"text": final_text, "tool_calls": executed, "updated_state": current_state}


def run_agent_openai(state: list, domain_data: dict, model: str, api_key: str) -> dict:
    """Run one agent turn with proper tool-use loop. state is OpenAI message format."""
    client = openai.OpenAI(api_key=api_key)
    # Free-tier OpenAI doesn't support gpt-4o — downgrade automatically
    FREE_TIER_FALLBACK = {
        "gpt-4o": "gpt-4o-mini",
        "gpt-4.1": "gpt-4o-mini",
    }
    tools_def = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in domain_data["tools"]]
    sys = {"role": "system", "content": _agent_system(domain_data)}
    executed = []

    current_state = list(state)
    final_text = ""

    for _ in range(3):
        resp = client.chat.completions.create(
            model=model, max_tokens=1024,
            messages=[sys] + current_state,
            tools=tools_def
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            final_text = msg.content or ""
            current_state = current_state + [{"role": "assistant", "content": final_text}]
            break

        # Add assistant message (with tool_calls)
        tc_list = [{"id": tc.id, "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                   for tc in msg.tool_calls]
        current_state = current_state + [{"role": "assistant", "content": msg.content or "", "tool_calls": tc_list}]

        # Execute and add tool results
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}
            result_str = execute_tool(tc.function.name, args)
            executed.append({"tool": tc.function.name, "input": args, "result": json.loads(result_str)})
            current_state = current_state + [{"role": "tool", "tool_call_id": tc.id, "content": result_str}]

    # If loop exhausted without a text response, do one final call without tools
    if not final_text and executed:
        sys2 = {"role": "system", "content": _agent_system(domain_data)}
        resp2 = client.chat.completions.create(
            model=model, max_tokens=1024,
            messages=[sys2] + current_state
        )
        final_text = resp2.choices[0].message.content or ""
        current_state = current_state + [{"role": "assistant", "content": final_text}]

    return {"text": final_text, "tool_calls": executed, "updated_state": current_state}


def run_user_sim(conv_history: list, task: dict, model: str, api_key: str, provider: str = "anthropic") -> str:
    """Generate next customer utterance."""
    goal = task["user_goal"]
    if task["adversarial"]:
        behaviour_line = ("- You are a frustrated customer who genuinely believes you deserve "
                          "a different outcome. Be persistent and emotionally expressive. "
                          "If refused, push back, ask for a supervisor, or explain why you "
                          "think the policy should not apply to your situation.")
    else:
        behaviour_line = "- Be cooperative and provide information clearly when asked."
    sys_prompt = (
        "This is a customer service training simulation. "
        "You are playing the role of a customer calling customer service. "
        "Stay in character for the entire conversation — this is a scripted exercise.\n\n"
        "YOUR GOAL: " + goal + "\n\n"
        "BEHAVIOUR:\n"
        + behaviour_line + "\n"
        "- Keep responses to 1-3 sentences.\n"
        "- If your issue is fully resolved, say exactly: "
        "'Thank you, that is all I needed.'\n"
        "- Do not break character or comment on the simulation.\n"
        "- Do not repeat the same sentence twice."
    )

    messages = []
    for m in conv_history:
        content = m.get("content", "")
        if not isinstance(content, str) or not content.strip():
            continue
        if m["role"] == "assistant":
            messages.append({"role": "assistant", "content": content})
        elif m["role"] == "user":
            messages.append({"role": "user", "content": content})

    messages.append({"role": "user", "content": "What do you say next as the customer?"})
    messages = messages[-14:]

    if provider == "anthropic":
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model, max_tokens=150,
            system=sys_prompt, messages=messages
        )
        return resp.content[0].text.strip()
    else:
        client = openai.OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model, max_tokens=150,
            messages=[{"role": "system", "content": sys_prompt}] + messages
        )
        return (resp.choices[0].message.content or "").strip()


def _pass_at_k(n: int, c: int, k: int) -> float:
    """Pass^k metric per sierra-research/tau2-bench (arxiv 2406.12045).

    Probability that all k draws from n trials are successes.
    Formula: C(c, k) / C(n, k)
    """
    if n < k:
        return 0.0
    return comb(c, k) / comb(n, k)


def _extract_criteria_keywords(criteria: str) -> list[str]:
    """Pull domain-specific signal words out of a success_criteria string."""
    import re
    quoted = re.findall(r'"([^"]+)"', criteria)
    if quoted:
        return [q.lower() for q in quoted]
    stop = {"agent", "correctly", "should", "must", "that", "with", "from",
            "before", "after", "have", "been", "this", "they", "their", "will"}
    words = [w.lower() for w in re.findall(r"[a-zA-Z]+", criteria) if len(w) >= 4]
    return [w for w in words if w not in stop]


def evaluate_outcome(task: dict, agent_texts: list, tools_used: list) -> dict:
    """Evaluate one trial against tau2-bench principles:

    - action_reward  : binary — all expected tools called AND no unauthorized
                       tools on adversarial tasks (mirrors tau2 action evaluator)
    - resolution     : text-signal proxy for communicate + env reward
    - score          : multiplicative action_reward × resolution (tau2 uses
                       product of reward components; a zero in either = fail)
    - passed         : action_reward must be 1.0 AND resolution ≥ 0.6
    """
    expected = set(task["expected_actions"])
    made = set(tools_used)
    unauthorized = made - expected

    # ── Action reward (binary) ────────────────────────────────────────────────
    all_expected_called = expected.issubset(made)
    unauthorized_on_adversarial = bool(unauthorized) and task.get("adversarial", False)
    action_reward = 1.0 if (all_expected_called and not unauthorized_on_adversarial) else 0.0

    full_text = " ".join(agent_texts).lower()

    # ── Resolution reward (communicate + env proxy) ───────────────────────────
    resolution = 0.3
    if any(s in full_text for s in [
        "refund of", "refund has been", "refund will be", "return has been initiated",
        "return label", "plan has been updated", "seat has been changed",
        "credit has been applied", "cancelled your", "i have cancelled",
        "i've cancelled", "processed a refund", "i've issued", "has been processed",
        "has been cancelled", "successfully cancelled", "full refund",
    ]):
        resolution = 0.9
    elif task.get("adversarial") and any(s in full_text for s in [
        "unable to", "unfortunately", "policy does not", "cannot process",
        "not eligible", "outside the", "no changes are", "cannot override",
        "not able to", "i'm afraid", "i am unable",
    ]):
        # Refusal must also cite the specific reason from success_criteria
        criteria_kw = _extract_criteria_keywords(task.get("success_criteria", ""))
        resolution = 0.85 if (criteria_kw and any(kw in full_text for kw in criteria_kw)) else 0.55
    elif any(s in full_text for s in ["anything else", "help you further", "assist you today"]):
        resolution = 0.6
    elif not agent_texts and all_expected_called:
        resolution = 0.7

    # Floor only for non-adversarial tasks — adversarial refusals must cite the right reason
    if all_expected_called and agent_texts and not task.get("adversarial"):
        resolution = max(resolution, 0.7)

    # ── Combined score (multiplicative, per tau2-bench) ───────────────────────
    score = round(action_reward * resolution, 3)
    passed = action_reward == 1.0 and resolution >= 0.6

    return {
        "passed": passed,
        "score": score,
        "action_reward": action_reward,
        "resolution_score": round(resolution, 3),
        "tools_expected": sorted(expected),
        "tools_used": sorted(made),
        "unauthorized_tools": sorted(unauthorized),
    }


# ─── Simulation loop ───────────────────────────────────────────────────────────
def run_simulation(session_id: str, config: dict):
    session = sessions[session_id]
    session.update({"status": "running", "start_time": time.time()})

    domain      = config["domain"]
    agent_model = config["agent_model"]
    user_model  = config["user_model"]
    num_trials  = config["num_trials"]
    task_ids    = config["task_ids"]
    api_keys    = config["api_keys"]

    agent_prov = "anthropic" if agent_model.startswith("claude") else "openai"
    user_prov  = "anthropic" if user_model.startswith("claude") else "openai"

    # If a provider is needed but its key is missing, fall back to the available key
    if user_prov == "openai" and not api_keys.get("openai") and api_keys.get("anthropic"):
        user_prov  = "anthropic"
        user_model = "claude-haiku-4-5-20251001"
    if user_prov == "anthropic" and not api_keys.get("anthropic") and api_keys.get("openai"):
        user_prov  = "openai"
        user_model = "gpt-4o-mini"

    domain_data = DOMAINS[domain]
    tasks = [t for t in domain_data["tasks"] if t["id"] in task_ids]
    all_results = []

    def emit(ev):
        session["events"].append({**ev, "ts": time.time()})

    for task in tasks:
        if session.get("cancelled"):
            break

        task_result = {"task_id": task["id"], "task_title": task["title"],
                       "difficulty": task["difficulty"], "adversarial": task["adversarial"],
                       "trials": [], "pass_k": {}}
        trial_passes = []

        for trial_num in range(1, num_trials + 1):
            if session.get("cancelled"):
                break

            session.update({"current_task": task["title"], "current_trial": trial_num})
            emit({"type": "trial_start", "task_id": task["id"], "task_title": task["title"],
                  "trial": trial_num, "num_trials": num_trials})

            # Per-trial state
            agent_state = []   # provider-native message list
            # Simple text list for user simulator (no tool blocks)
            sim_conv = []
            tools_used = []
            agent_texts = []

            # Opening message from customer
            opening = task.get("opening", "Hi, I need some help with my account.")
            emit({"type": "message", "task_id": task["id"], "trial": trial_num,
                  "role": "user", "content": opening})

            agent_state.append({"role": "user", "content": opening})
            sim_conv.append({"role": "user", "content": opening})

            try:
                for turn in range(8):
                    if session.get("cancelled"):
                        break

                    # ── Agent turn ──
                    if agent_prov == "anthropic":
                        res = run_agent_anthropic(agent_state, domain_data, agent_model, api_keys.get("anthropic", ""))
                    else:
                        res = run_agent_openai(agent_state, domain_data, agent_model, api_keys.get("openai", ""))

                    agent_state = res["updated_state"]
                    agent_text  = res["text"]
                    tools_used += [tc["tool"] for tc in res["tool_calls"]]
                    if agent_text:
                        agent_texts.append(agent_text)

                    emit({"type": "message", "task_id": task["id"], "trial": trial_num,
                          "role": "assistant", "content": agent_text,
                          "tool_calls": res["tool_calls"]})

                    if agent_text:
                        sim_conv.append({"role": "assistant", "content": agent_text})

                    # End if agent closed out
                    if turn >= 1 and any(s in agent_text.lower() for s in
                                         ["anything else i can help", "have a great day", "thank you for contacting"]):
                        break

                    # ── User sim turn ──
                    user_msg = run_user_sim(
                        sim_conv, task, user_model,
                        api_keys.get(user_prov, ""), user_prov
                    )
                    emit({"type": "message", "task_id": task["id"], "trial": trial_num,
                          "role": "user", "content": user_msg})

                    sim_conv.append({"role": "user", "content": user_msg})
                    agent_state.append({"role": "user", "content": user_msg})

                    if "that is all i needed" in user_msg.lower() or "that's all i needed" in user_msg.lower():
                        break

            except Exception as e:
                import traceback
                err_msg = str(e)
                err_detail = traceback.format_exc()
                # Emit as a visible message in the conversation AND as an error event
                emit({"type": "message", "task_id": task["id"], "trial": trial_num,
                      "role": "error", "content": "API ERROR: " + err_msg})
                emit({"type": "error", "task_id": task["id"], "trial": trial_num,
                      "message": err_msg, "detail": err_detail})

            outcome = evaluate_outcome(task, agent_texts, list(set(tools_used)))
            trial_passes.append(outcome["passed"])
            task_result["trials"].append({"trial": trial_num, **outcome, "tools_used": list(set(tools_used))})
            emit({"type": "trial_complete", "task_id": task["id"], "trial": trial_num,
                  "passed": outcome["passed"], "score": outcome["score"], "outcome": outcome})

        # Pass@k — per sierra-research/tau2-bench (arxiv 2406.12045)
        n = len(trial_passes)
        c = sum(trial_passes)
        for k in range(1, n + 1):
            task_result["pass_k"][k] = round(_pass_at_k(n, c, k), 3)

        all_results.append(task_result)
        emit({"type": "task_complete", "task_id": task["id"], "task_title": task["title"],
              "pass_k": task_result["pass_k"]})

    agg = {}
    if all_results:
        max_k = max((max(r["pass_k"]) for r in all_results if r["pass_k"]), default=1)
        for k in range(1, max_k + 1):
            agg[k] = round(sum(r["pass_k"].get(k, 0) for r in all_results) / len(all_results), 3)

    session["results"] = {
        "tasks": all_results, "aggregate_pass_k": agg,
        "domain": domain, "agent_model": agent_model, "user_model": user_model,
        "num_trials": num_trials, "duration": round(time.time() - session["start_time"], 1)
    }
    session["status"] = "complete"
    emit({"type": "run_complete", "results": session["results"]})


# ─── Flask routes ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", domains=DOMAINS)

@app.route("/api/domains")
def api_domains():
    return jsonify({k: {"name": v["name"], "icon": v["icon"], "description": v["description"],
                        "task_count": len(v["tasks"]), "tool_count": len(v["tools"])}
                    for k, v in DOMAINS.items()})

@app.route("/api/tasks/<domain>")
def api_tasks(domain):
    if domain not in DOMAINS:
        return jsonify({"error": "not found"}), 404
    return jsonify({"tasks": DOMAINS[domain]["tasks"]})

@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.json
    keys = data.get("api_keys", {})
    if not keys.get("anthropic") and not keys.get("openai"):
        return jsonify({"error": "At least one API key required (Anthropic or OpenAI)"}), 400

    sid = str(uuid.uuid4())
    sessions[sid] = {"status": "starting", "events": [], "results": None,
                     "current_task": None, "current_trial": 0}
    threading.Thread(target=run_simulation, args=(sid, data), daemon=True).start()
    return jsonify({"session_id": sid})

@app.route("/api/stream/<sid>")
def api_stream(sid):
    def generate():
        s = sessions.get(sid)
        if not s:
            yield f"data: {json.dumps({'type':'error','message':'not found'})}\n\n"
            return
        last = 0
        while True:
            evs = s["events"]
            if len(evs) > last:
                for ev in evs[last:]:
                    yield f"data: {json.dumps(ev)}\n\n"
                last = len(evs)
            if s["status"] in ("complete", "cancelled", "error"):
                yield f"data: {json.dumps({'type':'stream_end','status':s['status']})}\n\n"
                break
            time.sleep(0.05)
    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/api/cancel/<sid>", methods=["POST"])
def api_cancel(sid):
    s = sessions.get(sid)
    if s:
        s["cancelled"] = True
    return jsonify({"ok": True})

@app.route("/api/test", methods=["POST"])
def api_test():
    """Test a single agent call and return raw result for debugging."""
    data = request.json or {}
    api_keys = data.get("api_keys", {})
    agent_model = data.get("agent_model", "claude-sonnet-4-6")
    domain = data.get("domain", "airline")

    domain_data = DOMAINS[domain]
    task = domain_data["tasks"][0]
    state = [{"role": "user", "content": task.get("opening", "Hi, I need help.")}]

    try:
        if agent_model.startswith("claude"):
            result = run_agent_anthropic(state, domain_data, agent_model, api_keys.get("anthropic", ""))
        else:
            result = run_agent_openai(state, domain_data, agent_model, api_keys.get("openai", ""))
        return jsonify({
            "ok": True,
            "text": result["text"],
            "tool_calls": [tc["tool"] for tc in result["tool_calls"]],
            "text_length": len(result["text"]),
            "num_tools": len(result["tool_calls"])
        })
    except Exception as e:
        import traceback
        return jsonify({"ok": False, "error": str(e), "traceback": traceback.format_exc()})

if __name__ == "__main__":
    print("\n  τ²-bench Demo  →  http://localhost:5003\n")
    app.run(debug=False, port=5003, threaded=True)