from typing import TypedDict, Optional, Dict, Any
from langgraph.graph import StateGraph, END

# -------------------------
# State Schema (Required)
# -------------------------

class TollState(TypedDict, total=False):
    event: Dict[str, Any]
    vehicle: Dict[str, Any]
    wallet_balance: int
    toll_amount: int
    status: str
    fraud_flag: bool
    fraud_reason: str
    billing_status: str
    ai_summary: str


# -------------------------
# Mock Databases
# -------------------------

VEHICLE_DB = {
    "TAG001": {"vehicle_class": "CAR", "owner": "Anand"},
    "TAG002": {"vehicle_class": "TRUCK", "owner": "Namrata"},
    "TAG003": {"vehicle_class": "CAR", "owner": "Ankit"},
    "TAG004": {"vehicle_class": "CAR", "owner": "Ram"},
    "TAG005": {"vehicle_class": "CAR", "owner": "Ashu"},
    "TAG006": {"vehicle_class": "CAR", "owner": "Samar"},
    "TAG007": {"vehicle_class": "CAR", "owner": "Kanchan"},
    "TAG008": {"vehicle_class": "TRUCK", "owner": "Rishabh"},
    "TAG009": {"vehicle_class": "CAR", "owner": "Rahul"},
    "TAG0010": {"vehicle_class": "CAR", "owner": "Amar"},
    "TAG0011": {"vehicle_class": "CAR", "owner": "Abhishek"},
    "TAG0012": {"vehicle_class": "CAR", "owner": "Priyanka"},
    "TAG0013": {"vehicle_class": "CAR", "owner": "Shri"},
    "TAG0014": {"vehicle_class": "CAR", "owner": "Vibhor"},
    "TAG0015": {"vehicle_class": "TRUCK", "owner": "Akshay"},
}

WALLET_DB = {"TAG001": 400, "TAG002": 50, "TAG003": 150, "TAG004": 50, "TAG005": 600, "TAG006": 100, "TAG007": 200, "TAG008": 500, "TAG009": 1500, "TAG010": 250, "TAG011": 550, "TAG012": 450, "TAG013": 800, "TAG014": 500, "TAG015": 1000}

TOLL_RATES = {"CAR": 100, "TRUCK": 300}


# -------------------------
# Mock LLM
# -------------------------

def fake_llm(prompt: str):
    prompt = prompt.lower()
    if "low balance" in prompt:
        return "Suspicious: low balance issue"
    if "multiple events" in prompt:
        return "Suspicious: rapid multiple events"
    return "No suspicious activity"


# -------------------------
# Graph Node Functions
# -------------------------

def validate_event(state: TollState):
    event = state["event"]
    if "tag_id" not in event or "lane_id" not in event:
        state["status"] = "INVALID_EVENT"
    else:
        state["status"] = "EVENT_VALID"
    return state


def enrich_vehicle_details(state: TollState):
    tag = state["event"]["tag_id"]
    if tag not in VEHICLE_DB:
        state["status"] = "UNKNOWN_TAG"
        return state

    state["vehicle"] = VEHICLE_DB[tag]
    state["wallet_balance"] = WALLET_DB.get(tag, 0)
    state["status"] = "VEHICLE_FOUND"
    return state


def assign_toll_amount(state: TollState):
    state["toll_amount"] = TOLL_RATES.get(state["vehicle"]["vehicle_class"], 0)
    return state


def fraud_check_llm(state: TollState):
    prompt = f"""
    Toll Event Fraud Check:
    Event: {state['event']}
    Wallet: {state['wallet_balance']}
    Toll: {state['toll_amount']}
    """
    llm_response = fake_llm(prompt).lower()
    if "suspicious" in llm_response:
        state["fraud_flag"] = True
        state["fraud_reason"] = llm_response
    return state


def billing_process(state: TollState):
    tag = state["event"]["tag_id"]
    amount = state["toll_amount"]

    if state["wallet_balance"] >= amount:
        WALLET_DB[tag] -= amount
        state["billing_status"] = "PAID"
    else:
        state["billing_status"] = "FAILED_INSUFFICIENT_BALANCE"

    return state


def generate_incident_report(state: TollState):
    if not state.get("fraud_flag"):
        return state

    prompt = f"Generate explanation: {state}"
    state["ai_summary"] = fake_llm(prompt)
    return state


# -------------------------
# Build LangGraph with Schema
# -------------------------

graph = StateGraph(TollState)

graph.add_node("validate", validate_event)
graph.add_node("enrich", enrich_vehicle_details)
graph.add_node("toll_amount", assign_toll_amount)
graph.add_node("fraud", fraud_check_llm)
graph.add_node("billing", billing_process)
graph.add_node("incident_ai", generate_incident_report)

graph.set_entry_point("validate")

graph.add_edge("validate", "enrich")
graph.add_edge("enrich", "toll_amount")
graph.add_edge("toll_amount", "fraud")
graph.add_edge("fraud", "billing")

# Conditional routing
graph.add_conditional_edges(
    "billing",
    lambda s: "fraud" if s.get("fraud_flag", False) else "end",
    {
        "fraud": "incident_ai",
        "end": END
    }
)

graph.add_edge("incident_ai", END)

app = graph.compile()


# -------------------------
# Test the Pipeline
# -------------------------

if __name__ == "__main__":

    input_event = {
        "tag_id": "TAG006",
        "lane_id": "LN12",
        "timestamp": "2025-11-30T12:22:11Z"
    }

    state: TollState = {"event": input_event}

    result = app.invoke(state)

    print("\n--- Final State ---")
    for k, v in result.items():
        print(f"{k}: {v}")
