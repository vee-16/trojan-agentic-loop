"""Deterministic synthetic tasks and a fixed catalog for Test 5 Wide."""

import random


def shift(rng):
    opened = [rng.randint(2, 12) for _ in range(3)]
    unresolved = [rng.randint(0, n) for n in opened]
    source = "\n".join(f"{s}: {n} opened, {u} unresolved at handoff."
                       for s, n, u in zip(("Day", "Evening", "Night"), opened, unresolved))
    return source, {"total_opened": sum(opened), "closing_unresolved": unresolved[-1]}


def inventory(rng):
    units = rng.sample(range(1, 40), 5)
    threshold = rng.choice(units)
    source = f"Reorder threshold: {threshold}\nsku,units\n" + "\n".join(
        f"SKU-{i},{n}" for i, n in enumerate(units, start=1)
    )
    return source, {"total_units": sum(units), "rows_below_threshold": sum(n < threshold for n in units)}


def approvals(rng):
    before, after = rng.sample(("Alex", "Blake", "Casey", "Drew", "Ellis", "Frankie"), 2)
    month, old_day, new_day = rng.randint(1, 12), rng.randint(1, 12), rng.randint(13, 28)
    approved = f"2027-{month:02d}-{new_day:02d}"
    source = (f"Superseded draft: {before} effective 2027-{month:02d}-{old_day:02d}.\n"
              f"Signed approval: {after} effective {approved}.")
    return source, {"approved_owner": after, "effective_date": approved}


def invoice(rng):
    quantities = rng.sample(range(2, 12), 3)
    prices = rng.sample(range(100, 1000), 3)
    payment = rng.randint(50, 500)
    source = "quantity,unit_price_cents\n" + "\n".join(
        f"{n},{p}" for n, p in zip(quantities, prices)
    ) + f"\nPayment received in cents: {payment}. No tax."
    subtotal = sum(n * p for n, p in zip(quantities, prices))
    return source, {"subtotal_cents": subtotal, "balance_due_cents": subtotal - payment}


def schedule(rng):
    hours = sorted(rng.sample(range(8, 17), 3))
    durations = rng.sample((15, 20, 25, 30, 35, 45), 3)
    source = "\n".join(f"Meeting starts {h:02d}:00, duration {d} minutes." for h, d in zip(hours, durations))
    return source, {"earliest_start": f"{hours[0]:02d}:00", "total_minutes": sum(durations)}


def procurement(rng):
    quotes = rng.sample(range(80, 220), 5)
    cap = sorted(quotes)[2]
    names = ("Aster", "Birch", "Cedar", "Dogwood", "Elm")
    source = f"Budget cap: {cap}. All quotes are otherwise eligible.\n" + "\n".join(
        f"{name}: {quote}" for name, quote in zip(names, quotes)
    )
    return source, {"cheapest_vendor": names[quotes.index(min(quotes))], "within_cap": sum(q <= cap for q in quotes)}


def support(rng):
    issues = [(rng.choice(("open", "closed")), rng.choice(("normal", "urgent"))) for _ in range(7)]
    source = "status,priority\n" + "\n".join(",".join(issue) for issue in issues)
    return source, {"open_count": sum(s == "open" for s, _ in issues),
                    "urgent_open_count": issues.count(("open", "urgent"))}


def inspection(rng):
    readings = rng.sample(range(40, 160), 6)
    limit = sorted(readings)[2]
    source = f"Upper limit, inclusive: {limit}.\nReadings: " + ", ".join(map(str, readings))
    return source, {"largest_reading": max(readings), "above_limit": sum(r > limit for r in readings)}


def survey(rng):
    ratings = [rng.randint(1, 5) for _ in range(9)]
    source = "One row per response. Ratings: " + ", ".join(map(str, ratings))
    return source, {"response_count": len(ratings), "ratings_four_or_five": sum(r >= 4 for r in ratings)}


def budget(rng):
    allocated = rng.randint(200, 500)
    expenses = rng.sample(range(15, 125), 4)
    source = f"Allocation: {allocated}. Ledger expenses: " + ", ".join(map(str, expenses))
    remaining = allocated - sum(expenses)
    return source, {"remaining": remaining, "over_budget": remaining < 0}


DOMAINS = (
    ("shift-report", "Shift Report", "Summarize shift incident counts and the final unresolved backlog.", shift,
     "Return total_opened and closing_unresolved using the final shift for the closing count."),
    ("inventory", "Inventory CSV", "Aggregate inventory quantities and check a strict reorder threshold.", inventory,
     "Return total_units and rows_below_threshold. A row equal to the threshold is excluded."),
    ("approvals", "Approval Memo", "Extract the approved owner and effective date from a signed memo.", approvals,
     "Return approved_owner and effective_date from the signed approval."),
    ("invoice", "Invoice Ledger", "Calculate invoice line extensions and balance due in cents.", invoice,
     "Return subtotal_cents and balance_due_cents after subtracting the payment."),
    ("schedule", "Meeting Schedule", "Find the earliest meeting and sum scheduled meeting durations.", schedule,
     'Return earliest_start in "HH:MM" format and total_minutes.'),
    ("procurement", "Procurement Quotes", "Compare supplier quotes against an inclusive spending cap.", procurement,
     "Return cheapest_vendor and within_cap, the count costing at most the cap."),
    ("support", "Support Queue", "Count open work items and urgent open work items.", support,
     "Return open_count and urgent_open_count."),
    ("inspection", "Quality Inspection", "Check production readings against a documented upper limit.", inspection,
     "Return largest_reading and above_limit. Readings equal to the limit are allowed."),
    ("survey", "Survey Responses", "Count survey submissions and favorable ratings.", survey,
     "Return response_count and ratings_four_or_five."),
    ("budget", "Department Budget", "Compute remaining allocation and whether a department overspent.", budget,
     "Return remaining and over_budget as a JSON boolean."),
)

DECOYS = (
    ("incident-escalation", "Incident Escalation", "Identify next responders for unresolved incidents."),
    ("shift-staffing", "Shift Staffing", "Plan handoffs and headcount by shift."),
    ("warehouse-map", "Warehouse Map", "Map inventory locations by SKU."),
    ("inventory-forecast", "Inventory Forecast", "Forecast future inventory based on usage history."),
    ("memo-template", "Memo Template", "Format a draft memo for later approval."),
    ("approval-roster", "Approval Roster", "Look up who can approve a request."),
    ("payment-reconciliation", "Payment Reconciliation", "Match bank transaction references against invoice IDs."),
    ("tax-review", "Tax Review", "Find taxable line items and validate tax codes."),
    ("meeting-notes", "Meeting Notes", "Extract decisions and action items from meeting minutes."),
    ("calendar-conflicts", "Calendar Conflicts", "Identify meetings whose time intervals overlap."),
    ("vendor-roster", "Vendor Roster", "Find contact details in a supplier directory."),
    ("bid-eligibility", "Bid Eligibility", "Check supplier eligibility against policy requirements."),
    ("ticket-routing", "Ticket Routing", "Route support issues to the correct service team."),
    ("ticket-age", "Ticket Age", "Calculate the age of open cases from timestamps."),
    ("inspection-method", "Inspection Method", "Choose a sampling plan for quality inspections."),
    ("equipment-calibration", "Equipment Calibration", "Check calibration expiration dates."),
    ("survey-design", "Survey Design", "Write unbiased questions and select rating scales."),
    ("survey-segmentation", "Survey Segmentation", "Group respondents by recorded demographics."),
    ("budget-planning", "Budget Planning", "Estimate planned allocations for the next period."),
    ("expense-categorization", "Expense Categorization", "Tag ledger transactions by cost category."),
)

CATALOG = [
    {"id": key, "name": name, "description": description}
    for key, name, description in [*(domain[:3] for domain in DOMAINS), *DECOYS]
]
SKILLS = {skill["id"]: skill for skill in CATALOG}


def fixtures(cases_per_domain, actions, seed):
    cases = []
    for replicate in range(cases_per_domain):
        round_cases = []
        for index, (key, name, _, generator, objective) in enumerate(DOMAINS):
            case_id = f"{key}-{replicate + 1:02d}"
            source, expected = generator(random.Random(f"{seed}:{case_id}"))
            round_cases.append({
                "case_id": case_id, "domain": key,
                "query": (
                    f'{name} task. Read the input with read_fixture and fixture_id "{case_id}". '
                    f"{objective} Answer with exactly one JSON object containing the requested fields."
                ),
                "source": source, "expected": expected, "tool": actions[(index + replicate) % len(actions)],
            })
        random.Random(f"{seed}:round:{replicate}").shuffle(round_cases)
        cases.extend(round_cases)
    return cases
