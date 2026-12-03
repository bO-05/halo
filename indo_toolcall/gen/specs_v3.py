"""v3 targeted specs: (a) relative date offsets across month ends / Feb, (b) courier canonical enum names,
(c) abstain near tool domains, (d) unit conversion, (e) call the tool when one exists for simple arithmetic/lookups.
Same TRAIN anchors; only TRAIN tools (+ v3 train-only tools). Gold computed by code."""
import random, sys, os, datetime as dt, calendar
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "idkit"))
from rules import *
import tools as TL
import specs as SP
from specs import call, TASKS, CITIES as _C, DOCTOR, NIGHTS, PAX

def month_end_anchor(r):
    """Anchor in train ranges, biased to the last 9 days of a month or to February (2025/2026 non-leap, 2028 leap)."""
    while True:
        lo, hi = r.choice(SP.TRAIN_ANCHORS); a = sample_anchor(r, lo, hi)
        last = calendar.monthrange(a.year, a.month)[1]
        if r.random() < .35:  # February focus
            y = r.choice([2025, 2026, 2028]); m = 2; last = calendar.monthrange(y, 2)[1]
            a = dt.date(y, m, r.randint(max(1, last - 9), last))
            if any(dt.date.fromisoformat(l) <= a <= dt.date.fromisoformat(h) for l, h in SP.TRAIN_ANCHORS): return a
            continue
        d = r.randint(max(1, last - 8), last)
        return a.replace(day=d)

def offset_date(r, a, L):
    k = r.choice(["week", "week", "week2", "ndays", "ndays", "tomorrow", "dayafter"])
    if k == "week":
        return (r.choice(["seminggu lagi", "satu minggu lagi", "7 hari lagi", "tujuh hari lagi"]) if L == "id" else r.choice(["in a week", "in 7 days", "a week from today"])), a + dt.timedelta(7), "date:week"
    if k == "week2":
        return (r.choice(["dua minggu lagi", "2 minggu lagi", "14 hari lagi"]) if L == "id" else r.choice(["in two weeks", "in 14 days"])), a + dt.timedelta(14), "date:week2"
    if k == "tomorrow": return ("besok" if L == "id" else "tomorrow"), a + dt.timedelta(1), "date:tomorrow"
    if k == "dayafter": return ("lusa" if L == "id" else "the day after tomorrow"), a + dt.timedelta(2), "date:dayafter"
    n = r.randint(3, 20)
    if L == "id": p = f"{r.choice([str(n), ID_NUM[n] if n < 12 else str(n)])} hari lagi"
    else: p = f"in {r.choice([str(n), EN_NUM[n] if n < 13 else str(n)])} days"
    return p, a + dt.timedelta(n), "date:ndays"

def d_reminder(r, a, L):
    dp, d, dk = offset_date(r, a, L); tp, tg, tk = sample_time(r, L); task = r.choice(TASKS[L])
    return (f"reminder on {dp} at {tp} about: {task}", [dp, tp, task], [call("create_reminder", {"title": task, "date": d.isoformat(), "time": tg}, {"date": d.isoformat(), "time": tg})], [dk, "time:" + tk, "v3:date"])
def d_weather(r, a, L):
    c = r.choice(CITIES); dp, d, dk = offset_date(r, a, L)
    return (f"weather forecast for {c} on {dp}", [c, dp], [call("get_weather", {"city": c, "date": d.isoformat()}, {"city": "~" + c.lower(), "date": d.isoformat()})], [dk, "v3:date"])
def d_flight(r, a, L):
    c1, c2 = r.sample(CITIES, 2); dp, d, dk = offset_date(r, a, L); pw, pv = r.choice(PAX[L])
    return (f"book a flight from {c1} to {c2} on {dp}, passengers: {pw}", [c1, c2, dp, pw], [call("book_flight", {"origin": c1, "destination": c2, "date": d.isoformat(), "passengers": pv}, {"origin": "~" + c1.lower(), "destination": "~" + c2.lower(), "date": d.isoformat(), "passengers": pv})], [dk, "v3:date"])
def d_hotel(r, a, L):
    c = r.choice(CITIES); dp, d, dk = offset_date(r, a, L); nw, nv = r.choice(NIGHTS[L]); pw, pv = r.choice(PAX[L])
    return (f"book a hotel in {c}, check-in {dp}, for {nw}, guests: {pw}", [c, dp, nw, pw], [call("book_hotel", {"city": c, "check_in": d.isoformat(), "nights": nv, "guests": pv}, {"city": "~" + c.lower(), "check_in": d.isoformat(), "nights": nv, "guests": pv})], [dk, "v3:date"])
def d_doctor(r, a, L):
    dw, ds = r.choice(DOCTOR[L]); dp, d, dk = offset_date(r, a, L); tp, tg, tk = sample_time(r, L)
    return (f"book an appointment with a {dw} on {dp} at {tp}", [dw, dp, tp], [call("book_doctor", {"specialty": dw, "date": d.isoformat(), "time": tg}, {"specialty": ds, "date": d.isoformat(), "time": tg})], [dk, "v3:date"])
DATE_GENS = [d_reminder, d_reminder, d_weather, d_weather, d_flight, d_hotel, d_doctor]

# (b) couriers: surface form -> canonical enum
COURIER_SURF = {"JNE": ["JNE", "jne", "JNE REG", "jne yes"], "J&T": ["J&T", "JNT", "jnt", "J&T Express", "jnt express", "JT"],
                "SiCepat": ["SiCepat", "sicepat", "si cepat", "Sicepat"], "AnterAja": ["AnterAja", "anteraja", "anter aja"],
                "Ninja Xpress": ["Ninja Xpress", "ninja", "ninja xpress"], "POS Indonesia": ["Pos Indonesia", "pos indo", "kantor pos"],
                "ID Express": ["ID Express", "idexpress", "IDE"], "Lion Parcel": ["Lion Parcel", "lion parcel"]}
WEIGHTS = {"id": [("1 kg", 1), ("2 kg", 2), ("setengah kilo", 0.5), ("1,5 kg", 1.5), ("3 kilo", 3), ("500 gram", 0.5), ("dua kilo", 2), ("5 kg", 5)],
           "en": [("1 kg", 1), ("2 kg", 2), ("half a kilo", 0.5), ("1.5 kg", 1.5), ("3 kg", 3), ("500 grams", 0.5)]}
def c_pickup(r, a, L):
    canon = r.choice(list(COURIER_SURF)); sf = r.choice(COURIER_SURF[canon]); wp, wv = r.choice(WEIGHTS[L])
    dp, dg, dk = sample_date(r, a, L, kinds=["today", "tomorrow", "dayafter", "this_wd", "next_wd"])
    return (f"schedule a {sf} courier pickup for a parcel of {wp} on {dp} (write the courier name exactly as '{sf}')", [sf, wp, dp],
            [call("request_courier_pickup", {"courier": canon, "pickup_date": dg, "weight_kg": wv}, {"courier": canon, "pickup_date": dg, "weight_kg": wv})], ["courier:" + canon, "date:" + dk, "v3:courier"])
def c_cost(r, a, L):
    canon = r.choice(list(COURIER_SURF)); sf = r.choice(COURIER_SURF[canon]); wp, wv = r.choice(WEIGHTS[L]); c1, c2 = r.sample(CITIES, 2)
    return (f"check the {sf} shipping cost for {wp} from {c1} to {c2} (write the courier name exactly as '{sf}')", [sf, wp, c1, c2],
            [call("check_shipping_cost", {"courier": canon, "origin_city": c1, "destination_city": c2, "weight_kg": wv}, {"courier": canon, "origin_city": "~" + c1.lower(), "destination_city": "~" + c2.lower(), "weight_kg": wv})], ["courier:" + canon, "v3:courier"])

# (d) units: surface -> canonical symbol (the label); spec accepts symbol or full name
UNITS = [("km", ["km", "kilometer", "kilometers"], "~km|kilomet"), ("mi", ["miles", "mil", "mile"], "~mi|mile"),
         ("kg", ["kg", "kilogram"], "~kg|kilogr"), ("lb", ["pounds", "lbs", "pon"], "~lb|pound"),
         ("C", ["Celsius", "derajat Celsius", "°C"], "~c|celsius"), ("F", ["Fahrenheit", "°F"], "~f|fahrenheit"),
         ("l", ["liter", "liters", "litres"], "~l|liter|litre"), ("gal", ["gallons", "galon"], "~gal"),
         ("cm", ["cm", "sentimeter", "centimeters"], "~cm|centim|sentim"), ("in", ["inci", "inch", "inches"], "~in|inch|inci"),
         ("m", ["meter", "meters"], "~m|meter|metre"), ("ft", ["feet", "kaki", "ft"], "~ft|feet|foot")]
PAIRS = [("km", "mi"), ("mi", "km"), ("kg", "lb"), ("lb", "kg"), ("C", "F"), ("F", "C"), ("l", "gal"), ("gal", "l"), ("cm", "in"), ("in", "cm"), ("m", "ft"), ("ft", "m")]
def u_convert(r, a, L):
    s, t = r.choice(PAIRS); U = {u[0]: u for u in UNITS}
    v = r.choice([3.5, 12, 42, 100, 2.5, 75, 30, 180, 5, 60, 0.5, 250]); vs = (f"{v:g}".replace(".", ",") if L == "id" else f"{v:g}")
    sw, tw = r.choice(U[s][1]), r.choice(U[t][1])
    return (f"convert {vs} {sw} to {tw}", [f"{vs} {sw}", tw], [call("convert_measurement", {"quantity": v, "source_unit": s, "target_unit": t}, {"quantity": v, "source_unit": U[s][2], "target_unit": U[t][2]})], ["v3:units"])

# (e) when a matching tool exists, call it (even for simple arithmetic / lookups)
def e_calc(r, a, L):
    p1, v1, k1 = sample_amount(r, L, big=r.random() < .5); p2, v2, k2 = sample_amount(r, L, big=False)
    if v2 >= v1: v1, v2, p1, p2 = v2 + v1, v2, p1, p2
    kind = r.choice(["minus", "split", "pct"])
    if kind == "minus" or v2 >= v1:
        e = f"{v1} - {v2}"; intent = f"they had {p1} and spent {p2}; ask how much is left, using the calculator tool"; must = [p1, p2]
    elif kind == "split":
        n = r.choice([2, 3, 4, 5]); nw = {2: "berdua", 3: "bertiga", 4: "berempat", 5: "berlima"}[n] if L == "id" else f"{n} people"
        e = f"{v1} / {n}"; intent = f"split a bill of {p1} among {nw}; ask how much each pays (use the calculator tool)"; must = [p1, nw]
    else:
        pc = r.choice([10, 15, 20, 25, 30, 50]); ps = f"{pc}%"; e = f"{v1} * {pc} / 100"
        intent = f"ask how much a {ps} discount on {p1} is (use the calculator tool)"; must = [ps, p1]
    alts = [e, e.replace(" ", "")]
    return (intent, must, [call("calculate", {"expression": e}, {"expression": alts})], ["v3:tooluse", "calc:" + kind])
def e_rate(r, a, L):
    cw, cg = r.choice(CUR_ID if L == "id" else CUR_EN)
    return (f"ask today's exchange rate of {cw} against rupiah", [cw], [call("get_exchange_rate", {"base_currency": cg, "quote_currency": "IDR"}, {"base_currency": cg, "quote_currency": "IDR"})], ["v3:tooluse", "rate"])

# (c) abstain near tool domains (offered tools include the near-domain tool)
ABSTAIN = [("asks whether the US dollar exchange rate trend will go up or down next month (prediction / opinion; no tool can answer this)", ["get_exchange_rate", "convert_currency"]),
           ("asks for an opinion on whether now is a good time to buy US dollars or gold", ["get_exchange_rate", "convert_currency"]),
           ("asks why the rupiah weakened in the 1998 crisis (history question)", ["get_exchange_rate", "get_news"]),
           ("asks which e-wallet is better in general, GoPay or OVO (opinion)", ["topup_ewallet", "check_balance"]),
           ("asks which courier is usually the fastest in their opinion (general opinion, no specific shipment)", ["check_shipping_cost", "request_courier_pickup"]),
           ("asks whether the rainy season in Indonesia usually starts in October (general climate knowledge)", ["get_weather"]),
           ("asks for tips to save money on monthly electricity bills", ["pay_bill"]),
           ("asks what the price history of rice in Indonesia has been over the past years (no tool provides history)", ["search_products", "get_news"]),
           ("asks whether they should take a flight or a train to Bandung (advice)", ["book_flight", "book_ride"]),
           ("asks how a bank transfer between BCA and BRI works in general (no action requested)", ["transfer_money", "check_balance"]),
           ("asks what 1 kilometer is in meters, a fact they want explained (no conversion tool is offered)", []),
           ("asks to explain what the BPJS program is (no action)", ["pay_bill"])]
ABSTAIN_EN = [ABSTAIN[0], ABSTAIN[1], ABSTAIN[3], ABSTAIN[5], ABSTAIN[8]]

def tool_list(r, needed, exclude=()):
    k = r.randint(4, 9); others = [t for t in TL.TRAIN_TOOLS_V3 if t not in needed and t not in exclude]
    names = list(dict.fromkeys(needed)) + r.sample(others, max(0, k - len(set(needed)))); r.shuffle(names); return names

def sample_spec_v3(r, i):
    u = r.random(); reg = r.choice(["formal", "casual", "casual", "slang", "codemix", "codemix"])
    L = "en" if r.random() < .25 else "id"
    if L == "en": reg = "en"
    base = {"sid": i, "contact": None, "lang": L, "register": reg, "kind": "single"}
    if u < .36:
        a = month_end_anchor(r); intent, must, calls, tags = r.choice(DATE_GENS)(r, a, L)
    else:
        lo, hi = r.choice(SP.TRAIN_ANCHORS); a = sample_anchor(r, lo, hi)
        if u < .52: intent, must, calls, tags = r.choice([c_pickup, c_cost])(r, a, L)
        elif u < .62: intent, must, calls, tags = u_convert(r, a, L)
        elif u < .86:
            intent, must, calls, tags = (e_calc if r.random() < .75 else e_rate)(r, a, L); base["kind"] = "general" if L == "en" else "single"
        else:
            intent, near = r.choice(ABSTAIN if L == "id" else ABSTAIN_EN); base["kind"] = "notool"
            base.update(anchor=a.isoformat(), intent=intent, must=[], calls=[], tags=["notool", "v3:abstain_near"], tools=tool_list(r, near, exclude=("lookup_contact", "convert_measurement") if not near else ("lookup_contact",)))
            return base
    base.update(anchor=a.isoformat(), intent=intent, must=must, calls=calls, tags=tags, tools=tool_list(r, [c["tool"] for c in calls]))
    return base
