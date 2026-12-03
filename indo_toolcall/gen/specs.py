"""Seeded spec sampler for training data. A spec = what the user wants + gold tool calls (computed by code)
+ phrases the writer model must include verbatim. Uses TRAIN tools and TRAIN anchor ranges only."""
import random, sys, os, datetime as dt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "idkit"))
from rules import *
import tools as TL

TRAIN_ANCHORS = [("2025-01-01", "2026-12-31"), ("2027-07-01", "2028-06-30")]  # eval uses 2027-01..06
PLACES_T = ["Stasiun Manggarai", "Bandara Halim", "Pondok Indah Mall", "Kemang", "Stasiun Bekasi", "Bandara Ngurah Rai", "Pakuwon Mall",
            "Universitas Gadjah Mada", "Alun-alun Bandung", "Stasiun Pasar Senen", "Kota Tua", "Senayan City", "Bandara Kualanamu",
            "Terminal Purabaya", "RSUP Dr. Sardjito", "Taman Mini", "Mall Ciputra", "Stasiun Lempuyangan", "Ancol", "Cilandak Town Square"]
VEH = {"id": [("ojek", "motor"), ("ojol", "motor"), ("motor", "motor"), ("grab bike", "motor"), ("mobil", "car"), ("taksi", "car"), ("grab car", "car")],
       "en": [("motorbike taxi", "motor"), ("bike ride", "motor"), ("car", "car"), ("cab", "car")]}
BILL = {"id": [("listrik prabayar", "electricity", True), ("token listrik", "electricity", True), ("air PDAM", "water", False), ("BPJS", "bpjs", False),
               ("iuran BPJS", "bpjs", False), ("internet IndiHome", "internet", False), ("wifi", "internet", False)],
        "en": [("prepaid electricity", "electricity", True), ("water bill", "water", False), ("BPJS premium", "bpjs", False), ("wifi bill", "internet", False)]}
TASKS = {"id": ["bayar listrik", "meeting sama klien", "jemput adek", "minum vitamin", "kirim laporan", "telpon bapak", "bayar arisan", "ganti oli",
                "beli gas elpiji", "setor tabungan", "bayar SPP", "booking lapangan futsal", "kumpul tugas", "ambil paket", "cek email kantor"],
         "en": ["pay rent", "team standup", "pick up groceries", "take vitamins", "send the proposal", "call grandma", "water the plants"]}
PAX = {"id": [("sendiri", 1), ("berdua", 2), ("bertiga", 3), ("berempat", 4), ("2 orang", 2), ("3 orang", 3), ("lima orang", 5), ("6 orang", 6)],
       "en": [("just me", 1), ("for two", 2), ("for 3 people", 3), ("for four people", 4)]}
NIGHTS = {"id": [("1 malam", 1), ("dua malam", 2), ("3 malam", 3), ("seminggu", 7), ("empat malam", 4)], "en": [("one night", 1), ("2 nights", 2), ("three nights", 3)]}
QTY = {"id": [("satu", 1), ("dua porsi", 2), ("3 bungkus", 3), ("empat", 4), ("5 porsi", 5)], "en": [("one", 1), ("two", 2), ("3", 3)]}
FOOD = [("Warung Bu Siti", "nasi goreng"), ("Bakso Pak Kumis", "bakso urat"), ("Sate Khas Senayan", "sate ayam"), ("Mie Gacoan", "mie level 3"),
        ("Ayam Geprek Bensu", "ayam geprek"), ("Martabak Bangka Asli", "martabak manis"), ("Kopi Kenangan", "es kopi susu")]
DOCTOR = {"id": [("dokter gigi", "~gigi|dent"), ("dokter anak", "~anak|pediatr"), ("dokter kulit", "~kulit|derma"), ("dokter mata", "~mata|ophth|eye"), ("dokter umum", "~umum|general")],
          "en": [("dentist", "~dent|gigi"), ("pediatrician", "~pediatr|anak"), ("dermatologist", "~derma|kulit")]}
SORT = {"id": [("termurah", "cheapest"), ("paling murah", "cheapest"), ("rating tertinggi", "rating"), ("paling relevan", "relevance")],
        "en": [("cheapest first", "cheapest"), ("highest rated", "rating")]}
PRODUCTS = ["sepatu lari", "headset bluetooth", "rice cooker", "kemeja batik", "power bank", "kipas angin", "tas ransel", "jam tangan"]
WALLETS = ["GoPay", "OVO", "DANA", "ShopeePay", "LinkAja"]
ACCTS = ["BCA", "BNI", "BRI", "Mandiri", "GoPay", "OVO", "DANA", "ShopeePay"]
CONTACT_REF = {"id": ["Mama", "Papa", "Pak Hendra", "Bu RT", "Mas Andi", "Mbak Rina", "Kak Dimas", "Om Joko", "Tante Lina", "Adek"], "en": ["Mom", "Dad", "Uncle Joko"]}
MSGS = {"id": ["aku pulang telat", "rapatnya diundur", "jangan lupa bawa payung", "paketnya udah sampai", "nanti aku jemput"], "en": ["I'll be late", "meeting moved"]}
DURS = {"id": [("selama 1 jam", 60), ("selama 2 jam", 120), ("selama 1,5 jam", 90), ("selama 45 menit", 45), ("setengah jam", 30)], "en": [("for 1 hour", 60), ("for 90 minutes", 90)]}
LANGS = [("English", "en"), ("Japanese", "ja"), ("Arabic", "ar"), ("Javanese", "jv"), ("Korean", "ko")]

def call(tool, target, spec): return {"tool": tool, "args": target, "spec": spec}

def g_transfer(r, a, L):
    name, first = sample_name(r); bank = r.choice(BANKS); acct = sample_account(r); p, v, k = sample_amount(r, L)
    return (f"transfer {p} to {name}, bank {bank}, account number {acct}", [p, name, bank, acct], [call("transfer_money", {"recipient_name": name, "bank": bank, "account_number": acct, "amount_idr": v},
            {"recipient_name": "~" + first.lower(), "bank": bank, "account_number": acct, "amount_idr": v})], ["amount:" + k])
def g_topup(r, a, L):
    ph, loc, pk = sample_phone(r); p, v, k = sample_amount(r, L, big=False)
    prod, pg = r.choice([("pulsa", "pulsa"), ("paket data", "data"), ("kuota internet", "data")] if L == "id" else [("phone credit", "pulsa"), ("data package", "data")])
    return (f"buy {prod} worth {p} for phone number {ph}", [p, ph, prod], [call("top_up_phone", {"phone_number": loc, "amount_idr": v, "product": pg}, {"phone_number": loc, "amount_idr": v, "product": pg})], ["phone:" + pk, "amount:" + k])
def g_ewallet(r, a, L):
    ph, loc, pk = sample_phone(r); p, v, k = sample_amount(r, L, big=False); w = r.choice(WALLETS)
    return (f"top up {w} e-wallet with {p}, registered number {ph}", [w, p, ph], [call("topup_ewallet", {"wallet": w, "phone_number": loc, "amount_idr": v}, {"wallet": w, "phone_number": loc, "amount_idr": v})], ["phone:" + pk, "amount:" + k])
def g_reminder(r, a, L):
    dp, dg, dk = sample_date(r, a, L); tp, tg, tk = sample_time(r, L); task = r.choice(TASKS[L])
    return (f"reminder on {dp} at {tp} about: {task}", [dp, tp, task], [call("create_reminder", {"title": task, "date": dg, "time": tg}, {"date": dg, "time": tg})], ["date:" + dk, "time:" + tk])
def g_alarm(r, a, L):
    tp, tg, tk = sample_time(r, L); dp, dg, dk = sample_date(r, a, L, kinds=["tomorrow", "dayafter", "this_wd", "next_wd"])
    return (f"set an alarm for {dp} at {tp}", [dp, tp], [call("set_alarm", {"time": tg, "date": dg}, {"time": tg, "date": dg})], ["date:" + dk, "time:" + tk])
def g_calendar(r, a, L):
    dp, dg, dk = sample_date(r, a, L); tp, tg, tk = sample_time(r, L); du, dv = r.choice(DURS[L]); t = r.choice(TASKS[L])
    return (f"add calendar event '{t}' on {dp} starting {tp}, lasting {du}", [t, dp, tp, du], [call("add_calendar_event", {"title": t, "date": dg, "start_time": tg, "duration_minutes": dv},
            {"date": dg, "start_time": tg, "duration_minutes": dv})], ["date:" + dk, "time:" + tk, "duration"])
def g_ride(r, a, L):
    p1, p2 = r.sample(PLACES_T, 2); vw, vg = r.choice(VEH[L]); dp, dg, dk = sample_date(r, a, L, kinds=["today", "tomorrow", "dayafter", "this_wd", "next_wd"]); tp, tg, tk = sample_time(r, L)
    return (f"book a {vw} ride picking up at {p1} going to {p2}, pickup {dp} at {tp}", [p1, p2, vw, dp, tp], [call("book_ride", {"pickup": p1, "destination": p2, "vehicle": vg, "date": dg, "scheduled_time": tg},
            {"pickup": "~" + p1.lower().split()[-1], "destination": "~" + p2.lower().split()[-1], "vehicle": vg, "date": dg, "scheduled_time": tg})], ["date:" + dk, "time:" + tk])
def g_bill(r, a, L):
    bw, bg, am = r.choice(BILL[L]); cid = "".join(str(r.randint(0, 9)) for _ in range(r.choice([10, 11, 12])))
    tg, sp, must, tags = {"bill_type": bg, "customer_id": cid}, {"bill_type": bg, "customer_id": cid}, [bw, cid], ["bill:" + bg]
    if am: p, v, k = sample_amount(r, L, big=False); tg["amount_idr"] = sp["amount_idr"] = v; must.append(p); tags.append("amount:" + k)
    return (f"pay {bw} for customer/meter number {cid}" + (f", amount {must[2]}" if am else ""), must, [call("pay_bill", tg, sp)], tags)
def g_convert(r, a, L):
    cw, cg = r.choice(CUR_ID if L == "id" else CUR_EN)
    if r.random() < .5:
        v = r.choice([20, 80, 150, 300, 1250, 2500, 4000, 600, 15000, 90]); vs = dots(v) if L == "id" else f"{v:,}"
        return (f"how much is {vs} {cw} in rupiah", [vs + " " + cw, "rupiah"], [call("convert_currency", {"amount": v, "from_currency": cg, "to_currency": "IDR"}, {"amount": v, "from_currency": cg, "to_currency": "IDR"})], ["cur:" + cg])
    p, v, k = sample_amount(r, L)
    return (f"convert {p} (rupiah) into {cw}", [p, cw], [call("convert_currency", {"amount": v, "from_currency": "IDR", "to_currency": cg}, {"amount": v, "from_currency": "IDR", "to_currency": cg})], ["cur:" + cg, "amount:" + k])
def g_weather(r, a, L):
    c = r.choice(CITIES); dp, dg, dk = sample_date(r, a, L)
    return (f"weather forecast for {c} on {dp}", [c, dp], [call("get_weather", {"city": c, "date": dg}, {"city": "~" + c.lower(), "date": dg})], ["date:" + dk])
def g_flight(r, a, L):
    c1, c2 = r.sample(CITIES, 2); dp, dg, dk = sample_date(r, a, L); pw, pv = r.choice(PAX[L])
    return (f"book a flight from {c1} to {c2} on {dp}, passengers: {pw}", [c1, c2, dp, pw], [call("book_flight", {"origin": c1, "destination": c2, "date": dg, "passengers": pv}, {"origin": "~" + c1.lower(), "destination": "~" + c2.lower(), "date": dg, "passengers": pv})], ["date:" + dk])
def g_hotel(r, a, L):
    c = r.choice(CITIES); dp, dg, dk = sample_date(r, a, L); nw, nv = r.choice(NIGHTS[L]); pw, pv = r.choice(PAX[L])
    return (f"book a hotel in {c}, check-in {dp}, for {nw}, guests: {pw}", [c, dp, nw, pw], [call("book_hotel", {"city": c, "check_in": dg, "nights": nv, "guests": pv}, {"city": "~" + c.lower(), "check_in": dg, "nights": nv, "guests": pv})], ["date:" + dk])
def g_food(r, a, L):
    rest, item = r.choice(FOOD); qw, qv = r.choice(QTY[L]); tg = {"restaurant": rest, "item": item, "quantity": qv}; must = [rest, item, qw]
    sp = {"restaurant": "~" + rest.lower().split()[0], "item": "~" + item.split()[0], "quantity": qv}; tags = []
    if r.random() < .4: p, v, k = sample_amount(r, L, big=False); tg["max_price_idr"] = sp["max_price_idr"] = v; must.append(p); tags.append("amount:" + k)
    return (f"order {qw} {item} from {rest}" + (f", maximum budget {must[3]}" if len(must) > 3 else ""), must, [call("order_food", tg, sp)], tags)
def g_balance(r, a, L):
    ac = r.choice(ACCTS); return (f"check my {ac} balance", [ac], [call("check_balance", {"account": ac}, {"account": ac})], [])
def g_doctor(r, a, L):
    dw, ds = r.choice(DOCTOR[L]); dp, dg, dk = sample_date(r, a, L); tp, tg, tk = sample_time(r, L)
    return (f"book an appointment with a {dw} on {dp} at {tp}", [dw, dp, tp], [call("book_doctor", {"specialty": dw, "date": dg, "time": tg}, {"specialty": ds, "date": dg, "time": tg})], ["date:" + dk, "time:" + tk])
def g_search(r, a, L):
    q = r.choice(PRODUCTS); p, v, k = sample_amount(r, L, big=r.random() < .3); sw, sg = r.choice(SORT[L])
    return (f"search the marketplace for {q} with maximum price {p}, sorted {sw}", [q, p, sw], [call("search_products", {"query": q, "max_price_idr": v, "sort": sg}, {"query": "~" + q.split()[0], "max_price_idr": v, "sort": sg})], ["amount:" + k])
def g_message(r, a, L):
    c = r.choice(CONTACT_REF[L]); m = r.choice(MSGS[L])
    return (f"send a WhatsApp to {c} saying: {m}", [c, m], [call("send_message", {"contact_name": c, "message": m}, {"contact_name": "~" + c.lower().split()[-1]})], ["contact"])

SINGLE = [(g_transfer, 3), (g_topup, 3), (g_ewallet, 1), (g_reminder, 4), (g_alarm, 1), (g_calendar, 2), (g_ride, 2), (g_bill, 2), (g_convert, 2),
          (g_weather, 2), (g_flight, 2), (g_hotel, 1), (g_food, 1), (g_balance, 1), (g_doctor, 1), (g_search, 1), (g_message, 1)]

def contact(r):
    name, first = sample_name(r, full=False)
    ph, local, pk = sample_phone(r, kinds=["plus62", "plus62_compact", "62", "local_dash", "local", "plus62_space"])
    return {"name": first, "phone": ph, "bank": r.choice(BANKS), "account_number": sample_account(r)}, local, pk

def g_dependent(r, a, L):
    c, local, pk = contact(r); kind = r.choice(["pulsa", "transfer", "ewallet"])
    look = call("lookup_contact", {"name": c["name"]}, {"name": "~" + c["name"].lower()})
    if kind == "pulsa":
        p, v, k = sample_amount(r, L, big=False)
        return ("buy phone credit for a saved contact (number must come from the contact list)", [p, c["name"], "pulsa" if L == "id" else "phone credit"], [look, call("top_up_phone", {"phone_number": local, "amount_idr": v, "product": "pulsa"}, {"phone_number": local, "amount_idr": v, "product": "pulsa"})], ["multi:dependent", "phone:contact_" + pk], c)
    if kind == "ewallet":
        p, v, k = sample_amount(r, L, big=False); w = r.choice(WALLETS)
        return (f"top up a saved contact's {w} (number must come from the contact list)", [p, c["name"], w], [look, call("topup_ewallet", {"wallet": w, "phone_number": local, "amount_idr": v}, {"wallet": w, "phone_number": local, "amount_idr": v})], ["multi:dependent", "phone:contact_" + pk], c)
    p, v, k = sample_amount(r, L)
    return ("transfer money to a saved contact (account must come from the contact list)", [p, c["name"]], [look, call("transfer_money", {"recipient_name": c["name"], "bank": c["bank"], "account_number": c["account_number"], "amount_idr": v},
            {"recipient_name": "~" + c["name"].lower(), "bank": c["bank"], "account_number": c["account_number"], "amount_idr": v})], ["multi:dependent", "amount:" + k], c)

def g_parallel(r, a, L):
    g1, g2 = r.sample([g_weather, g_reminder, g_topup, g_bill, g_alarm, g_flight, g_balance, g_message, g_convert], 2)
    i1, m1, c1, t1 = g1(r, a, L); i2, m2, c2, t2 = g2(r, a, L)
    return (f"two independent requests in one message: (1) {i1}; (2) {i2}", m1 + m2, c1 + c2, ["multi:parallel"] + t1 + t2, None)

NOTOOL_ID = [("missing info: wants to transfer money but gives no amount and no account number", "transfer_money"),
             ("missing info: wants phone credit but gives no phone number", "top_up_phone"), ("missing info: wants a reminder but gives no time", "create_reminder"),
             ("missing info: wants a flight but gives no destination", "book_flight"), ("missing info: wants to pay a bill but no customer number", "pay_bill"),
             ("missing info: wants a ride but no destination", "book_ride"), ("small talk / greeting", None), ("thanks / closing", None),
             ("general knowledge question about Indonesia", None), ("asks what a slang or date word means (e.g. 'lusa', 'goceng', 'setengah delapan')", None),
             ("asks for advice or a recipe", None), ("asks to write a short caption or message text for them (no sending)", None),
             ("asks a simple arithmetic or percentage question that can be answered directly", None)]
NOTOOL_EN = NOTOOL_ID[:4] + NOTOOL_ID[6:9]

def gen_news(r):
    t = r.choice(["electric cars", "Premier League", "AI chips", "Indonesian elections", "climate"])
    return ("get news headlines", [t], [call("get_news", {"topic": t}, {"topic": "~" + t.split()[0].lower()})])
def gen_translate(r):
    s = r.choice(["selamat ulang tahun", "terima kasih banyak", "di mana stasiun terdekat"]); ln, lc = r.choice(LANGS)
    return ("translate a short Indonesian text", [f"'{s}'", ln], [call("translate_text", {"text": s, "target_language": lc}, {"text": "~" + s.split()[0].lower(), "target_language": lc})])
def gen_calc(r):
    e = r.choice(["(125 + 375) * 3", "4500 / 12", "17 * 23", "(80 - 15) * 4"])
    return ("evaluate an arithmetic expression with the calculator tool", [e], [call("calculate", {"expression": e}, {"expression": [e, e.replace(" ", "")]})])
def gen_note(r):
    t = r.choice(["Groceries", "Ideas", "Packing list"]); c = r.choice(["eggs, milk, rice", "launch a podcast", "passport, charger"])
    return ("create a note", [f"'{t}'", f"'{c}'"], [call("create_note", {"title": t, "content": c}, {"title": "~" + t.split()[0].lower()})])
GENERAL = [gen_news, gen_translate, gen_calc, gen_note]

def tool_list(r, needed, exclude=()):
    k = r.randint(4, 9); others = [t for t in TL.TRAIN_TOOLS if t not in needed and t not in exclude]
    names = list(dict.fromkeys(needed)) + r.sample(others, max(0, k - len(set(needed)))); r.shuffle(names); return names

def sample_spec(r, i):
    lo, hi = r.choice(TRAIN_ANCHORS); a = sample_anchor(r, lo, hi)
    u = r.random(); reg = r.choice(["formal", "casual", "casual", "slang", "codemix", "codemix"])
    base = {"sid": i, "anchor": a.isoformat(), "contact": None}
    if u < .50: L, kind = "id", "single"
    elif u < .65: L, kind = "id", "multi"
    elif u < .73: L, kind, reg = "en", "single", "en"
    elif u < .76: L, kind, reg = "en", "multi", "en"
    elif u < .87: L, kind = "id", "notool"
    elif u < .91: L, kind, reg = "en", "notool", "en"
    else: L, kind, reg = "en", "general", "en"
    base.update(lang=L, register=reg, kind=kind)
    if kind == "single":
        fs, ws = zip(*SINGLE); intent, must, calls, tags = r.choices(fs, ws)[0](r, a, L)
    elif kind == "multi":
        intent, must, calls, tags, c = (g_dependent if r.random() < .5 else g_parallel)(r, a, L); base["contact"] = c
    elif kind == "general":
        intent, must, calls = r.choice(GENERAL)(r); tags = ["general"]
    else:
        intent, tool = r.choice(NOTOOL_ID if L == "id" else NOTOOL_EN); must, calls, tags = [], [], ["notool"]
        base["tools"] = tool_list(r, [tool] if tool else [], exclude=("lookup_contact",))
    base.update(intent=intent, must=must, calls=calls, tags=tags)
    base.setdefault("tools", tool_list(r, [c["tool"] for c in calls]))
    return base

def sample_spec_enboost(r, i):
    """English + general-tool-use only (anti-regression mix). Same disjoint anchors/tools as sample_spec."""
    lo, hi = r.choice(TRAIN_ANCHORS)
    a = sample_anchor(r, lo, hi)
    base = {"sid": i, "anchor": a.isoformat(), "contact": None, "lang": "en", "register": "en"}
    u = r.random()
    # ~45% en single, 20% en multi, 20% general, 15% en notool
    if u < 0.45:
        kind = "single"
        fs, ws = zip(*SINGLE)
        intent, must, calls, tags = r.choices(fs, ws)[0](r, a, "en")
    elif u < 0.65:
        kind = "multi"
        intent, must, calls, tags, c = (g_dependent if r.random() < .5 else g_parallel)(r, a, "en")
        base["contact"] = c
    elif u < 0.85:
        kind = "general"
        intent, must, calls = r.choice(GENERAL)(r)
        tags = ["general"]
    else:
        kind = "notool"
        intent, tool = r.choice(NOTOOL_EN)
        must, calls, tags = [], [], ["notool"]
        base["tools"] = tool_list(r, [tool] if tool else [], exclude=("lookup_contact",))
    base.update(kind=kind, intent=intent, must=must, calls=calls, tags=tags)
    base.setdefault("tools", tool_list(r, [c["tool"] for c in calls]))
    return base
