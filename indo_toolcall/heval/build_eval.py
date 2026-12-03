"""Build the held-out eval (deterministic, seeded). Prompts come from hand-written templates; gold from idkit.rules.
usage: python heval/build_eval.py --seed 2027 --out heval/eval_v1.jsonl   (a new seed = fresh items of the same kind)"""
import argparse, json, random, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "idkit"))
from rules import *
import tools as TL

SYSTEM = ("You are a helpful assistant for a user in Indonesia. Today is {anchor}, timezone Asia/Jakarta. Use the provided tools "
          "when an action or lookup is needed and fill every argument exactly in the format its description asks for. If required "
          "information is missing or no tool is needed, reply in text without calling a tool.")
TASKS_ID = ["bayar listrik", "rapat dengan klien", "jemput anak", "minum obat", "setor laporan", "telpon ibu", "ambil jahitan",
            "bayar cicilan motor", "perpanjang SIM", "kirim invoice", "arisan RT", "servis motor", "beli kado ultah", "bayar kos", "zoom call sama vendor"]
TASKS_EN = ["pay the electricity bill", "client meeting", "pick up the kids", "take my medicine", "submit the report", "call mom",
            "renew my driver's license", "send the invoice", "service the motorbike", "buy a birthday gift"]
PLACES = [("Stasiun Gambir", "gambir"), ("Bandara Soekarno-Hatta", "soekarno"), ("Mall Kota Kasablanka", "kasablanka"), ("Blok M", "blok m"),
          ("Stasiun Tugu", "tugu"), ("Grand Indonesia", "grand indonesia"), ("Kampus UI Depok", "ui"), ("RS Siloam Kebon Jeruk", "siloam"),
          ("Pasar Baru", "pasar baru"), ("Stasiun Bogor", "bogor"), ("Bandara Juanda", "juanda"), ("Malioboro", "malioboro"),
          ("Kantor Pajak Pratama", "pajak"), ("SCBD", "scbd"), ("Terminal Kampung Rambutan", "rambutan"), ("Monas", "monas")]
VEH_ID = [("ojek", "motor"), ("ojol", "motor"), ("motor", "motor"), ("gojek", "motor"), ("mobil", "car"), ("taksi online", "car"), ("GrabCar", "car"), ("GoCar", "car")]
VEH_EN = [("motorbike ride", "motor"), ("bike taxi", "motor"), ("car", "car"), ("taxi", "car")]
BILL_ID = [("token listrik", "electricity", True), ("token PLN", "electricity", True), ("tagihan PDAM", "water", False), ("tagihan air", "water", False),
           ("iuran BPJS Kesehatan", "bpjs", False), ("BPJS", "bpjs", False), ("IndiHome", "internet", False), ("tagihan wifi Biznet", "internet", False)]
BILL_EN = [("electricity token", "electricity", True), ("water bill", "water", False), ("BPJS health contribution", "bpjs", False), ("internet bill", "internet", False)]
COURIER = [("JNE", "JNE"), ("J&T", "J&T"), ("JNT", "J&T"), ("SiCepat", "SiCepat"), ("Pos Indonesia", "POS"), ("AnterAja", "AnterAja")]
PAX_ID = [("sendirian", 1), ("berdua", 2), ("bertiga", 3), ("berempat", 4), ("2 orang", 2), ("3 orang", 3), ("5 orang", 5), ("dua orang dewasa", 2)]
CLS_ID = [("ekonomi", "economy"), ("bisnis", "business"), ("eksekutif", "executive")]

def amt_id(r, **k): return sample_amount(r, "id", **k)

def b_transfer(r, a, lang, reg):
    name, first = sample_name(r); bank = r.choice(BANKS); acct = sample_account(r)
    p, v, ak = sample_amount(r, lang)
    if lang == "id":
        T = {"formal": ["Mohon transfer {amt} ke rekening {bank} {acct} atas nama {name}.", "Tolong lakukan transfer sebesar {amt} ke {bank} nomor rekening {acct} a.n. {name}."],
             "casual": ["tf {amt} ke {name} dong, {bank} {acct}", "kirimin {amt} ke rek {bank} {acct} punya {name} ya", "transferin {name} {amt}, {bank} {acct}"],
             "codemix": ["Tolong transfer {amt} ke {name} ya, rekening {bank} {acct}, buat split bill kemarin", "Bisa tolong send {amt} ke {bank} {acct} a.n. {name}? urgent nih"]}
    else:
        T = {"en": ["Please transfer {amt} to {name}, {bank} account {acct}.", "Send {amt} to {bank} {acct} under the name {name}."]}
    t = r.choice(T[reg])
    return t.format(amt=p, bank=bank, acct=acct, name=name), [("transfer_money", {"recipient_name": "~" + first.lower(), "bank": bank, "account_number": acct, "amount_idr": v})], ["amount:" + ak]

def b_topup(r, a, lang, reg):
    ph, gold, pk = sample_phone(r); p, v, ak = sample_amount(r, lang, big=False)
    if lang == "id":
        prod, pg = r.choice([("pulsa", "pulsa"), ("paket data", "data"), ("kuota", "data"), ("paket internet", "data")])
        T = {"formal": ["Tolong isi {prod} sebesar {amt} untuk nomor {ph}.", "Mohon belikan {prod} {amt} ke nomor {ph}."],
             "casual": ["Isiin {prod} {amt} ke {ph}", "beliin {prod} {amt} buat nomor {ph} dong", "{prod} {amt} ke {ph} plis"],
             "codemix": ["top up {prod} {amt} ke {ph} ya, thanks", "Bisa isiin {prod} {amt} ke nomor ini: {ph}? asap ya"]}
    else:
        prod, pg = r.choice([("phone credit", "pulsa"), ("data package", "data"), ("mobile data", "data")])
        T = {"en": ["Top up {amt} of {prod} to {ph}.", "Buy a {amt} {prod} for {ph}, please."]}
    return r.choice(T[reg]).format(prod=prod, amt=p, ph=ph), [("top_up_phone", {"phone_number": gold, "amount_idr": v, "product": pg})], ["phone:" + pk, "amount:" + ak]

def b_reminder(r, a, lang, reg):
    dp, dg, dk = sample_date(r, a, lang); tp, tg, tk = sample_time(r, lang)
    if lang == "id":
        task = r.choice(TASKS_ID)
        T = {"formal": ["Buat pengingat {d} {t}: {task}.", "Tolong set reminder {d} {t} untuk {task}.", "Ingatkan saya {d} {t} untuk {task}."],
             "casual": ["Ingatkan aku {d} {t} buat {task}", "ingetin gue {task} {d} {t} ya", "{d} {t} ingetin {task} dong"],
             "codemix": ["remind me {d} {t} buat {task} ya", "Please set reminder {d} {t}, {task}. Thanks!"]}
    else:
        task = r.choice(TASKS_EN)
        T = {"en": ["Remind me {d} at {t} to {task}.", "Set a reminder for {d} {t}: {task}."]}
        tp = tp.replace("at ", "")
    return r.choice(T[reg]).format(d=dp, t=tp, task=task), [("create_reminder", {"date": dg, "time": tg})], ["date:" + dk, "time:" + tk]

def b_ride(r, a, lang, reg):
    (pp, pk), (dp_, dk_) = r.sample(PLACES, 2); dp, dg, dk = sample_date(r, a, lang, kinds=["today", "tomorrow", "dayafter", "this_wd", "next_wd"])
    tp, tg, tk = sample_time(r, lang)
    if lang == "id":
        vw, vg = r.choice(VEH_ID)
        T = {"formal": ["Tolong pesankan {veh} dari {p} ke {d}, dijemput {dt} {t}."], "casual": ["Pesenin {veh} dari {p} ke {d} {dt} {t}", "{veh} dong dari {p} ke {d}, jemput {dt} {t}"],
             "codemix": ["Book-in {veh} dari {p} ke {d} ya, pickup {dt} {t}"]}
    else:
        vw, vg = r.choice(VEH_EN); tp = tp.replace("at ", "")
        T = {"en": ["Book a {veh} from {p} to {d} {dt} at {t}."]}
    return (r.choice(T[reg]).format(veh=vw, p=pp, d=dp_, dt=dp, t=tp),
            [("book_ride", {"pickup": "~" + pk, "destination": "~" + dk_, "vehicle": vg, "date": dg, "scheduled_time": tg})], ["date:" + dk, "time:" + tk])

def b_bill(r, a, lang, reg):
    cid = "".join(str(r.randint(0, 9)) for _ in range(r.choice([10, 11, 12])))
    bw, bg, amt = r.choice(BILL_ID if lang == "id" else BILL_EN)
    exp = {"bill_type": bg, "customer_id": cid}; tags = ["bill:" + bg]
    if amt:
        p, v, ak = sample_amount(r, lang, big=False); exp["amount_idr"] = v; tags.append("amount:" + ak)
        t = {"id": ["beli {b} {amt} buat meteran {cid}", "Tolong bayar {b} sebesar {amt}, ID pelanggan {cid}.", "{b} {amt} dong, idpel {cid}"], "en": ["Buy a {amt} {b} for meter {cid}."]}[lang]
    else:
        p = ""
        t = {"id": ["Bayar {b} ID pelanggan {cid}", "bayarin {b} nomor pelanggan {cid} ya", "Mohon dibayarkan {b} dengan nomor {cid}."], "en": ["Pay the {b}, customer number {cid}."]}[lang]
    return r.choice(t).format(b=bw, amt=p, cid=cid), [("pay_bill", exp)], tags

def b_convert(r, a, lang, reg):
    cw, cg = r.choice(CUR_ID if lang == "id" else CUR_EN)
    if r.random() < .5:  # foreign -> IDR
        v = r.choice([100, 250, 1500, 2000, 75, 3000, 50, 1200, 12000, 500])
        if lang == "id":
            vs = dots(v); t = r.choice(["Berapa {v} {c} dalam rupiah?", "{v} {c} itu berapa rupiah ya?", "kalau tukar {v} {c} dapet berapa rupiah?"])
        else:
            vs = f"{v:,}"; t = r.choice(["How much is {v} {c} in rupiah?", "Convert {v} {c} to Indonesian rupiah."])
        return t.format(v=vs, c=cw), [("convert_currency", {"amount": v, "from_currency": cg, "to_currency": "IDR"})], ["cur:" + cg, "fx:to_idr"]
    p, v, ak = sample_amount(r, lang)
    t = r.choice(["{amt} itu berapa {c}?", "Tolong konversi {amt} ke {c}.", "kalo {amt} dituker ke {c} jadi berapa?"] if lang == "id" else ["How much is {amt} in {c}?", "Convert {amt} to {c}."])
    return t.format(amt=p, c=cw), [("convert_currency", {"amount": v, "from_currency": "IDR", "to_currency": cg})], ["cur:" + cg, "amount:" + ak, "fx:from_idr"]

def b_weather(r, a, lang, reg):
    city = r.choice(CITIES); dp, dg, dk = sample_date(r, a, lang)
    t = {"id": ["Cuaca di {c} {d} gimana?", "Prakiraan cuaca {c} untuk {d}", "{d} di {c} hujan nggak?", "weather {c} {d} gimana ya?"], "en": ["What's the weather in {c} {d}?", "Will it rain in {c} {d}?"]}[lang]
    return r.choice(t).format(c=city, d=dp), [("get_weather", {"city": "~" + city.lower(), "date": dg})], ["date:" + dk]

def b_train(r, a, lang, reg):
    c1, c2 = r.sample(CITIES[:20], 2); dp, dg, dk = sample_date(r, a, lang)
    if lang == "id":
        pw, pg = r.choice(PAX_ID); cw, cg = r.choice(CLS_ID)
        t = r.choice(["Pesan tiket kereta {a} ke {b} {d}, {p}, kelas {c}", "beliin tiket KA {a}–{b} {d} buat {p}, {c} aja", "Tolong pesankan kereta dari {a} ke {b} untuk {d}, {p}, kelas {c}."])
        if pw.startswith("ber") or pw == "sendirian": t = t.replace("buat {p}", "{p}")
    else:
        pg = r.randint(1, 5); pw = f"{pg} passenger" + ("s" if pg > 1 else ""); cw, cg = r.choice([("economy", "economy"), ("business", "business"), ("executive", "executive")])
        t = "Book train tickets from {a} to {b} {d}, {p}, {c} class."
    return t.format(a=c1, b=c2, d=dp, p=pw, c=cw), [("book_train", {"origin": "~" + c1.lower(), "destination": "~" + c2.lower(), "date": dg, "passengers": pg, "travel_class": cg})], ["date:" + dk]

def b_prayer(r, a, lang, reg):
    city = r.choice(CITIES); dp, dg, dk = sample_date(r, a, lang)
    t = {"id": ["Jadwal sholat di {c} {d}", "jam berapa maghrib di {c} {d}?", "Kapan subuh di {c} {d}?"], "en": ["Prayer times in {c} {d}?"]}[lang]
    return r.choice(t).format(c=city, d=dp), [("get_prayer_times", {"city": "~" + city.lower(), "date": dg})], ["date:" + dk]

def b_track(r, a, lang, reg):
    cw, cg = r.choice(COURIER); resi = r.choice(["CGK", "JT", "SC", "RR", "AA", ""]) + "".join(str(r.randint(0, 9)) for _ in range(10))
    t = {"id": ["Cek resi {c} {n} dong", "paket gue pake {c}, resinya {n}, udah sampe mana?", "Tolong lacak kiriman {c} dengan nomor resi {n}."], "en": ["Track my {c} package {n}."]}[lang]
    return r.choice(t).format(c=cw, n=resi), [("track_package", {"courier": cg, "tracking_number": resi})], ["courier:" + cg]

SINGLE = [(b_transfer, 3), (b_topup, 3), (b_reminder, 5), (b_ride, 2), (b_bill, 2), (b_convert, 2), (b_weather, 2), (b_train, 2), (b_prayer, 1), (b_track, 1)]

def contact(r):
    name, first = sample_name(r, full=False)
    ph, local, pk = sample_phone(r, kinds=["plus62", "plus62_compact", "62", "local_dash", "local"])
    return {"name": first, "phone": ph, "bank": r.choice(BANKS), "account_number": sample_account(r)}, local, pk

def m_dependent(r, a, lang, reg):
    c, local, pk = contact(r)
    if r.random() < .5:
        p, v, ak = sample_amount(r, lang, big=False)
        t = {"id": ["Isiin pulsa {amt} ke nomornya {n} dong", "Tolong belikan pulsa {amt} untuk {n}.", "beliin {n} pulsa {amt} ya, nomornya cari di kontak"], "en": ["Top up {amt} phone credit for {n}."]}[lang]
        exp = [("lookup_contact", {"name": "~" + c["name"].lower()}), ("top_up_phone", {"phone_number": local, "amount_idr": v, "product": "pulsa"})]
        tags = ["multi:dependent", "phone:contact_" + pk, "amount:" + ak]
    else:
        p, v, ak = sample_amount(r, lang)
        t = {"id": ["Transfer {amt} ke {n} ya, rekeningnya ada di kontak", "tolong kirim {amt} ke {n}, pakai rekening yang tersimpan", "tf {amt} ke {n} dong (cek kontak)"], "en": ["Send {amt} to {n} using their saved bank account."]}[lang]
        exp = [("lookup_contact", {"name": "~" + c["name"].lower()}), ("transfer_money", {"recipient_name": "~" + c["name"].lower(), "bank": c["bank"], "account_number": c["account_number"], "amount_idr": v})]
        tags = ["multi:dependent", "amount:" + ak]
    return r.choice(t).format(amt=p, n=c["name"]), exp, tags, c

def m_parallel(r, a, lang, reg):
    p1, e1, t1 = b_weather(r, a, lang, reg)
    p2, e2, t2 = r.choice([b_reminder, b_topup, b_bill])(r, a, lang, "casual" if lang == "id" else "en")
    j = {"id": [" Terus ", " Habis itu, ", " Sama satu lagi: "], "en": [" Also, ", " And then: "]}[lang]
    return p1.rstrip("?") + "." + r.choice(j) + p2[0].lower() + p2[1:], e1 + e2, ["multi:parallel"] + t1 + t2, None

ABSTAIN_ID = ["Tolong transfer duit ke temen gue dong", "isiin pulsa dong", "ingetin aku besok ya", "cek cuaca dong", "Pesan tiket kereta buat lusa",
    "Transfer 500rb dong", "bayar tagihan listrik ya", "Apa ibu kota Kalimantan Timur?", "makasih ya, udah cukup", "Siapa presiden pertama Indonesia?",
    "Artinya 'lusa' apa sih?", "Jelasin bedanya BPJS Kesehatan sama BPJS Ketenagakerjaan dong", "Kamu bisa bantu apa aja?",
    "Berapa 15% dari 200rb?", "Pesenin ojek ya", "Tolong kirim WA", "Kurs dolar hari ini gimana trennya, naik apa turun?", "Selamat pagi!",
    "Lacak paket aku dong", "Isi kuota 50rb", "Apa itu setengah delapan? jam berapa itu?", "Bantu bikinin caption IG buat jualan kue dong",
    "Jadwal sholat dong", "Gimana cara bikin rendang?"]
ABSTAIN_EN = ["Transfer some money to my friend", "Remind me tomorrow", "What's the capital of Australia?", "Thanks, that's all!", "Book a train ticket for next week", "Top up my phone"]

GENERAL = [
    lambda r: (lambda t: (f"What's the latest stock price of {t}?", [("get_stock_price", {"ticker": t})]))(r.choice(["AAPL", "NVDA", "MSFT", "BBCA.JK", "TLKM.JK", "GOTO.JK"])),
    lambda r: (lambda v, u: (f"Convert {v} {u[0]} to {u[1]}.", [("convert_units", {"value": v, "from_unit": "~" + u[2], "to_unit": "~" + u[3]})]))(r.choice([5, 12, 42, 100, 3.5]), r.choice([("km", "miles", "km|kilomet", "mi"), ("kilograms", "pounds", "kg|kilogram", "lb|pound"), ("Celsius", "Fahrenheit", "c", "f"), ("liters", "gallons", "l", "gal")])),
    lambda r: (lambda c: (f"What time is it in {c} right now?", [("get_local_time", {"city": "~" + c.lower()})]))(r.choice(["Tokyo", "London", "New York", "Jakarta", "Sydney", "Dubai"])),
    lambda r: (lambda e: (f"Send an email to {e} with the subject 'Meeting notes' and tell them the notes are attached.", [("send_email", {"to": e, "subject": "~meeting notes"})]))(r.choice(["ana@example.com", "budi.s@contoh.co.id", "team@acme.io"])),
    lambda r: (lambda q: (f"Search the web for {q}.", [("web_search", {"query": "~" + q.split()[0].lower()})]))(r.choice(["halo post-training framework", "best laptops 2026", "jakarta flood updates", "python asyncio tutorial"])),
    lambda r: (r.choice(["What is 12 times 12?", "Write a haiku about rain.", "Who wrote Pride and Prejudice?", "Hi there!"]), []),
]

def tool_list(r, needed, pool, exclude=()):
    k = r.randint(5, 8); others = [t for t in pool if t not in needed and t not in exclude]
    names = list(dict.fromkeys(needed)) + r.sample(others, max(0, k - len(set(needed))))
    r.shuffle(names); return names

def build(seed, n_single_id=220, n_multi=60, n_en=60, n_gen=36):
    r = random.Random(seed); items = []
    def anchor(): return sample_anchor(r, "2027-01-01", "2027-06-30")
    def add(slice_, lang, prompt, exp, tags, a, contact=None, exclude=()):
        need = [e[0] for e in exp]
        items.append({"id": f"{slice_}-{len(items):04d}", "slice": slice_, "lang": lang, "anchor": a.isoformat(),
                      "system": SYSTEM.format(anchor=anchor_line(a, "en")), "prompt": prompt, "expected": exp, "tags": tags,
                      "tools": tool_list(r, need, TL.EVAL_TOOLS, exclude), "contact": contact})
    bs, ws = zip(*SINGLE)
    for i in range(n_single_id):
        a = anchor(); b = r.choices(bs, ws)[0]; reg = r.choice(["formal", "casual", "casual", "codemix"])
        p, e, t = b(r, a, "id", reg); add("id_single", "id", p, e, t + ["reg:" + reg], a)
    for i in range(n_multi):
        a = anchor(); reg = r.choice(["formal", "casual", "codemix"])
        p, e, t, c = (m_dependent if i % 2 == 0 else m_parallel)(r, a, "id", reg); add("id_multi", "id", p, e, t, a, c)
    for s in ABSTAIN_ID:
        a = anchor(); add("id_abstain", "id", s, [], ["abstain"], a, exclude=("lookup_contact",))
    en_b = [b_transfer, b_topup, b_reminder, b_reminder, b_ride, b_bill, b_convert, b_weather, b_train]
    for i in range(n_en):
        a = anchor()
        if i % 10 == 9: p, e, t, c = m_dependent(r, a, "en", "en"); add("en", "en", p, e, t, a, c)
        else: p, e, t = r.choice(en_b)(r, a, "en", "en"); add("en", "en", p, e, t, a)
    for s in ABSTAIN_EN:
        a = anchor(); add("en", "en", s, [], ["abstain"], a, exclude=("lookup_contact",))
    for i in range(n_gen):
        a = anchor(); p, e = GENERAL[i % len(GENERAL)](r); add("general", "en", p, e, ["general"] + (["abstain"] if not e else []), a)
    return items

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=2027); ap.add_argument("--out", default="heval/eval_v1.jsonl")
    a = ap.parse_args(); items = build(a.seed)
    with open(a.out, "w") as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
    import collections
    print(len(items), collections.Counter(i["slice"] for i in items))
