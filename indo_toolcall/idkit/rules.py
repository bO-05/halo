"""Deterministic Indonesian/English surface-form rules shared by the eval and the train generator.
Every sampler returns (surface_text, gold_value). Gold is computed by code, never by a model."""
import datetime as dt, random

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ID_NUM = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh", "sebelas"]
EN_NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]

def terbilang(n):
    """Indonesian number words (n < 1e9)."""
    if n < 12: return ID_NUM[n]
    if n < 20: return terbilang(n - 10) + " belas"
    if n < 100: return terbilang(n // 10) + " puluh" + ("" if n % 10 == 0 else " " + terbilang(n % 10))
    if n < 200: return "seratus" + ("" if n == 100 else " " + terbilang(n - 100))
    if n < 1000: return terbilang(n // 100) + " ratus" + ("" if n % 100 == 0 else " " + terbilang(n % 100))
    if n < 2000: return "seribu" + ("" if n == 1000 else " " + terbilang(n - 1000))
    if n < 1_000_000: return terbilang(n // 1000) + " ribu" + ("" if n % 1000 == 0 else " " + terbilang(n % 1000))
    return terbilang(n // 1_000_000) + " juta" + ("" if n % 1_000_000 == 0 else " " + terbilang(n % 1_000_000))

def en_words(n):
    ones = EN_NUM + ["thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if n < 20: return ones[n]
    if n < 100: return tens[n // 10] + ("" if n % 10 == 0 else "-" + ones[n % 10])
    if n < 1000: return ones[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + en_words(n % 100))
    if n < 1_000_000: return en_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + en_words(n % 1000))
    return en_words(n // 1_000_000) + " million" + ("" if n % 1_000_000 == 0 else " " + en_words(n % 1_000_000))

def dots(n): return f"{n:,}".replace(",", ".")

# ---------------- dates ----------------
def sample_anchor(rng, lo, hi):
    lo, hi = dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)
    return lo + dt.timedelta(days=rng.randrange((hi - lo).days + 1))

def anchor_line(a, lang):
    if lang == "id": return f"{HARI[a.weekday()]}, {a.day} {BULAN[a.month-1]} {a.year} ({a.isoformat()})"
    return f"{DAYS[a.weekday()]}, {MONTHS[a.month-1]} {a.day}, {a.year} ({a.isoformat()})"

def _next_occ(a, d, m):
    y = a.year
    try: t = dt.date(y, m, d)
    except ValueError: return None
    if t <= a:
        try: t = dt.date(y + 1, m, d)
        except ValueError: return None
    return t

def sample_date(rng, a, lang, kinds=None):
    """Return (phrase, iso, kind). Conventions: '<Hari> ini' = later this Mon-Sun week;
    '<Hari> depan' = that weekday in next Mon-Sun week (only when >=2 days away)."""
    wd = a.weekday()
    opts = []
    opts += [("today", 0), ("tomorrow", 1), ("dayafter", 2), ("ndays", None), ("week", 7)]
    if wd < 6: opts.append(("this_wd", None))
    opts += [("next_wd", None), ("abs_month", None), ("ddmm", None)]
    if (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1) != a: opts.append(("eom", None))
    opts.append(("first_next", None))
    if lang == "en": opts = [o for o in opts if o[0] != "ddmm"]  # M/D vs D/M is ambiguous for Indonesian users
    if kinds: opts = [o for o in opts if o[0] in kinds] or opts
    k, off = rng.choice(opts)
    if k == "today": return ("hari ini" if lang == "id" else "today"), a.isoformat(), k
    if k == "tomorrow": return ("besok" if lang == "id" else "tomorrow"), (a + dt.timedelta(1)).isoformat(), k
    if k == "dayafter": return ("lusa" if lang == "id" else "the day after tomorrow"), (a + dt.timedelta(2)).isoformat(), k
    if k == "week": return (rng.choice(["seminggu lagi", "satu minggu lagi"]) if lang == "id" else "in a week"), (a + dt.timedelta(7)).isoformat(), k
    if k == "ndays":
        n = rng.randint(3, 10)
        if lang == "id": p = f"{rng.choice([str(n), ID_NUM[n] if n < 12 else str(n)])} hari lagi"
        else: p = f"in {rng.choice([str(n), EN_NUM[n]])} days"
        return p, (a + dt.timedelta(n)).isoformat(), k
    if k == "this_wd":
        t = rng.randint(wd + 1, 6)
        p = (f"{HARI[t]} ini" if rng.random() < .6 else f"hari {HARI[t]} ini") if lang == "id" else f"this {DAYS[t]}"
        return p, (a + dt.timedelta(t - wd)).isoformat(), k
    if k == "next_wd":
        for _ in range(20):
            t = rng.randint(0, 6); delta = 7 - wd + t
            if delta >= 2: break
        p = (f"{HARI[t]} depan" if rng.random() < .6 else f"hari {HARI[t]} minggu depan") if lang == "id" else f"{DAYS[t]} next week"
        return p, (a + dt.timedelta(delta)).isoformat(), k
    if k == "eom":
        e = (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        return ("akhir bulan ini" if lang == "id" else "the last day of this month"), e.isoformat(), k
    if k == "first_next":
        f = (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        return ("tanggal 1 bulan depan" if lang == "id" else "the 1st of next month"), f.isoformat(), k
    for _ in range(50):
        d, m = rng.randint(1, 28), rng.randint(1, 12)
        t = _next_occ(a, d, m)
        if t and (t - a).days <= 300: break
    if k == "abs_month":
        p = (f"tanggal {d} {BULAN[m-1]}" if rng.random() < .7 else f"tgl {d} {BULAN[m-1][:3]}") if lang == "id" else f"{MONTHS[m-1]} {d}"
    else:
        p = (f"tgl {d}/{m}" if rng.random() < .5 else f"tanggal {d}/{m}") if lang == "id" else f"{m}/{d}"
    return p, t.isoformat(), k

DATE_WORDS_ID = ["hari ini", "besok", "lusa", "minggu", "bulan", "tanggal", "tgl"] + [h.lower() for h in HARI]
DATE_WORDS_EN = ["today", "tomorrow", "week", "month"] + [d.lower() for d in DAYS] + [m.lower() for m in MONTHS]

# ---------------- times ----------------
def _to24(h12, part):
    if part == "pagi": return 0 if h12 == 12 else h12
    if part == "siang": return h12 if h12 >= 11 else h12 + 12
    return h12 + 12 if h12 < 12 else 12  # sore / malam

def sample_time(rng, lang, kinds=None):
    """Return (phrase, 'HH:MM', kind)."""
    ks = ["jam_part", "setengah", "seperempat", "dot24", "colon24"]
    if kinds: ks = [k for k in ks if k in kinds] or ks
    k = rng.choice(ks)
    words = rng.random() < .3
    if k in ("dot24", "colon24"):
        h, m = rng.randint(5, 22), rng.choice([0, 15, 30, 45, 10, 20, 40, 50])
        sep = "." if k == "dot24" else ":"
        if lang == "id": return f"{rng.choice(['jam', 'pukul'])} {h:02d}{sep}{m:02d}", f"{h:02d}:{m:02d}", k
        return f"{h:02d}:{m:02d}" if rng.random() < .5 else f"at {h:02d}:{m:02d}", f"{h:02d}:{m:02d}", k
    part, h12 = rng.choice([("pagi", h) for h in range(5, 11)] + [("siang", h) for h in (11, 12, 1, 2)] +
                           [("sore", h) for h in (3, 4, 5)] + [("malam", h) for h in (7, 8, 9, 10, 11)])
    if k == "jam_part":
        h24 = _to24(h12, part)
        if lang == "id": return f"jam {ID_NUM[h12] if words and h12 < 12 else h12} {part}", f"{h24:02d}:00", k
        ap = "am" if h24 < 12 else "pm"
        hh = h24 % 12 or 12
        return rng.choice([f"{hh} {ap}", f"{hh}{ap}", f"{hh} o'clock in the " + {"pagi": "morning", "siang": "afternoon", "sore": "afternoon", "malam": "evening"}[part] if part != "siang" or h24 > 12 else f"{hh} pm"]), f"{h24:02d}:00", k
    if k == "setengah":  # setengah N = (N-1):30
        n = h12 + 1 if h12 < 12 else 1
        base = h12  # (n-1)
        h24 = _to24(base, part)
        if lang == "id":
            nn = ID_NUM[n] if (words and n < 12) else str(n)
            return f"{rng.choice(['jam ', ''])}setengah {nn} {part}", f"{h24:02d}:30", k
        hh = h24 % 12 or 12
        return f"half past {EN_NUM[hh] if words else hh} " + ("in the morning" if h24 < 12 else "in the afternoon" if h24 < 18 else "in the evening"), f"{h24:02d}:30", k
    # seperempat: lewat (H:15) or kurang (H-1:45)
    h24 = _to24(h12, part)
    if rng.random() < .5:
        if lang == "id": return f"jam {h12} lewat seperempat {part}", f"{h24:02d}:15", k
        hh = h24 % 12 or 12
        return f"quarter past {hh} " + ("am" if h24 < 12 else "pm"), f"{h24:02d}:15", k
    t = (h24 - 1) % 24
    if lang == "id": return f"jam {h12} kurang seperempat {part}", f"{t:02d}:45", k
    hh = h24 % 12 or 12
    return f"quarter to {hh} " + ("am" if h24 < 12 or h24 == 24 else "pm"), f"{t:02d}:45", k

# ---------------- amounts ----------------
def sample_amount(rng, lang, big=None, kinds=None):
    """Return (phrase, int_value, kind)."""
    if big is None: big = rng.random() < .4
    if big:
        v = rng.choice([1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_250_000, 4_750_000, 5_000_000, 7_500_000, 10_000_000, 12_500_000, 1_200_000, 2_750_000, 500_000])
    else:
        v = rng.choice([5_000, 10_000, 15_000, 20_000, 25_000, 50_000, 75_000, 100_000, 150_000, 200_000, 250_000, 300_000, 350_000, 450_000, 120_000, 85_000])
    j = v / 1e6; k_ = v // 1000
    if lang == "id":
        forms = [("rp_dots", f"Rp{dots(v)}"), ("rp_space", f"Rp {dots(v)}"), ("words", terbilang(v))]
        if v < 1_000_000:
            forms += [("rb", f"{k_}rb"), ("ribu", f"{k_} ribu"), ("k", f"{k_}k"), ("rebu", f"{k_} rebu"), ("rp_dots00", f"Rp {dots(v)},00")]
            if v == 5000: forms.append(("slang", "goceng"))
            if v == 10000: forms.append(("slang", "ceban"))
            if v == 500_000: forms += [("setengah", "setengah juta"), ("gopek", "gopek")]
        else:
            js = (f"{j:g}").replace(".", ",")
            forms += [("juta", f"{js} juta"), ("jt", f"{js}jt"), ("rp_dots", f"Rp{dots(v)}")]
            if v % 1_000_000 and v > 1_000_000:
                forms.append(("juta_ribu", f"{v // 1_000_000} juta {(v % 1_000_000) // 1000} ribu"))
            if v == 1_000_000: forms.append(("sejuta", "sejuta"))
        if kinds: forms = [f for f in forms if f[0] in kinds] or forms
        kd, p = rng.choice(forms)
        if kd == "gopek": kd, p = "setengah", "setengah juta"  # gopek is ambiguous (500 vs 500rb); keep out
        return p, v, kd
    forms = [("rp", f"Rp{v:,}"), ("idr", f"IDR {v:,}"), ("words", en_words(v) + " rupiah")]
    if v < 1_000_000: forms += [("k", f"{k_}k"), ("thousand", f"{k_} thousand rupiah")]
    else: forms += [("million", f"{j:g} million rupiah"), ("mil", f"{j:g} million")]
    kd, p = rng.choice(forms)
    return p, v, kd

# ---------------- phones ----------------
def sample_phone(rng, kinds=None):
    pre = rng.choice(["0811", "0812", "0813", "0821", "0822", "0852", "0853", "0857", "0858", "0877", "0878", "0895", "0896", "0838"])
    rest = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([7, 8])))
    local = pre + rest
    intl = "62" + local[1:]
    a, b = rest[:4], rest[4:]
    forms = [("local", local), ("local_dash", f"{pre}-{a}-{b}"), ("local_space", f"{pre} {a} {b}"),
             ("plus62", f"+62 {pre[1:]}-{a}-{b}"), ("plus62_compact", "+" + intl), ("62", intl), ("plus62_space", f"+62 {pre[1:]} {a} {b}")]
    if kinds: forms = [f for f in forms if f[0] in kinds] or forms
    kd, p = rng.choice(forms)
    return p, local, kd

# ---------------- currencies ----------------
CUR_ID = [("dolar AS", "USD"), ("dolar Amerika", "USD"), ("USD", "USD"), ("ringgit", "MYR"), ("ringgit Malaysia", "MYR"),
          ("yen", "JPY"), ("yen Jepang", "JPY"), ("won Korea", "KRW"), ("dolar Singapura", "SGD"), ("SGD", "SGD"),
          ("riyal Saudi", "SAR"), ("riyal", "SAR"), ("euro", "EUR"), ("baht Thailand", "THB"), ("dolar Australia", "AUD"),
          ("yuan", "CNY"), ("rupee India", "INR"), ("peso Filipina", "PHP")]
CUR_EN = [("US dollars", "USD"), ("Malaysian ringgit", "MYR"), ("Japanese yen", "JPY"), ("Korean won", "KRW"),
          ("Singapore dollars", "SGD"), ("Saudi riyals", "SAR"), ("euros", "EUR"), ("Thai baht", "THB"),
          ("Australian dollars", "AUD"), ("Chinese yuan", "CNY"), ("Indian rupees", "INR"), ("Philippine pesos", "PHP")]
RUPIAH_ID = ["rupiah", "Rp", "IDR"]

# ---------------- names / entities ----------------
FIRST = ["Budi", "Siti", "Agus", "Dewi", "Rizky", "Nadia", "Fauzan", "Putri", "Andi", "Rina", "Bayu", "Intan", "Dimas", "Ayu", "Hendra",
         "Wulan", "Yusuf", "Lestari", "Fajar", "Maya", "Gilang", "Citra", "Arif", "Nur", "Teguh", "Sari", "Joko", "Fitri", "Rahmat", "Indah",
         "Made", "Ketut", "Ucok", "Asep", "Ujang", "Nyoman", "Kadek", "Tiara", "Raka", "Salsa", "Bagas", "Anisa", "Reza", "Vina", "Eko", "Yogi"]
LAST = ["Santoso", "Rahmawati", "Wijaya", "Pratama", "Saputra", "Hidayat", "Lubis", "Siregar", "Nasution", "Kusuma", "Setiawan",
        "Hakim", "Wibowo", "Utami", "Halim", "Tanjung", "Simanjuntak", "Gunawan", "Permana", "Suryadi", ""]
BANKS = ["BCA", "BNI", "BRI", "Mandiri", "BSI", "CIMB", "Jago", "SeaBank"]
CITIES = ["Jakarta", "Bandung", "Surabaya", "Medan", "Makassar", "Semarang", "Yogyakarta", "Denpasar", "Palembang", "Balikpapan",
          "Malang", "Solo", "Pontianak", "Manado", "Padang", "Banda Aceh", "Pekanbaru", "Samarinda", "Kupang", "Jayapura", "Bogor",
          "Mataram", "Ambon", "Batam", "Cirebon", "Tasikmalaya", "Jambi", "Bengkulu", "Ternate", "Sorong"]

def sample_name(rng, full=None):
    f = rng.choice(FIRST); l = rng.choice(LAST)
    if full is None: full = rng.random() < .5
    return (f + (" " + l if l and full else "")), f

def sample_account(rng): return "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([10, 10, 12, 13])))
