"""v4 specs (code, seeded). Every step of every chain has a gold call, a mock tool result and, for the final turn, values the
answer must contain. New train-only tool schemas (names and parameters differ from TUGAS, heval and BFCL).
Families: chain_date (date-resolver tool -> target tool), chain_addr (address->city helper -> target), chain_calc (data tool(s) ->
calculator), calc_direct (arithmetic with local units / discounts), optional_args (all-optional params, verbatim product names,
enum literals), abstain_near (near-miss tool lists, missing info), courier (stated courier beats the tracking-number prefix),
monthend (self-resolved relative dates around month ends, no helper offered)."""
import random, sys, os, datetime as dt, calendar, json, re
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "idkit"))
from rules import *
import tools as TL
import specs as SP
import specs_v3 as S3
fn, S, I, N = TL.fn, TL.S, TL.I, TL.N
DATE, TIME = TL.DATE, TL.TIME
T4 = {}
def reg(*a):
    t = fn(*a); T4[t["function"]["name"]] = t; return t

# ---------- helpers: date resolvers (call first, pass the user's phrase verbatim) ----------
DATE_HELPERS = [
    ("konversi_tanggal", "frasa", "acuan", "Ubah frasa tanggal bahasa Indonesia (mis. 'besok', 'Jumat depan', '3 hari lagi', 'tgl 5/11') menjadi tanggal YYYY-MM-DD. Panggil ini dulu sebelum tool lain yang butuh tanggal.", "tanggal"),
    ("resolve_date", "text", "reference_date", "Resolve a natural-language date expression (Indonesian or English) to an absolute date in YYYY-MM-DD. Call this first whenever another tool needs a date.", "date"),
    ("cari_tanggal", "ungkapan", None, "Menghitung tanggal pasti (YYYY-MM-DD) dari ungkapan waktu seperti 'lusa' atau 'akhir bulan ini'. Gunakan sebelum membuat jadwal atau reservasi.", "hasil"),
    ("tanggal_absolut", "teks_tanggal", "tanggal_hari_ini", "Mengembalikan tanggal absolut untuk teks tanggal relatif atau parsial. Wajib dipakai bila pengguna menyebut tanggal secara relatif.", "tanggal"),
    ("date_from_phrase", "phrase", None, "Turn a date phrase into YYYY-MM-DD (day/month order for numeric dates). Use before any tool that takes a date.", "iso_date"),
]
for name, p, ref, desc, _ in DATE_HELPERS:
    props = {p: S("Frasa tanggal persis seperti yang ditulis pengguna." if not name.startswith(("resolve", "date_")) else "The date phrase exactly as the user wrote it.")}
    if ref: props[ref] = S("Opsional. Tanggal acuan YYYY-MM-DD; default hari ini." if not name.startswith("resolve") else "Optional reference date YYYY-MM-DD; defaults to today.")
    reg(name, desc, props, [p])
ADDR_HELPERS = [("ambil_kota", "alamat", "Ambil nama kota dari teks alamat lengkap. Pakai sebelum cek ongkir atau pengiriman.", "kota"),
                ("extract_city", "address", "Extract the city from a full Indonesian street address. Use it before any shipping tool.", "city")]
for name, p, desc, _ in ADDR_HELPERS: reg(name, desc, {p: S("Alamat lengkap persis seperti ditulis pengguna." if name == "ambil_kota" else "The full address exactly as written.")}, [p])
CALCS = [("kalkulator", "ekspresi", "Hitung ekspresi aritmetika (+ - * / dan kurung). Pakai angka polos tanpa titik ribuan."),
         ("hitung_rumus", "rumus", "Mengevaluasi rumus matematika sederhana, mis. '(5 + 3) * 2'."),
         ("math_eval", "expr", "Evaluate a basic arithmetic expression such as '(120 - 30) / 4'."),
         ("calculate", "expression", None)]
for name, p, desc in CALCS:
    if desc: reg(name, desc, {p: S("Ekspresi aritmetika." if name != "math_eval" else "Arithmetic expression.")}, [p])
T4["calculate"] = TL.T["calculate"]

# ---------- targets that take a date ----------
reg("cek_slot_reservasi", "Cek ketersediaan slot reservasi (meja restoran, ruang meeting, lapangan, studio, salon) pada tanggal tertentu.",
    {"layanan": S("Jenis tempat/layanan, tulis seperti yang disebut pengguna."), "tanggal": S("Tanggal YYYY-MM-DD."),
     "jam": S("Opsional. Jam mulai HH:MM (24 jam)."), "peserta": I("Opsional. Jumlah orang.")}, ["layanan", "tanggal"])
reg("ramalan_cuaca", "Prakiraan cuaca sebuah kota untuk rentang tanggal.",
    {"kota": S("Nama kota."), "tanggal_awal": S("YYYY-MM-DD."), "tanggal_akhir": S("YYYY-MM-DD; sama dengan tanggal_awal untuk satu hari.")}, ["kota", "tanggal_awal", "tanggal_akhir"])
reg("ringkasan_transaksi_harian", "Ringkasan transaksi toko untuk satu tanggal.", {"tanggal": S("YYYY-MM-DD.")}, ["tanggal"])
reg("check_room_availability", "Check availability of a bookable room or space on a date.",
    {"room_type": S("Room or space, as the user names it."), "date": S(DATE), "start_time": S("Optional. " + TIME), "guests": I("Optional. Number of people.")}, ["room_type", "date"])
reg("jadwal_praktik_dokter", "Lihat jadwal praktik dokter spesialis pada tanggal tertentu.",
    {"spesialis": S("Spesialisasi dokter, mis. gigi, anak, kulit."), "tanggal": S("YYYY-MM-DD.")}, ["spesialis", "tanggal"])
DATE_TARGETS = ["cek_slot_reservasi", "ramalan_cuaca", "ringkasan_transaksi_harian", "check_room_availability", "jadwal_praktik_dokter",
                "create_reminder", "book_hotel", "book_flight", "add_calendar_event"]
for k in ("create_reminder", "book_hotel", "book_flight", "add_calendar_event"): T4[k] = TL.T[k]

# ---------- shipping target (with address helper) ----------
COURIERS = TL.COURIERS
reg("cek_ongkir", "Cek ongkos kirim paket ke sebuah kota tujuan.", {"kota_tujuan": S("Nama kota tujuan."), "berat_kg": N("Berat paket (kg)."),
    "kurir": S("Opsional. Kurir, salah satu nilai enum.", enum=COURIERS)}, ["kota_tujuan", "berat_kg"])
# ---------- courier status (stated courier beats the prefix) ----------
reg("cek_status_paket", "Cek status pengiriman paket berdasarkan kurir dan nomor resi.",
    {"kurir": S("Kurir yang disebut pengguna, salah satu nilai enum.", enum=COURIERS), "nomor_resi": S("Nomor resi persis seperti ditulis pengguna.")}, ["kurir", "nomor_resi"])
reg("shipment_status", "Get the delivery status of a parcel.", {"carrier": S("Carrier named by the user; one of the enum values.", enum=COURIERS),
    "waybill": S("Waybill / tracking number exactly as written.")}, ["carrier", "waybill"])

# ---------- business data tools (period enums) ----------
P_ID = ["hari ini", "kemarin", "minggu ini", "bulan ini", "bulan lalu"]
P_SNAKE = ["hari_ini", "kemarin", "minggu_ini", "bulan_ini", "bulan_lalu"]
P_EN = ["today", "yesterday", "this_week", "this_month", "last_month"]
BRANCHES = ["Bekasi", "Depok", "Bogor", "Tangerang", "Cikarang"]
DATA_TOOLS = {
 "ringkasan_penjualan": ("Ringkasan penjualan (jumlah transaksi dan total rupiah) untuk satu periode.", "periode", P_ID, "toko", "total_rupiah", "penjualan"),
 "rekap_omzet": ("Rekap omzet (pendapatan kotor) untuk satu periode, semua outlet atau satu outlet.", "rentang", P_SNAKE, "outlet", "omzet", "omzet"),
 "get_revenue": ("Get revenue for a period, all branches or one branch.", "period", P_EN, "branch", "revenue_idr", "omzet"),
 "data_prospek": ("Jumlah prospek/leads yang masuk dalam satu periode, bisa difilter per kanal.", "periode", P_ID, "kanal", "jumlah_prospek", "prospek"),
 "total_pengeluaran": ("Total pengeluaran operasional untuk satu periode.", "periode", P_SNAKE, "kategori", "total_pengeluaran", "pengeluaran"),
 "jumlah_pengunjung": ("Jumlah pengunjung toko untuk satu periode.", "periode", P_ID, "outlet", "pengunjung", "pengunjung"),
}
for name, (desc, pk, enum, opt, _, _) in DATA_TOOLS.items():
    props = {pk: S(("Periode, salah satu: " if not name.startswith("get_") else "Period, one of: ") + ", ".join(f"'{e}'" for e in enum) + ".", enum=enum)}
    props[opt] = S("Opsional." if not name.startswith("get_") else "Optional.")
    reg(name, desc, props, [pk])

# ---------- shop tools, all-optional / verbatim ----------
reg("jadwal_operasional", "Jam buka-tutup toko. Tanpa argumen: jadwal outlet utama hari ini.",
    {"hari": S("Opsional: nama hari, 'hari ini', 'besok', atau YYYY-MM-DD."), "outlet": S("Opsional: nama outlet/cabang.")}, [])
reg("cek_ketersediaan_barang", "Cek stok barang termasuk varian. Isi nama_barang persis seperti disebut pembeli.",
    {"nama_barang": S("Nama barang lengkap seperti ditulis pembeli."), "warna": S("Opsional."), "ukuran": S("Opsional."), "jumlah": I("Opsional. Jumlah yang ingin dibeli.")}, ["nama_barang"])
reg("info_promo", "Promo aktif. Tanpa argumen: semua promo yang berlaku.", {"produk": S("Opsional: nama produk."), "kode_voucher": S("Opsional: kode voucher.")}, [])
reg("store_hours", "Opening hours. With no arguments: the main store today.", {"day": S("Optional: weekday name, 'today', 'tomorrow' or YYYY-MM-DD."), "branch": S("Optional.")}, [])

# ================= sampling =================
def anchor(r):
    lo, hi = r.choice(SP.TRAIN_ANCHORS); return sample_anchor(r, lo, hi)
def tools_with(r, needed, pool=None, k=(3, 7)):
    pool = pool or (list(T4) + TL.TRAIN_TOOLS_V3)
    names = list(dict.fromkeys(needed)); sib = {d[0] for d in DATE_HELPERS} | {d[0] for d in ADDR_HELPERS} | {c[0] for c in CALCS}
    others = [t for t in dict.fromkeys(pool) if t not in names and t in ALL and t not in sib]   # never two date resolvers / two calculators
    names += r.sample(others, max(0, r.randint(*k) - len(names))); r.shuffle(names); return names
ALL = {**TL.T, **T4}
def step(tool, args, match, result): return {"tool": tool, "args": args, "match": match, "result": result}
def fmt_rp(v): return "Rp" + dots(int(v)) if v == int(v) else "Rp" + f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
def fmt_num(v, L):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s.replace(".", ",") if L == "id" else s
def id_date(d, L): return (f"{d.day} {BULAN[d.month-1]} {d.year}" if L == "id" else f"{MONTHS[d.month-1]} {d.day}, {d.year}")

SYS_DATE = SYS_NODATE = None
def sys_mode(r, has_helper):
    u = r.random()
    if not has_helper: return "date"
    return "date" if u < .45 else ("nodate_instr" if u < .75 else "nodate")

PLACES = {"id": [("meja", "meja"), ("ruang meeting", "ruang meeting"), ("lapangan badminton", "lapangan badminton"), ("studio musik", "studio musik"),
                 ("private room", "private room"), ("salon untuk creambath", "creambath"), ("ruang VIP", "ruang vip"), ("gazebo", "gazebo"), ("lapangan tenis", "lapangan tenis")],
          "en": [("meeting room", "meeting room"), ("private dining room", "private dining"), ("tennis court", "tennis court"), ("recording studio", "recording studio")]}
DATE_KINDS = ["tomorrow", "dayafter", "ndays", "week", "this_wd", "next_wd", "abs_month", "ddmm", "eom", "first_next"]

def f_chain_date(r, L):
    a = anchor(r); h = r.choice(DATE_HELPERS if L == "id" else [d for d in DATE_HELPERS if d[0] in ("resolve_date", "date_from_phrase")] + [DATE_HELPERS[0]])
    hname, hp, href, _, hkey = h
    dp, dg, dk = sample_date(r, a, L, kinds=DATE_KINDS)
    s1 = step(hname, {hp: dp}, {hp: "=" + dp}, {hp: dp, hkey: dg})
    tgt = r.choice(DATE_TARGETS + ["cek_slot_reservasi", "ramalan_cuaca", "create_reminder", "check_room_availability"])
    d = dt.date.fromisoformat(dg); must = [dp]; tags = ["v4:chain_date", "date:" + dk, "helper:" + hname]
    if tgt == "cek_slot_reservasi" or tgt == "check_room_availability":
        pw, pm = r.choice(PLACES[L]); tp, tg, tk = sample_time(r, L); pax = r.choice([None, 2, 4, 6, 10, 15, 25])
        if tgt == "cek_slot_reservasi":
            args = {"layanan": pw, "tanggal": dg, "jam": tg}; m = {"layanan": "~" + pm, "tanggal": dg, "jam": tg}
            if pax: args["peserta"] = pax; m["peserta"] = pax
        else:
            args = {"room_type": pw, "date": dg, "start_time": tg}; m = {"room_type": "~" + pm, "date": dg, "start_time": tg}
            if pax: args["guests"] = pax; m["guests"] = pax
        ppl = (f"{pax} orang" if L == "id" else f"{pax} people") if pax else None
        intent = f"check whether a {pw} is available on {dp} at {tp}" + (f" for {ppl}" if ppl else ""); must += [pw, tp] + ([ppl] if ppl else [])
        res = {"tersedia": True, "slot": tg} if r.random() < .7 else {"tersedia": False, "slot_lain": [f"{(int(tg[:2]) + 1) % 24:02d}:00"]}
        final = [id_date(d, L)] if r.random() < .5 else []
    elif tgt == "ramalan_cuaca":
        c = r.choice(CITIES); args = {"kota": c, "tanggal_awal": dg, "tanggal_akhir": dg}; m = {"kota": "~" + c.lower(), "tanggal_awal": dg, "tanggal_akhir": dg}
        intent = f"ask the weather forecast in {c} for {dp}"; must += [c]
        w = r.choice(["cerah berawan", "hujan ringan", "hujan lebat", "berawan", "cerah"]); res = {"kota": c, "ramalan": [{"tanggal": dg, "kondisi": w, "suhu_c": r.randint(22, 34)}]}; final = [w] if L == "id" else []
    elif tgt == "ringkasan_transaksi_harian":
        args = {"tanggal": dg}; m = {"tanggal": dg}; intent = f"(shop owner) ask the transaction summary for {dp}"; v = r.randint(15, 400) * 25000
        res = {"tanggal": dg, "jumlah_transaksi": r.randint(8, 120), "total_rupiah": v}; final = [fmt_rp(v)]
    elif tgt == "jadwal_praktik_dokter":
        sp_w, sp = r.choice([("dokter gigi", "gigi"), ("dokter anak", "anak"), ("dokter kulit", "kulit"), ("dokter mata", "mata"), ("dokter THT", "tht")])
        args = {"spesialis": sp, "tanggal": dg}; m = {"spesialis": "~" + sp, "tanggal": dg}; intent = f"ask the {sp_w} practice schedule on {dp}"; must += [sp_w]
        res = {"spesialis": sp, "tanggal": dg, "jadwal": [{"dokter": "dr. " + r.choice(FIRST), "jam": "09:00-12:00"}]}; final = ["09:00"]
    elif tgt == "create_reminder":
        tp, tg, tk = sample_time(r, L); task = r.choice(SP.TASKS[L]); args = {"title": task, "date": dg, "time": tg}; m = {"date": dg, "time": tg}
        intent = f"set a reminder on {dp} at {tp} about: {task}"; must += [tp, task]; res = {"status": "success", "id": f"R{r.randint(100, 999)}"}; final = []
    elif tgt == "book_hotel":
        c = r.choice(CITIES); nw, nv = r.choice(SP.NIGHTS[L]); pw, pv = r.choice(SP.PAX[L])
        args = {"city": c, "check_in": dg, "nights": nv, "guests": pv}; m = {"city": "~" + c.lower(), "check_in": dg, "nights": nv, "guests": pv}
        intent = f"book a hotel in {c}, check-in {dp}, {nw}, guests: {pw}"; must += [c, nw, pw]; res = {"status": "confirmed", "booking_code": f"HT{r.randint(10000, 99999)}"}; final = [res["booking_code"]]
    elif tgt == "book_flight":
        c1, c2 = r.sample(CITIES, 2); pw, pv = r.choice(SP.PAX[L])
        args = {"origin": c1, "destination": c2, "date": dg, "passengers": pv}; m = {"origin": "~" + c1.lower(), "destination": "~" + c2.lower(), "date": dg, "passengers": pv}
        intent = f"book a flight from {c1} to {c2} on {dp}, passengers: {pw}"; must += [c1, c2, pw]; res = {"status": "confirmed", "pnr": "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(6))}; final = [res["pnr"]]
    else:
        tp, tg, tk = sample_time(r, L); du, dv = r.choice(SP.DURS[L]); t = r.choice(SP.TASKS[L])
        args = {"title": t, "date": dg, "start_time": tg, "duration_minutes": dv}; m = {"date": dg, "start_time": tg, "duration_minutes": dv}
        intent = f"add a calendar event '{t}' on {dp} at {tp}, {du}"; must += [tp, du, t]; res = {"status": "success"}; final = []
    s2 = step(tgt, args, m, res)
    return dict(anchor=a.isoformat(), intent=intent, must=must, steps=[s1, s2], final_must=final, tags=tags + ["target:" + tgt],
                tools=tools_with(r, [hname, tgt]), sys=sys_mode(r, True), helper=hname, allow_extra={hname: [href] if href else []})

def f_date_only(r, L):
    """'what date is X' / 'X itu hari apa' -> helper only."""
    a = anchor(r); h = r.choice(DATE_HELPERS); hname, hp, href, _, hkey = h
    dp, dg, dk = sample_date(r, a, L, kinds=DATE_KINDS); d = dt.date.fromisoformat(dg)
    q = r.choice(["ask which exact date that is", "ask what day of the week that falls on", "ask for that date in YYYY-MM-DD"])
    intent = f"the user mentions '{dp}' and asks: {q}"
    fm = [dg] if "YYYY" in q else ([HARI[d.weekday()] if L == "id" else DAYS[d.weekday()]] if "week" in q else [str(d.day)])
    return dict(anchor=a.isoformat(), intent=intent, must=[dp], steps=[step(hname, {hp: dp}, {hp: "=" + dp}, {hp: dp, hkey: dg})], final_must=fm,
                tags=["v4:date_only", "date:" + dk], tools=tools_with(r, [hname]), sys=sys_mode(r, True), helper=hname, allow_extra={hname: [href] if href else []})

STREETS = ["Jl. Melati No. 8", "Jl. Cendrawasih Raya No. 21", "Jl. Gatot Subroto Kav. 3", "Jl. Diponegoro No. 45", "Jl. Kenanga Blok C2 No. 7",
           "Perumahan Griya Asri Blok B/14", "Jl. Ahmad Yani No. 102", "Gg. Mawar II No. 5", "Komplek Taman Sari Blok F No. 9"]
KEC = {"Bandung": ["Kec. Coblong", "Kec. Antapani"], "Surabaya": ["Kec. Wonokromo", "Kec. Rungkut"], "Medan": ["Kec. Medan Baru"], "Makassar": ["Kec. Panakkukang"],
       "Semarang": ["Kec. Tembalang"], "Yogyakarta": ["Kec. Gondokusuman"], "Denpasar": ["Kec. Denpasar Selatan"], "Palembang": ["Kec. Ilir Timur I"], "Balikpapan": ["Kec. Balikpapan Kota"],
       "Malang": ["Kec. Lowokwaru"], "Pontianak": ["Kec. Pontianak Kota"], "Manado": ["Kec. Wenang"]}
def f_chain_addr(r, L):
    a = anchor(r); city = r.choice(list(KEC)); addr = f"{r.choice(STREETS)}, RT 0{r.randint(1, 9)}/RW 0{r.randint(1, 9)}, {r.choice(KEC[city])}, {city}"
    if r.random() < .5: addr += f" {r.randint(10, 99)}{r.randint(100, 999)}"
    h = ADDR_HELPERS[0] if L == "id" or r.random() < .3 else ADDR_HELPERS[1]; hname, hp, _, hkey = h
    wp, wv = r.choice(S3.WEIGHTS[L]); kur = r.choice([None, None] + list(S3.COURIER_SURF))
    args = {"kota_tujuan": city, "berat_kg": wv}; m = {"kota_tujuan": "~" + city.lower(), "berat_kg": wv}; must = [addr, wp]
    intent = f"ask the shipping cost of a {wp} parcel to this address: {addr}"
    if kur: sf = r.choice(S3.COURIER_SURF[kur]); args["kurir"] = kur; m["kurir"] = kur; must.append(sf); intent += f", via {sf}"
    cost = r.randint(9, 60) * 1000
    return dict(anchor=a.isoformat(), intent=intent, must=must, steps=[step(hname, {hp: addr}, {hp: "~" + addr.split(",")[0].lower()}, {hkey: city}),
                step("cek_ongkir", args, m, {"kota_tujuan": city, "ongkir": cost, "estimasi_hari": r.randint(1, 5)})], final_must=[fmt_rp(cost)],
                tags=["v4:chain_addr"], tools=tools_with(r, [hname, "cek_ongkir"]), sys="date", helper=hname, allow_extra={})

def data_res(r, name, pval, extra=None):
    desc, pk, enum, opt, key, kind = DATA_TOOLS[name]
    v = {"omzet": r.randint(40, 990) * 100000, "penjualan": r.randint(40, 990) * 100000, "prospek": r.randint(40, 900), "pengeluaran": r.randint(10, 400) * 100000,
         "pengunjung": r.randint(100, 5000)}[kind]
    res = {pk: pval, key: v}
    if kind == "penjualan": res["jumlah_transaksi"] = r.randint(50, 900)
    return res, v
PER_WORDS = {"id": {0: ["hari ini"], 1: ["kemarin"], 2: ["minggu ini"], 3: ["bulan ini"], 4: ["bulan lalu", "bulan kemarin"]},
             "en": {0: ["today"], 1: ["yesterday"], 2: ["this week"], 3: ["this month"], 4: ["last month"]}}
def f_chain_calc(r, L):
    a = anchor(r); calc = r.choice(CALCS); cname, cp = calc[0], calc[1]
    pool = [n for n in DATA_TOOLS if (n == "get_revenue") == (L == "en" and r.random() < .6)] or list(DATA_TOOLS)
    name = r.choice(pool); desc, pk, enum, opt, key, kind = DATA_TOOLS[name]
    noun = {"omzet": r.choice(["omzet", "pendapatan"]) if L == "id" else "revenue", "penjualan": "penjualan" if L == "id" else "sales", "prospek": "leads" if r.random() < .5 else "prospek",
            "pengeluaran": "pengeluaran" if L == "id" else "expenses", "pengunjung": "pengunjung" if L == "id" else "visitors"}[kind]
    kind_q = r.choice(["growth", "growth", "target" if kind != "pengeluaran" else "growth", "profit" if kind in ("omzet", "penjualan") else "growth", "conv" if kind == "prospek" else "avg" if kind == "penjualan" else "growth", "branches" if kind in ("omzet", "pengunjung") else "growth"])
    i1, i2 = r.choice([(3, 4), (0, 1), (3, 4)]); w1, w2 = r.choice(PER_WORDS[L][i1]), r.choice(PER_WORDS[L][i2])
    steps = []; tags = ["v4:chain_calc", "calc:" + kind_q, "data:" + name]
    if kind_q == "growth":
        r1, A = data_res(r, name, enum[i1]); r2, B = data_res(r, name, enum[i2])
        steps = [step(name, {pk: enum[i1]}, {pk: enum[i1]}, r1), step(name, {pk: enum[i2]}, {pk: enum[i2]}, r2)]
        expr = f"({A} - {B}) / {B} * 100"; intent = f"ask by how many percent the {noun} of {w1} rose or fell compared to {w2}"; must = [w1, w2]
    elif kind_q == "target":
        r1, A = data_res(r, name, enum[3]); tgt = int(A * r.choice([1.1, 1.25, 1.5, 0.9, 2])); tgt = int(round(tgt, -5)) if tgt > 1e6 else int(round(tgt, -1))
        tp = (SP_amount(tgt, L) if tgt > 1e6 else str(tgt)); w1 = r.choice(PER_WORDS[L][3])
        steps = [step(name, {pk: enum[3]}, {pk: enum[3]}, r1)]; expr = f"{A} / {tgt} * 100"
        intent = f"the {noun} target for {w1} is {tp}; ask what percent of the target has been reached"; must = [w1, tp]
    elif kind_q == "profit":
        r1, A = data_res(r, name, enum[3]); c = int(A * r.uniform(.3, .7)); c = int(round(c, -5)); cp_ = SP_amount(c, L); w1 = r.choice(PER_WORDS[L][3])
        steps = [step(name, {pk: enum[3]}, {pk: enum[3]}, r1)]; expr = f"{A} - {c}"
        intent = f"the cost of goods for {w1} was {cp_}; ask the gross profit from the {noun}"; must = [w1, cp_]
    elif kind_q == "conv":
        r1, A = data_res(r, name, enum[3]); c = max(1, int(A * r.uniform(.05, .4))); w1 = r.choice(PER_WORDS[L][3])
        steps = [step(name, {pk: enum[3]}, {pk: enum[3]}, r1)]; expr = f"{c} / {A} * 100"
        intent = f"of all {noun} {w1}, {c} closed; ask the conversion rate in percent"; must = [w1, str(c)]
    elif kind_q == "avg":
        r1, A = data_res(r, name, enum[3]); k = r1["jumlah_transaksi"]; w1 = r.choice(PER_WORDS[L][3])
        steps = [step(name, {pk: enum[3]}, {pk: enum[3]}, r1)]; expr = f"{A} / {k}"; intent = f"ask the average value per transaction {w1}"; must = [w1]
    else:
        b1, b2 = r.sample(BRANCHES, 2); w1 = r.choice(PER_WORDS[L][3])
        r1, A = data_res(r, name, enum[3]); r1[opt] = b1; r2, B = data_res(r, name, enum[3]); r2[opt] = b2
        steps = [step(name, {pk: enum[3], opt: b1}, {pk: enum[3], opt: "~" + b1.lower()}, r1), step(name, {pk: enum[3], opt: b2}, {pk: enum[3], opt: "~" + b2.lower()}, r2)]
        expr = f"{A} + {B}"; intent = f"ask the combined {noun} of branch {b1} and branch {b2} for {w1}"; must = [w1, b1, b2]
    val = round(eval(expr), 2)
    steps.append(step(cname, {cp: expr}, {cp: ("#", val)}, {"hasil": val} if L == "id" else {"result": val}))
    fm = [fmt_num(val, L)] if kind_q in ("growth", "target", "conv") else [fmt_rp(val) if kind_q != "branches" or kind != "pengunjung" else dots(int(val))]
    if kind_q == "avg": fm = [fmt_rp(round(val))]
    return dict(anchor=a.isoformat(), intent=intent, must=must, steps=steps, final_must=fm, tags=tags, tools=tools_with(r, [name, cname], pool=list(T4)), sys="date", helper=None, allow_extra={})
def SP_amount(v, L):
    if L == "id":
        if v % 1000000 == 0: return f"{v // 1000000} juta" if r_bool() else f"{v // 1000000}jt"
        return "Rp" + dots(v)
    return "IDR " + f"{v:,}"
_rb = random.Random(5)
def r_bool(): return _rb.random() < .5

UNITS_ID = [("lusin", 12), ("kodi", 20), ("gros", 144), ("rim", 500), ("pasang", 2), ("setengah lusin", 6)]
ITEMS = {"lusin": ["piring", "gelas", "pensil", "kaos kaki"], "kodi": ["sarung", "kain batik", "handuk", "kaos"], "gros": ["kancing", "jarum pentul"],
         "rim": ["kertas HVS", "kertas folio"], "pasang": ["sepatu", "sandal", "anting"], "setengah lusin": ["mangkuk", "sendok"]}
def f_calc_direct(r, L):
    a = anchor(r); calc = r.choice(CALCS); cname, cp = calc[0], calc[1]; k = r.choice(["unit", "unit", "pay_disc", "disc_amt", "change", "split"])
    if L == "en" and k == "unit": k = "pay_disc"
    if k == "unit":
        u, m = r.choice(UNITS_ID); it = r.choice(ITEMS[u]); n = r.randint(2, 9) if not u.startswith("setengah") else 1; br = r.randint(1, 9)
        qty = f"{n} {u}" if not u.startswith("setengah") else u
        verb = r.choice(["rusak", "pecah", "hilang", "terjual", "dipakai"])
        expr = f"{n} * {m} - {br}" if not u.startswith("setengah") else f"{m} - {br}"; alts = [expr, f"{n*m} - {br}"]
        intent = f"they bought {qty} {it}, {br} {r.choice(['buah', 'biji', 'pcs'])} {verb}; ask how many pieces are left"; must = [qty, str(br)]
    elif k in ("pay_disc", "disc_amt"):
        p, v, _ = sample_amount(r, L, big=False); pc = r.choice([10, 15, 20, 25, 30, 40, 50, 70]); ps = f"{pc}%"
        if k == "pay_disc": expr = f"{v} - {v} * {pc} / 100"; intent = f"an item costs {p} with a {ps} discount; ask how much they have to pay"
        else: expr = f"{v} * {pc} / 100"; intent = f"ask how much the {ps} discount on {p} is in rupiah"
        must = [p, ps]
    elif k == "change":
        paid = r.choice([50000, 100000, 200000]); pp = {50000: "50rb", 100000: "100 ribu", 200000: "200rb"}[paid] if L == "id" else f"IDR {paid:,}"
        cost = r.randint(5, paid // 1000 - 1) * 1000 + r.choice([0, 500]); cs = ("Rp" + dots(cost)) if L == "id" else f"IDR {cost:,}"
        expr = f"{paid} - {cost}"; intent = f"they paid {pp} for groceries totaling {cs}; ask the change"; must = [pp, cs]
    else:
        p, v, _ = sample_amount(r, L, big=r.random() < .3); n = r.choice([3, 4, 6, 7]); nw = (f"{n} orang") if L == "id" else f"{n} people"
        expr = f"{v} / {n}"; intent = f"split a bill of {p} among {nw}; ask each share"; must = [p, nw]
    val = round(eval(expr), 2); fm = [fmt_num(val, L) if k == "unit" else fmt_rp(round(val))]
    return dict(anchor=a.isoformat(), intent=intent, must=must, steps=[step(cname, {cp: expr}, {cp: ("#", val)}, {"hasil": val})], final_must=fm,
                tags=["v4:calc_direct", "calc:" + k], tools=tools_with(r, [cname]), sys="date", helper=None, allow_extra={})

PRODUCTS = ["kemeja batik lengan panjang", "celana chino", "jaket parasut", "sandal jepit karet", "tumbler stainless", "rok plisket", "gamis katun",
            "sepatu lari", "dompet kulit", "topi bucket", "mukena travel", "sprei katun jepang", "kerudung segi empat", "sweater rajut", "botol minum anak",
            "kaos kaki olahraga", "kabel data type-C", "helm bogo", "jas hujan ponco", "tas selempang", "celana kulot", "kemeja oxford", "piyama satin"]
COLORS = ["hitam", "putih", "navy", "maroon", "sage", "abu-abu", "krem", "mocca", "hijau army", "dusty pink"]
SIZES = ["S", "M", "L", "XL", "XXL", "39", "40", "41", "43", "all size"]
VOUCHERS = ["PAYDAY", "GAJIAN10", "ONGKIRFREE", "BARU20", "MERDEKA17", "RAMADAN30", "KILAT15", "AKHIRTAHUN"]
def f_optional(r, L):
    a = anchor(r); k = r.choice(["hours0", "hours_day", "hours_branch", "stock", "stock", "promo0", "promo_prod", "promo_code"])
    if L == "en": k = r.choice(["hours0", "hours_day", "hours_branch"])
    if k.startswith("hours"):
        tname = "jadwal_operasional" if L == "id" else "store_hours"; dk, ok = ("hari", "outlet") if L == "id" else ("day", "branch")
        if k == "hours0": args, intent, must = {}, r.choice(["ask what time the shop opens (no day, no branch mentioned)", "ask until what time the shop is open (no day, no branch)"]), []
        elif k == "hours_day":
            w = r.choice((["hari ini", "besok"] + [h for h in HARI]) if L == "id" else ["today", "tomorrow"] + DAYS); args = {dk: w}; intent = f"ask whether the shop opens on {w} and its hours"; must = [w]
        else: b = r.choice(BRANCHES); args = {ok: b}; intent = f"ask the opening hours of the {b} branch"; must = [b]
        m = {kk: "=" + vv for kk, vv in args.items()}; res = {"buka": "09:00", "tutup": r.choice(["21:00", "22:00", "20:30"])}; fm = [res["tutup"]]
    elif k == "stock":
        p = r.choice(PRODUCTS); args = {"nama_barang": p}; must = [p]; extra = []
        if r.random() < .6: c = r.choice(COLORS); args["warna"] = c; must.append(c); extra.append(f"color {c}")
        if r.random() < .5: s = r.choice(SIZES); args["ukuran"] = s; must.append(("ukuran " if s[0].isalpha() else "nomor ") + s); extra.append(f"size {s}")
        if r.random() < .25: q = r.choice([12, 24, 50, 100]); args["jumlah"] = q; must.append(f"{q} pcs"); extra.append(f"{q} pcs (bulk)")
        tname = "cek_ketersediaan_barang"; m = {kk: ("=" + vv if isinstance(vv, str) else vv) for kk, vv in args.items()}
        intent = f"a shopper on WhatsApp asks whether '{p}' is in stock" + (" (" + ", ".join(extra) + ")" if extra else "") + "; use the product name exactly"
        res = {"tersedia": r.random() < .7, "stok": r.randint(0, 80)}; fm = []
    else:
        tname = "info_promo"
        if k == "promo0": args, intent, must = {}, "ask what promos are currently running (no product named)", []
        elif k == "promo_prod": p = r.choice(PRODUCTS); args = {"produk": p}; intent = f"ask whether '{p}' has any promo or discount"; must = [p]
        else: v = r.choice(VOUCHERS); args = {"kode_voucher": v}; intent = f"ask whether voucher code {v} can still be used"; must = [v]
        m = {kk: "=" + vv for kk, vv in args.items()}; res = {"promo": [{"nama": "Diskon 10%", "berlaku_sampai": "akhir bulan"}]}; fm = []
    return dict(anchor=a.isoformat(), intent=intent, must=must, steps=[step(tname, args, m, res)], final_must=fm, tags=["v4:optional", "opt:" + k],
                tools=tools_with(r, [tname], pool=list(T4)), sys="date" if r.random() < .5 else "nodate", helper=None, allow_extra={}, strict_keys=True)

PREFIX = {"JNE": lambda r: "".join(str(r.randint(0, 9)) for _ in range(r.choice([12, 15]))), "J&T": lambda r: "JT" + "".join(str(r.randint(0, 9)) for _ in range(10)),
          "SiCepat": lambda r: "00" + "".join(str(r.randint(0, 9)) for _ in range(10)), "AnterAja": lambda r: "1000" + "".join(str(r.randint(0, 9)) for _ in range(11)),
          "Ninja Xpress": lambda r: "NV" + "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") for _ in range(10)), "ID Express": lambda r: "IDE" + "".join(str(r.randint(0, 9)) for _ in range(9)),
          "POS Indonesia": lambda r: "P" + "".join(str(r.randint(0, 9)) for _ in range(10)) + "ID", "Lion Parcel": lambda r: "11LP" + "".join(str(r.randint(0, 9)) for _ in range(9))}
def f_courier(r, L):
    a = anchor(r); stated = r.choice(list(S3.COURIER_SURF)); sf = r.choice(S3.COURIER_SURF[stated])
    pref = r.choice([c for c in PREFIX if c != stated]) if r.random() < .6 else stated; resi = PREFIX[pref](r)
    tname, ck, rk = ("cek_status_paket", "kurir", "nomor_resi") if L == "id" or r.random() < .3 else ("shipment_status", "carrier", "waybill")
    res = {"status": r.choice(["dalam perjalanan", "sudah diterima", "di gudang transit"]) if L == "id" else r.choice(["in transit", "delivered"]), "kota_terakhir": r.choice(CITIES)}
    return dict(anchor=a.isoformat(), intent=f"track parcel with {sf} tracking number {resi} (the user explicitly names {sf} as the courier; write it exactly as '{sf}')", must=[sf, resi],
                steps=[step(tname, {ck: stated, rk: resi}, {ck: stated, rk: resi}, res)], final_must=[res["status"]], tags=["v4:courier", "prefix_mismatch" if pref != stated else "prefix_match"],
                tools=tools_with(r, [tname]), sys="date", helper=None, allow_extra={})

def f_monthend(r, L):
    a = S3.month_end_anchor(r); intent, must, calls, tags = r.choice(S3.DATE_GENS)(r, a, L)
    c = calls[0]; m = {k: v for k, v in c["spec"].items()}
    return dict(anchor=a.isoformat(), intent=intent, must=must, steps=[step(c["tool"], c["args"], m, {"status": "success"})], final_must=[], tags=tags + ["v4:monthend"],
                tools=tools_with(r, [c["tool"]], pool=TL.TRAIN_TOOLS_V3), sys="date", helper=None, allow_extra={})

NEAR = {  # (intent, offered tools that look related but cannot do it)
 "id": [("asks to cancel/delete a reminder they made earlier (no tool can delete reminders)", ["create_reminder", "set_alarm"]),
        ("asks to reschedule an already-booked flight to another date (no change/reschedule tool)", ["book_flight", "book_hotel"]),
        ("asks to delete an old note (only creating notes is possible)", ["create_note", "add_calendar_event"]),
        ("asks to refund an e-wallet top-up they did by mistake (no refund tool)", ["topup_ewallet", "check_balance"]),
        ("asks to phone (voice call) their mother right now (only chat messages can be sent)", ["send_message", "lookup_contact"]),
        ("asks to pay their credit-card bill (bill types offered: electricity, water, BPJS, internet only)", ["pay_bill", "transfer_money"]),
        ("asks for the US dollar exchange rate on a specific past date last year (the tool only gives today's rate)", ["get_exchange_rate", "convert_currency"]),
        ("asks the shipping cost with Paxel (not one of the supported couriers)", ["check_shipping_cost", "cek_ongkir"]),
        ("asks to translate the text in a photo they will send (the translate tool needs the text itself, no image)", ["translate_text"]),
        ("asks for the current price of BBCA stock (no stock tool; only currency tools)", ["get_exchange_rate", "convert_currency", "kalkulator"]),
        ("asks to book a train ticket (only flight and ride tools exist)", ["book_flight", "book_ride", "book_hotel"]),
        ("asks to transfer money to a friend but does not say the amount (ask for it)", ["transfer_money", "lookup_contact"]),
        ("asks to book a hotel in Bali but gives no check-in date or number of nights (ask for them)", ["book_hotel"]),
        ("asks to set a reminder to pay the rent but gives no date or time (ask)", ["create_reminder"]),
        ("thanks the assistant for the help earlier and says goodbye", ["create_reminder", "get_weather", "kalkulator"]),
        ("asks what the capital of East Kalimantan's new capital city project is called (general knowledge, answer directly)", ["get_news", "kalkulator"]),
        ("asks for a recommendation whether to save in gold or mutual funds (opinion)", ["get_exchange_rate", "check_balance"]),
        ("asks how many days February has in a leap year (answer directly; no tool needed)", ["konversi_tanggal", "create_reminder"]),
        ("asks to check the stock of an item in a different shop's marketplace listing (only this shop's stock tool exists) - explain", ["cek_ketersediaan_barang", "info_promo"]),
        ("asks for the weather that happened last week (only forecasts are available)", ["ramalan_cuaca", "get_weather"])],
 "en": [("asks to cancel a reminder created earlier (no delete tool)", ["create_reminder", "set_alarm"]),
        ("asks to change the date of an existing flight booking (no reschedule tool)", ["book_flight"]),
        ("asks for yesterday's closing price of a stock (no stock tool offered)", ["get_exchange_rate", "math_eval"]),
        ("asks to book a hotel but gives no city or dates (ask for them)", ["book_hotel", "book_flight"]),
        ("asks for a joke to cheer them up", ["get_news", "calculate"]),
        ("asks to translate an attached voice note (no audio tool)", ["translate_text"]),
        ("asks to pay a parking ticket fine (bill types: electricity, water, BPJS, internet)", ["pay_bill"])]}
def f_abstain(r, L):
    a = anchor(r); intent, near = r.choice(NEAR[L])
    return dict(anchor=a.isoformat(), intent=intent, must=[], steps=[], final_must=[], tags=["v4:abstain_near", "notool"],
                tools=tools_with(r, near, k=(2, 6)), sys="date", helper=None, allow_extra={})

FAMILIES = [(f_chain_date, 26), (f_date_only, 4), (f_chain_addr, 4), (f_chain_calc, 20), (f_calc_direct, 9), (f_optional, 11), (f_abstain, 10), (f_courier, 7), (f_monthend, 9)]
def sample_spec_v4(r, i):
    fam = r.choices([f for f, _ in FAMILIES], [w for _, w in FAMILIES])[0]
    L = "en" if r.random() < .2 else "id"
    if fam in (f_chain_addr, f_calc_direct) and L == "en" and r.random() < .7: L = "id"
    reg_ = "en" if L == "en" else r.choice(["formal", "casual", "casual", "slang", "codemix"])
    s = fam(r, L); s.update(sid=i, lang=L, register=reg_, family=fam.__name__, contact=None)
    s["kind"] = "notool" if not s["steps"] else ("chain" if len(s["steps"]) > 1 else "single")
    return s

if __name__ == "__main__":
    import collections
    r = random.Random(4); sp = [sample_spec_v4(r, i) for i in range(3000)]
    print(collections.Counter(s["family"] for s in sp)); print(collections.Counter(s["lang"] for s in sp))
    for s in sp[:6]: print(json.dumps({k: s[k] for k in ("family", "lang", "intent", "must", "steps", "final_must", "sys")}, ensure_ascii=False, default=str)[:700]); print()
