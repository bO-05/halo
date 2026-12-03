"""IDTC v0 tool schemas (shared by ID and EN prompts; only the user turn changes)."""
SYSTEM = ("You are a helpful assistant for a user in Indonesia. Today is Wednesday, 2026-10-07 "
          "(Asia/Jakarta). Use the provided tools when an action or lookup is needed and fill every "
          "argument exactly in the format its description asks for. If required information is "
          "missing or no tool is needed, reply in text without calling a tool.")

def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}
S = lambda d, **k: {"type": "string", "description": d, **k}
I = lambda d: {"type": "integer", "description": d}
N = lambda d: {"type": "number", "description": d}
DATE = "Date in YYYY-MM-DD format."
TIME = "Time in 24-hour HH:MM format."
TOOLS = [
 fn("transfer_money", "Transfer money from the user's bank account to another bank account.",
    {"recipient_name": S("Account holder name."),
     "bank": S("Destination bank.", enum=["BCA","BNI","BRI","Mandiri","BSI","CIMB","Jago","SeaBank"]),
     "account_number": S("Destination account number, digits only."),
     "amount_idr": I("Amount in Indonesian rupiah as a plain integer, e.g. 1500000."),
     "note": S("Optional transfer note.")}, ["recipient_name","bank","account_number","amount_idr"]),
 fn("top_up_phone", "Buy phone credit (pulsa) or a mobile data package for a phone number.",
    {"phone_number": S("Indonesian mobile number in local format starting with 08, digits only, e.g. 081234567890."),
     "amount_idr": I("Nominal in rupiah as a plain integer."),
     "product": S("pulsa = phone credit, data = data/internet quota package.", enum=["pulsa","data"])},
    ["phone_number","amount_idr","product"]),
 fn("create_reminder", "Create a reminder at a specific date and time.",
    {"title": S("Short reminder text."), "date": S(DATE), "time": S(TIME)}, ["title","date","time"]),
 fn("book_ride", "Book an online ride (ojek/taxi).",
    {"pickup": S("Pickup location."), "destination": S("Destination."),
     "vehicle": S("motor = motorbike, car = car.", enum=["motor","car"]),
     "scheduled_time": S("Optional pickup time, " + TIME)}, ["pickup","destination","vehicle"]),
 fn("pay_bill", "Pay a utility or insurance bill, or buy a prepaid electricity token.",
    {"bill_type": S("Bill category.", enum=["electricity","water","bpjs","internet"]),
     "customer_id": S("Customer / meter / participant number, digits only."),
     "amount_idr": I("Optional amount in rupiah as a plain integer (for prepaid tokens).")},
    ["bill_type","customer_id"]),
 fn("search_products", "Search an online marketplace.",
    {"query": S("Search keywords."), "max_price_idr": I("Optional maximum price in rupiah, plain integer."),
     "sort": S("Sort order.", enum=["relevance","cheapest","rating"])}, ["query"]),
 fn("book_train", "Book intercity train tickets.",
    {"origin": S("Origin city."), "destination": S("Destination city."), "date": S(DATE),
     "passengers": I("Number of passengers."),
     "travel_class": S("Class.", enum=["economy","business","executive"])},
    ["origin","destination","date","passengers","travel_class"]),
 fn("send_message", "Send a chat message (WhatsApp) to a contact.",
    {"contact_name": S("Contact name as saved."), "message": S("Message text.")}, ["contact_name","message"]),
 fn("track_package", "Track a parcel shipment.",
    {"courier": S("Courier.", enum=["JNE","J&T","SiCepat","POS","AnterAja"]),
     "tracking_number": S("Tracking (resi) number.")}, ["courier","tracking_number"]),
 fn("get_prayer_times", "Get Islamic prayer times for a city and date.",
    {"city": S("City."), "date": S(DATE)}, ["city","date"]),
 fn("convert_currency", "Convert an amount between currencies.",
    {"amount": N("Amount to convert as a plain number, e.g. 2500000 or 1500."),
     "from_currency": S("ISO 4217 code, e.g. IDR."), "to_currency": S("ISO 4217 code.")},
    ["amount","from_currency","to_currency"]),
 fn("get_weather", "Get the weather forecast for a city on a date.",
    {"city": S("City."), "date": S(DATE)}, ["city","date"]),
]
