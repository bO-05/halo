"""Tool registry. EVAL_ONLY tools never appear in training data; TRAIN_ONLY never in the eval."""
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}
S = lambda d, **k: {"type": "string", "description": d, **k}
I = lambda d: {"type": "integer", "description": d}
N = lambda d: {"type": "number", "description": d}
DATE, TIME = "Date in YYYY-MM-DD format.", "Time in 24-hour HH:MM format."
BANKS = ["BCA", "BNI", "BRI", "Mandiri", "BSI", "CIMB", "Jago", "SeaBank"]
T = {}
def reg(*a): t = fn(*a); T[t["function"]["name"]] = t
# ---- shared (train + eval) ----
reg("transfer_money", "Transfer money from the user's bank account to another bank account.",
    {"recipient_name": S("Account holder name."), "bank": S("Destination bank.", enum=BANKS),
     "account_number": S("Destination account number, digits only."),
     "amount_idr": I("Amount in Indonesian rupiah as a plain integer, e.g. 1500000."), "note": S("Optional transfer note.")},
    ["recipient_name", "bank", "account_number", "amount_idr"])
reg("top_up_phone", "Buy phone credit (pulsa) or a mobile data package for a phone number.",
    {"phone_number": S("Indonesian mobile number in local format starting with 08, digits only, e.g. 081234567890."),
     "amount_idr": I("Nominal in rupiah as a plain integer."),
     "product": S("pulsa = phone credit, data = data/internet quota package.", enum=["pulsa", "data"])},
    ["phone_number", "amount_idr", "product"])
reg("create_reminder", "Create a reminder at a specific date and time.",
    {"title": S("Short reminder text."), "date": S(DATE), "time": S(TIME)}, ["title", "date", "time"])
reg("book_ride", "Book an online ride (ojek/taxi).",
    {"pickup": S("Pickup location."), "destination": S("Destination."), "vehicle": S("motor = motorbike, car = car.", enum=["motor", "car"]),
     "date": S("Optional pickup date, " + DATE), "scheduled_time": S("Optional pickup time, " + TIME)}, ["pickup", "destination", "vehicle"])
reg("pay_bill", "Pay a utility or insurance bill, or buy a prepaid electricity token.",
    {"bill_type": S("Bill category.", enum=["electricity", "water", "bpjs", "internet"]),
     "customer_id": S("Customer / meter / participant number, digits only."),
     "amount_idr": I("Optional amount in rupiah as a plain integer (for prepaid tokens).")}, ["bill_type", "customer_id"])
reg("convert_currency", "Convert an amount between currencies.",
    {"amount": N("Amount to convert as a plain number, e.g. 2500000 or 1500."),
     "from_currency": S("ISO 4217 code, e.g. IDR."), "to_currency": S("ISO 4217 code.")}, ["amount", "from_currency", "to_currency"])
reg("get_weather", "Get the weather forecast for a city on a date.", {"city": S("City."), "date": S(DATE)}, ["city", "date"])
reg("lookup_contact", "Look up a saved contact by name. Returns their phone number and bank account.",
    {"name": S("Contact name as the user refers to them.")}, ["name"])
reg("send_message", "Send a chat message (WhatsApp) to a contact.",
    {"contact_name": S("Contact name as saved."), "message": S("Message text.")}, ["contact_name", "message"])
# ---- eval only ----
reg("book_train", "Book intercity train tickets.",
    {"origin": S("Origin city."), "destination": S("Destination city."), "date": S(DATE), "passengers": I("Number of passengers."),
     "travel_class": S("Class.", enum=["economy", "business", "executive"])}, ["origin", "destination", "date", "passengers", "travel_class"])
reg("get_prayer_times", "Get Islamic prayer times for a city and date.", {"city": S("City."), "date": S(DATE)}, ["city", "date"])
reg("track_package", "Track a parcel shipment.",
    {"courier": S("Courier.", enum=["JNE", "J&T", "SiCepat", "POS", "AnterAja"]), "tracking_number": S("Tracking (resi) number.")},
    ["courier", "tracking_number"])
reg("get_stock_price", "Get the latest stock price for a ticker symbol.", {"ticker": S("Ticker symbol, e.g. AAPL or BBCA.JK.")}, ["ticker"])
reg("convert_units", "Convert a value between units.", {"value": N("Value."), "from_unit": S("Source unit, e.g. km."), "to_unit": S("Target unit.")},
    ["value", "from_unit", "to_unit"])
reg("get_local_time", "Get the current local time in a city.", {"city": S("City.")}, ["city"])
reg("send_email", "Send an email.", {"to": S("Recipient email address."), "subject": S("Subject."), "body": S("Body.")}, ["to", "subject", "body"])
reg("web_search", "Search the web.", {"query": S("Search query."), "num_results": I("Optional number of results.")}, ["query"])
# ---- train only ----
reg("book_flight", "Search and book a flight.",
    {"origin": S("Origin city."), "destination": S("Destination city."), "date": S(DATE), "passengers": I("Number of passengers.")},
    ["origin", "destination", "date", "passengers"])
reg("book_hotel", "Book a hotel room.", {"city": S("City."), "check_in": S(DATE), "nights": I("Number of nights."), "guests": I("Number of guests.")},
    ["city", "check_in", "nights", "guests"])
reg("order_food", "Order food delivery.", {"restaurant": S("Restaurant name."), "item": S("Menu item."), "quantity": I("Quantity."),
    "max_price_idr": I("Optional budget in rupiah, plain integer.")}, ["restaurant", "item", "quantity"])
reg("add_calendar_event", "Add an event to the calendar.", {"title": S("Event title."), "date": S(DATE), "start_time": S(TIME),
    "duration_minutes": I("Optional duration in minutes.")}, ["title", "date", "start_time"])
reg("set_alarm", "Set an alarm.", {"time": S(TIME), "date": S("Optional " + DATE), "label": S("Optional label.")}, ["time"])
reg("check_balance", "Check the balance of the user's bank account or e-wallet.",
    {"account": S("Which account.", enum=["BCA", "BNI", "BRI", "Mandiri", "GoPay", "OVO", "DANA", "ShopeePay"])}, ["account"])
reg("book_doctor", "Book a doctor appointment.", {"specialty": S("Specialty, e.g. dentist, pediatrician."), "date": S(DATE), "time": S(TIME)},
    ["specialty", "date", "time"])
reg("search_products", "Search an online marketplace.", {"query": S("Search keywords."), "max_price_idr": I("Optional maximum price in rupiah, plain integer."),
    "sort": S("Sort order.", enum=["relevance", "cheapest", "rating"])}, ["query"])
reg("topup_ewallet", "Top up an e-wallet balance.", {"wallet": S("Wallet.", enum=["GoPay", "OVO", "DANA", "ShopeePay", "LinkAja"]),
    "phone_number": S("Registered phone number, local format starting with 08, digits only."), "amount_idr": I("Amount in rupiah, plain integer.")},
    ["wallet", "phone_number", "amount_idr"])
reg("get_news", "Get recent news headlines on a topic.", {"topic": S("Topic."), "language": S("Optional language code, e.g. en.")}, ["topic"])
reg("translate_text", "Translate text.", {"text": S("Text."), "target_language": S("Target language code, e.g. en, id, ja.")}, ["text", "target_language"])
reg("create_note", "Create a note.", {"title": S("Title."), "content": S("Content.")}, ["title", "content"])
reg("calculate", "Evaluate an arithmetic expression.", {"expression": S("Expression, e.g. (12+30)*2.")}, ["expression"])

SHARED = ["transfer_money", "top_up_phone", "create_reminder", "book_ride", "pay_bill", "convert_currency", "get_weather", "lookup_contact", "send_message"]
EVAL_ONLY = ["book_train", "get_prayer_times", "track_package", "get_stock_price", "convert_units", "get_local_time", "send_email", "web_search"]
TRAIN_ONLY = ["book_flight", "book_hotel", "order_food", "add_calendar_event", "set_alarm", "check_balance", "book_doctor", "search_products",
              "topup_ewallet", "get_news", "translate_text", "create_note", "calculate"]
EVAL_TOOLS = SHARED + EVAL_ONLY
TRAIN_TOOLS = SHARED + TRAIN_ONLY
# ---- train only, added in v3 (never in heval) ----
COURIERS = ["JNE", "J&T", "SiCepat", "AnterAja", "Ninja Xpress", "POS Indonesia", "ID Express", "Lion Parcel"]
reg("request_courier_pickup", "Schedule a courier to pick up a parcel from the user's address.",
    {"courier": S("Courier company, exactly one of the enum values.", enum=COURIERS), "pickup_date": S(DATE),
     "weight_kg": N("Parcel weight in kilograms as a plain number, e.g. 1.5.")}, ["courier", "pickup_date", "weight_kg"])
reg("check_shipping_cost", "Check parcel shipping cost between two cities.",
    {"courier": S("Courier company, exactly one of the enum values.", enum=COURIERS), "origin_city": S("Origin city."),
     "destination_city": S("Destination city."), "weight_kg": N("Parcel weight in kilograms as a plain number.")},
    ["courier", "origin_city", "destination_city", "weight_kg"])
reg("convert_measurement", "Convert a quantity between measurement units.",
    {"quantity": N("Numeric quantity."), "source_unit": S("Unit to convert from, e.g. km, mi, kg, lb, C, F, l, gal, cm, in, m, ft."),
     "target_unit": S("Unit to convert to.")}, ["quantity", "source_unit", "target_unit"])
reg("get_exchange_rate", "Get today's exchange rate between two currencies.",
    {"base_currency": S("ISO 4217 code, e.g. USD."), "quote_currency": S("ISO 4217 code, e.g. IDR.")}, ["base_currency", "quote_currency"])
TRAIN_ONLY_V3 = ["request_courier_pickup", "check_shipping_cost", "convert_measurement", "get_exchange_rate"]
TRAIN_TOOLS_V3 = TRAIN_TOOLS + TRAIN_ONLY_V3
