"""SpamShield - Email Security Dashboard

A Tkinter desktop app that classifies emails as SPAM or NORMAL using
TF-IDF features and a Multinomial Naive Bayes model, and keeps a
searchable history of every analysis in a local SQLite database.
"""

import os, re, sqlite3, csv
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ====================== MODEL SETUP ======================
nltk.download("stopwords", quiet=True)

if os.path.exists("data.csv"):
    df = pd.read_csv("data.csv")[["label", "text"]]
elif os.path.exists("spam.csv"):
    df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "text"]
elif os.path.exists("SMSSpamCollection"):
    df = pd.read_csv("SMSSpamCollection", sep="\t", header=None, names=["label", "text"])
else:
    raise FileNotFoundError(
        "Dataset not found. Place data.csv, spam.csv or SMSSpamCollection "
        "in the same folder as this script."
    )

df = df.drop_duplicates().reset_index(drop=True)
df["label"] = df["label"].astype(str).str.lower().str.strip()
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
df = df.dropna(subset=["label_num", "text"])

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def clean_text(text):
    words = re.sub(r"[^a-zA-Z]", " ", str(text)).lower().split()
    return " ".join(stemmer.stem(word) for word in words if word not in stop_words)


df["clean"] = df["text"].apply(clean_text)
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["clean"], df["label_num"], test_size=0.2, random_state=42, stratify=df["label_num"]
)
vectorizer = TfidfVectorizer(max_features=3000)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)
model = MultinomialNB()
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test)) * 100


def predict_email(subject, body):
    combined = (subject.strip() + " " + body.strip()).strip()
    if not combined:
        raise ValueError("Enter a subject or an email body.")
    features = vectorizer.transform([clean_text(combined)])
    prediction = int(model.predict(features)[0])
    confidence = float(model.predict_proba(features)[0][prediction] * 100)
    return prediction, confidence


# ====================== HISTORY DATABASE ======================
DB_FILE = "spamshield_history.db"
conn = sqlite3.connect(DB_FILE)
conn.execute("""CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    subject TEXT,
    body TEXT NOT NULL,
    result TEXT NOT NULL,
    confidence REAL NOT NULL
)""")
conn.commit()


def save_history(subject, body, result, confidence):
    conn.execute("INSERT INTO history(date, subject, body, result, confidence) VALUES(?,?,?,?,?)",
                 (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), subject, body, result, confidence))
    conn.commit()


def get_history(filter_value="All", search_text=""):
    sql = "SELECT id, date, subject, body, result, confidence FROM history"
    conditions, args = [], []
    if filter_value in ("SPAM", "NORMAL"):
        conditions.append("result=?")
        args.append(filter_value)
    if search_text.strip():
        conditions.append("(subject LIKE ? OR body LIKE ?)")
        term = f"%{search_text.strip()}%"
        args.extend([term, term])
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY id DESC"
    return conn.execute(sql, args).fetchall()


def get_counts():
    total = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
    spam = conn.execute("SELECT COUNT(*) FROM history WHERE result='SPAM'").fetchone()[0]
    normal = conn.execute("SELECT COUNT(*) FROM history WHERE result='NORMAL'").fetchone()[0]
    return total, spam, normal


# ====================== GUI ======================
BG = "#0A1020"
SIDEBAR = "#101A2C"
CARD = "#152238"
CARD_ALT = "#1B2B45"
WHITE = "#F3F6FC"
MUTED = "#9AAAC2"
BLUE = "#5B9BFF"
GREEN = "#36D39A"
RED = "#FF687E"
YELLOW = "#F5C76A"

root = tk.Tk()
root.title("SpamShield — Email Security Dashboard")
root.geometry("1120x760")
root.minsize(960, 680)
root.configure(bg=BG)

style = ttk.Style()
style.theme_use("clam")
style.configure("Treeview", background=CARD, foreground=WHITE, fieldbackground=CARD,
                rowheight=34, borderwidth=0, font=("Segoe UI", 9))
style.configure("Treeview.Heading", background=CARD_ALT, foreground=WHITE,
                font=("Segoe UI", 9, "bold"), relief="flat")
style.map("Treeview", background=[("selected", "#284A78")], foreground=[("selected", WHITE)])
style.configure("TCombobox", fieldbackground=CARD_ALT, background=CARD_ALT, foreground=WHITE)

# Layout
sidebar = tk.Frame(root, bg=SIDEBAR, width=225)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)
content = tk.Frame(root, bg=BG)
content.pack(side="left", fill="both", expand=True)

# Sidebar branding
brand = tk.Frame(sidebar, bg=SIDEBAR)
brand.pack(fill="x", padx=22, pady=(28, 25))
tk.Label(brand, text="✉", bg=BLUE, fg="white", font=("Segoe UI", 19, "bold"),
         width=2, pady=5).pack(side="left")
brand_text = tk.Frame(brand, bg=SIDEBAR)
brand_text.pack(side="left", padx=10)
tk.Label(brand_text, text="SPAMSHIELD", bg=SIDEBAR, fg=WHITE,
         font=("Segoe UI", 14, "bold")).pack(anchor="w")
tk.Label(brand_text, text="EMAIL SECURITY", bg=SIDEBAR, fg=MUTED,
         font=("Segoe UI", 8, "bold")).pack(anchor="w")

tk.Label(sidebar, text="WORKSPACE", bg=SIDEBAR, fg="#7386A4",
         font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=24, pady=(8, 10))

pages = {}
nav_buttons = {}
current_page = "Dashboard"


def make_page(name):
    page = tk.Frame(content, bg=BG)
    pages[name] = page
    return page


dashboard = make_page("Dashboard")
analyzer = make_page("Email Analyzer")
history_page = make_page("Email History")


def show_page(name):
    global current_page
    current_page = name
    for page in pages.values():
        page.pack_forget()
    pages[name].pack(fill="both", expand=True, padx=28, pady=26)
    for key, button in nav_buttons.items():
        button.configure(bg="#233653" if key == name else SIDEBAR,
                         fg=WHITE if key == name else MUTED)
    if name == "Dashboard":
        refresh_dashboard()
    if name == "Email History":
        refresh_history()


def nav_button(name, icon, page_name):
    btn = tk.Button(sidebar, text=f"  {icon}   {name}", anchor="w",
                    command=lambda: show_page(page_name),
                    bg=SIDEBAR, fg=MUTED, activebackground="#233653",
                    activeforeground=WHITE, relief="flat", bd=0,
                    font=("Segoe UI", 10, "bold"), padx=16, pady=12,
                    cursor="hand2")
    btn.pack(fill="x", padx=12, pady=3)
    nav_buttons[page_name] = btn


nav_button("Dashboard", "▦", "Dashboard")
nav_button("Analyze Email", "✉", "Email Analyzer")
nav_button("History", "◷", "Email History")

sidebar_bottom = tk.Frame(sidebar, bg=SIDEBAR)
sidebar_bottom.pack(side="bottom", fill="x", padx=20, pady=20)
tk.Label(sidebar_bottom, text="MODEL STATUS", bg=SIDEBAR, fg="#7386A4",
         font=("Segoe UI", 8, "bold")).pack(anchor="w")
tk.Label(sidebar_bottom, text="●  Trained & Ready", bg=SIDEBAR, fg=GREEN,
         font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(5, 0))


# Common helpers
def page_heading(parent, title, subtitle):
    tk.Label(parent, text=title, bg=BG, fg=WHITE,
             font=("Segoe UI", 21, "bold")).pack(anchor="w")
    tk.Label(parent, text=subtitle, bg=BG, fg=MUTED,
             font=("Segoe UI", 10)).pack(anchor="w", pady=(4, 18))


def card(parent, padding=18, bg=CARD):
    frame = tk.Frame(parent, bg=bg, padx=padding, pady=padding)
    return frame


def make_button(parent, text, command, color=BLUE, fg="white", padx=16, pady=10):
    return tk.Button(parent, text=text, command=command, bg=color, fg=fg,
                     activebackground=color, activeforeground=fg, relief="flat",
                     bd=0, font=("Segoe UI", 9, "bold"), padx=padx, pady=pady,
                     cursor="hand2")


# ====================== DASHBOARD ======================
page_heading(dashboard, "Dashboard", "Your email screening overview and recent activity.")
stats_row = tk.Frame(dashboard, bg=BG)
stats_row.pack(fill="x", pady=(0, 16))

stat_cards = {}


def create_stat(parent, title, icon, color):
    box = tk.Frame(parent, bg=CARD, padx=16, pady=15)
    box.pack(side="left", fill="x", expand=True, padx=(0, 10))
    tk.Label(box, text=icon, bg=CARD, fg=color, font=("Segoe UI", 16, "bold")).pack(anchor="w")
    number = tk.Label(box, text="0", bg=CARD, fg=WHITE, font=("Segoe UI", 22, "bold"))
    number.pack(anchor="w", pady=(8, 0))
    tk.Label(box, text=title, bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
    stat_cards[title] = number


create_stat(stats_row, "Emails Analyzed", "✉", BLUE)
create_stat(stats_row, "Spam Detected", "⚠", RED)
create_stat(stats_row, "Normal Emails", "✓", GREEN)
create_stat(stats_row, "Model Accuracy", "◎", YELLOW)

recent_frame = card(dashboard, 15)
recent_frame.pack(fill="both", expand=True)
recent_header = tk.Frame(recent_frame, bg=CARD)
recent_header.pack(fill="x", pady=(0, 12))
tk.Label(recent_header, text="Recent Emails", bg=CARD, fg=WHITE,
         font=("Segoe UI", 12, "bold")).pack(side="left")
make_button(recent_header, "VIEW HISTORY  →", lambda: show_page("Email History"),
            color=CARD_ALT, fg=WHITE, padx=12, pady=7).pack(side="right")

recent_tree = ttk.Treeview(recent_frame, columns=("date", "subject", "result", "confidence"),
                           show="headings", height=9)
for col, title, width in [("date", "Date", 150), ("subject", "Subject", 380),
                          ("result", "Result", 100), ("confidence", "Confidence", 110)]:
    recent_tree.heading(col, text=title)
    recent_tree.column(col, width=width, anchor="w")
recent_tree.pack(fill="both", expand=True)

dashboard_footer = tk.Frame(dashboard, bg=BG)
dashboard_footer.pack(fill="x", pady=(14, 0))
tk.Label(dashboard_footer, text="Detection engine: TF-IDF + Multinomial Naive Bayes",
         bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
tk.Label(dashboard_footer, text="Dataset-trained model. Accuracy reflects the held-out test split.",
         bg=BG, fg=YELLOW, font=("Segoe UI", 8)).pack(anchor="w", pady=(3, 0))


def refresh_dashboard():
    total, spam, normal = get_counts()
    stat_cards["Emails Analyzed"].config(text=str(total))
    stat_cards["Spam Detected"].config(text=str(spam))
    stat_cards["Normal Emails"].config(text=str(normal))
    stat_cards["Model Accuracy"].config(text=f"{accuracy:.1f}%")
    for item in recent_tree.get_children():
        recent_tree.delete(item)
    for row in get_history()[:8]:
        rid, date, subject, body, result, conf = row
        recent_tree.insert("", "end", values=(date, subject or "(No subject)", result, f"{conf:.1f}%"))


# ====================== EMAIL ANALYZER ======================
page_heading(analyzer, "Email Analyzer", "Paste an email and run a machine-learning spam check.")
form = card(analyzer)
form.pack(fill="x")

tk.Label(form, text="EMAIL SUBJECT", bg=CARD, fg=MUTED,
         font=("Segoe UI", 9, "bold")).pack(anchor="w")
subject_entry = tk.Entry(form, bg=CARD_ALT, fg=WHITE, insertbackground=WHITE,
                         relief="flat", font=("Segoe UI", 10), bd=0)
subject_entry.pack(fill="x", ipady=11, pady=(7, 15))
subject_entry.insert(0, "")

tk.Label(form, text="EMAIL BODY", bg=CARD, fg=MUTED,
         font=("Segoe UI", 9, "bold")).pack(anchor="w")
body_frame = tk.Frame(form, bg=CARD_ALT)
body_frame.pack(fill="x", pady=(7, 13))
body_text = tk.Text(body_frame, height=8, wrap="word", bg=CARD_ALT, fg=WHITE,
                    insertbackground=WHITE, relief="flat", font=("Segoe UI", 10),
                    padx=12, pady=12)
body_text.pack(fill="both", expand=True)

analyzer_actions = tk.Frame(form, bg=CARD)
analyzer_actions.pack(fill="x", pady=(2, 0))


def clear_analyzer():
    subject_entry.delete(0, "end")
    body_text.delete("1.0", "end")
    result_panel.pack_forget()
    subject_entry.focus_set()


def analyze():
    subject = subject_entry.get().strip()
    body = body_text.get("1.0", "end-1c").strip()
    if not subject and not body:
        messagebox.showinfo("Missing Email", "Please enter a subject or an email body.")
        return
    try:
        pred, conf = predict_email(subject, body)
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return
    label = "SPAM" if pred == 1 else "NORMAL"
    save_history(subject, body, label, conf)
    result_panel.pack(fill="x", pady=(15, 0))
    if pred == 1:
        panel_bg = "#301F2D"
        result_icon.configure(text="⚠", bg="#422637", fg=RED)
        result_heading.configure(text="SPAM LIKELY", fg=RED)
        result_sub.configure(text="This email looks suspicious based on learned patterns.")
        result_conf.configure(fg=RED)
        bar_bg = "#513247"
        bar_fg = RED
    else:
        panel_bg = "#18322F"
        result_icon.configure(text="✓", bg="#22443C", fg=GREEN)
        result_heading.configure(text="LIKELY NORMAL", fg=GREEN)
        result_sub.configure(text="The model considers this email to be normal.")
        result_conf.configure(fg=GREEN)
        bar_bg = "#2B5148"
        bar_fg = GREEN
    # Keep every widget inside the result panel on the same background color
    for widget in (result_panel, result_top, result_text_frame, result_heading,
                   result_sub, result_conf, result_bar):
        widget.configure(bg=panel_bg)
    result_conf.configure(text=f"{conf:.1f}%")
    result_bar.delete("all")
    result_bar.create_rectangle(0, 0, 500, 9, fill=bar_bg, outline="")
    result_bar.create_rectangle(0, 0, 500 * conf / 100, 9, fill=bar_fg, outline="")
    result_panel.update_idletasks()
    refresh_dashboard()
    refresh_history()


make_button(analyzer_actions, "  ANALYZE EMAIL  ", analyze).pack(side="left")
make_button(analyzer_actions, "CLEAR FIELDS", clear_analyzer, color=CARD_ALT, fg=WHITE).pack(side="left", padx=9)

result_panel = tk.Frame(analyzer, bg="#18322F", padx=16, pady=15)
result_top = tk.Frame(result_panel, bg=result_panel["bg"])
result_top.pack(fill="x")
result_icon = tk.Label(result_top, text="✓", font=("Segoe UI", 18, "bold"),
                       bg="#22443C", fg=GREEN, width=3, pady=4)
result_icon.pack(side="left", padx=(0, 12))
result_text_frame = tk.Frame(result_top, bg=result_panel["bg"])
result_text_frame.pack(side="left", fill="x", expand=True)
result_heading = tk.Label(result_text_frame, text="LIKELY NORMAL",
                          font=("Segoe UI", 12, "bold"), bg=result_panel["bg"], fg=GREEN)
result_heading.pack(anchor="w")
result_sub = tk.Label(result_text_frame, text="Result will appear after analysis.",
                      font=("Segoe UI", 9), bg=result_panel["bg"], fg=MUTED)
result_sub.pack(anchor="w", pady=(4, 0))
result_conf = tk.Label(result_top, text="0.0%", font=("Segoe UI", 12, "bold"),
                       bg=result_panel["bg"], fg=GREEN)
result_conf.pack(side="right")
result_bar = tk.Canvas(result_panel, height=9, bg=result_panel["bg"], highlightthickness=0)
result_bar.pack(fill="x", pady=(12, 0))

tk.Label(analyzer, text="Tip: Subject and body are combined before prediction. Results are estimates, not a guarantee.",
         bg=BG, fg=YELLOW, font=("Segoe UI", 8)).pack(anchor="w", pady=(12, 0))

# ====================== HISTORY ======================
page_heading(history_page, "Email History", "Search, filter, inspect, or export previous analyses.")
history_controls = tk.Frame(history_page, bg=BG)
history_controls.pack(fill="x", pady=(0, 12))

search_var = tk.StringVar()
search_entry = tk.Entry(history_controls, textvariable=search_var, bg=CARD_ALT, fg=WHITE,
                        insertbackground=WHITE, relief="flat", font=("Segoe UI", 10))
search_entry.pack(side="left", fill="x", expand=True, ipady=9, padx=(0, 10))
search_entry.insert(0, "")
search_entry.bind("<KeyRelease>", lambda event: refresh_history())

filter_var = tk.StringVar(value="All")
filter_box = ttk.Combobox(history_controls, textvariable=filter_var, values=["All", "SPAM", "NORMAL"],
                          state="readonly", width=12)
filter_box.pack(side="left", padx=(0, 10))
filter_box.bind("<<ComboboxSelected>>", lambda event: refresh_history())

history_table_frame = tk.Frame(history_page, bg=CARD)
history_table_frame.pack(fill="both", expand=True)
history_tree = ttk.Treeview(history_table_frame,
                            columns=("id", "date", "subject", "result", "confidence"),
                            show="headings")
for col, label, width in [("id", "ID", 45), ("date", "Date", 150), ("subject", "Subject", 370),
                          ("result", "Result", 90), ("confidence", "Confidence", 105)]:
    history_tree.heading(col, text=label)
    history_tree.column(col, width=width, anchor="w")
yscroll = ttk.Scrollbar(history_table_frame, orient="vertical", command=history_tree.yview)
history_tree.configure(yscrollcommand=yscroll.set)
history_tree.pack(side="left", fill="both", expand=True)
yscroll.pack(side="right", fill="y")

history_actions = tk.Frame(history_page, bg=BG)
history_actions.pack(fill="x", pady=(12, 0))


def selected_history_id():
    selected = history_tree.selection()
    if not selected:
        messagebox.showinfo("Select Email", "Select an email from the history first.")
        return None
    return int(history_tree.item(selected[0], "values")[0])


def view_selected():
    rid = selected_history_id()
    if rid is None:
        return
    row = conn.execute("SELECT date, subject, body, result, confidence FROM history WHERE id=?", (rid,)).fetchone()
    if not row:
        return
    date, subject, body, result, confidence = row
    win = tk.Toplevel(root)
    win.title("Email History Detail")
    win.geometry("650x500")
    win.configure(bg=BG)
    tk.Label(win, text=f"{result}  •  {confidence:.1f}% confidence",
             bg=BG, fg=RED if result == "SPAM" else GREEN,
             font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=20, pady=(18, 8))
    tk.Label(win, text=f"Date: {date}", bg=BG, fg=MUTED,
             font=("Segoe UI", 9)).pack(anchor="w", padx=20)
    tk.Label(win, text=f"Subject: {subject or '(No subject)'}", bg=BG, fg=WHITE,
             font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=20, pady=10)
    details = tk.Text(win, bg=CARD, fg=WHITE, font=("Segoe UI", 10),
                      wrap="word", relief="flat", padx=12, pady=12)
    details.pack(fill="both", expand=True, padx=20, pady=(0, 20))
    details.insert("1.0", body)
    details.configure(state="disabled")


def delete_selected():
    rid = selected_history_id()
    if rid is None:
        return
    if messagebox.askyesno("Delete Record", "Delete the selected record?"):
        conn.execute("DELETE FROM history WHERE id=?", (rid,))
        conn.commit()
        refresh_history()
        refresh_dashboard()


def clear_all_history():
    if messagebox.askyesno("Clear All", "Delete the entire email history? This cannot be undone."):
        conn.execute("DELETE FROM history")
        conn.commit()
        refresh_history()
        refresh_dashboard()


def export_history():
    rows = get_history(filter_var.get(), search_var.get())
    if not rows:
        messagebox.showinfo("No Records", "There is no history to export.")
        return
    filename = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV file", "*.csv")],
                                            initialfile="SpamShield_Email_History.csv")
    if not filename:
        return
    with open(filename, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["ID", "Date", "Subject", "Body", "Result", "Confidence (%)"])
        writer.writerows(rows)
    messagebox.showinfo("Export Complete", "History exported to CSV.")


make_button(history_actions, "VIEW EMAIL", view_selected, color=BLUE).pack(side="left")
make_button(history_actions, "DELETE SELECTED", delete_selected, color="#B74358").pack(side="left", padx=8)
make_button(history_actions, "EXPORT CSV", export_history, color=CARD_ALT, fg=WHITE).pack(side="left")
make_button(history_actions, "CLEAR ALL", clear_all_history, color="#703546").pack(side="right")


def refresh_history():
    for item in history_tree.get_children():
        history_tree.delete(item)
    for row in get_history(filter_var.get(), search_var.get()):
        rid, date, subject, body, result, conf = row
        history_tree.insert("", "end", values=(rid, date, subject or "(No subject)", result, f"{conf:.1f}%"))


history_tree.bind("<Double-1>", lambda event: view_selected())

# Open default screen
show_page("Dashboard")
root.protocol("WM_DELETE_WINDOW", lambda: (conn.close(), root.destroy()))
root.mainloop()
