"""
╔══════════════════════════════════════════════════════════════════════╗
║     PLACEMENT CELL MANAGEMENT & STUDENT ELIGIBILITY SYSTEM          ║
║     Built with: pandas | numpy | matplotlib                         ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import sys

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
CSV_FILE = "test.csv"
MIN_CGPA = 7.0
MAX_BACKLOGS = 0

COLORS = {
    "header"  : "\033[1;36m",   # Cyan bold
    "success" : "\033[1;32m",   # Green bold
    "warning" : "\033[1;33m",   # Yellow bold
    "error"   : "\033[1;31m",   # Red bold
    "info"    : "\033[1;34m",   # Blue bold
    "reset"   : "\033[0m",
    "dim"     : "\033[2m",
}

def c(text, color): return f"{COLORS[color]}{text}{COLORS['reset']}"


# ══════════════════════════════════════════════
#  1. DATA HANDLING
# ══════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    """Load CSV, coerce types, fill missing values."""
    if not os.path.exists(CSV_FILE):
        print(c(f"[ERROR] '{CSV_FILE}' not found in current directory.", "error"))
        sys.exit(1)

    df = pd.read_csv(CSV_FILE)

    # Normalise column names
    df.columns = [col.strip() for col in df.columns]

    # Map the CSV Student_ID to what the script expects (RollNo)
    df = df.rename(columns={"Student_ID": "RollNo"})

    # Coerce numeric fields
    df["CGPA"]     = pd.to_numeric(df["CGPA"],     errors="coerce")
    df["Backlogs"] = pd.to_numeric(df["Backlogs"], errors="coerce").fillna(0).astype(int)
    df["RollNo"]   = df["RollNo"].astype(str).str.strip()

    # Generate fake names if the Name column doesn't exist
    if "Name" not in df.columns:
        df["Name"] = "Student " + df["RollNo"]

    # Fill missing strings (and create the columns if they are totally missing)
    for col in ["Name", "Branch", "Skills", "PlacementStatus"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").str.strip()
        else:
            df[col] = "Unknown"

    # Fill missing CGPA with branch mean
    df["CGPA"] = df.groupby("Branch")["CGPA"].transform(
        lambda x: x.fillna(x.mean())
    )
    df["CGPA"] = df["CGPA"].fillna(df["CGPA"].mean())

    return df

def display_summary(df: pd.DataFrame):
    """Print dataset overview statistics."""
    
    # Pre-calculate formatted values to avoid nested f-string quote clashing
    mean_cgpa = f"{df['CGPA'].mean():.2f}"
    max_cgpa = f"{df['CGPA'].max():.2f}"
    min_cgpa = f"{df['CGPA'].min():.2f}"
    
    print(c("\n╔══════════  DATASET SUMMARY  ══════════╗", "header"))
    print(f"  Total Students   : {c(len(df), 'success')}")
    print(f"  Total Branches   : {c(df['Branch'].nunique(), 'info')}")
    print(f"  Mean CGPA        : {c(mean_cgpa, 'info')}")
    print(f"  Highest CGPA     : {c(max_cgpa, 'success')}")
    print(f"  Lowest CGPA      : {c(min_cgpa, 'warning')}")
    print(f"  Placed Students  : {c((df['PlacementStatus'] == 'Placed').sum(), 'success')}")
    print(f"  Unplaced Students: {c((df['PlacementStatus'] == 'Unplaced').sum(), 'warning')}")
    print(f"  Students w/ Backlogs: {c((df['Backlogs'] > 0).sum(), 'error')}")
    print(c("╚═══════════════════════════════════════╝\n", "header"))


def view_students(df: pd.DataFrame):
    """Display formatted student table."""
    print(c("\n══════════  ALL STUDENTS  ══════════", "header"))
    display_df = df[["RollNo","Name","Branch","CGPA","Backlogs","PlacementStatus"]].copy()
    display_df["CGPA"] = display_df["CGPA"].round(2)
    print(display_df.to_string(index=False))
    display_summary(df)


# ══════════════════════════════════════════════
#  2. ELIGIBILITY SYSTEM
# ══════════════════════════════════════════════

def check_eligibility(df: pd.DataFrame) -> pd.DataFrame:
    """Tag each row with Eligibility column."""
    df = df.copy()
    df["Eligible"] = (df["CGPA"] >= MIN_CGPA) & (df["Backlogs"] <= MAX_BACKLOGS)
    return df


def show_eligibility(df: pd.DataFrame):
    """Print eligible and non-eligible student lists and offer export."""
    df = check_eligibility(df)
    cols = ["RollNo","Name","Branch","CGPA","Backlogs","PlacementStatus"]

    eligible     = df[df["Eligible"]][cols]
    non_eligible = df[~df["Eligible"]][cols]

    print(c(f"\n✅  ELIGIBLE STUDENTS  (CGPA ≥ {MIN_CGPA}, Backlogs = 0)", "success"))
    print(c(f"   Count: {len(eligible)}", "success"))
    if not eligible.empty:
        print(eligible.to_string(index=False))
    else:
        print(c("   No eligible students found.", "warning"))

    print(c(f"\n❌  NON-ELIGIBLE STUDENTS", "error"))
    print(c(f"   Count: {len(non_eligible)}", "error"))
    if not non_eligible.empty:
        print(non_eligible.to_string(index=False))
    else:
        print(c("   No non-eligible students found.", "warning"))

    # --- NEW: Export Feature ---
    if not eligible.empty:
        export = input(c("\n  Do you want to download the Eligible list as a CSV? (y/n): ", "info")).strip().lower()
        if export == 'y':
            filename = "eligible_students.csv"
            eligible.to_csv(filename, index=False)
            print(c(f"  ✓ Successfully saved {len(eligible)} records to '{filename}'.", "success"))


# ══════════════════════════════════════════════
#  3. SEARCH & FILTER
# ══════════════════════════════════════════════

def search_by_name(df: pd.DataFrame):
    name = input(c("  Enter student name (partial OK): ", "info")).strip()
    result = df[df["Name"].str.contains(name, case=False, na=False)]
    if result.empty:
        print(c("  No student found with that name.", "warning"))
    else:
        print(result.to_string(index=False))


def search_by_roll(df: pd.DataFrame):
    roll = input(c("  Enter Roll No: ", "info")).strip()
    result = df[df["RollNo"] == roll]
    if result.empty:
        print(c("  No student found with that Roll No.", "warning"))
    else:
        print(result.to_string(index=False))


def filter_by_branch(df: pd.DataFrame):
    branches = df["Branch"].unique()
    print(c(f"  Available Branches: {', '.join(branches)}", "info"))
    branch = input(c("  Enter branch name: ", "info")).strip()
    result = df[df["Branch"].str.upper() == branch.upper()]
    if result.empty:
        print(c("  No students found in that branch.", "warning"))
    else:
        print(result.to_string(index=False))


def filter_by_cgpa(df: pd.DataFrame):
    try:
        low  = float(input(c("  Minimum CGPA: ", "info")))
        high = float(input(c("  Maximum CGPA: ", "info")))
        result = df[(df["CGPA"] >= low) & (df["CGPA"] <= high)]
        if result.empty:
            print(c("  No students in that CGPA range.", "warning"))
        else:
            print(result.to_string(index=False))
    except ValueError:
        print(c("  Invalid input. Please enter numeric values.", "error"))


def search_filter_menu(df: pd.DataFrame):
    while True:
        print(c("\n── Search & Filter ──", "header"))
        print("  1. Search by Name")
        print("  2. Search by Roll No")
        print("  3. Filter by Branch")
        print("  4. Filter by CGPA Range")
        print("  5. Back")
        choice = input(c("  Choice: ", "info")).strip()
        if   choice == "1": search_by_name(df)
        elif choice == "2": search_by_roll(df)
        elif choice == "3": filter_by_branch(df)
        elif choice == "4": filter_by_cgpa(df)
        elif choice == "5": break
        else: print(c("  Invalid choice.", "error"))


# ══════════════════════════════════════════════
#  4. ANALYTICS & VISUALIZATION
# ══════════════════════════════════════════════

def plot_cgpa_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ax.hist(df["CGPA"], bins=10, color="#58a6ff", edgecolor="#0d1117", linewidth=0.8)
    ax.axvline(MIN_CGPA, color="#f85149", linestyle="--", linewidth=1.5,
               label=f"Eligibility Threshold ({MIN_CGPA})")
    ax.axvline(df["CGPA"].mean(), color="#3fb950", linestyle="--", linewidth=1.5,
               label=f"Mean CGPA ({df['CGPA'].mean():.2f})")

    ax.set_title("CGPA Distribution", color="white", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("CGPA", color="#8b949e")
    ax.set_ylabel("Number of Students", color="#8b949e")
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values(): spine.set_edgecolor("#30363d")
    ax.legend(facecolor="#161b22", labelcolor="white")
    plt.tight_layout()
    plt.savefig("cgpa_distribution.png", dpi=150, bbox_inches="tight")
    print(c("  Chart saved → cgpa_distribution.png", "success"))
    plt.show()


def plot_branch_count(df: pd.DataFrame):
    counts = df["Branch"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    palette = ["#58a6ff","#3fb950","#d29922","#f85149","#bc8cff","#39d353"]
    bars = ax.bar(counts.index, counts.values,
                  color=palette[:len(counts)], edgecolor="#0d1117", linewidth=0.8)

    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha="center", color="white", fontsize=10)

    ax.set_title("Branch-wise Student Count", color="white", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("Branch", color="#8b949e")
    ax.set_ylabel("Count", color="#8b949e")
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values(): spine.set_edgecolor("#30363d")
    plt.tight_layout()
    plt.savefig("branch_count.png", dpi=150, bbox_inches="tight")
    print(c("  Chart saved → branch_count.png", "success"))
    plt.show()


def plot_eligibility_pie(df: pd.DataFrame):
    df = check_eligibility(df)
    eligible_count     = df["Eligible"].sum()
    non_eligible_count = len(df) - eligible_count

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    wedges, texts, autotexts = ax.pie(
        [eligible_count, non_eligible_count],
        labels=["Eligible", "Non-Eligible"],
        autopct="%1.1f%%",
        colors=["#3fb950", "#f85149"],
        startangle=140,
        wedgeprops=dict(edgecolor="#0d1117", linewidth=2),
    )
    for t in texts: t.set_color("white")
    for at in autotexts: at.set_color("white"); at.set_fontweight("bold")

    ax.set_title("Eligible vs Non-Eligible Students", color="white",
                 fontsize=15, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("eligibility_pie.png", dpi=150, bbox_inches="tight")
    print(c("  Chart saved → eligibility_pie.png", "success"))
    plt.show()


def analytics_menu(df: pd.DataFrame):
    while True:
        print(c("\n── Analytics & Visualization ──", "header"))
        print("  1. CGPA Distribution (Histogram)")
        print("  2. Branch-wise Student Count (Bar Chart)")
        print("  3. Eligible vs Non-Eligible (Pie Chart)")
        print("  4. All Charts")
        print("  5. Back")
        choice = input(c("  Choice: ", "info")).strip()
        if   choice == "1": plot_cgpa_distribution(df)
        elif choice == "2": plot_branch_count(df)
        elif choice == "3": plot_eligibility_pie(df)
        elif choice == "4":
            plot_cgpa_distribution(df)
            plot_branch_count(df)
            plot_eligibility_pie(df)
        elif choice == "5": break
        else: print(c("  Invalid choice.", "error"))


# ══════════════════════════════════════════════
#  5. PLACEMENT MANAGEMENT
# ══════════════════════════════════════════════

def placement_stats(df: pd.DataFrame):
    placed   = (df["PlacementStatus"] == "Placed").sum()
    unplaced = (df["PlacementStatus"] == "Unplaced").sum()
    pct      = (placed / len(df) * 100) if len(df) else 0

    print(c("\n╔══════════  PLACEMENT STATISTICS  ══════════╗", "header"))
    print(f"  Total Students    : {c(len(df), 'info')}")
    print(f"  Placed            : {c(placed, 'success')}")
    print(f"  Unplaced          : {c(unplaced, 'warning')}")
    print(f"  Placement Rate    : {c(f'{pct:.1f}%', 'success')}")
    print(c("╚════════════════════════════════════════════╝\n", "header"))

    top = df.nlargest(5, "CGPA")[["RollNo","Name","Branch","CGPA","PlacementStatus"]]
    print(c("🏆  TOP 5 PERFORMERS (by CGPA):", "success"))
    print(top.to_string(index=False))


def mark_placement(df: pd.DataFrame) -> pd.DataFrame:
    roll = input(c("  Enter Roll No to update placement status: ", "info")).strip()
    idx  = df.index[df["RollNo"] == roll].tolist()
    if not idx:
        print(c("  Roll No not found.", "error"))
        return df
    print(f"  Current Status: {df.loc[idx[0], 'PlacementStatus']}")
    status = input(c("  New Status (Placed / Unplaced): ", "info")).strip().capitalize()
    if status not in ("Placed", "Unplaced"):
        print(c("  Invalid status. Use 'Placed' or 'Unplaced'.", "error"))
        return df
    df.loc[idx[0], "PlacementStatus"] = status
    print(c(f"  ✓ Updated {df.loc[idx[0],'Name']} → {status}", "success"))
    return df


def placement_menu(df: pd.DataFrame) -> pd.DataFrame:
    while True:
        print(c("\n── Placement Management ──", "header"))
        print("  1. View Placement Statistics")
        print("  2. Mark Student as Placed/Unplaced")
        print("  3. Back")
        choice = input(c("  Choice: ", "info")).strip()
        if   choice == "1": placement_stats(df)
        elif choice == "2": df = mark_placement(df)
        elif choice == "3": break
        else: print(c("  Invalid choice.", "error"))
    return df


# ══════════════════════════════════════════════
#  6. DATA UPDATE
# ══════════════════════════════════════════════

def add_student(df: pd.DataFrame) -> pd.DataFrame:
    print(c("\n  ── Add New Student ──", "header"))
    try:
        roll   = input(c("  Roll No        : ", "info")).strip()
        if roll in df["RollNo"].values:
            print(c("  Roll No already exists.", "error")); return df
        name   = input(c("  Name           : ", "info")).strip()
        branch = input(c("  Branch         : ", "info")).strip()
        cgpa   = float(input(c("  CGPA           : ", "info")))
        skills = input(c("  Skills         : ", "info")).strip()
        bl     = int(input(c("  Backlogs       : ", "info")))
        status = input(c("  Placement Status (Placed/Unplaced): ", "info")).strip().capitalize()

        new_row = pd.DataFrame([{
            "RollNo": roll, "Name": name, "Branch": branch,
            "CGPA": cgpa, "Skills": skills, "Backlogs": bl,
            "PlacementStatus": status
        }])
        df = pd.concat([df, new_row], ignore_index=True)
        print(c("  ✓ Student added successfully.", "success"))
    except ValueError:
        print(c("  Invalid input. Student not added.", "error"))
    return df


def update_student(df: pd.DataFrame) -> pd.DataFrame:
    roll = input(c("  Enter Roll No to update: ", "info")).strip()
    idx  = df.index[df["RollNo"] == roll].tolist()
    if not idx:
        print(c("  Roll No not found.", "error")); return df
    i = idx[0]
    print(f"  Current record:\n{df.loc[i].to_string()}")
    print(c("\n  (Press Enter to keep existing value)", "dim"))

    fields = ["Name", "Branch", "CGPA", "Skills", "Backlogs", "PlacementStatus"]
    for field in fields:
        val = input(c(f"  New {field}: ", "info")).strip()
        if val:
            try:
                if field == "CGPA":    df.loc[i, field] = float(val)
                elif field == "Backlogs": df.loc[i, field] = int(val)
                else: df.loc[i, field] = val
            except ValueError:
                print(c(f"  Invalid value for {field}. Skipped.", "warning"))
    print(c("  ✓ Student updated successfully.", "success"))
    return df


def save_data(df: pd.DataFrame):
    df.to_csv(CSV_FILE, index=False)
    print(c(f"  ✓ Data saved to '{CSV_FILE}'.", "success"))


def data_update_menu(df: pd.DataFrame) -> pd.DataFrame:
    while True:
        print(c("\n── Data Update ──", "header"))
        print("  1. Add New Student")
        print("  2. Update Student Details")
        print("  3. Save to CSV")
        print("  4. Back")
        choice = input(c("  Choice: ", "info")).strip()
        if   choice == "1": df = add_student(df)
        elif choice == "2": df = update_student(df)
        elif choice == "3": save_data(df)
        elif choice == "4": break
        else: print(c("  Invalid choice.", "error"))
    return df


# ══════════════════════════════════════════════
#  MAIN MENU
# ══════════════════════════════════════════════

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║  ██████  ██       █████   ██████  ███████ ███    ███ ███████ ║
║  ██   ██ ██      ██   ██ ██      ██      ████  ████ ██      ║
║  ██████  ██      ███████ ██      █████   ██ ████ ██ █████   ║
║  ██      ██      ██   ██ ██      ██      ██  ██  ██ ██      ║
║  ██      ███████ ██   ██  ██████ ███████ ██      ██ ███████ ║
║                                                              ║
║      PLACEMENT CELL MANAGEMENT & ELIGIBILITY SYSTEM         ║
╚══════════════════════════════════════════════════════════════╝
"""


def main():
    print(c(BANNER, "header"))
    df = load_data()
    print(c(f"  ✓ Loaded {len(df)} student records from '{CSV_FILE}'", "success"))
    display_summary(df)

    while True:
        print(c("\n╔══════════  MAIN MENU  ══════════╗", "header"))
        print("  1. 📋  View Students")
        print("  2. 🎯  Check Eligibility")
        print("  3. 🔍  Search & Filter")
        print("  4. 📊  View Analytics")
        print("  5. 🏢  Placement Management")
        print("  6. 💾  Update Data")
        print("  7. 🚪  Exit")
        print(c("╚══════════════════════════════════╝", "header"))

        choice = input(c("  Select option [1-7]: ", "info")).strip()

        if   choice == "1": view_students(df)
        elif choice == "2": show_eligibility(df)
        elif choice == "3": search_filter_menu(df)
        elif choice == "4": analytics_menu(df)
        elif choice == "5": df = placement_menu(df)
        elif choice == "6": df = data_update_menu(df)
        elif choice == "7":
            print(c("\n  Goodbye! 👋\n", "success"))
            break
        else:
            print(c("  Invalid choice. Please enter 1-7.", "error"))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(c("\n\n  [Program forcefully stopped.] Goodbye! 👋\n", "warning"))
        sys.exit(0)