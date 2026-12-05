import argparse
import csv
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Set

import matplotlib.pyplot as plt

CODE_EXTS: Set[str] = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}

# Add teammates' emails here (including GitHub noreply emails) -> canonical name
AUTHOR_ALIASES: Dict[str, str] = {
    "abdullah.mahmoud.fouad@gmail.com": "Abdullah Fouad",
    "abdulrhmanmohammed.600@gmail.com": "Abdulrhman Khalifa",
    "alimah.152005@gmail.com": "Ali Habib",
    "amrhisham343@gmail.com": "Amr Sakr",
    "youssefmicheal123@gmail.com": "Youssef Michael",
}


def canonical_author(name: str, email: str) -> str:
    return AUTHOR_ALIASES.get(email.lower(), name)


def parse_git_log() -> tuple:
    """Parse non-merge git history for commits, active days, weekly counts, and line deltas."""
    cmd = ["git", "log", "--no-merges", "--numstat", "--format=COMMIT|%an|%ae|%ad", "--date=short"]
    raw = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")

    commits = Counter()
    active_days = defaultdict(set)
    weekly_commits = defaultdict(Counter)
    code_added = Counter()
    code_removed = Counter()
    other_added = Counter()
    other_removed = Counter()
    file_touches = defaultdict(Counter)

    current_author = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("COMMIT|"):
            _, name, email, date_str = line.split("|", 3)
            current_author = canonical_author(name, email)
            commits[current_author] += 1
            active_days[current_author].add(date_str)
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            iso_year, iso_week, _ = dt.isocalendar()
            weekly_commits[current_author][f"{iso_year}-W{iso_week:02d}"] += 1
        elif current_author is not None:
            parts = line.split("\t")
            if len(parts) == 3:
                added_s, removed_s, filepath = parts
                added = int(added_s) if added_s.isdigit() else 0
                removed = int(removed_s) if removed_s.isdigit() else 0
                ext = Path(filepath).suffix.lower()
                if ext in CODE_EXTS:
                    code_added[current_author] += added
                    code_removed[current_author] += removed
                else:
                    other_added[current_author] += added
                    other_removed[current_author] += removed
                file_touches[current_author][filepath] += 1

    return commits, active_days, weekly_commits, code_added, code_removed, other_added, other_removed, file_touches


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSE473 git contribution table and weekly chart.")
    parser.add_argument("--out-csv", type=Path, default=Path("results/git_contributions.csv"))
    parser.add_argument("--out-fig", type=Path, default=Path("results/figures/git_weekly_commits.png"))
    args = parser.parse_args()

    (
        commits,
        active_days,
        weekly_commits,
        code_added,
        code_removed,
        other_added,
        other_removed,
        file_touches,
    ) = parse_git_log()

    authors = sorted(commits.keys())
    rows = []
    for author in authors:
        top_files = ", ".join(f for f, _ in file_touches[author].most_common(3))
        rows.append(
            {
                "member": author,
                "commits": commits[author],
                "active_days": len(active_days[author]),
                "code_added": code_added[author],
                "code_removed": code_removed[author],
                "other_added": other_added[author],
                "other_removed": other_removed[author],
                "main_files": top_files,
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "member", "commits", "active_days",
        "code_added", "code_removed", "other_added", "other_removed", "main_files",
    ]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("| Member | Commits | Active Days | Code (+ / -) | Other/Notebooks (+ / -) | Main Files |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['member']} | {r['commits']} | {r['active_days']} | "
            f"+{r['code_added']} / -{r['code_removed']} | "
            f"+{r['other_added']} / -{r['other_removed']} | {r['main_files']} |"
        )

    # Plot weekly commits per member
    all_weeks = sorted({w for c in weekly_commits.values() for w in c.keys()})
    if all_weeks:
        fig, ax = plt.subplots(figsize=(max(6, len(all_weeks) * 1.2), 4))
        x = range(len(all_weeks))
        width = 0.8 / max(1, len(authors))
        for i, author in enumerate(authors):
            vals = [weekly_commits[author].get(w, 0) for w in all_weeks]
            offsets = [xi + (i - (len(authors) - 1) / 2) * width for xi in x]
            ax.bar(offsets, vals, width=width, label=author)

        ax.set_xticks(list(x))
        ax.set_xticklabels(all_weeks, rotation=30, ha="right")
        ax.set_ylabel("Commits")
        ax.set_title("Team T05 — Weekly Commits per Member")
        ax.legend()
        plt.tight_layout()
        args.out_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.out_fig, dpi=180)
        plt.close(fig)
        print(f"\nSaved weekly commits chart to {args.out_fig}")


if __name__ == "__main__":
    main()