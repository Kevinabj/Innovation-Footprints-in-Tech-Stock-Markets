import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _load_notebook(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _iter_code_cells(nb: Dict[str, Any]) -> Iterable[str]:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        if isinstance(src, list):
            yield "".join(src)
        else:
            yield str(src)


def _extract_var_from_cells(nb: Dict[str, Any], var_name: str) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of a python dict variable from notebook code cells."""
    needle = f"{var_name} ="
    for code in _iter_code_cells(nb):
        if needle not in code:
            continue

        # Try executing the whole cell (these event-definition cells are pure python literals + prints)
        env: Dict[str, Any] = {}
        try:
            exec(code, {}, env)
            val = env.get(var_name)
            if isinstance(val, dict):
                return val
        except Exception:
            pass

        # Fallback: execute only the assignment block by brace-matching
        idx = code.find(needle)
        if idx == -1:
            continue
        after = code[idx:]
        eq_idx = after.find("=")
        if eq_idx == -1:
            continue
        brace_start = after.find("{", eq_idx)
        if brace_start == -1:
            continue

        # Naive brace matching (works for these dict literals; their strings contain no braces)
        depth = 0
        end_pos = None
        for i, ch in enumerate(after[brace_start:], start=brace_start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = i + 1
                    break

        if end_pos is None:
            continue

        assignment = after[:end_pos]
        env2: Dict[str, Any] = {}
        try:
            exec(assignment, {}, env2)
            val2 = env2.get(var_name)
            if isinstance(val2, dict):
                return val2
        except Exception:
            continue

    return None


def _rows_from_event_dict(d: Dict[str, Any], *, event_type_key: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for event_name, info in d.items():
        if not isinstance(info, dict):
            continue
        date = str(info.get("date", "")).strip()
        et = str(info.get(event_type_key, "")).strip()
        desc = str(info.get("description", "")).strip()
        rows.append(
            {
                "date": date,
                "event": str(event_name).strip(),
                "event_type": et,
                "description": desc,
            }
        )
    return rows


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]

    sources: List[Tuple[Path, List[Tuple[str, str]]]] = [
        (repo_root / "apple_event_analysis.ipynb", [("apple_events", "event_type")]),
        (repo_root / "nvidia_event_analysis.ipynb", [("nvidia_events", "event_type")]),
        (repo_root / "tesla_event_analysis.ipynb", [("tesla_events", "event_type")]),
        (repo_root / "innovation_sector_event_analysis.ipynb", [("innovation_events", "event_type")]),
        (
            repo_root / "healthcare_sector_event_analysis.ipynb",
            [("drug_innovations", "innovation_type"), ("tech_innovations", "innovation_type")],
        ),
    ]

    all_rows: List[Dict[str, str]] = []

    for nb_path, vars_and_type_keys in sources:
        nb = _load_notebook(nb_path)
        for var_name, type_key in vars_and_type_keys:
            d = _extract_var_from_cells(nb, var_name)
            if d is None:
                raise RuntimeError(f"Could not extract {var_name} from {nb_path.name}")
            all_rows.extend(_rows_from_event_dict(d, event_type_key=type_key))

    # Sort chronologically (date is YYYY-MM-DD)
    all_rows.sort(key=lambda r: (r["date"], r["event"]))

    out_path = repo_root / "data" / "timeline_all_events.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "event", "event_type", "description"])
        w.writeheader()
        w.writerows(all_rows)

    print(f"Wrote {len(all_rows)} events -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



