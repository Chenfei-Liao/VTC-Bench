"""Paired evaluation. Overall includes samples missed by the original model."""


def group(origin, downsample):
    if not origin:
        return None
    return "B" if downsample else "A"


def summarize(rows):
    def accuracy(key, subset):
        correct = sum(row[key] for row in subset)
        total = len(subset)
        return {
            "correct": correct,
            "total": total,
            "accuracy_pct": round(100 * correct / total, 3) if total else None,
        }

    if not rows or len({row["doc_id"] for row in rows}) != len(rows):
        raise ValueError("Expected non-empty paired results with unique doc_id")
    result = {key: accuracy(key, rows) for key in ("origin", "downsample", "method")}
    for label in ("A", "B"):
        subset = [r for r in rows if group(r["origin"], r["downsample"]) == label]
        result[label] = accuracy("method", subset)
    return result


def macro_accuracy(rows, key):
    """MMStar's lmms-eval overall is a mean across L2 topics, not examples."""
    from collections import defaultdict
    from statistics import mean

    topics = defaultdict(list)
    for row in rows:
        topics[row["l2_category"]].append(row[key])
    return round(100 * mean(mean(values) for values in topics.values()), 3)
