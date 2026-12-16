def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def cer(predictions, references):
    errors = sum(levenshtein(p, r) for p, r in zip(predictions, references))
    return errors / max(1, sum(len(r) for r in references))


def wer(predictions, references):
    errors = sum(levenshtein(p.split(), r.split()) for p, r in zip(predictions, references))
    return errors / max(1, sum(len(r.split()) for r in references))
