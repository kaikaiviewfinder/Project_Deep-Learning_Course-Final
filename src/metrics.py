import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence

from .text_utils import tokenize


def ngrams(tokens: Sequence[str], n: int) -> List[tuple]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def modified_precision(candidate: List[str], references: List[List[str]], n: int) -> tuple:
    cand_counts = Counter(ngrams(candidate, n))
    if not cand_counts:
        return 0, 0
    max_ref_counts = Counter()
    for ref in references:
        ref_counts = Counter(ngrams(ref, n))
        for gram, count in ref_counts.items():
            max_ref_counts[gram] = max(max_ref_counts[gram], count)
    clipped = {gram: min(count, max_ref_counts[gram]) for gram, count in cand_counts.items()}
    return sum(clipped.values()), sum(cand_counts.values())


def closest_ref_length(candidate_len: int, references: List[List[str]]) -> int:
    ref_lens = [len(ref) for ref in references]
    return min(ref_lens, key=lambda ref_len: (abs(ref_len - candidate_len), ref_len))


def corpus_bleu(candidates: List[str], references_list: List[List[str]], max_n: int = 4, smooth: float = 1e-9) -> Dict[str, float]:
    tokenized_candidates = [tokenize(c) for c in candidates]
    tokenized_refs = [[tokenize(r) for r in refs] for refs in references_list]

    results = {}
    for n_max in range(1, max_n + 1):
        precisions = []
        for n in range(1, n_max + 1):
            clipped_sum = 0
            total_sum = 0
            for cand, refs in zip(tokenized_candidates, tokenized_refs):
                clipped, total = modified_precision(cand, refs, n)
                clipped_sum += clipped
                total_sum += total
            precisions.append((clipped_sum + smooth) / (total_sum + smooth))

        cand_len = sum(len(c) for c in tokenized_candidates)
        ref_len = sum(closest_ref_length(len(c), refs) for c, refs in zip(tokenized_candidates, tokenized_refs))
        if cand_len == 0:
            bp = 0.0
        elif cand_len > ref_len:
            bp = 1.0
        else:
            bp = math.exp(1.0 - ref_len / max(cand_len, 1))

        score = bp * math.exp(sum(math.log(p) for p in precisions) / n_max)
        results[f"BLEU-{n_max}"] = float(score)
    return results


def lcs_len(x: List[str], y: List[str]) -> int:
    if not x or not y:
        return 0
    dp = [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        prev = 0
        for j in range(1, len(y) + 1):
            temp = dp[j]
            if x[i - 1] == y[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def rouge_l_single(candidate: List[str], references: List[List[str]]) -> float:
    best = 0.0
    for ref in references:
        lcs = lcs_len(candidate, ref)
        if lcs == 0:
            continue
        p = lcs / max(len(candidate), 1)
        r = lcs / max(len(ref), 1)
        score = 2 * p * r / max(p + r, 1e-12)
        best = max(best, score)
    return best


def meteor_single(candidate: List[str], references: List[List[str]]) -> float:
    """A lightweight METEOR-style score using exact unigram matches.

    This avoids external corpora downloads. It is suitable for course comparison,
    but it is not the official METEOR implementation.
    """
    best = 0.0
    cand_counter = Counter(candidate)
    for ref in references:
        ref_counter = Counter(ref)
        matches = sum((cand_counter & ref_counter).values())
        if matches == 0:
            continue
        precision = matches / max(len(candidate), 1)
        recall = matches / max(len(ref), 1)
        f_mean = (10 * precision * recall) / max(recall + 9 * precision, 1e-12)

        # Fragment penalty approximation: count matched chunks in candidate order.
        ref_positions = defaultdict(list)
        for idx, tok in enumerate(ref):
            ref_positions[tok].append(idx)
        last_ref_pos = -2
        chunks = 0
        used = set()
        for tok in candidate:
            pos = None
            for p in ref_positions.get(tok, []):
                if p not in used:
                    pos = p
                    break
            if pos is None:
                continue
            used.add(pos)
            if pos != last_ref_pos + 1:
                chunks += 1
            last_ref_pos = pos
        penalty = 0.5 * (chunks / max(matches, 1)) ** 3
        score = (1 - penalty) * f_mean
        best = max(best, score)
    return best


def build_cider_document_frequency(references_list: List[List[List[str]]], max_n: int = 4):
    df = [defaultdict(float) for _ in range(max_n)]
    n_docs = len(references_list)
    for refs in references_list:
        unique_grams_per_n = [set() for _ in range(max_n)]
        for ref in refs:
            for n in range(1, max_n + 1):
                unique_grams_per_n[n - 1].update(ngrams(ref, n))
        for n in range(1, max_n + 1):
            for gram in unique_grams_per_n[n - 1]:
                df[n - 1][gram] += 1.0
    return df, n_docs


def tfidf_vector(tokens: List[str], n: int, df, n_docs: int):
    grams = ngrams(tokens, n)
    counts = Counter(grams)
    total = max(sum(counts.values()), 1)
    vec = {}
    for gram, count in counts.items():
        tf = count / total
        idf = math.log((n_docs + 1.0) / (df[n - 1].get(gram, 0.0) + 1.0))
        vec[gram] = tf * idf
    return vec


def cosine_sim(v1: Dict[tuple, float], v2: Dict[tuple, float]) -> float:
    if not v1 or not v2:
        return 0.0
    dot = sum(v * v2.get(k, 0.0) for k, v in v1.items())
    norm1 = math.sqrt(sum(v * v for v in v1.values()))
    norm2 = math.sqrt(sum(v * v for v in v2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def cider_score(candidates: List[str], references_list: List[List[str]], max_n: int = 4) -> float:
    tokenized_candidates = [tokenize(c) for c in candidates]
    tokenized_refs = [[tokenize(r) for r in refs] for refs in references_list]
    df, n_docs = build_cider_document_frequency(tokenized_refs, max_n=max_n)

    scores = []
    for cand, refs in zip(tokenized_candidates, tokenized_refs):
        score_n = []
        for n in range(1, max_n + 1):
            cand_vec = tfidf_vector(cand, n, df, n_docs)
            ref_sims = []
            for ref in refs:
                ref_vec = tfidf_vector(ref, n, df, n_docs)
                ref_sims.append(cosine_sim(cand_vec, ref_vec))
            score_n.append(sum(ref_sims) / max(len(ref_sims), 1))
        scores.append(10.0 * sum(score_n) / max_n)
    return float(sum(scores) / max(len(scores), 1))


def evaluate_captions(candidates: List[str], references_list: List[List[str]]) -> Dict[str, float]:
    assert len(candidates) == len(references_list)
    tokenized_candidates = [tokenize(c) for c in candidates]
    tokenized_refs = [[tokenize(r) for r in refs] for refs in references_list]

    metrics = corpus_bleu(candidates, references_list, max_n=4)
    rouge_scores = [rouge_l_single(c, refs) for c, refs in zip(tokenized_candidates, tokenized_refs)]
    meteor_scores = [meteor_single(c, refs) for c, refs in zip(tokenized_candidates, tokenized_refs)]
    metrics["ROUGE-L"] = float(sum(rouge_scores) / max(len(rouge_scores), 1))
    metrics["METEOR-lite"] = float(sum(meteor_scores) / max(len(meteor_scores), 1))
    metrics["CIDEr-lite"] = cider_score(candidates, references_list)
    return metrics
