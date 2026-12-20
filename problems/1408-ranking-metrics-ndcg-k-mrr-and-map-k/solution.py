import math
import numpy as np

def dcg_at_k(rels, k):
    # TODO: sum of rels[i] / log2(i + 2) over the first k entries
    rels = np.array(rels)[:k]
    return np.sum(rels / np.log2(np.arange(len(rels)) + 2)).round(4)


def ndcg_at_k(rels, k):
    # TODO: dcg / ideal dcg (rels sorted descending), 0.0 if ideal is 0, rounded to 4 decimals
    dcg  = dcg_at_k(rels, k)
    idcg = dcg_at_k(sorted(rels, reverse=True), k) + 1e-8
    ndcg = dcg/idcg
    return round(ndcg.item(), 4)


def mrr(ranked_lists):
    # TODO: mean over queries of 1 / (rank of first relevant), 0 if none, rounded to 4 decimals
    MRR = 0
    for l in ranked_lists:
        l = np.array(l)
        if (l != 0).sum() > 0:
            k = 1 + np.where(l != 0)[0][0]
            MRR += 1 / k

    MRR = MRR / len(ranked_lists)
    return round(MRR, 4)


def map_at_k(ranked_lists, k):
    # TODO: mean over queries of average precision at k (denominator min(k, R)), rounded to 4 decimals
    mAP = 0
    for l in ranked_lists:
        R = sum(l)
        if R == 0:
            continue
        l = np.array(l)[:k]
        P = np.cumsum(l) / np.arange(1, len(l)+1)
        AP = np.sum(P * l) / min(k, R)
        mAP += AP

    mAP = mAP / len(ranked_lists)
    return round(mAP, 4)