"""Whether a picture placed by the motion sensor alone stands where it says: things far off have to show in it where a firmly placed picture beside it puts them."""

import cv2
import numpy as np


def off(a, b, K, turn, least=30):
    """By how many pixels, at the middle of all matches, picture a misses b (grey, the same lens) when turned as told, a to b; None with too few matches to say"""
    find, even = cv2.SIFT_create(6000, contrastThreshold=0.01), cv2.createCLAHE(3, (8, 8))
    (pa, da), (pb, db) = (find.detectAndCompute(even.apply(x), None) for x in (a, b))
    if da is None or db is None or len(da) < least or len(db) < 2:
        return None
    hits = [x for x, y in cv2.BFMatcher().knnMatch(da, db, 2) if x.distance < 0.8 * y.distance]
    if len(hits) < least:
        return None
    pa, pb = np.array([pa[x.queryIdx].pt for x in hits]), np.array([pb[x.trainIdx].pt for x in hits])
    ok = cv2.findHomography(pa, pb, cv2.RANSAC, 12.0)[1]
    ok = np.zeros(len(pa), bool) if ok is None else ok.ravel() > 0
    if ok.sum() < least:
        return None
    ray = np.c_[(pa[ok] - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(ok.sum())] @ np.asarray(turn).T
    at = ray[:, :2] / np.where(ray[:, 2:] > 0.05, ray[:, 2:], np.inf) * [K[0, 0], K[1, 1]] + K[:2, 2]
    return float(np.median(np.linalg.norm(at - pb[ok], axis=1)))


def sharp(a):
    return float(cv2.Laplacian(a, cv2.CV_64F).var())
