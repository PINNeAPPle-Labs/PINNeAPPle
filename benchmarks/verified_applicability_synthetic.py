"""Reproducible synthetic correlated-feature OOD benchmark."""
import json

import numpy as np

from pinneapple_analysis.verification.applicability import CalibratedDistance
from pinneapple_analysis.verification.ood_metrics import ranking_metrics


def run(seed=42):
    rng=np.random.default_rng(seed)
    cov=[[1,.95],[.95,1]]
    def sample(n):
        return rng.multivariate_normal([0,0],cov,n)
    detector=CalibratedDistance().fit(sample(500),sample(500))
    inside=sample(300)
    outside=sample(300)+[2,-2]
    scores=[detector.assess(x).score for x in np.concatenate([inside,outside])]
    return ranking_metrics([0]*300+[1]*300,scores)

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
