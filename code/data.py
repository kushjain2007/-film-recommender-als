import numpy as np

N_VIEWERS=943
N_FILMS=1682

# Reads a MovieLens file (viewer, film, rating, time) and makes ids start at 0.
def load_u(path):
    table=np.loadtxt(path,dtype=int)
    return table[:,0]-1,table[:,1]-1,table[:,2].astype(float)

# Randomly holds out 10% of the ratings as validation (fixed seed so it is always the same split).
def split_validation(viewers,films,ratings,seed=0):
    order=np.random.default_rng(seed).permutation(len(ratings))
    n_val=len(ratings)//10
    val,train=order[:n_val],order[n_val:]
    return (viewers[train],films[train],ratings[train]),(viewers[val],films[val],ratings[val])

# Number of training ratings of each film.
def film_counts(films):
    return np.bincount(films,minlength=N_FILMS)

# Baseline: each film's training mean; films with no training rating get the overall training mean.
def film_mean_baseline(films,ratings):
    counts=film_counts(films)
    sums=np.bincount(films,weights=ratings,minlength=N_FILMS)
    means=np.full(N_FILMS,ratings.mean())
    means[counts>0]=sums[counts>0]/counts[counts>0]
    return means
