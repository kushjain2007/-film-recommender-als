import numpy as np

# Solves the ridge problem: x = (F^T F + lam I)^-1 F^T r, the best vector for one viewer (or film).
def ridge_solve(F,r,lam):
    d=F.shape[1]
    return np.linalg.solve(F.T@F+lam*np.eye(d),F.T@r)

# For every id (viewer or film), lists the positions of its known ratings.
def group_by(ids):
    groups={}
    for position,one_id in enumerate(ids):
        groups.setdefault(one_id,[]).append(position)
    return {one_id:np.array(positions) for one_id,positions in groups.items()}

# One half-sweep: keep the other side fixed and solve a ridge problem for every id on this side.
# Ids with no known rating are not in groups, so their vector stays zero.
def update_side(X,Y,own_ids,other_ids,ratings,groups,lam):
    for one_id,positions in groups.items():
        X[one_id]=ridge_solve(Y[other_ids[positions]],ratings[positions],lam)

# Objective = sum of squared errors over known ratings + lam * (sum of all squared numbers in P and Q).
def objective(P,Q,viewers,films,ratings,lam):
    errors=ratings-np.sum(P[viewers]*Q[films],axis=1)
    return np.sum(errors**2)+lam*(np.sum(P**2)+np.sum(Q**2))

# ALS: start with small random Q, then alternate exact ridge updates of P (viewers) and Q (films).
# Returns P, Q and the objective after every half-sweep.
def run_als(viewers,films,ratings,n_viewers,n_films,d,lam,sweeps=20,seed=0):
    rng=np.random.default_rng(seed)
    P=np.zeros((n_viewers,d))
    Q=0.1*rng.standard_normal((n_films,d))
    Q[np.setdiff1d(np.arange(n_films),films)]=0
    viewer_groups=group_by(viewers)
    film_groups=group_by(films)
    history=[objective(P,Q,viewers,films,ratings,lam)]
    for sweep in range(sweeps):
        update_side(P,Q,viewers,films,ratings,viewer_groups,lam)
        history.append(objective(P,Q,viewers,films,ratings,lam))
        update_side(Q,P,films,viewers,ratings,film_groups,lam)
        history.append(objective(P,Q,viewers,films,ratings,lam))
    return P,Q,history

# Prediction = p dot q, clipped to 1..5. If the viewer or the film has a zero vector
# (no training rating), use the film mean instead (film_mean already holds the overall mean for unseen films).
def predict(P,Q,viewers,films,film_mean):
    predictions=np.sum(P[viewers]*Q[films],axis=1)
    no_vector=(P[viewers]==0).all(axis=1)|(Q[films]==0).all(axis=1)
    predictions[no_vector]=film_mean[films[no_vector]]
    return np.clip(predictions,1,5)

# Root mean squared error between predictions and true ratings.
def rmse(predictions,ratings):
    return np.sqrt(np.mean((predictions-ratings)**2))
