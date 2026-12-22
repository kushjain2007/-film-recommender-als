import numpy as np
import matplotlib.pyplot as plt
from als import ridge_solve,run_als

# Toy table: 3 viewers x 3 films, 6 known ratings.
table=np.loadtxt('data/toy_ratings.csv',delimiter=',',skiprows=1)
viewers,films,ratings=table[:,0].astype(int),table[:,1].astype(int),table[:,2]

# (a) Hand example: film numbers 1 and 2, ratings 3 and 5, lam=1 gives p=13/6.
p=ridge_solve(np.array([[1.],[2.]]),np.array([3.,5.]),1.0)[0]
print('hand example p =',p,' 13/6 =',13/6)
assert abs(p-13/6)<1e-12

# (b) First viewer update with every film number = 1 (d=1, lam=1) gives 2, 2, 2.667.
Q=np.ones((3,1))
first_update=[ridge_solve(Q[films[viewers==v]],ratings[viewers==v],1.0)[0] for v in range(3)]
print('first viewer update =',np.round(first_update,3))
assert np.allclose(first_update,[2,2,8/3])

# (c) The objective must never increase after either half-sweep.
P,Q,history=run_als(viewers,films,ratings,3,3,d=1,lam=1.0,sweeps=10)
print('objective:',np.round(history,4))
assert all(b<=a+1e-9 for a,b in zip(history,history[1:])),'objective went up!'
print('OK: objective never increases')

# (d) Figure.
plt.plot(history,marker='o')
plt.xlabel('half-sweep (odd = viewers, even = films)')
plt.ylabel('objective')
plt.title('Toy example')
plt.savefig('figures/toy_objective.png',dpi=120)
