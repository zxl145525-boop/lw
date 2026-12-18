"""Post-hoc feasibility audit only. No action mix exported for policy use."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag,eye,hstack,vstack,csr_matrix
from report_v6 import REF
from run_v13 import ROOT,r,save


def vectors():
    counts=np.array([(a,b,30-a-b) for a in range(1,29) for b in range(1,30-a)])
    weights=np.asarray(r.SCENARIO_WEIGHTS)
    return np.minimum(1,np.exp(np.log(counts/10)@weights.T))


def bound(minimum=1.,direction=False,maximize=False):
    # Every no-coverage month has the same zero vector. Relax the multiples
    # of 1/90 constraint and allow arbitrary mixtures independently by group.
    v=np.vstack((vectors(),np.zeros(7)))
    n=len(v)
    target=np.concatenate([np.asarray(REF[k]).T.ravel() for k in ("I","II")])
    A=block_diag([v.T]*4,format="csr")
    N=A.shape[1]
    eq=hstack((block_diag([np.ones((1,n))]*4),csr_matrix((4,28))))
    inequalities=[hstack((A,-eye(28))),hstack((-A,-eye(28)))]
    rhs=[target,-target]
    if direction:
        # Relax strict direction to allow equality, hence a lower bound.
        diff=block_diag([np.hstack((-np.eye(7),np.eye(7)))]*2)
        signs=np.sign(diff@target)
        inequalities.append(hstack((csr_matrix(-signs[:,None]*(diff@A).toarray()),csr_matrix((14,28)))))
        rhs.append(np.zeros(14))
    objective=np.r_[np.zeros(N),np.ones(28)/28]
    if maximize:
        inequalities.append(csr_matrix(objective[None,:]))
        rhs.append([.1])
        objective=np.zeros(N+28)
        objective[n-1:N:n]=.25
    limits=([(0,None)]*(n-1)+[(0,1-minimum)])*4+[(0,None)]*28
    res=linprog(objective,A_ub=vstack(inequalities),b_ub=np.concatenate(rhs),
                A_eq=eq,b_eq=np.ones(4),bounds=limits,method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return 1-res.fun if maximize else res.fun


if __name__=="__main__":
    result=dict(equal_min=float(vectors()[:,0].min()),all_covered=bound(),
                all_covered_signs=bound(direction=True),unrestricted=bound(0),
                max_mean_coverage_at_point_one=bound(0,maximize=True),
                max_mean_coverage_with_signs=bound(0,True,True))
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/"bounds.json",result)
    print(result)
