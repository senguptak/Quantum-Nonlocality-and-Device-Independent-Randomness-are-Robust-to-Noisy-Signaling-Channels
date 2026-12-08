def getFacet():
    """
    Define the facet H_p in Eq 16 of the manuscript
    """

    r1 = [0, 1+beta**2, 0, 0]
    r2 = [0, beta**2, 1, 0]
    r3 = [0, -beta*(beta**2 + beta - 1), 0, 0]
    r4 = [-beta*(beta**2 -1), -beta**2*(1+beta), 0, beta]

    F = (1/Gamma) * np.array([r1,r2,r3,r4])

    return F

def getQuantumDist(sys):
    """
    Convert a two-qubit quantum strategy parameterization into its behavior
    """
    [a0, a1, b0, b1, th] = sys[:] # Quantum strategy
    
    [id,sx,sy,sz] = [qtp.qeye(2),qtp.sigmax(),qtp.sigmay(),qtp.sigmaz()]
    state = cos(th)*qtp.ket('00') + sin(th)* qtp.ket('11')
    state = state.proj() # State

    A0 = cos(a0)*sz + sin(a0)*sx
    A1 = cos(a1)*sz + sin(a1)*sx
    B0 = cos(b0)*sz + sin(b0)*sx
    B1 = cos(b1)*sz + sin(b1)*sx

    # Alice POVM elements
    M00 = (1/2)*(id + A0)
    M10 = (1/2)*(id - A0)
    M01 = (1/2)*(id + A1)
    M11 = (1/2)*(id - A1)

    # Bob POVM elements
    N00 = (1/2)*(id + B0)
    N10 = (1/2)*(id - B0)
    N01 = (1/2)*(id + B1)
    N11 = (1/2)*(id - B1)

    APOVM = [[M00,M10],[M01,M11]]
    BPOVM = [[N00,N10],[N01,N11]]

    # Behavior
    dist = np.zeros((4,4))
    for x in range(2):
        for y in range(2):
            for a in range(2):
                for b in range(2):
                    Op = qtp.tensor(APOVM[x][a],BPOVM[y][b])
                    prob = (state * Op).tr().real
                    i = 2*x + a
                    j = 2*y + b
                    dist[i][j] = prob

    return dist

def getLocalStrat(alpha, beta, poly):
    """
    Convert a determinisitic local strategy, parameterized by angles alpha[x][y] and beta[x][y], into a behavior. Poly = 0,1,2,3 chooses which polytope S the behavior belongs to, ie, S_{(1,p),(1,p)}, S_{(1,p),(p,1)}, S_{(p,1),(1,p)} or S_{(p,1),(p,1)}.
    """
    # Note that alpha[x][y] in 0,1 and beta[x][y] in 0,1, so we have to write (-1)**alpha[x][y] etc

    A_obs = []
    B_obs = []

    # The following defines the marginals <A_{x,y}> and <B_{x,y}> according to Eqs. F17 to F20 in the manuscript
    # S_{(1,p),(1,p)}
    if poly == 0:
        A00 = p*(-1)**alpha[0][0] + (1-p)*(-1)**alpha[0][1]
        A10 = p*(-1)**alpha[1][0] + (1-p)*(-1)**alpha[1][1]

        A01 = (-1)**alpha[0][1]
        A11 = (-1)**alpha[1][1]

        B00 = p*(-1)**beta[0][0] + (1-p)*(-1)**beta[1][0]
        B01 = p*(-1)**beta[0][1] + (1-p)*(-1)**beta[1][1]

        B10 = (-1)**beta[1][0]
        B11 = (-1)**beta[1][1]
        
    elif poly == 1: # S_{(1,p),(p,1)}
        A00 = p*(-1)**alpha[0][0] + (1-p)*(-1)**alpha[0][1]
        A10 = p*(-1)**alpha[1][0] + (1-p)*(-1)**alpha[1][1]

        A01 = (-1)**alpha[0][1]
        A11 = (-1)**alpha[1][1]

        B00 = (-1)**beta[0][0]
        B01 = (-1)**beta[0][1]

        B10 = p*(-1)**beta[1][0] + (1-p)*(-1)**beta[0][0]
        B11 = p*(-1)**beta[1][1] + (1-p)*(-1)**beta[0][1]
        
    elif poly == 2: # S_{(p,1),(1,p)}
        A00 = (-1)**alpha[0][0]
        A10 = (-1)**alpha[1][0]

        A01 = p*(-1)**alpha[0][1] + (1-p)*(-1)**alpha[0][0]
        A11 = p*(-1)**alpha[1][1] + (1-p)*(-1)**alpha[1][0]

        B00 = p*(-1)**beta[0][0] + (1-p)*(-1)**beta[1][0]
        B01 = p*(-1)**beta[0][1] + (1-p)*(-1)**beta[1][1]

        B10 = (-1)**beta[1][0]
        B11 = (-1)**beta[1][1]

    elif poly == 3: # S_{(p,1),(p,1)}
        A00 = (-1)**alpha[0][0]
        A10 = (-1)**alpha[1][0]

        A01 = p*(-1)**alpha[0][1] + (1-p)*(-1)**alpha[0][0]
        A11 = p*(-1)**alpha[1][1] + (1-p)*(-1)**alpha[1][0]

        B00 = (-1)**beta[0][0]
        B01 = (-1)**beta[0][1]

        B10 = p*(-1)**beta[1][0] + (1-p)*(-1)**beta[0][0]
        B11 = p*(-1)**beta[1][1] + (1-p)*(-1)**beta[0][1]

    Axy = [ [A00,A01] , [A10,A11] ]
    Bxy = [ [B00,B01] , [B10,B11] ]

    # Compute behavior
    dist = np.zeros((4,4))
    for x in range(2):
        for y in range(2):
            for a in range(2):
                for b in range(2):
                    i = 2*x + a
                    j = 2*y + b

                    A_op = Axy[x][y]
                    B_op = Bxy[x][y]

                    # Convert to probabilities according to Eq F21
                    dist[i][j] = (1/4)*(1 + (-1)**a * A_op)*(1 + (-1)**b * B_op)
    return dist

def checkAllLocals():
    """
    Evaluate the inner product of H_p in Eq 16 with every vertex defined in Eqs F17 to F20. Returns the maximum value.
    """
    # Get H_p    
    facet = getFacet()
    
    facet_vals = []
    # For every polytope that defines S_{(1,p)*,(1,p)*}
    for poly in range(4): 
        # 16 possible deterministic strategies for Alice indexed from 0 to 15
        for strat_idx_A in range(16):
            # 16 possible deterministic strategies for Bob indexed from 0 to 15
            for strat_idx_B in range(16):

                # Turn strategy index to a 4 bit string
                binary_A = format(strat_idx_A, '04b')
                binary_B = format(strat_idx_B, '04b')

                # Find corresponding values of alpha[x][y] and beta[x][y]
                alpha = np.zeros((2,2))
                beta = np.zeros((2,2))
                for x in range(2):
                    for y in range(2):
                        bin_idx = 2*x + y

                        # Look at entry bin_idx in string and add this
                        alpha[x][y] = int(binary_A[bin_idx])
                        beta[x][y] = int(binary_B[bin_idx])

                # Turn local strategy into behavior
                dist = getLocalStrat(alpha, beta, poly)

                # Evaluate inner product
                value = 0
                for i in range(4):
                    for j in range(4):
                        value += dist[i][j] * facet[i][j]
                value = 1 - value # Value of V_p(P) in proposition 3 
                facet_vals += [value]
                
    return max(facet_vals)

def quantumValue():
    """
    Compute the violation of H_p <= 1 for the nonsignaling quantum strategy in Eq F23. We compute a range of values for theta between 0 and atan( beta**3 / (1+beta-beta**3)), according to Eq F25, and compute both the analytical bound and the numerical value from a calculation using QUTIP. 
    """

    ps = 100
    theta_max = atan( beta**3 / (1+beta-beta**3))
    theta_vals = np.linspace(0,theta_max,ps)
    facet_vals = np.zeros(ps)
    ana_vals = np.zeros(ps)
    it = 0

    # Get H_p
    facet = getFacet()
    
    for th in theta_vals:  
        # Define strategy
        phi = 2*atan(sqrt(tan(th)))
        a0 = -phi
        a1 = 0
        b0 = 0
        b1 = phi -pi
        sys = [a0, a1, b0, b1, th]

        # Get behavior
        dist = getQuantumDist(sys)

        # Compute inner product
        value = 0
        for i in range(4):
            for j in range(4):
                value += facet[i][j] * dist[i][j]
        facet_vals[it] = 1 - value 

        # Analytical value in F24
        ana_vals[it] = 1 - sin(th)**2/Gamma * ( (1+beta)*sin(th)/(sin(th)+cos(th)) - beta**3)
        it += 1

    # Make a plot
    fig = plt.figure()
    ax = fig.add_subplot()

    ax.plot(theta_vals, facet_vals,linewidth=2,linestyle='-',color="blue",label="Numerical")
    ax.plot(theta_vals, ana_vals,linewidth=2,linestyle='--',color="red",label="Analytical")
    
    ax.set_ylabel(r'Facet value',fontsize=16)
    ax.set_xlabel(r'$\theta$',fontsize=16)
    ax.grid(True)
    ax.tick_params(axis='both', labelsize= 14)
    ax.legend()
    
    return max(ana_vals)
                    
from math import sqrt,sin,cos,tan,log,exp,pi,atan,atan2
import numpy as np
import matplotlib.pyplot as plt
import qutip as qtp

# Note that at p > 0.9 the quantum violation becomes too small to see numerically 
p = 0.8
beta = 1- p
Gamma = (beta-1)*(beta**4 -beta**3 - 4*beta**2 - 2*beta -2)

max_LHV = checkAllLocals()
max_quantum = quantumValue()

print("-----------------")
print("Signaling noise p:", p)
print("Maximum local value:", max_LHV)
print("Quantum value:", max_quantum)
print("-----------------")