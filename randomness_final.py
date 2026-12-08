def getObjA(ti, A, Z):
    """
    Get the BFF objective function for a quadrature node ti. 
    """
    F = [A[0][0], 1 - A[0][0]] # Alice's POVM
    objective = 0.0

    for a in range(2):
        objective += F[a]*(Z[a] + Dagger(Z[a]) + (1-ti)*Dagger(Z[a])*Z[a]) + ti*Z[a]*Dagger(Z[a]) 
        
    return objective

def solveSDP(sdp, m, A, B, Z):
    """
    Compute the sequence of SDPs to get a lower bound on the certified randomness
    """
    t,w = generateQuadrature(m) # Generate G-R quaderature nodes
    ent = 0
    for i in range(0,2*m):
        new_objective = getObjA(t[i],A,Z) # Update objective for current node
        sdp.set_objective(new_objective)
        sdp.solve('mosek') # Solve relaxation
        constant = w[i]/(math.log(2)*t[i])
        ent += constant*(1+sdp.dual) # 1 is for constant at front
    return ent

def calculateEntNew(q, mu):
    """
    Compute lower bound on certified randomness for a tilted-Bell functional T_q with parameter q in (2/5,1) at a depolarizing noise mu in [0,1], when Alice's input is sent to Bob with probability p, and her negated input is sent with probability 1-p (p in [1/2,1) is defined globally).
    """
    A = generate_measurements([2,2],'A') # Define operators in the problem
    B = generate_measurements([2,2,2,2],'B') # Bob has four measurements since he has two inputs (his input y, and the noisy copy of Alice's input x')
    Z = generate_operators('Z',2,hermitian = 0)
    allOperators = flatten([A,B,Z])

    # Define Bob's effective POVMs that depend on Bob's input y, and Alice's true input x. The noisy copy of Alice's input seen by Bob is x'.
    # Convention for Bob's measurements: 
    # B[0][0] -> y=0 x'=0
    # B[1][0] -> y=0 x'=1
    # B[2][0] -> y=1 x'=0
    # B[3][0] -> y=1 x'=1
    
    Nb_y0_x0 = [p*B[0][0] + (1-p)*B[1][0] , 1 - p*B[0][0] - (1-p)*B[1][0]]
    Nb_y0_x1 = [p*B[1][0] + (1-p)*B[0][0] , 1 - p*B[1][0] - (1-p)*B[0][0]]
    Nb_y1_x0 = [p*B[2][0] + (1-p)*B[3][0] , 1 - p*B[2][0] - (1-p)*B[3][0]]
    Nb_y1_x1 = [p*B[3][0] + (1-p)*B[2][0] , 1 - p*B[3][0] - (1-p)*B[2][0]]

    # Bob's observables
    B_y0_x0 = Nb_y0_x0[0] - Nb_y0_x0[1]
    B_y0_x1 = Nb_y0_x1[0] - Nb_y0_x1[1]
    B_y1_x0 = Nb_y1_x0[0] - Nb_y1_x0[1]
    B_y1_x1 = Nb_y1_x1[0] - Nb_y1_x1[1]

    # Alice's observables 
    A0 = A[0][0] - (1-A[0][0])
    A1 = A[1][0] - (1-A[1][0])
    
    extras = ["ABZ","AZ*Z"]
    monos = getExtraMonomials(A, B, Z, extras) # Get extra monomials

    subs = getSubs(A, B, Z) # PVM and commutation constraints

    # Functions for computing the optimal quantum strategy for T_q
    g1 = (1 - 2*q)/(-1 + 3*q)
    f1 = (sqrt(q) * sqrt(-2 + 5* q))/(1 - 3* q)

    g2 = sqrt(q/(6*q-2))
    f2 = -(sqrt(-2 + 5*q)/sqrt(-2 + 6*q))

    theta = 0.5*np.arctan2(f1,g1) 
    phi = np.arctan2(f2,g2) 

    # Optimal quantum strategy for T_q plus depolarizing noise mu
    a0 = pi/2
    a1 = 0
    b0 = phi
    b1 = pi - phi
    theta = theta 
    sys = [a0, a1, b0, b1, theta, mu]

    # Get observed Bell value of T_q at at mu-depolarizing noise. chsh_val is ignored here
    chsh_val, new_val = getBellVal(sys,q)
    
    # T_q Bell op expression
    Bell_op = (B_y0_x0 - B_y1_x0)*((1-2*q)/q) + A0*(B_y0_x0 + B_y1_x0) + A1*(B_y0_x1 - B_y1_x1)*(1-q)/q
    score = new_val

    momentIneqs = [] # Extras
    momentEqs = []
    opEqs = []
    opIneqs = []

    objective = getObjA(1,A,Z) # Place holder objective

    # Constraints that Bob does not see signaling on the level of correlations, else he would abort
    momentEqs += [B_y0_x0 - B_y0_x1]
    momentEqs += [B_y1_x0 - B_y1_x1]

    # Bell inequality constraint
    momentEqs += [Bell_op - score]
    
    time = stopwatch.Stopwatch()
    time.start()
    sdp = SdpRelaxation(allOperators, normalized = True, parallel = 0) # Create inital relaxation to solve
    
    sdp.get_relaxation(level = LEVEL, equalities = opEqs, inequalities = opIneqs, momentequalities = momentEqs, momentinequalities = momentIneqs[:], objective=objective, substitutions=subs, extramonomials = monos) 
  
    bound = solveSDP(sdp,m,A,B,Z) # Calculate bound

    if VERBOSE == True:
        print("Solved! Total time:",str(time),"H(A|X=0,E) > ",bound,"q_val",q)    
    time.stop()
    time.reset()
    return bound

def calculateEntCHSH(mu):
    """
    Compute lower bound on certified randomness for CHSH inequality at a depolarizing noise mu in [0,1], when Alice's input is sent to Bob with probability p, and her negated input is sent with probability 1-p (p in [1/2,1) is defined globally).
    """
    A = generate_measurements([2,2],'A') # Define operators in the problem
    B = generate_measurements([2,2,2,2],'B')
    Z = generate_operators('Z',2,hermitian = 0)
    allOperators = flatten([A,B,Z])
    
    # (same convention as above)
    Nb_y0_x0 = [p*B[0][0] + (1-p)*B[1][0] , 1 - p*B[0][0] - (1-p)*B[1][0]]
    Nb_y0_x1 = [p*B[1][0] + (1-p)*B[0][0] , 1 - p*B[1][0] - (1-p)*B[0][0]]
    Nb_y1_x0 = [p*B[2][0] + (1-p)*B[3][0] , 1 - p*B[2][0] - (1-p)*B[3][0]]
    Nb_y1_x1 = [p*B[3][0] + (1-p)*B[2][0] , 1 - p*B[3][0] - (1-p)*B[2][0]]
    
    B_y0_x0 = Nb_y0_x0[0] - Nb_y0_x0[1]
    B_y0_x1 = Nb_y0_x1[0] - Nb_y0_x1[1]
    B_y1_x0 = Nb_y1_x0[0] - Nb_y1_x0[1]
    B_y1_x1 = Nb_y1_x1[0] - Nb_y1_x1[1]
    
    A0 = A[0][0] - (1-A[0][0])
    A1 = A[1][0] - (1-A[1][0])
    
    extras = ["ABZ","AZ*Z"]
    monos = getExtraMonomials(A,B,Z,extras) # Get extra monomials

    subs = getSubs(A,B,Z) # Compute what we need to define outside summation

    # Optimal CHSH strategy plus mu depolarizing noise
    a0 = 0
    a1 = pi/2
    b0 = pi/4
    b1 = -pi/4
    theta = pi/4 
    sys = [a0, a1, b0, b1, theta, mu]

    # Get corresponding CHSH value
    chsh_val, new_val = getBellVal(sys, 1/2)

    # CHSH Bell operator
    Bell_op = A0 * (B_y0_x0 + B_y1_x0) + A1 * (B_y0_x1 - B_y1_x1)
    score = chsh_val

    momentIneqs = [] # Extras
    momentEqs = []
    opEqs = []
    opIneqs = []

    objective = getObjA(1,A,Z) # Place holder objective

    # Correlation NS constraints
    momentEqs += [B_y0_x0 - B_y0_x1]
    momentEqs += [B_y1_x0 - B_y1_x1]

    # CHSH constraint
    momentEqs += [Bell_op - score]
    
    time = stopwatch.Stopwatch()
    time.start()
    sdp = SdpRelaxation(allOperators, normalized = True, parallel = 0) # Create inital relaxation to solve
    
    sdp.get_relaxation(level = LEVEL, equalities = opEqs, inequalities = opIneqs, momentequalities = momentEqs, momentinequalities = momentIneqs[:], objective=objective, substitutions=subs, extramonomials = monos) 
     
    bound = solveSDP(sdp,m,A,B,Z) # Calculate bound
    
    if VERBOSE == True:
        print("Solved! Total time:",str(time),"H(A|X=0,E) > ",bound)  
    time.stop()
    time.reset()
    return bound

def generateQuadrature(m):
    """
    Generate G-R quadrature nodes and weights
    """
    t, w = chaospy.quad_gauss_radau(m, chaospy.Uniform(0, 1), 1)
    t = t[0]
    return t, w

def getExtraMonomials(A,B,Z,extras):
    """
    Return extra monomials ABZ and AZZ to add to SDP relaxation
    """
    monos = []
    ZZ = Z + [Dagger(z) for z in Z]
    Aflat = flatten(A)
    Bflat = flatten(B)
    
    for mon in extras:
        if mon == "ABZ":
            # Generate all combinations of ABZ
            for a in Aflat:
                for b in Bflat:
                    for z in ZZ:
                        monos += [a*b*z]
        elif mon == "AZ*Z":
            # Generate all combinations of AZ*Z
            for z in Z:
                monos += [A[0][0]*Dagger(z)*z]

    return monos[:]

def getSubs(A,B,Z):
    """
    Get all substitutions for the problem: PVM constraints and commutation constraints
    """
    subs = {}
    subs.update(projective_measurement_constraints(A,B)) # Alice and Bob have commutative projective measurements
    for a in flatten([A,B]):
        for z in Z:
            subs.update({z*a : a*z, Dagger(z)*a : a*Dagger(z)}) # Commutativity between Alice/Bob and Eve
    return subs

def getBellVal(sys, q):
    """
    Compute the value of the Bell operators T_q and CHSH for a two-qubit strategy sys
    """
    [a0, a1, b0, b1, theta, mu] = sys[:]
    
    [id,sx,sy,sz] = [qtp.qeye(2),qtp.sigmax(),qtp.sigmay(),qtp.sigmaz()]
    state = cos(theta) * qtp.ket('00') + sin(theta) * qtp.ket('11')
    state = (1-mu) * state.proj() + mu * qtp.tensor(id,id) /4

    M00 = (cos(a0/2)*qtp.ket('0') + sin(a0/2)*qtp.ket('1')).proj()
    M10 = id - M00

    M01 = (cos(a1/2)*qtp.ket('0') + sin(a1/2)*qtp.ket('1')).proj()
    M11 = id - M01

    N00 = (cos(b0/2)*qtp.ket('0') + sin(b0/2)*qtp.ket('1')).proj()
    N10 = id - N00

    N01 = (cos(b1/2)*qtp.ket('0') + sin(b1/2)*qtp.ket('1')).proj()
    N11 = id - N01

    A0 = M00 - M10
    A1 = M01 - M11
    B0 = N00 - N10
    B1 = N01 - N11
    
    CHSHOp = qtp.tensor(A0,B0 + B1) + qtp.tensor(A1,B0 - B1)
    newOp = ((1-2*q)/q) * qtp.tensor(id,B0 - B1) + qtp.tensor(A0,B0 + B1) + ((1-q)/q) * qtp.tensor(A1,B0 - B1)

    CHSHval = (state * CHSHOp).tr().real
    newOpVal = (state * newOp).tr().real
    return CHSHval, newOpVal

def optimizeNew(mu):
    """
    Heuristic approach to finding optimal parameter q for randomness certification at depolarizing noise mu and Alice-Bob signaling noise p (definied globally)
    """
    it = 0
    tol = 1e-4
    max_iter = 50

    # First find out if the function is increasing or decreasing with q to determine bounds of optimization
    opt_flag = 0
    r_p = calculateEntNew(p, mu)
    if r_p <= 1e-5: # q = p cannot certify entropy so exit
        if VERBOSE == True:
            print("Zero entropy")
        rand_opt = 0
        q_opt = p
    else:
        # If entropy can be certified, see if function is increasing or decreasing about q = p
        q_up = p + 1e-4
        q_down = p - 1e-4
        rand_up = calculateEntNew(q_up, mu)
        if rand_up > r_p:
            if VERBOSE == True:
                print("Gradient positive")
            opt_flag = 1 # Run following optimization procedure
            grad = 0
            qL = p
            qR = 1
        else:
            rand_down = calculateEntNew(q_down, mu)
            if rand_down > r_p:
                if VERBOSE == True:
                    print("Gradient negative")
                opt_flag = 1 # Run following optimization procedure
                grad = 1
                # if q_prev < p:
                #     qL = p - 0.1
                # else:
                qL = 0.46 # This fixed bound works well in practice
                qR = p
            else:
                rand_opt = r_p
                q_opt = p
                if VERBOSE == True:
                    print("Gradient zero")
                    print("Converged, q_opt:", q_opt, "rand_opt:", rand_opt) 
              
    while (opt_flag == 1):
        diff = (qL+qR)/2
        qL_test = (qL + diff)/2
        qR_test = (qR + diff)/2
            
        rL = calculateEntNew(qL_test, mu)
        rR = calculateEntNew(qR_test, mu)
        if (abs(rL - rR) < tol) or it > max_iter:
            opt_flag = 0
            randMid = calculateEntNew(diff, mu)
            rL = calculateEntNew(qL, mu)
            rR = calculateEntNew(qR, mu)
            randChoice = np.array([r_p,randMid,rL,rR])
            qChoice = np.array([p, diff, qL, qR])
            idx = np.argmax(randChoice)
            rand_opt = randChoice[idx]
            q_opt = qChoice[idx]
            if VERBOSE == True:
                if it > max_iter:
                    print("Did not converge, q_opt:", q_opt, "rand_opt:", rand_opt)
                else:
                    print("Converged, q_opt:", q_opt, "rand_opt:", rand_opt) 
        elif rL > rR:
            qR = diff
        elif rL < rR:
            qL = diff
        it += 1
            
    return rand_opt, q_opt

def optimize_q(x0):
    """
    Alternative Scipy-optimize-minimize code for finding optimal functional T_q
    """
    fun = lambda x : opt_obj(x)
    bnds = [[0.4, 1]]
    res = minimize(fun, x0, method='SLSQP', bounds=bnds, tol = 1e-8)
    return -res.fun, res.x

def opt_obj(x):
    return -calculateEntNew(x[0], mu)

from ncpol2sdpa import *

import math
from math import sqrt,sin,cos,tan,log,exp,pi
import numpy as np
import matplotlib.pyplot as plt
from sympy.physics.quantum.dagger import Dagger
import chaospy
import stopwatch
from scipy.optimize import minimize
from scipy.optimize import NonlinearConstraint
import qutip as qtp

"""
Code for BFF method is adapted from https://github.com/peterjbrown519/DI-rates
"""

VERBOSE = False
LEVEL = 2
m = 4

p = 0.7
mu = 0.05
rand_opt, opt_q = optimizeNew(mu)
rand_p = calculateEntNew(p, mu)
rand_CHSH = calculateEntCHSH(mu)
print("-----------------")
print("One way signaling noise p:", p)
print("Depolarizing noise mu:", mu)
print("Randomness from optimal tilted:", rand_opt, "q_opt:", opt_q)
print("Randomness from tilted q = p:", rand_p)
print("Randomness from CHSH:", rand_CHSH)
print("-----------------")