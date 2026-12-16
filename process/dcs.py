import numpy as np
from .autocorr import calculate_single_acf
from scipy.optimize import curve_fit

class analyticalSolns:

    def __init__(self,
                mua,
                mus_p,
                n,
                wv,
                rho,
                pl_samples=None,
                alpha = 1):
        
        # optical properties
        self.mua=mua
        self.mus_p=mus_p
        self.n=n
        self.alpha=alpha
        
        # experimental parameters
        self.wv=wv
        self.rho=rho
        self.pl_samples = pl_samples

        # calculations
        self.k_0 = 2*np.pi*self.n/self.wv

    def semi_infinite_g2(self,taus,Db,beta):

        """ 
        Semi-infinite solution to diffusion correlation equation
        Equation 2.40 chao zhou thesis

        Input:
        taus: lags for acf
        Db: Brownian diffusion coefficient, m^2/s
        beta: coherence parameter

        Output:
        g2: acf

        """

        Db=Db/1e9 # numerical stability for fit

        R = -1.440/self.n**2+0.710/self.n+0.668+0.0636*self.n # Effective reflection coefficient
        ze = 2/3*(1+R)/(1-R)
        z_b = ze/self.mus_p
        z_0 = (self.mua + self.mus_p)**-1
        r_1 =(self.rho**2 + z_0**2)**0.5
        r_2 = (self.rho**2 + (z_0 + 2*z_b)**2)**0.5
        delta_r2 = 6*Db*taus
        K = (3*self.mua*self.mus_p + self.alpha*self.mus_p**2*self.k_0**2*delta_r2)**0.5
        K_tau0 = (3*self.mua*self.mus_p)**0.5
        G1 = (3*self.mus_p/(4*np.pi))*(np.exp(-K*r_1)/r_1 - np.exp(-K*r_2)/r_2)
        G1_tau0=(3*self.mus_p/(4*np.pi))*(np.exp(-K_tau0*r_1)/r_1 - np.exp(-K_tau0*r_2)/r_2)
        g1 = abs(G1/G1_tau0)
        g2 = (1+beta*(g1**2))

        return g2
    
    def semi_infinite_g1(self,taus,Db):

        """ 
        Semi-infinite solution to diffusion correlation equation
        Equation 2.40 chao zhou thesis

        Input:
        taus: lags for acf
        Db: Brownian diffusion coefficient, m^2/s
        beta: coherence parameter

        Output:
        g2: acf

        """

        R = -1.440/self.n**2+0.710/self.n+0.668+0.0636*self.n # Effective reflection coefficient
        ze = 2/3*(1+R)/(1-R)
        z_b = ze/self.mus_p
        z_0 = (self.mua + self.mus_p)**-1
        r_1 =(self.rho**2 + z_0**2)**0.5
        r_2 = (self.rho**2 + (z_0 + 2*z_b)**2)**0.5
        delta_r2 = 6*Db*taus/1e9
        K = (3*self.mua*self.mus_p + self.alpha*self.mus_p**2*self.k_0**2*delta_r2)**0.5
        K_tau0 = (3*self.mua*self.mus_p)**0.5
        G1 = (3*self.mus_p/(4*np.pi))*(np.exp(-K*r_1)/r_1 - np.exp(-K*r_2)/r_2)
        G1_tau0=(3*self.mus_p/(4*np.pi))*(np.exp(-K_tau0*r_1)/r_1 - np.exp(-K_tau0*r_2)/r_2)
        g1 = abs(G1/G1_tau0)

        return g1
    
    def analytical_g1(self,taus,Db):

        '''
        returns |g_1|, i.e. magnitude of g_1
        '''

        Db = Db/1e9

        Y=self.pl_samples*self.mus_p
        g1=np.empty((len(taus),len(self.pl_samples)))

        for lagidx in range(len(taus)):
            g1[lagidx,:]=np.exp(-2*self.k_0**2*Y*Db*taus[lagidx]) # the imaginary part gets canceled out in the magnitude calculation

        g1=np.sum(g1,axis=1)
        g1 = g1/g1[0]

        return g1

def singleExponential(x,beta,tau_c):

    """ 
    single exponential function

    Input:
    x: lags
    beta: coherence parameter
    tau_c: decay constant

    Output:
    g2

    """
    y=1+beta*np.exp(-x/tau_c)
    return y

def singleExponential_Db(x, beta, Db):

    """ 
    single exponential function

    Input:
    x: lags
    beta: coherence parameter
    tau_c: decay constant

    Output:
    g2

    """
    (tau, k, Y ) = x
    y=1+beta*np.exp(-4*k**2*Db*Y*tau)
    return y

def calculate_fit_Db(signal,dt, k, Y,max_lag=1e-2,
                  num_taus = 50):
    
    acf, taus = calculate_single_acf(signal,dt,
                                      max_lag=max_lag,
                                      num_taus = num_taus)

    p0 = (0.2, 1e-5)  # initial guesses
    bounds = ([None,None], # e.g., gamma >= 0
            [None,None])

    popt, pcov = curve_fit(
            singleExponential_Db, (taus,k,Y),acf,
            p0=p0,
            bounds=bounds)
    
    return popt[0], popt[1], acf, taus

def calculate_fit_tauc(signal,dt,max_lag=1e-2,
                  num_taus = 50):
    
    acf, taus = calculate_single_acf(signal,dt,
                                      max_lag=max_lag,
                                      num_taus = num_taus)

    p0 = (0.2, 1e-5)  # initial guesses
    bounds = ([None,None], # e.g., gamma >= 0
            [None,None])

    popt, pcov = curve_fit(
            singleExponential, taus,acf,
            p0=p0,
            bounds=bounds)
    
    return popt[0], popt[1], acf, taus