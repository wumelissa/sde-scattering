#!/usr/bin/env python

import numpy as np

def find_nearest(array,value):

        """ 
        Find nearest value in array to input

        Input:
        array: array
        value: input value

        Output:
        idx: index of nearest value
        array[idx]: nearest value
        """

        array = np.asarray(array)
        idx = np.uint64((np.abs(array - value)).argmin())
        return idx, array[idx]

class simulateIntensity():
    # all units are in meters
    def __init__(self,
                 mua,
                 mus_p,
                 n_in,
                 wv,
                 rho,
                 g,
                 dt = 1e-7):
                #  Db = 1e-12):

        # optical properties
        self.mua=mua # absorption coeff
        self.mus_p=mus_p # reduced scattering coef
        self.n_in=n_in # tissue refractive index
        self.wv=wv # wavelength
        self.g=g # anisotropy
        self.k0=2*np.pi*self.n_in/self.wv # wavenumber

        # experimental properties
        self.rho=rho # source-detector separation
        self.dt = dt

        # dynamic properties
        # self.Db = Db

    def generate_pld(self, num_pls=100000):
        
        """ 
        Simulates a pathlength distribution for a semi-infinite medium
        Ref equation 4.16, boas thesis

        Input:
        num_pls: number of pathlengths to simulate

        Output:
        pls: pathlengths
        pld: density

        """

        e0=8.8541878128e-12 # electric constant
        m0=4*np.pi*1e-7 # magnetic constant
        c=1/np.sqrt(e0*m0) # speed of light

        ls=1/self.mus_p # photon random walk step length
        v = c/self.n_in # speed of light in medium
        Dp=v/(3*(self.mus_p+self.mua)) # photon diffusion coefficient

        r1=np.sqrt(self.rho**2 + ls**2)
        Reff=-1.44*self.n_in**-2+0.71*self.n_in**-1+0.668+0.0636*self.n_in
        zb=2*ls*(1+Reff)/(3*(1-Reff))
        r2=np.sqrt((2*zb + ls)**2 + self.rho**2)

        pls=np.linspace(self.rho/4, self.rho*500,num_pls) # pathlengths sampled
        term1=(np.sqrt(4*np.pi*Dp/(v*r1**2))*np.exp(-np.sqrt(v*self.mua*r1**2/Dp))-
            np.sqrt(4*np.pi*Dp/(v*r2**2))*np.exp(-np.sqrt(v*self.mua*r2**2/Dp)))**-1
        term2 = pls**(-3/2)*(np.exp(-v*r1**2/(4*Dp*pls))-np.exp(-v*r2**2/(4*Dp*pls)))*np.exp(-self.mua*pls)

        pld=term1*term2
        return pls, pld
        
    def sample_pld(self,
                   num_pls=100000,
                   num_samples=1000, rng = None):

        """ 
        Sample the pathlength distribution from simulation

        Input:
        num_pls: number of pathlengths to simulate
        num_samples: number of pathlengths to sample

        Output:
        pl_samples: pathlength samples
        pls: pathlengths
        pld: density
        """
        rng = np.random.default_rng() if rng is None else rng
        pls,pld=self.generate_pld(num_pls=num_pls)
        cdf=np.cumsum(pld)/np.sum(pld)
        pl_samples=np.empty((num_samples,1))

        samples=rng.uniform(size=num_samples)
        for sampleidx in range(0,len(samples)):
            pl_samples[sampleidx]=pls[find_nearest(cdf,samples[sampleidx])[0]]
        
        return pl_samples.ravel(), pls, pld