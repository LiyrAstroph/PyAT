PyAT
=====

**Py**\ thon **A**\ stronomical **T**\ ools.

PyAT is a package providing useful tools for astronomical analysis.
It is in continuous development and currently provides
the following procedures

- Estimate the systematic error of a light curve;
- Generate formatted input files for MICA package;
- Calculate mean and rms spectra and their line widths;
- Remove outliers from a light curve using the median filter;
- Rebin light curves using the inverse variance weighting;
- Rebin spectra by keeping the total flux unchanged;
- Calculate interpolated cross-correlation function (ICCF);
- Reconstruct light curves using damped random walk model;
- Detrend light curves using a linear trend;
- AGN spectral templates (Glikman et al. 2006; Vanden Berk et al. 2001);
- Quasar spectral energy distribution templates (Elvis et al. 1994; Shang et al. 2011);
- Merge spectral segments;
- Smooth data using Savitzky-Golay filter;
- Cosmological calculations.

++++++++++++++++++++++++++++++++++++++++++++++++++++++++
Read `the documentation <https://pyat.readthedocs.io>`_
++++++++++++++++++++++++++++++++++++++++++++++++++++++++

To install PyAT, use the terminal command 

.. code-block:: python

    #option 1: install PyAT from PyPI (if available)
    python -m pip install pyatools

    #note: the package name is `pyatools` instead of `pyat` 
    #      to avoid conflict with other packages.

    #option 2: download the source code and run
    python setup.py install --user
    # or
    python -m pip install .

    #option 3: install PyAT directly from the GitHub repository
    python -m pip install git+https://github.com/yanrongli/PyAT.git

    
  