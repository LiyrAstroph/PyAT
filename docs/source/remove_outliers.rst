.. _remove_outliers_label:

Remove Outliers
===============

Astronomical light curves often contain spurious data points (outliers) caused
by cosmic rays, instrumental glitches, or bad photometry. These points can
seriously bias subsequent analysis, such as variability modeling or
cross-correlation studies. PyAT provides a simple procedure to identify and
remove outliers using a median filter.

PyAT Implementation
-------------------

The procedure first smooths the flux array ``y`` with a median filter of a
given window ``size``, obtaining a robust local estimate
:math:`\tilde{y}_i` that is insensitive to isolated spikes. For each data
point, the standardized deviation from the median is computed as

.. math::

    s_i = \frac{|y_i - \tilde{y}_i|}{e_i},

where :math:`e_i` is the uncertainty of the :math:`i`-th point. Points whose
standardized deviation exceeds a threshold ``limit`` are flagged as outliers,

.. math::

    s_i \geq \mathrm{limit},

and are removed from the time series. The median filter is implemented with
``scipy.ndimage.median_filter`` using ``mode='nearest'`` so that points near
the edges are also handled.

.. note::

    The default ``size=1`` leaves the flux array unchanged (a median filter of
    width 1 is the identity), so **no** outliers will be removed. A window
    ``size > 1`` (typically an odd integer such as 3 or 5) must be specified
    for the filter to be effective.

.. function:: remove_outliers(t, y, yerr, size=1, limit=10)

    :annotation: numpy.ndarray, numpy.ndarray, numpy.ndarray, int, float -> numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray
    :synopsis: Remove outliers from a light curve using the median filter.

    :param t: Time array of the light curve.
    :param y: Flux array of the light curve.
    :param yerr: Error array of the light curve.
    :param size: Size of the median filter (see the note above; use ``size > 1``).
    :param limit: Threshold for outliers, measured in units of the standardized
                  deviation of a point from the median-filtered value.
    :return: ``t``, ``y``, ``yerr``, ``idx``.

             ``t``, ``y``, ``yerr`` are the arrays with the outliers removed.

             ``idx`` is an array containing the indexes of the removed outliers
             in the original input arrays.
    :rtype: numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray

Examples
--------

First import PyAT and load an example light curve:

.. code-block:: python

    import numpy as np
    from pyat import remove_outliers
    import matplotlib.pyplot as plt

    lc = np.loadtxt("lc1.txt")
    t, y, e = lc[:, 0], lc[:, 1], lc[:, 2]

For illustration, we inject a few artificial outliers into the data:

.. code-block:: python

    rng = np.random.default_rng(12)
    bad = rng.choice(len(t), 6, replace=False)
    y_inj = y.copy()
    y_inj[bad] += rng.choice([-1, 1], len(bad)) * 0.4

Then remove the outliers with a median filter of ``size=5`` and a threshold
of ``limit=5``:

.. code-block:: python

    tc, yc, ec, idx = remove_outliers(t, y_inj, e, size=5, limit=5)
    print("Removed {} outliers at indexes: {}".format(len(idx), idx))

We can visualize the result by plotting the data before and after cleaning:

.. code-block:: python

    from scipy import ndimage

    ys = ndimage.median_filter(y_inj, size=5, mode='nearest')

    fig = plt.figure(figsize=(8, 6))

    ax = fig.add_subplot(211)
    ax.errorbar(t, y_inj, e, ls="none", marker="o", ms=4, mfc="none",
                mec="C0", ecolor="C0", label="Data with outliers")
    ax.plot(t, ys, color="gray", lw=1, label="Median filter (size=5)")
    ax.plot(t[idx], y_inj[idx], ls="none", marker="x", ms=9, mew=2,
            color="C3", label="Removed outliers")
    ax.set_ylabel("Flux")
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.minorticks_on()

    ax2 = fig.add_subplot(212, sharex=ax)
    ax2.errorbar(tc, yc, ec, ls="none", marker="o", ms=4, mfc="none",
                 mec="C2", ecolor="C2", label="Cleaned data")
    ax2.set_ylabel("Flux")
    ax2.set_xlabel("Time (days)")
    ax2.legend(fontsize=9)
    ax2.minorticks_on()

    fig.tight_layout()
    fig.savefig("remove_outliers.jpg", dpi=300)
    plt.show()

The output figure is

.. figure:: _static/remove_outliers.jpg
    :alt: remove_outliers.jpg
    :align: center

    Outlier removal with the median filter. The gray curve in the upper panel
    is the median-filtered flux, red crosses mark the detected outliers, and
    the lower panel shows the cleaned light curve.

The ``idx`` array returned by the function is useful if one wants to keep
track of which points were discarded, for example to apply the same masking to
other data arrays of the same length.
