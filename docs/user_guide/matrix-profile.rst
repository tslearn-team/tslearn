.. _matrix-profile:

Matrix Profile
==============

The Matrix Profile, :math:`MP`, is a new time series that can be calculated based on an input time series :math:`T` and a subsequence length :math:`m`. :math:`MP_i` corresponds to the minimal distance from the query subsequence :math:`T_{i\rightarrow i+m}` to any subsequence in :math:`T` [1]_.  As the distance from the query subsequence to itself will be equal to zero, :math:`T_{i-\frac{m}{4}\rightarrow i+\frac{m}{4}}` is considered as an exclusion zone. In order to construct the Matrix Profile, a distance profile which is :ref:`similar to the distance calculation used to transform time series into their shapelet-transform space <shapelets>`, is calculated for each subsequence, as illustrated below:

.. figure:: ../auto_examples/misc/images/sphx_glr_plot_distance_and_matrix_profile_001.svg
    :width: 80%
    :align: center

    For each segment, the distances to all subsequences of the time series are calculated and the minimal distance that does not correspond to the original location of the segment (where the distance is zero) is returned.


Implementation
--------------

The Matrix Profile implementation provided in ``tslearn`` uses numpy or wraps around STUMPY [2]_. Three different versions are available:

* ``numpy``: a slow implementation 
* ``stump``: a fast CPU version, which requires STUMPY to be installed
* ``gpu_stump``: a GPU implementation for univariate input that requires STUMPY and a GPU

Multivariate matrix profiles
-----------------------------

An event may repeat in only a subset of the channels of a time series.
For a series with :math:`d` channels, the ``numpy`` and ``stump`` implementations
return a profile with :math:`d` columns [4]_. Column ``k - 1`` gives the smallest
mean distance obtainable by matching :math:`k` channels to **one other window**
outside the exclusion zone. For each candidate window, this is the mean of
the :math:`k` smallest channel distances. The selected channels and the best
matching window may change with :math:`k`.

By default, each channel is standardized within its window. Set
``scale=False`` to compare the original values. A channel with a non-finite
value in either window cannot contribute to a match. If no eligible pair has
enough valid channels, the distance is infinite.

See :ref:`sphx_glr_auto_examples_misc_plot_multivariate_matrix_profile.py`
for an example of a pattern hidden by an unrelated sensor.


Possible Applications
---------------------

The Matrix Profile allows for many possible applications, which are well documented on the page created by the original authors [3]_. Some of these applications include: motif and shapelet extraction, discord detection, earthquake detection, and many more.


.. minigallery:: tslearn.matrix_profile.MatrixProfile
    :add-heading: Examples Involving Matrix Profile
    :heading-level: -


.. raw:: html

    <div style="clear: both;" />

References
----------

.. [1] C. M. Yeh, Y. Zhu, L. Ulanova, N.Begum et al.
       Matrix Profile I: All Pairs Similarity Joins for Time Series: A
       Unifying View that Includes Motifs, Discords and Shapelets.
       ICDM 2016.
.. [2] https://github.com/TDAmeritrade/stumpy
.. [3] https://www.cs.ucr.edu/~eamonn/MatrixProfile.html
.. [4] C.-C. M. Yeh, N. Kavantzas and E. Keogh.
       `Matrix Profile VI: Meaningful Multidimensional Motif Discovery
       <https://www.cs.ucr.edu/~eamonn/Motif_Discovery_ICDM.pdf>`_.
       ICDM 2017.
