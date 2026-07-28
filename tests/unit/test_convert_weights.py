"""Unit tests for the pure numpy weight-layout conversions in convert_weights.py.

These verify the exact axis permutations independently of any framework
being installed -- a mistake here would silently produce a shape-valid but
numerically wrong kernel, so shape alone isn't sufficient verification.
"""
import numpy as np

import convert_weights as cw


def test_convert_conv3d_kernel_shape_and_values():
    # Keras Conv3D kernel: (kD, kH, kW, Cin, Cout)
    kd, kh, kw, cin, cout = 3, 3, 3, 2, 4
    kernel = np.arange(kd * kh * kw * cin * cout).reshape(kd, kh, kw, cin, cout)

    converted = cw.convert_conv3d_kernel(kernel)

    assert converted.shape == (cout, cin, kd, kh, kw)
    # spot-check specific elements land where expected after the permutation
    for d, h, w, ci, co in [(0, 0, 0, 0, 0), (2, 1, 0, 1, 3), (1, 2, 2, 0, 2)]:
        assert converted[co, ci, d, h, w] == kernel[d, h, w, ci, co]


def test_convert_conv3d_transpose_kernel_shape_and_values():
    # Keras Conv3DTranspose kernel: (kD, kH, kW, Cout, Cin) -- note Cout before Cin,
    # the reverse of a regular Conv3D kernel's channel axis order.
    kd, kh, kw, cout, cin = 2, 2, 2, 5, 3
    kernel = np.arange(kd * kh * kw * cout * cin).reshape(kd, kh, kw, cout, cin)

    converted = cw.convert_conv3d_transpose_kernel(kernel)

    # PyTorch ConvTranspose3d weight: (Cin, Cout, kD, kH, kW)
    assert converted.shape == (cin, cout, kd, kh, kw)
    for d, h, w, co, ci in [(0, 0, 0, 0, 0), (1, 1, 0, 4, 2), (0, 1, 1, 2, 1)]:
        assert converted[ci, co, d, h, w] == kernel[d, h, w, co, ci]


def test_convert_dense_kernel_shape_and_values():
    # Keras Dense kernel: (in_features, out_features)
    in_f, out_f = 6, 3
    kernel = np.arange(in_f * out_f).reshape(in_f, out_f)

    converted = cw.convert_dense_kernel(kernel)

    assert converted.shape == (out_f, in_f)
    np.testing.assert_array_equal(converted, kernel.T)
