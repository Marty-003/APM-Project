from plotting import plotResults
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma, denoise_tv_chambolle
from scipy.ndimage import spline_filter
import numpy as np

"""
    Methods applied:
        - Bilateral filter
        - TV-Chambolle smoothing
        - B-spline smoothing
        - FFT low-pass filtering    

    Tested: bilateral filter
    To implement: Wavelet, diffusion-based, matched filtering, vesselness-based approaches (from the article)
    TODO: compare all methods and choose the best one
"""

def smoothBSpline(ds_normalized, plot=False):
    """
    Apply B-spline smoothing to the normalized single frame image.
    Parameters:
        ds_normalized (xarray.DataArray): Normalized image data.
    Returns:
        ndarray: B-spline smoothed image.
    """
    arr = ds_normalized.values if hasattr(ds_normalized, 'values') else ds_normalized
    #imgn = ds_normalized.values
    imgn = arr
    img_bspline = spline_filter(imgn, order=3)

    if plot:
        plotCompare(ds_normalized, img_bspline, "B-spline smoothing")

    return img_bspline

def smoothTV(ds_normalized, plot=False):
    """
    Apply TV-Chambolle smoothing to the normalized single frame image.
    Parameters:
        ds_normalized (xarray.DataArray): Normalized image data.
    Returns:
        ndarray: TV-Chambolle smoothed image.
    """
    imgn = ds_normalized.values
    img_tv = denoise_tv_chambolle(imgn, weight=0.07)

    if plot:
        plotCompare(ds_normalized, img_tv, "TV-Chambolle smoothing")

    return img_tv

def smoothFFT(ds_normalized, plot=False):
    """
    Apply FFT low-pass filtering to the normalized single frame image.
    Parameters:
        ds_normalized (xarray.DataArray): Normalized image data.
    Returns:
        ndarray: FFT low-pass filtered image.   
    """
    imgn = ds_normalized.values

    # FFT low-pass filtering
    F = np.fft.fft2(imgn)
    Fshift = np.fft.fftshift(F)
    rows, cols = imgn.shape
    crow, ccol = rows // 2, cols // 2
    radius = 50
    mask = np.zeros((rows, cols), dtype=np.float32)
    Y, X = np.ogrid[:rows, :cols]
    dist = np.sqrt((X - ccol)**2 + (Y - crow)**2)
    mask[dist <= radius] = 1

    F_low = Fshift * mask
    F_ishift = np.fft.ifftshift(F_low)
    img_fft = np.fft.ifft2(F_ishift)
    img_fft = np.abs(img_fft)
    img_fft = (img_fft - img_fft.min()) / (img_fft.max() - img_fft.min())

    if plot:
        plotCompare(ds_normalized, img_fft, "FFT low-pass filtering")

    return img_fft

def smoothBilateral(ds_normalized, plot=False): 
    """
    Apply Bilateral filtering to the normalized single frame image.
    Parameters:
        ds_normalized (xarray.DataArray): Normalized image data.
    Returns:
        ndarray: Bilateral filtered image.
    """
    imgn = ds_normalized.values
    img_bilat = denoise_bilateral(imgn, sigma_color=0.05, sigma_spatial=2, channel_axis=None)

    if plot:
        plotCompare

    return img_bilat

def plotCompare(ds_normalized, img_smoothed, method_name):
    """
    Compare original normalized image with smoothed image.
    Parameters:
        ds_normalized (xarray.DataArray): Normalized image data.
        img_smoothed (ndarray): Smoothed image data.
        method_name (str): Name of the smoothing method for title.
    """
    imgn = ds_normalized.values

    figures = [
        {'data': imgn, 'title': "Original normalized", 'cmap': "gray", 'colorbar': True},
        {'data': img_smoothed, 'title': f"{method_name} smoothed", 'cmap': "gray", 'colorbar': True}
    ]

    plotResults(figures)