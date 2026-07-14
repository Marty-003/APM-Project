import __main__
import matplotlib
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.widgets import Slider, RectangleSelector, Button
from matplotlib.patches import Rectangle
#matplotlib.use("TkAgg")   # use Tk backend to avoid Qt error
import xarray as xr
import numpy as np
from scipy import signal
from scipy.ndimage import binary_dilation, spline_filter, label
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma
from skimage.filters import sato, frangi, meijering, threshold_otsu
from skimage.restoration import denoise_tv_chambolle
from skimage.morphology import remove_small_objects, remove_small_holes, binary_erosion, binary_dilation
from scipy.signal import savgol_filter, butter, filtfilt

from smoothImage import smoothBSpline, smoothTV, smoothFFT, smoothBilateral
from normalizeImage import normalizeWithPercentile, normalizeWithThreshold, normAdjustedThr
from plotting import vesselHist, plotResults, linearHistogram

file_path_data = "D:/APM_Project/APM_KidneyProject-Natalia_new/APM_KidneyProject-Natalia_new/20241011b_control_f_vehicle_adult.nc"
file_path_mask = "D:/APM_Project/APM_KidneyProject-Natalia_new/APM_KidneyProject-Natalia_new/subject01_mask20241011b_control_f_vehicle_adult_mask.nc"

ds = xr.open_dataset(file_path_data, decode_timedelta=True)

print(ds)

var = ds['tlsc']

first_frame = var.isel(t=0)
first_frame.load()

mask_ds = xr.open_dataset(mask_path)
mask = mask_ds[list(mask_ds.data_vars)[0]]
mask.load()


print(first_frame.shape)
print(mask.shape)
first_frame.plot()


if __name__ == "__main__":
    imgNorm = normalizeWithThreshold(first_frame,  thr = 0.148, plot = True)
    #img_bspline = smoothBSpline(imgNorm)
    #imgNormP = normalizeWithPercentile(img_bspline, p_lo=1, p_hi=99, plot=True)
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    